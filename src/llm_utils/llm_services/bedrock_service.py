"""
AWS Bedrock service — boto3 ``bedrock-runtime.converse``.

Unlike the OpenAI-compatible providers (DeepSeek / Z.AI / xAI / Moonshot, which
subclass ``OpenAIService``), Bedrock is NOT OpenAI-wire-compatible, so this is a
from-scratch ``BaseLLMService`` subclass — closest in shape to
``SlurmClusterService``. boto3 is sync-only, so each ``converse`` call runs in
``asyncio.to_thread`` inside the same semaphore-gathered concurrency pattern the
other services use, keeping the ``batch_chat`` seam identical.

Credentials come from the standard AWS credential chain (a named profile / env
``AWS_*`` / instance role) — NOT a bearer token. Same code on every host; only
the per-host AWS credential provisioning differs, exactly like the other API keys.

Config knobs (constructor kwargs, or a consumer's config loader), all optional:
  - ``aws_profile``  — named profile; else ``AWS_PROFILE`` env; else default chain.
  - ``aws_region``   — else ``AWS_REGION`` / ``AWS_DEFAULT_REGION`` env; else us-east-1.
"""
import asyncio
import base64
import os
from typing import Any, Dict, List, Optional, Tuple, Union

from ..base_llm_service import (
    BaseLLMService, _backoff_seconds, is_account_fatal_error, is_rate_limit_error,
    make_mechanism_error, redact_secrets, same_endpoint, text_or_empty_output,
)
from ..exceptions import FatalModelError, InvalidCredentialError
from ..llm_model import LLMModel
from ..media_utils import encode_image_to_b64
from .ordered_parts import OrderedParts, image_path_or_object, is_text
from .._logging import get_logger

logger = get_logger(__name__)

# MIME → Bedrock converse image `format` enum (converse wants raw bytes + a
# format tag, not a base64 data-URI like the OpenAI-shaped `image_url`).
_BEDROCK_IMAGE_FORMATS = {
    "image/png": "png",
    "image/jpeg": "jpeg",
    "image/jpg": "jpeg",
    "image/gif": "gif",
    "image/webp": "webp",
}

# Errors that mean the AWS CREDENTIALS are bad/expired — they will NOT recover
# mid-run, so retrying every row is pointless (slow) and the right response is to
# stop the whole run FAST with an actionable message. Temporary STS credentials
# in particular expire after hours and are not auto-refreshed by boto3.
_CREDENTIAL_MARKERS = (
    "ExpiredToken", "ExpiredTokenException",
    "UnrecognizedClientException", "InvalidClientTokenId",
    "SignatureDoesNotMatch", "InvalidSignatureException",
    "CredentialsError", "NoCredentialsError", "TokenRefreshRequired",
)
# Errors that mean this model isn't invocable with the current creds (not enabled
# in the account / no invoke permission / wrong id) — also won't recover mid-run.
_ACCESS_MARKERS = ("AccessDeniedException", "AccessDenied")


class BedrockCredentialsError(InvalidCredentialError):
    """Raised (fail-fast) when Bedrock creds are expired/invalid, so a run stops
    with a clear message instead of grinding every row into a cryptic error.
    Subclasses ``InvalidCredentialError`` so a runner's account-fatal handler
    (``except AccountFatalError``) catches expired AWS creds too."""


class BedrockAccessError(FatalModelError):
    """Raised (fail-fast) when a Bedrock model can't be invoked with the current
    account/creds (not enabled, no permission, or a bad model id). Subclasses
    ``FatalModelError`` — per-model, so a runner can mark this model failed and
    continue with others."""


class BedrockService(BaseLLMService):
    """AWS Bedrock via bedrock-runtime.converse. Region/profile via config/env."""

    DEFAULT_REGION = "us-east-1"

    def __init__(self, model: LLMModel, **kwargs):
        super().__init__(
            # Conservative default for accounts with unknown TPM/RPM limits;
            # throttling is retried with backoff. Raise via kwargs if the
            # account's limits allow.
            max_concurrency=kwargs.pop("max_concurrency", 8),
            max_retries=kwargs.pop("max_retries", 5),
            batch_poll_interval=kwargs.pop("batch_poll_interval", 30),
            batch_timeout=kwargs.pop("batch_timeout", 3600),
        )
        self.model = model
        self.temperature = kwargs.get("temperature", 0.0)
        self.max_tokens = kwargs.get("max_tokens", 4096)
        self.expected_output_tokens = kwargs.get("expected_output_tokens")
        self.region = (
            kwargs.get("aws_region")
            or os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or self.DEFAULT_REGION
        )
        # None → boto3 default chain (which itself honours AWS_PROFILE env).
        self.aws_profile = kwargs.get("aws_profile") or os.environ.get("AWS_PROFILE")

        # Lazy import so the whole llm_utils import tree still loads in envs
        # without boto3 installed (only instantiating a Bedrock service needs it).
        try:
            import boto3
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "boto3 is required for Provider.BEDROCK — install the extra: "
                '`uv add "llm_utils[bedrock]"` (or `uv add boto3`).'
            ) from e

        session = (
            boto3.Session(profile_name=self.aws_profile)
            if self.aws_profile
            else boto3.Session()
        )
        self._client = session.client("bedrock-runtime", region_name=self.region)
        logger.info(
            "Initialized Bedrock service for %s (region=%s, profile=%s)",
            model.model_id, self.region, self.aws_profile or "default-chain",
        )

    def _resolved_destination(self, call_kwargs: dict):
        """``"us"`` when the client sends to the standard bedrock-runtime
        endpoint of a US region and the model id is not a global
        cross-region profile (which may run outside the US); else
        unresolved."""
        meta = getattr(self._client, "meta", None)
        region = getattr(meta, "region_name", None) or ""
        endpoint = getattr(meta, "endpoint_url", None) or ""
        if not region.startswith("us-"):
            return None, f"Bedrock region {region!r} is not a US region"
        expected = f"https://bedrock-runtime.{region}.amazonaws.com"
        if not same_endpoint(endpoint, expected):
            return None, f"Bedrock endpoint {endpoint!r} is not {expected!r}"
        if str(self.model.model_id).startswith("global."):
            return None, "a global inference profile may run outside the US"
        return "us", f"bedrock-runtime in {region}"

    # ------------------------------------------------------------------
    # Message formatting — Bedrock `converse` shape
    # ------------------------------------------------------------------

    @staticmethod
    def _image_block(img: Any) -> Dict[str, Any]:
        b64, mime = encode_image_to_b64(img)
        raw = base64.b64decode(b64)
        fmt = _BEDROCK_IMAGE_FORMATS.get((mime or "").lower(), "png")
        return {"image": {"format": fmt, "source": {"bytes": raw}}}

    @staticmethod
    def _format_messages(
        messages: List[Union[Tuple[str, Optional[Any]], OrderedParts]],
    ) -> List[Dict[str, Any]]:
        """One conversation as Bedrock ``converse`` messages.

        A ``(text, image_or_None)`` tuple renders as today: the text, then the
        tuple's images in order. An ``OrderedParts`` renders its text and image
        parts in exactly the order given (``ordered_parts.py``).
        """
        bedrock_msgs: List[Dict[str, Any]] = []
        for message in messages:
            if isinstance(message, OrderedParts):
                bedrock_msgs.append({"role": "user", "content": [
                    {"text": part} if is_text(part)
                    else BedrockService._image_block(image_path_or_object(part))
                    for part in message.parts]})
                continue
            text, image = message
            content: List[Dict[str, Any]] = [{"text": text}]
            if image is not None:
                images = image if isinstance(image, list) else [image]
                for img in images:
                    if img is None:
                        continue
                    content.append(BedrockService._image_block(img))
            bedrock_msgs.append({"role": "user", "content": content})
        return bedrock_msgs

    def _inference_config(self, temperature: float, max_tokens: int) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {"maxTokens": max_tokens}
        # Shared quirk rule — see BaseLLMService._accepts_temperature.
        if self._accepts_temperature():
            cfg["temperature"] = temperature
        return cfg

    def _converse(self, bedrock_msgs, system_message, temperature, max_tokens):
        """Sync boto3 converse call (run via asyncio.to_thread)."""
        params: Dict[str, Any] = {
            "modelId": self.model.model_id,
            "messages": bedrock_msgs,
            "inferenceConfig": self._inference_config(temperature, max_tokens),
        }
        if system_message:
            params["system"] = [{"text": system_message}]
        return self._client.converse(**params)

    @staticmethod
    def _extract_response(response: Dict[str, Any]) -> str:
        try:
            blocks = response["output"]["message"]["content"]
        except (KeyError, TypeError) as e:
            return make_mechanism_error(f"bedrock response parse error: {e}")
        text = "\n".join(b["text"] for b in blocks if isinstance(b, dict) and "text" in b)
        stop = response.get("stopReason", "unknown")
        return text_or_empty_output(
            text, stop, f"[LLM response filtered out due to: {stop}]")

    # ------------------------------------------------------------------
    # Async execution
    # ------------------------------------------------------------------

    async def _one_call(
        self,
        sem: asyncio.Semaphore,
        bedrock_msgs: List[Dict],
        system_message: Optional[str],
        temperature: float,
        max_tokens: int,
        is_test: bool,
        stop: Optional[list] = None,
    ) -> str:
        async with sem:
            if stop:
                # A sibling hit a fatal error: this request is never sent.
                return make_mechanism_error(
                    f"not sent: the batch stopped on {type(stop[0]).__name__}")
            for attempt in range(self.max_retries + 1):
                try:
                    response = await asyncio.to_thread(
                        self._converse,
                        bedrock_msgs, system_message, temperature, max_tokens,
                    )
                except Exception as e:
                    raw = str(e)
                    err = redact_secrets(raw)
                    dead_creds = any(m in raw for m in _CREDENTIAL_MARKERS)
                    no_access = any(m in raw for m in _ACCESS_MARKERS)
                    if (not (is_account_fatal_error(e) or dead_creds or no_access)
                            and is_rate_limit_error(e)
                            and attempt < self.max_retries):
                        wait = _backoff_seconds(attempt)
                        logger.warning(
                            "Bedrock throttled, retry %d/%d in %.1fs",
                            attempt + 1, self.max_retries, wait,
                        )
                        await asyncio.sleep(wait)
                        continue
                    # Final outcome: this call failed (one ledger row).
                    self._record_failure(e, is_test=is_test)
                    # Fail FAST on an exhausted credit balance / billing quota —
                    # account-global, never recovers mid-run (Bedrock creds are
                    # handled by the AWS-specific markers below).
                    self._raise_if_account_fatal(e)
                    # Fail FAST on dead creds / no-access — these never recover
                    # mid-run, so raise once (aborts the whole batch) instead of
                    # retrying every row into a cryptic MECHANISM_ERROR.
                    if dead_creds:
                        raise BedrockCredentialsError(
                            f"AWS Bedrock credentials are expired/invalid "
                            f"({self.model.model_id}): {err}\n"
                            f"Temporary STS credentials expire after a few hours "
                            f"and are NOT auto-refreshed — re-mint them where the "
                            f"AWS profile lives, then re-run."
                        ) from e
                    if no_access:
                        raise BedrockAccessError(
                            f"AWS Bedrock model not invocable "
                            f"({self.model.model_id}): {err}\n"
                            f"Check the model is enabled in the account and the id "
                            f"is exactly the invocable id (Claude = us.*-prefixed "
                            f"inference profile; qwen/deepseek/nova = bare on-demand id)."
                        ) from e
                    # Per-model 404 / not-found → FatalModelError (run can
                    # continue on other models), same as the sibling services.
                    self._check_fatal_error(e, self.model.model_id)
                    logger.error("Bedrock converse error (%s): %s", self.model.model_id, err)
                    return make_mechanism_error(err)
                # The call completed and is billed: record it once, and keep a
                # malformed body out of the failure path.
                try:
                    usage = response.get("usage") or {}
                    in_tok = usage.get("inputTokens", 0) or 0
                    out_tok = usage.get("outputTokens", 0) or 0
                except Exception:  # noqa: BLE001 — unreadable usage = unrecorded
                    in_tok = out_tok = None
                if in_tok is not None:
                    cost = (
                        in_tok * self.model.input_price
                        + out_tok * self.model.output_price
                    ) / 1_000_000
                    self._record_usage(in_tok, out_tok, cost, is_test)
                try:
                    return self._extract_response(response)
                except Exception as e:  # noqa: BLE001 — per-item contract
                    return make_mechanism_error(f"bedrock response parse error: {e}")
        return make_mechanism_error("retries exhausted (unreachable)")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def batch_chat(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        system_message: Optional[str] = None,
        is_test: bool = False,
        **kwargs,
    ) -> List[Tuple[str, str]]:
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        # Clamp to the model's provider-enforced output ceiling. Bedrock 400s
        # if maxTokens exceeds a model's hard limit (the registry carries the
        # per-model cap, e.g. the Amazon Nova rows).
        cap = getattr(self.model, "max_output_tokens", None)
        if cap is not None and max_tokens > cap:
            logger.debug(
                "Clamping maxTokens %d → %d (model cap for %s)",
                max_tokens, cap, self.model.model_id,
            )
            max_tokens = cap

        prepared = [
            (cid, self._format_messages(msgs)) for cid, msgs in conversations
        ]
        logger.info(
            "Sending %d Bedrock requests async (concurrency=%d)",
            len(prepared), self.max_concurrency,
        )

        async def _run() -> List[str]:
            sem = asyncio.Semaphore(self.max_concurrency)
            stop: list = []      # the first fatal error; queued requests stay unsent

            async def one(msgs):
                try:
                    return await self._one_call(
                        sem, msgs, system_message, temperature, max_tokens, is_test, stop)
                except Exception as e:
                    stop.append(e)
                    raise

            # Every request already sent finishes and is recorded before a
            # fatal error propagates (a cancelled await would leave a billed
            # call unrecorded).
            out = await asyncio.gather(*(one(msgs) for _, msgs in prepared),
                                       return_exceptions=True)
            if stop:
                raise stop[0]
            return out

        responses = asyncio.run(_run())
        return [(cid, resp) for (cid, _), resp in zip(prepared, responses)]

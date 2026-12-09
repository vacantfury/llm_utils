"""
Anthropic Claude service — two serving routes behind one ``batch_chat``:

- **realtime**: concurrent Messages-API requests (full list price, seconds
  turnaround);
- **native Message Batches API**: submit → poll ``processing_status ==
  "ended"`` → collect by ``custom_id``, at 50 % price.

``batch_chat`` auto-routes by estimated job cost (``batch_threshold_usd``);
``use_batch_api`` forces either route. ``chat`` / ``chat_structured`` are
always realtime.
"""
import os
import time
import contextvars
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple, Union

import pydantic
from anthropic import Anthropic

from ..base_llm_service import (
    BaseLLMService, make_mechanism_error, redact_secrets, require_row_provider,
    require_unique_ids, same_endpoint, text_or_empty_output,
)
from ..claude_api_policy import require_claude_api_allowed
from ..usage_callback import STATUS_TIMEOUT
from ..llm_model import LLMModel, ModelQuirk, Provider
from ..media_utils import encode_image_to_b64
from .ordered_parts import OrderedParts, image_path_or_object, is_text, tuple_view
from .._logging import get_logger

logger = get_logger(__name__)

# Thinking models (THINKING_SHARES_OUTPUT_BUDGET quirk) spend max_tokens on
# thought before a word of visible text appears — the caller's max_tokens
# means VISIBLE text, so grant this much extra for the thinking share.
# (Same convention as GoogleService.)
_THINKING_HEADROOM = 8192

# The endpoint Anthropic rows register (the SDK's default base URL).
_ANTHROPIC_API_URL = "https://api.anthropic.com"


def _extract_text(message) -> str:
    """Extract the visible text from a Claude message object: all text blocks
    joined, in order (thinking blocks carry ``.thinking``, not ``.text``, and
    are skipped)."""
    if not message.content:
        return ""
    return "".join(
        block.text for block in message.content if hasattr(block, "text")
    )


def _text_or_empty(message) -> str:
    """The message's visible text, or an ``EmptyOutput`` carrying its
    ``stop_reason`` (``"refusal"``, ``"max_tokens"``, ...) when it has none."""
    return text_or_empty_output(
        _extract_text(message), getattr(message, "stop_reason", None), "",
        legacy_blank_only=True)


class ClaudeService(BaseLLMService):
    """Service for Anthropic Claude models."""

    PROVIDER = Provider.ANTHROPIC   # the rows this endpoint serves
    # chat goes straight to the realtime API (it overrides the base chat,
    # which funnels through batch_chat), so it is admitted on its own.
    _SPEND_GUARDED = BaseLLMService._SPEND_GUARDED + ("chat",)

    def __init__(self, model: LLMModel, **kwargs):
        require_row_provider(self, model)   # the row must name this endpoint
        require_claude_api_allowed(model)   # paid Claude API is opt-in per process
        super().__init__(
            max_concurrency=kwargs.pop("max_concurrency", 20),
            max_retries=kwargs.pop("max_retries", 5),
            batch_poll_interval=kwargs.pop("batch_poll_interval", 30),
            batch_timeout=kwargs.pop("batch_timeout", 3600),
            use_batch_api=kwargs.pop("use_batch_api", None),
            batch_threshold_usd=kwargs.pop("batch_threshold_usd", None),
        )
        self.model = model
        # Read the env var at construction (not import) so a key exported
        # after `import llm_utils` still works — same timing as OpenAIService.
        self.api_key = kwargs.get("api_key") or os.getenv("ANTHROPIC_API_KEY")
        self.temperature = kwargs.get("temperature", 0.0)
        self.max_tokens = kwargs.get("max_tokens", 4096)
        self.expected_output_tokens = kwargs.get("expected_output_tokens")
        # Extra request params merged verbatim into every API call
        # (parity with the OpenAI family's api_params seam).
        self.api_params: Dict[str, Any] = kwargs.get("api_params") or {}

        if self.api_key:
            self.client = Anthropic(api_key=self.api_key)
        else:
            # No explicit key: fall back to the SDK's own credential resolution
            # (ANTHROPIC_AUTH_TOKEN, CLI-login keychain credentials, …). Still
            # fail EARLY — at construction, like the explicit-key path — when
            # that resolves nothing either.
            no_creds = ValueError(
                "Anthropic credentials not found. Set ANTHROPIC_API_KEY in "
                ".env, pass api_key, or authenticate the SDK (auth token / "
                "CLI login)"
            )
            try:
                self.client = Anthropic()
            except Exception as e:
                raise no_creds from e
            if not any(
                getattr(self.client, attr, None)
                for attr in ("api_key", "auth_token", "credentials")
            ):
                raise no_creds
        logger.info(f"Initialized Claude service with {model.model_id}")

    def _supports_native_batch(self) -> bool:
        return True

    def _resolved_destination(self, call_kwargs: dict):
        """The registered endpoint's jurisdiction when the client really
        sends there (no base-URL override from the environment)."""
        actual = str(getattr(self.client, "base_url", ""))
        if not same_endpoint(actual, _ANTHROPIC_API_URL):
            return None, f"client base URL {actual!r} is not the registered {_ANTHROPIC_API_URL!r}"
        return self.PROVIDER.jurisdiction, f"registered endpoint {_ANTHROPIC_API_URL}"

    def _output_budget(self, max_tokens: int) -> int:
        """Effective max_tokens: always-thinking models (Opus 5 / Fable 5)
        get headroom so thought tokens can't starve the caller's visible-text
        budget. Clamped to the model's hard output cap when the registry
        declares one."""
        if self.model.has_quirk(ModelQuirk.THINKING_SHARES_OUTPUT_BUDGET):
            budget = max_tokens + _THINKING_HEADROOM
        else:
            budget = max_tokens
        hard_cap = getattr(self.model, "max_output_tokens", None)
        return min(budget, hard_cap) if hard_cap else budget

    # ------------------------------------------------------------------
    # Message formatting
    # ------------------------------------------------------------------

    @staticmethod
    def _image_block(img: Any) -> Dict[str, Any]:
        b64, media_type = encode_image_to_b64(img)
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": b64,
            },
        }

    @staticmethod
    def _format_conversation(
        messages: List[Union[Tuple[str, Optional[Any]], OrderedParts]],
    ) -> List[Dict[str, Any]]:
        """One conversation as Anthropic messages.

        A ``(text, image_or_None)`` tuple renders as today: the tuple's images
        in order, then the text. An ``OrderedParts`` renders its text and image
        parts in exactly the order given (``ordered_parts.py``).
        """
        anthropic_msgs: List[Dict[str, Any]] = []
        for message in messages:
            if isinstance(message, OrderedParts):
                anthropic_msgs.append({"role": "user", "content": [
                    {"type": "text", "text": part} if is_text(part)
                    else ClaudeService._image_block(image_path_or_object(part))
                    for part in message.parts]})
                continue
            text, image = message
            if image is None:
                anthropic_msgs.append({"role": "user", "content": text})
            else:
                images = image if isinstance(image, list) else [image]
                content: list = []
                for img in images:
                    if img is not None:
                        b64, media_type = encode_image_to_b64(img)
                        content.append({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": b64,
                            },
                        })
                content.append({"type": "text", "text": text})
                anthropic_msgs.append({"role": "user", "content": content})
        return anthropic_msgs

    def _build_request_params(
        self,
        messages: List[Dict],
        system_message: Optional[str],
        temperature: float,
        max_tokens: int,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # Extended thinking set through api_params or extra, e.g.
        # {"thinking": {"type": "enabled", "budget_tokens": 1024}}. Anthropic
        # requires max_tokens above the thinking budget and accepts no
        # temperature but its default (1) while thinking is on, so the budget
        # is added on top of the caller's visible-text max_tokens and no
        # temperature is sent.
        thinking = {**self.api_params, **(extra or {})}.get("thinking") or {}
        thinking_on = thinking.get("type") in ("enabled", "adaptive")
        budget = thinking.get("budget_tokens") if thinking.get("type") == "enabled" else 0
        params: Dict[str, Any] = {
            "model": self.model.model_id,
            "max_tokens": self._output_budget(max_tokens + (budget or 0)),
            "messages": messages,
        }
        # Temperature is gated by the shared quirk rule (Opus 4.7+ rejects
        # it with a 400). See BaseLLMService._accepts_temperature.
        if self._accepts_temperature() and not thinking_on:
            params["temperature"] = temperature
        if system_message:
            params["system"] = system_message
        if self.api_params:
            params.update(self.api_params)
        if extra:
            params.update(extra)
        return params

    # ------------------------------------------------------------------
    # Realtime route
    # ------------------------------------------------------------------

    def _realtime_one(
        self,
        messages: List[Dict],
        system_message: Optional[str],
        temperature: float,
        max_tokens: int,
        is_test: bool,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """One realtime Messages-API call → response text or mechanism-error
        string. Account-fatal and model-404 errors raise (abort the run)."""
        params = self._build_request_params(
            messages, system_message, temperature, max_tokens, extra)
        try:
            msg = self._retry_rate_limit_sync(
                lambda: self.client.messages.create(**params),
                label=f"Anthropic messages.create ({self.model.model_id})",
            )
        except Exception as e:  # noqa: BLE001 — same contract as batch path
            self._record_failure(e, is_test=is_test)
            self._raise_if_account_fatal(e)
            self._check_fatal_error(e, self.model.model_id)
            logger.error(f"Claude API error: {redact_secrets(e)}")
            return make_mechanism_error(redact_secrets(e))
        if hasattr(msg, "usage") and msg.usage:
            in_tok = msg.usage.input_tokens or 0
            out_tok = msg.usage.output_tokens or 0
            self._record_usage(in_tok, out_tok, self._call_cost(in_tok, out_tok), is_test)
        return _text_or_empty(msg)

    # ------------------------------------------------------------------
    # Native batch helpers
    # ------------------------------------------------------------------

    def _submit_batch(
        self,
        prepared: List[Tuple[str, List[Dict]]],
        system_message: Optional[str],
        temperature: float,
        max_tokens: int,
        extra: Optional[Dict[str, Any]] = None,
    ):
        requests = []
        for item_id, messages in prepared:
            params = self._build_request_params(
                messages, system_message, temperature, max_tokens, extra)
            requests.append({"custom_id": item_id, "params": params})

        logger.info(f"Submitting Claude batch with {len(requests)} requests")
        try:
            return self._retry_rate_limit_sync(
                lambda: self.client.messages.batches.create(requests=requests),
                label=f"Anthropic batches.create ({self.model.model_id})",
            )
        except Exception as e:
            # A failed submit is one failed call (no item reached the model).
            self._record_failure(e)
            # Bad key / empty credit balance surfaces here at submit time and
            # dooms every request in the run — abort fast, don't fail one task.
            self._raise_if_account_fatal(e)
            self._check_fatal_error(e, self.model.model_id)
            raise

    def _poll_until_done(self, batch):
        # The spend hold already moved onto the batch at submission.
        elapsed = 0
        while batch.processing_status != "ended":
            if elapsed >= self.batch_timeout:
                raise TimeoutError(
                    f"Claude batch {batch.id} not done after "
                    f"{self.batch_timeout}s — it keeps running server-side; "
                    f"recover later with harvest_batch_chat('{batch.id}')")
            time.sleep(self.batch_poll_interval)
            elapsed += self.batch_poll_interval
            batch = self._retry_rate_limit_sync(
                lambda: self.client.messages.batches.retrieve(batch.id),
                label=f"Anthropic batches.retrieve ({batch.id})",
            )

            counts = batch.request_counts
            logger.info(
                f"Batch {batch.id}: {batch.processing_status} "
                f"(succeeded={counts.succeeded}, processing={counts.processing}, "
                f"errored={counts.errored})"
            )
        return batch

    def _collect_results(
        self, batch, is_test: bool, record_usage: bool = True,
    ) -> Dict[str, str]:
        results: Dict[str, str] = {}
        # Materialize the result stream inside the retry wrapper: the stream
        # is itself a network transfer, and a transient error mid-iteration
        # would otherwise raise out of an already-paid batch.
        entries = self._retry_rate_limit_sync(
            lambda: list(self.client.messages.batches.results(batch.id)),
            label=f"Anthropic batches.results ({batch.id})",
        )
        def claim(item: Any) -> bool:
            # Each item is recorded once per run, whichever harvest (or
            # failed earlier attempt) reaches it first.
            return record_usage and self._claim_batch_item(batch.id, item)

        for entry in entries:
            cid = entry.custom_id
            result = entry.result
            if result.type == "succeeded":
                msg = result.message
                text = _text_or_empty(msg)
                if hasattr(msg, "usage") and msg.usage and claim(cid):
                    in_tok = msg.usage.input_tokens or 0
                    out_tok = msg.usage.output_tokens or 0
                    # Batches API bills at half the realtime list price,
                    # priced and labeled as the model the item ran (not this
                    # harvester's row).
                    priced = self._priced_model(getattr(msg, "model", None))
                    cost = self._call_cost(
                        in_tok, out_tok, priced, self.BATCH_COST_DISCOUNT)
                    self._record_usage(in_tok, out_tok, cost, is_test, model=priced)
                results[cid] = text
            else:
                # Non-"succeeded" item = a real processing failure (errored /
                # expired / canceled). Content refusals come back as
                # type="succeeded" with refusal text, so this is a mechanism error.
                detail = getattr(result, "error", None)
                if claim(cid):
                    self._record_failure(
                        f"batch_{result.type}",
                        status=STATUS_TIMEOUT if result.type == "expired" else None,
                        is_test=is_test)
                results[cid] = make_mechanism_error(
                    f"batch result type={result.type}"
                    + (f": {redact_secrets(detail)}" if detail else ""))
        return results

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        *,
        is_test: bool = False,
        **kwargs,
    ) -> str:
        """One prompt → one response, via the REAL-TIME Messages API.

        Overrides the base (which funnels singles through `batch_chat`) to
        skip the routing estimate entirely: an interactive single call always
        goes realtime."""
        self._check_model_override(self.api_params, kwargs.get("api_params"))
        return self._realtime_one(
            self._format_conversation([(prompt, None)]),
            system_message,
            kwargs.get("temperature", self.temperature),
            kwargs.get("max_tokens", self.max_tokens),
            is_test,
            kwargs.get("api_params"),
        )

    def batch_chat(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        system_message: Optional[str] = None,
        is_test: bool = False,
        **kwargs,
    ) -> List[Tuple[str, str]]:
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        extra = kwargs.get("api_params")
        require_unique_ids(conversations)
        self._check_model_override(self.api_params, extra)

        # Per-item formatting guard: one unreadable image path must fail that
        # item, not the whole call (and it fails before any spend).
        prepared: List[Tuple[str, List[Dict]]] = []
        format_failed: Dict[str, str] = {}
        for cid, msgs in conversations:
            try:
                prepared.append((cid, self._format_conversation(msgs)))
            except Exception as e:  # noqa: BLE001 — per-item contract
                format_failed[cid] = make_mechanism_error(
                    f"message formatting failed: {e}")

        if prepared and self._route_to_native_batch(
                tuple_view(conversations), max_tokens, self._output_hint(kwargs)):
            batch = self._submit_batch(
                prepared, system_message, temperature, max_tokens, extra)
            # Accepted: the spend hold now stays on the batch until it is
            # harvested, whatever happens below.
            self._hold_running_batch(batch.id)
            batch = self._poll_until_done(batch)
            results_map = self._collect_results(batch, is_test)
            for cid, _ in prepared:
                if cid not in results_map and self._claim_batch_item(batch.id, cid):
                    self._record_failure("batch_missing", is_test=is_test)
            self._settle_running_batch(batch.id)
        elif prepared:
            logger.info(
                f"Sending {len(prepared)} realtime requests "
                f"(concurrency={self.max_concurrency})")
            with ThreadPoolExecutor(
                max_workers=max(1, min(self.max_concurrency, len(prepared)))
            ) as pool:
                futures = {
                    # One context copy per task: the run spend cap's
                    # reservation (llm_utils.spend) follows the call.
                    cid: pool.submit(
                        contextvars.copy_context().run,
                        self._realtime_one, msgs, system_message,
                        temperature, max_tokens, is_test, extra)
                    for cid, msgs in prepared
                }
                results_map = {cid: f.result() for cid, f in futures.items()}
        else:
            results_map = {}

        return [
            (cid, format_failed.get(cid)
             or results_map.get(
                 cid, make_mechanism_error("missing from batch results")))
            for cid, _ in conversations
        ]

    def chat_structured(
        self,
        prompt: str,
        output_schema: Any,
        system_message: Optional[str] = None,
        *,
        is_test: bool = False,
        **kwargs,
    ) -> Any:
        """One prompt → one `output_schema` instance via `messages.parse`
        (real-time, not batch). Raises on API failure after retries; returns
        None when the model's output failed schema validation."""
        self._check_model_override(self.api_params, kwargs.get("api_params"))
        params = self._build_request_params(
            self._format_conversation([(prompt, None)]),
            system_message,
            kwargs.get("temperature", self.temperature),
            kwargs.get("max_tokens", self.max_tokens),
            kwargs.get("api_params"),
        )
        params["output_format"] = output_schema
        try:
            response = self._retry_rate_limit_sync(
                lambda: self.client.messages.parse(**params),
                label=f"Anthropic messages.parse ({self.model.model_id})",
            )
        except Exception as e:
            # The SDK validates the reply text inside messages.parse: a refusal
            # or a max_tokens cut raises pydantic's ValidationError after a
            # billed reply arrived, and it carries no usage, so the failure is
            # recorded with its cost unknown.
            self._record_failure(e, is_test=is_test, cost_unknown=isinstance(
                e, pydantic.ValidationError))
            self._raise_if_account_fatal(e)
            self._check_fatal_error(e, self.model.model_id)
            raise
        if hasattr(response, "usage") and response.usage:
            in_tok = response.usage.input_tokens or 0
            out_tok = response.usage.output_tokens or 0
            self._record_usage(in_tok, out_tok, self._call_cost(in_tok, out_tok), is_test)
        return response.parsed_output

    # ------------------------------------------------------------------
    # Resumable batch API — submit / status / harvest as separate calls, so
    # bulk work survives process exits: persist the batch id anywhere and
    # harvest from a later invocation. `batch_chat` above is the blocking
    # submit-poll-harvest composition of the same pieces.
    # ------------------------------------------------------------------

    def submit_batch_chat(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        system_message: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Submit a batch WITHOUT waiting; returns the provider batch id.
        Always uses the native Batches API regardless of job size."""
        self._check_model_override(self.api_params, kwargs.get("api_params"))
        prepared = [
            (cid, self._format_conversation(msgs))
            for cid, msgs in conversations
        ]
        batch = self._submit_batch(
            prepared,
            system_message,
            kwargs.get("temperature", self.temperature),
            kwargs.get("max_tokens", self.max_tokens),
            kwargs.get("api_params"),
        )
        return batch.id

    def batch_chat_status(self, batch_id: str) -> str:
        """The provider's processing status ("in_progress", "ended", …)."""
        batch = self._retry_rate_limit_sync(
            lambda: self.client.messages.batches.retrieve(batch_id),
            label=f"Anthropic batches.retrieve ({batch_id})",
        )
        return batch.processing_status

    def harvest_batch_chat(
        self, batch_id: str, *, is_test: bool = False,
    ) -> Optional[List[Tuple[str, str]]]:
        """Results of a previously submitted batch, or None while still running.

        Failed entries come back as mechanism-error strings; results arrive in
        PROVIDER order (only the batch id is known here, so input order cannot
        be reconstructed — match by your own ids). Usage/cost is recorded for
        succeeded entries, labeled with the model each ran, once per item per
        process (from any instance, thread, retry or the blocking
        ``batch_chat``); repeat harvests return results without re-recording.
        (A harvest from a *different* process records again — persist ledger
        state accordingly.)"""
        batch = self._retry_rate_limit_sync(
            lambda: self.client.messages.batches.retrieve(batch_id),
            label=f"Anthropic batches.retrieve ({batch_id})",
        )
        if batch.processing_status != "ended":
            return None
        results_map = self._collect_results(batch, is_test)
        return list(results_map.items())

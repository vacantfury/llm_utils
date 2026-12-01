"""
SLURM cluster service — uses ``AsyncOpenAI`` + ``asyncio.gather`` pointed at
a vLLM OpenAI-compatible HTTP endpoint.

Acquires an endpoint from the injected server manager for each batch call
and releases it afterwards so multiple tasks can share the server pool.
"""
import asyncio
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import httpx2
from openai import AsyncOpenAI

from .. import config
from ..base_llm_service import (
    BaseLLMService, _backoff_seconds, is_rate_limit_error, make_mechanism_error,
    personal_data_declared, text_or_empty_output,
)
from ..llm_model import LLMModel
from ..media_utils import encode_image_to_b64
from .ordered_parts import OrderedParts, openai_content
from .._logging import get_logger

logger = get_logger(__name__)


class SlurmClusterService(BaseLLMService):
    """Service for models served on a SLURM cluster via a vLLM HTTP server.

    Each request's read timeout allows queue/prefill time plus decode time
    for its final ``max_tokens``, using the ``slurm_cluster`` config section.
    A missing or None budget uses the service's configured maximum, then the
    route default. Set ``api_params={"timeout": ...}`` at construction or on
    a batch call to override the calculated SDK timeout (including None).
    """

    def __init__(self, model: LLMModel, **kwargs):
        # Duck-typed endpoint-provider contract — any object exposing
        # acquire_endpoint(model_id: str) -> str and
        # release_endpoint(model_id: str, endpoint: str). The serving
        # lifecycle (SLURM jobs, health, pooling) lives with the consumer's
        # cluster/device layer, not in this package.
        server_manager = kwargs.pop("server_manager", None)
        if not server_manager:
            raise ValueError(
                "SlurmClusterService requires 'server_manager' kwarg: an "
                "object with acquire_endpoint(model_id)/release_endpoint("
                "model_id, endpoint). Start the vLLM servers with your "
                "serving-lifecycle manager first."
            )

        super().__init__(
            max_concurrency=kwargs.pop("max_concurrency", 20),
            max_retries=kwargs.pop("max_retries", 5),
            batch_poll_interval=kwargs.pop("batch_poll_interval", 30),
            batch_timeout=kwargs.pop("batch_timeout", 3600),
        )
        self.model = model
        self.temperature = kwargs.get("temperature", 0.0)
        self.max_tokens = kwargs.get("max_tokens", config.get("slurm_cluster.max_tokens"))
        # Extra request params merged verbatim into every API call (vLLM's
        # OpenAI-compatible endpoint accepts most OpenAI params) — parity
        # with the OpenAI family's api_params seam.
        self.api_params: Dict[str, Any] = kwargs.get("api_params") or {}
        self.server_manager = server_manager

        logger.info(f"Initialized cluster service for {model.model_id} (dynamic pool)")

    def _request_timeout(self, max_tokens: Optional[int]) -> httpx2.Timeout:
        settings = config.get("slurm_cluster")
        if max_tokens is None:
            max_tokens = self.max_tokens
        if max_tokens is None:
            max_tokens = settings["max_tokens"]
        read_seconds = (
            settings["queue_prefill_seconds"]
            + settings["decode_seconds_per_token"] * max_tokens
        )
        return httpx2.Timeout(600.0, connect=60.0, read=read_seconds)

    def _resolved_destination(self, call_kwargs: dict):
        """Self-served by registration; the endpoint itself is acquired per
        call and checked before any request (``_require_self_served``)."""
        return "self", "endpoint checked when acquired"

    @staticmethod
    def _require_self_served(endpoint: str) -> None:
        """For a call declared to carry personal data: refuse (before any
        request) an endpoint whose host is neither loopback nor listed in
        ``slurm_cluster.self_served_hosts``."""
        import ipaddress
        from urllib.parse import urlsplit
        from ..exceptions import RetentionPolicyError
        try:
            host = (urlsplit(str(endpoint)).hostname or "").lower()
        except ValueError:
            host = ""
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = host == "localhost"
        listed = {str(h).lower() for h in (config.get("slurm_cluster.self_served_hosts") or [])}
        if not host or not (loopback or host in listed):
            raise RetentionPolicyError(
                f"personal data refused: SLURM endpoint host {host!r} is not self-served "
                f"(loopback, or listed in slurm_cluster.self_served_hosts). Nothing was sent.")

    def _make_async_client(self, server_url: str) -> AsyncOpenAI:
        return AsyncOpenAI(
            base_url=server_url,
            api_key="unused",
            http_client=httpx2.AsyncClient(
                trust_env=False,
                timeout=self._request_timeout(self.max_tokens),
            ),
        )

    # ------------------------------------------------------------------
    # Message formatting (text + optional images for VLMs via vLLM)
    # ------------------------------------------------------------------

    @staticmethod
    def _format_conversation(
        messages: List[Union[Tuple[str, Optional[Any]], OrderedParts]],
        system_message: Optional[str],
    ) -> List[Dict[str, Any]]:
        """One conversation as OpenAI-schema chat messages for vLLM.

        A ``(text, image_or_None)`` tuple renders as today: the text, then the
        tuple's images in order. An ``OrderedParts`` renders its text and image
        parts in exactly the order given (``ordered_parts.py``).
        """
        openai_msgs: List[Dict[str, Any]] = []
        if system_message:
            openai_msgs.append({"role": "system", "content": system_message})
        for message in messages:
            if isinstance(message, OrderedParts):
                openai_msgs.append({"role": "user", "content": openai_content(message)})
                continue
            text, image = message
            if image is None:
                openai_msgs.append({"role": "user", "content": text})
            else:
                images = image if isinstance(image, list) else [image]
                content: list = [{"type": "text", "text": text}]
                for img in images:
                    if img is not None:
                        b64, mime = encode_image_to_b64(img)
                        content.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64}"},
                        })
                openai_msgs.append({"role": "user", "content": content})
        return openai_msgs

    # ------------------------------------------------------------------
    # Async execution
    # ------------------------------------------------------------------

    async def _one_call(
        self,
        client: AsyncOpenAI,
        sem: asyncio.Semaphore,
        messages: List[Dict],
        temperature: float,
        max_tokens: Optional[int],
        is_test: bool,
        top_logprobs: Optional[int] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Optional[dict]]:
        params: Dict[str, Any] = {
            "model": self.model.model_id,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        # Shared quirk rule — see BaseLLMService._accepts_temperature.
        if self._accepts_temperature():
            params["temperature"] = temperature
        if self.api_params:
            params.update(self.api_params)
        if extra_params:
            params.update(extra_params)
        # Derive from the final output budget, not the service/client default.
        # Presence matters: an explicit timeout=None is an SDK override too.
        if "timeout" not in params:
            params["timeout"] = self._request_timeout(params.get("max_tokens"))
        if top_logprobs is not None:
            params.update({"logprobs": True, "top_logprobs": top_logprobs})
        async with sem:
            for attempt in range(self.max_retries + 1):
                started = time.monotonic()
                response = None
                try:
                    response = await client.chat.completions.create(**params)

                    choice = response.choices[0]
                    # Read as before 5faec60: a response may carry no finish_reason.
                    reason = getattr(choice, "finish_reason", None)
                    text = text_or_empty_output(
                        choice.message.content, reason,
                        f"[LLM response filtered out due to: {reason}]")

                    logprobs: Optional[dict] = None
                    if top_logprobs is not None:
                        lp = response.choices[0].logprobs
                        if lp is not None:
                            logprobs = lp.model_dump()

                    if hasattr(response, "usage") and response.usage:
                        in_tok = response.usage.prompt_tokens or 0
                        out_tok = response.usage.completion_tokens or 0
                        self._record_usage(in_tok, out_tok, 0.0, is_test)

                    return text, logprobs

                except Exception as e:
                    err = str(e)
                    if is_rate_limit_error(e) and attempt < self.max_retries:
                        wait = _backoff_seconds(attempt)
                        logger.warning(
                            f"Rate limit hit, retry {attempt + 1}/{self.max_retries} "
                            f"in {wait:.1f}s"
                        )
                        await asyncio.sleep(wait)
                        continue
                    # Final outcome: this call failed (one ledger row).
                    self._record_failure(e, is_test=is_test)
                    # Per-model 404 (a model the server never loaded) →
                    # FatalModelError, same contract as the API services.
                    self._check_fatal_error(e, self.model.model_id)
                    logger.error(f"vLLM API error: {err}")
                    return make_mechanism_error(err), None
                finally:
                    usage = getattr(response, "usage", None)
                    logger.info(
                        "vLLM request timing: model=%s max_tokens=%s "
                        "output_tokens=%s elapsed_s=%.3f response_received=%s timeout=%s",
                        self.model.model_id, params.get("max_tokens"),
                        getattr(usage, "completion_tokens", None),
                        time.monotonic() - started, response is not None,
                        params["timeout"],
                    )
        return make_mechanism_error("retries exhausted (unreachable)"), None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _batch_chat_impl(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        system_message: Optional[str],
        is_test: bool,
        top_logprobs: Optional[int],
        **kwargs,
    ) -> List[Tuple[str, str, Optional[dict]]]:
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)

        extra_params = kwargs.get("api_params")
        endpoint = self.server_manager.acquire_endpoint(self.model.model_id)
        try:
            if personal_data_declared():
                self._require_self_served(endpoint)
            prepared = [
                (cid, self._format_conversation(msgs, system_message))
                for cid, msgs in conversations
            ]

            logger.info(
                f"Sending {len(prepared)} requests async to vLLM "
                f"(concurrency={self.max_concurrency})"
            )

            async def _run() -> List[Tuple[str, Optional[dict]]]:
                # Client is created AND closed inside the event loop — one
                # per call, never leaked (httpx2 pools die with the client).
                client = self._make_async_client(endpoint)
                try:
                    sem = asyncio.Semaphore(self.max_concurrency)
                    tasks = [
                        self._one_call(
                            client, sem, msgs, temperature, max_tokens, is_test,
                            top_logprobs, extra_params,
                        )
                        for _, msgs in prepared
                    ]
                    return await asyncio.gather(*tasks)
                finally:
                    await client.close()

            responses = asyncio.run(_run())
            return [
                (cid, text, logprobs)
                for (cid, _), (text, logprobs) in zip(prepared, responses)
            ]
        finally:
            self.server_manager.release_endpoint(self.model.model_id, endpoint)

    def batch_chat(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        system_message: Optional[str] = None,
        is_test: bool = False,
        **kwargs,
    ) -> List[Tuple[str, str]]:
        return [
            (cid, text)
            for cid, text, _ in self._batch_chat_impl(
                conversations, system_message, is_test, None, **kwargs
            )
        ]

    def batch_chat_with_logprobs(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        system_message: Optional[str] = None,
        is_test: bool = False,
        top_logprobs: int = 5,
        **kwargs,
    ) -> List[Tuple[str, str, Optional[dict]]]:
        """``batch_chat`` plus the OpenAI-schema per-token logprob payload.

        vLLM's OpenAI-compatible endpoint returns logprobs when asked
        (``logprobs=True, top_logprobs=N``); the payload lands as the third
        element of each result tuple — None on mechanism error or when the
        server sent none. See ``BaseLLMService.batch_chat_with_logprobs``.
        """
        if top_logprobs is None:
            raise ValueError(
                "top_logprobs must be a positive int — use batch_chat for a "
                "no-logprobs run")
        return self._batch_chat_impl(
            conversations, system_message, is_test, top_logprobs, **kwargs
        )

"""
OpenAI service — two serving routes behind one ``batch_chat``:

- **realtime**: ``AsyncOpenAI`` + ``asyncio.gather`` concurrent requests
  (full list price, seconds-to-minutes turnaround);
- **native Batch API** (real OpenAI endpoint only): in-memory JSONL upload →
  queued batch (24h completion window, usually much faster) at 50% price.

``batch_chat`` auto-routes by estimated job cost (``batch_threshold_usd``);
``use_batch_api`` forces either route. OpenAI-compatible endpoints (DeepSeek,
Z.AI, xAI, …) don't implement ``/v1/batches`` and always run realtime.
"""
import asyncio
import io
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import pydantic
from openai import (
    AsyncOpenAI, ContentFilterFinishReasonError, LengthFinishReasonError, OpenAI,
)

from ..base_llm_service import (
    BaseLLMService, _backoff_seconds, is_account_fatal_error, is_rate_limit_error,
    make_mechanism_error, redact_secrets, require_row_provider, require_unique_ids,
    routing_params_present, same_endpoint, text_or_empty_output,
)
from ..constants import OPENAI_API_URL
from ..usage_callback import STATUS_ERROR, STATUS_TIMEOUT
from ..llm_model import LLMModel, ModelQuirk, Provider
from .. import constants as _constants  # noqa: F401  (side effect: load_dotenv)
from ..media_utils import encode_image_to_b64
from .ordered_parts import OrderedParts, openai_content, tuple_view
from .._logging import get_logger

logger = get_logger(__name__)

# Batch API terminal statuses. "expired" still carries partial results
# (finished items are returned and billed); "failed" = wholesale validation
# failure with no per-item results.
_BATCH_TERMINAL_STATUSES = frozenset({"completed", "failed", "expired", "cancelled"})

# Wall-clock ceiling on ONE realtime request (seconds). The SDK's own timeout
# is per read, and some endpoints (OpenRouter) keep a slow non-streaming
# request alive with whitespace, which resets that read timer forever: an
# intake leg hung 1h40m on one such call (2026-09-23). Matches the SDK's 600s
# read default; callers tune it with ``call_timeout=``.
_DEFAULT_CALL_TIMEOUT_S = 600.0


def _no_keepalive_async_http_client():
    """The SDK's default async HTTP client, keeping no idle connections.

    Every entry point (``batch_chat``, ``chat_structured``, ``achat``) runs in
    its own ``asyncio.run``, so one service sees a new event loop per call. A
    kept-alive connection belongs to the loop that opened it: reused from the
    next loop, the request is written and the read fails ("Event loop is
    closed", surfacing as ``APIConnectionError``), and the SDK's retry resends
    a request that was already sent (t22, 2026-10-09). Timeout, redirects and
    the connection ceiling stay the SDK's own defaults.

    The limits object is built from the SDK's own default's type: openai 2.x
    builds its client on ``httpx``, openai 3.x on ``httpx2`` and no longer
    installs ``httpx``, so importing either package by name breaks the other
    line (a fresh install of v9.3.0 or v10.0.0 failed with
    ``ModuleNotFoundError: httpx``, found 2026-11-11).
    """
    from openai import DEFAULT_CONNECTION_LIMITS, DefaultAsyncHttpxClient

    return DefaultAsyncHttpxClient(limits=type(DEFAULT_CONNECTION_LIMITS)(
        max_connections=DEFAULT_CONNECTION_LIMITS.max_connections,
        max_keepalive_connections=0))


class OpenAIService(BaseLLMService):
    """Service for OpenAI models (GPT-4o, GPT-5, etc.).

    Also the base for OpenAI-COMPATIBLE third-party endpoints (DeepSeek, Z.AI,
    xAI) — subclasses override the three class attributes below and inherit all
    request logic unchanged (see llm_services/openai_compatible_services.py).
    """

    # Provider overrides — subclasses change these for OpenAI-compatible endpoints.
    API_KEY_ENV: str = "OPENAI_API_KEY"       # env var holding the key
    BASE_URL: Optional[str] = None            # None → default OpenAI endpoint
    SERVICE_NAME: str = "OpenAI"              # for logs / error messages
    PROVIDER: Optional[Provider] = Provider.OPENAI   # the rows this endpoint serves
    # OpenAI exposes NO balance endpoint to any API key (the old dashboard
    # credit_grants route now demands a browser session token; verified
    # 2026-08-04). The org Costs/Usage APIs exist but need an Admin key —
    # see repo TODO. BALANCE_QUERY_VIA stays None (base default).

    def __init__(self, model: LLMModel, **kwargs):
        require_row_provider(self, model)   # the row must name this endpoint
        super().__init__(
            max_concurrency=kwargs.pop("max_concurrency", 20),
            max_retries=kwargs.pop("max_retries", 5),
            batch_poll_interval=kwargs.pop("batch_poll_interval", 30),
            batch_timeout=kwargs.pop("batch_timeout", 3600),
            # Native Batch API routing (real OpenAI endpoint only):
            #   None → auto (cost threshold) · True → always batch (NB: `chat`
            #   funnels through `batch_chat`, so forcing True queues single
            #   calls too) · False → never batch. See BaseLLMService.
            use_batch_api=kwargs.pop("use_batch_api", None),
            batch_threshold_usd=kwargs.pop("batch_threshold_usd", None),
        )
        self.model = model
        self.api_key = kwargs.get("api_key") or os.getenv(self.API_KEY_ENV)
        if not self.api_key:
            raise ValueError(
                f"{self.SERVICE_NAME} API key not found. Set {self.API_KEY_ENV} "
                f"in the environment (or a repo .env) or pass the api_key parameter"
            )
        self.temperature = kwargs.get("temperature", 0.0)
        self.max_tokens = kwargs.get("max_tokens", 4096)
        self.expected_output_tokens = kwargs.get("expected_output_tokens")
        # Extra request params passed verbatim to every API call (e.g.
        # response_format, seed, top_p). Per-call kwargs["api_params"] merges
        # on top of these.
        self.api_params: Dict[str, Any] = kwargs.get("api_params") or {}
        # Total per-request deadline; expiry is a mechanism error, not a hang.
        self.call_timeout: float = kwargs.get("call_timeout", _DEFAULT_CALL_TIMEOUT_S)

        if self.use_batch_api and self.BASE_URL is not None:
            logger.warning(
                f"{self.SERVICE_NAME}: use_batch_api=True ignored — "
                f"OpenAI-compatible endpoints do not implement /v1/batches")

        client_kwargs = {"api_key": self.api_key}
        if self.BASE_URL:
            client_kwargs["base_url"] = self.BASE_URL
        client_kwargs["http_client"] = _no_keepalive_async_http_client()
        self.async_client = AsyncOpenAI(**client_kwargs)
        # Sync client for the blocking batch flow (files + batches endpoints);
        # created lazily so realtime-only use never builds it.
        self._sync_client: Optional[OpenAI] = None
        # Batches the blocking batch_chat answered: their provider files are
        # deleted by close() (a clean ``with`` exit), never before the
        # answers are back with the caller.
        self._answered_batches: List[str] = []
        logger.info(f"Initialized {self.SERVICE_NAME} service with {model.model_id}")

    # ------------------------------------------------------------------
    # Model-specific helpers
    # ------------------------------------------------------------------

    def _build_api_params(
        self, messages: List[Dict], temperature: float, max_tokens: int,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"model": self.model.model_id, "messages": messages}

        if self._accepts_temperature():
            params["temperature"] = temperature

        if self.model.has_quirk(ModelQuirk.USES_MAX_COMPLETION_TOKENS):
            params["max_completion_tokens"] = max_tokens
        else:
            params["max_tokens"] = max_tokens

        if self.api_params:
            params.update(self.api_params)
        if extra:
            params.update(extra)
        return params

    @staticmethod
    def _extract_response(response) -> str:
        choice = response.choices[0]
        reason = getattr(choice, "finish_reason", None)
        return text_or_empty_output(
            choice.message.content, reason,
            f"[LLM response filtered out due to: {reason}]")

    # ------------------------------------------------------------------
    # Message formatting
    # ------------------------------------------------------------------

    @staticmethod
    def _format_conversation(
        messages: List[Union[Tuple[str, Optional[Any]], OrderedParts]],
        system_message: Optional[str],
    ) -> List[Dict[str, Any]]:
        """One conversation as chat-completions messages (this service and the
        OpenAI-compatible ones, which inherit it).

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
        sem: asyncio.Semaphore,
        messages: List[Dict],
        temperature: float,
        max_tokens: int,
        is_test: bool,
        extra: Optional[Dict[str, Any]] = None,
        stop: Optional[asyncio.Event] = None,
    ) -> str:
        async with sem:
            for attempt in range(self.max_retries + 1):
                # A sibling failed fatally. Queued items and pending retries
                # must not dispatch; requests already sent finish accounting.
                if stop is not None and stop.is_set():
                    return ""
                try:
                    params = self._build_api_params(messages, temperature, max_tokens, extra)
                    response = await asyncio.wait_for(
                        self.async_client.chat.completions.create(**params),
                        timeout=self.call_timeout,
                    )
                except Exception as e:
                    err = redact_secrets(e)
                    # Account-global failures (invalid key / no credits) can't
                    # recover mid-run — never retried, they abort the whole run
                    # below. Excluded BEFORE the rate-limit branch because
                    # OpenAI returns `insufficient_quota` as a 429.
                    if (not is_account_fatal_error(e) and is_rate_limit_error(e)
                            and attempt < self.max_retries
                            and (stop is None or not stop.is_set())):
                        wait = _backoff_seconds(attempt)
                        logger.warning(
                            f"Rate limit hit, retry {attempt + 1}/{self.max_retries} "
                            f"in {wait:.1f}s"
                        )
                        await asyncio.sleep(wait)
                        if stop is not None and stop.is_set():
                            self._record_failure(e, is_test=is_test)
                            return make_mechanism_error(err)
                        continue
                    # Final outcome: this call failed (one ledger row), then
                    # abort (account-fatal / 404) or return a mechanism error.
                    self._record_failure(e, is_test=is_test)
                    self._raise_if_account_fatal(e)
                    self._check_fatal_error(e, self.model.model_id)
                    logger.error(f"{self.SERVICE_NAME} API error: {err}")
                    return make_mechanism_error(err)
                # The call completed and is billed: record it once. A body
                # that cannot be read (e.g. no choices) is still billed, and
                # is recorded with status "error".
                try:
                    text, parse_error = self._extract_response(response), None
                except Exception as e:  # noqa: BLE001 (per-item contract)
                    text, parse_error = None, e
                if hasattr(response, "usage") and response.usage:
                    in_tok = response.usage.prompt_tokens or 0
                    out_tok = response.usage.completion_tokens or 0
                    self._record_usage(
                        in_tok, out_tok, self._call_cost(in_tok, out_tok), is_test,
                        **self._malformed_outcome(parse_error))
                if parse_error is not None:
                    return make_mechanism_error(
                        f"response parse error: {redact_secrets(parse_error)}")
                return text
        return make_mechanism_error("retries exhausted (unreachable)")

    # ------------------------------------------------------------------
    # Native Batch API (real OpenAI endpoint only)
    #
    # Same three-helper shape as ClaudeService/GoogleService (submit → poll →
    # collect); the JSONL file transport is an implementation detail hidden
    # here: the file is built in memory and uploaded via the Files API —
    # nothing touches disk. Neither the blocking ``batch_chat`` nor
    # ``harvest_batch_chat`` deletes the batch's files (they are the only copy
    # until the caller has the answers): ``close()`` (a clean ``with`` exit)
    # deletes those of batches ``batch_chat`` answered, and
    # ``cleanup_batch_chat`` deletes any finished batch's when the caller is
    # done.
    # ------------------------------------------------------------------

    def _supports_native_batch(self) -> bool:
        # Compatible endpoints (DeepSeek, Z.AI, xAI, …) don't implement
        # /v1/batches — only the real OpenAI endpoint batches.
        return self.BASE_URL is None

    @property
    def sync_client(self) -> OpenAI:
        if self._sync_client is None:
            # The same endpoint the realtime client resolved at construction
            # (the one the personal-data guard checked), never a fresh read
            # of the environment.
            self._sync_client = OpenAI(
                api_key=self.api_key, base_url=str(self.async_client.base_url))
        return self._sync_client

    def _resolved_destination(self, call_kwargs: dict):
        """The registered endpoint's jurisdiction when the client really
        sends there (no base-URL override from the environment) and no
        api_params steer an aggregator's routing; else unresolved."""
        registered = self.BASE_URL or OPENAI_API_URL
        clients = [self.async_client] + (
            [self._sync_client] if self._sync_client is not None else [])
        for client in clients:
            actual = str(getattr(client, "base_url", ""))
            if not same_endpoint(actual, registered):
                return None, f"client base URL {actual!r} is not the registered {registered!r}"
        key = routing_params_present(self.api_params, call_kwargs.get("api_params"))
        if key is not None:
            return None, f"api_params {key!r} steers routing the guard cannot judge"
        return getattr(self.PROVIDER, "jurisdiction", None), f"registered endpoint {registered}"

    def _submit_batch(
        self,
        prepared: List[Tuple[str, List[Dict]]],
        temperature: float,
        max_tokens: int,
        extra: Optional[Dict[str, Any]] = None,
    ):
        lines = []
        for cid, messages in prepared:
            body = self._build_api_params(messages, temperature, max_tokens, extra)
            lines.append(json.dumps({
                "custom_id": cid,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }))
        jsonl = ("\n".join(lines) + "\n").encode("utf-8")

        logger.info(
            f"Submitting {self.SERVICE_NAME} batch with {len(prepared)} requests "
            f"({len(jsonl) / 1e6:.1f} MB JSONL)")
        try:
            input_file = self._retry_rate_limit_sync(
                lambda: self.sync_client.files.create(
                    file=("batch.jsonl", io.BytesIO(jsonl)), purpose="batch"),
                label=f"{self.SERVICE_NAME} files.create ({self.model.model_id})",
            )
            return self._retry_rate_limit_sync(
                lambda: self.sync_client.batches.create(
                    input_file_id=input_file.id,
                    endpoint="/v1/chat/completions",
                    completion_window="24h",
                ),
                label=f"{self.SERVICE_NAME} batches.create ({self.model.model_id})",
            )
        except Exception as e:
            # A failed submit is one failed call (no item reached the model).
            self._record_failure(e)
            # Bad key / empty balance surfaces here at submit time and dooms
            # every request in the run — abort fast, don't fail one task.
            self._raise_if_account_fatal(e)
            raise

    @staticmethod
    def _malformed_outcome(parse_error: Optional[BaseException]) -> Dict[str, Any]:
        """The usage-record outcome of a billed reply: status "error" when it
        could not be read, else nothing (an ordinary success)."""
        if parse_error is None:
            return {}
        return {"status": STATUS_ERROR, "error_class": "malformed_response"}

    def _poll_until_done(self, batch):
        # The spend hold already moved onto the batch at submission.
        elapsed = 0
        while batch.status not in _BATCH_TERMINAL_STATUSES:
            if elapsed >= self.batch_timeout:
                raise TimeoutError(
                    f"{self.SERVICE_NAME} batch {batch.id} not done after "
                    f"{self.batch_timeout}s — it keeps running server-side; "
                    f"recover later with harvest_batch_chat('{batch.id}')")
            time.sleep(self.batch_poll_interval)
            elapsed += self.batch_poll_interval
            batch = self._retry_rate_limit_sync(
                lambda: self.sync_client.batches.retrieve(batch.id),
                label=f"{self.SERVICE_NAME} batches.retrieve ({batch.id})",
            )
            counts = batch.request_counts
            logger.info(
                f"Batch {batch.id}: {batch.status} "
                f"(completed={counts.completed}, failed={counts.failed}, "
                f"total={counts.total})")
        return batch

    def _download_jsonl(self, file_id: str) -> List[dict]:
        content = self._retry_rate_limit_sync(
            lambda: self.sync_client.files.content(file_id),
            label=f"{self.SERVICE_NAME} files.content ({file_id})",
        )
        return [json.loads(line) for line in content.text.splitlines() if line.strip()]

    def _collect_results(
        self, batch, is_test: bool, record_usage: bool = True,
        cleanup: bool = False,
    ) -> Dict[str, str]:
        """Map custom_id → response text (or mechanism-error string) from a
        terminal batch; records usage at batch price, labeled with the model
        each item ran, and one failed-call row per errored item (unless
        ``record_usage`` is False). Each item is recorded once per run
        (``_claim_batch_item``), so a retried or recovering harvest never
        records an item twice. Never deletes the batch's files unless
        ``cleanup`` is True: they are the only copy until the caller holds
        the answers."""
        results: Dict[str, str] = {}

        def claim(item: Any) -> bool:
            return record_usage and self._claim_batch_item(batch.id, item)

        if batch.status == "failed":
            # Wholesale validation failure — no per-item results exist; the
            # caller fills every id with a mechanism error naming the status.
            errs = "; ".join(
                f"{e.code}: {e.message}" for e in (batch.errors.data or [])
            ) if getattr(batch, "errors", None) else "unknown error"
            logger.error(
                f"{self.SERVICE_NAME} batch {batch.id} failed: {redact_secrets(errs)}")

        if batch.output_file_id:
            for entry in self._download_jsonl(batch.output_file_id):
                cid = entry.get("custom_id")
                resp = entry.get("response")
                if entry.get("error") or not resp or resp.get("status_code") != 200:
                    detail = entry.get("error") or {
                        "status_code": resp.get("status_code") if resp else None}
                    if claim(cid):
                        self._record_batch_item_failure(detail, is_test)
                    results[cid] = make_mechanism_error(
                        f"batch item error: {redact_secrets(detail)}")
                    continue
                body = resp.get("body") or {}
                usage = body.get("usage") or {}
                in_tok = usage.get("prompt_tokens", 0) or 0
                out_tok = usage.get("completion_tokens", 0) or 0
                try:
                    choice = body["choices"][0]
                    text, parse_error = text_or_empty_output(
                        (choice.get("message") or {}).get("content"),
                        choice.get("finish_reason"),
                        f"[LLM response filtered out due to: "
                        f"{choice.get('finish_reason')}]"), None
                except Exception as e:  # noqa: BLE001 (per-item contract)
                    text, parse_error = None, e
                if claim(cid):
                    # Batch API bills at half the realtime list price,
                    # priced and labeled as the model the batch ran (not
                    # this harvester's row).
                    priced = self._priced_model(body.get("model"))
                    self._record_usage(
                        in_tok, out_tok,
                        self._call_cost(in_tok, out_tok, priced, self.BATCH_COST_DISCOUNT),
                        is_test, model=priced, **self._malformed_outcome(parse_error))
                results[cid] = text if parse_error is None else make_mechanism_error(
                    f"response parse error: {redact_secrets(parse_error)}")

        if batch.error_file_id:
            for entry in self._download_jsonl(batch.error_file_id):
                cid = entry.get("custom_id")
                if cid and cid not in results:
                    if claim(cid):
                        self._record_batch_item_failure(entry.get("error"), is_test)
                    results[cid] = make_mechanism_error(
                        f"batch item error: {redact_secrets(entry.get('error'))}")

        if cleanup:
            self._cleanup_batch_files(batch)
        return results

    def _record_batch_item_failure(self, detail: Any, is_test: bool) -> None:
        """One failed-call row for an errored batch item. The error class is
        the item's error code (e.g. ``batch_expired``, which counts as a
        timeout) or ``http_<status>``."""
        code = None
        if isinstance(detail, dict):
            code = detail.get("code") or (
                f"http_{detail['status_code']}" if detail.get("status_code") else None)
        code = str(code or "batch_item_error")
        self._record_failure(
            code, status=STATUS_TIMEOUT if "expired" in code else None,
            is_test=is_test)

    def _cleanup_batch_files(self, batch) -> List[str]:
        """Delete the batch's input/output/error files (they otherwise
        persist in the org's file storage); returns the ids that could not
        be deleted. A file already gone counts as deleted."""
        failed: List[str] = []
        for fid in (batch.input_file_id, batch.output_file_id, batch.error_file_id):
            if fid:
                try:
                    self.sync_client.files.delete(fid)
                except Exception as e:  # noqa: BLE001 (reported to the caller)
                    if getattr(e, "status_code", None) == 404:
                        continue
                    logger.warning(f"could not delete batch file {fid}: {redact_secrets(e)}")
                    failed.append(fid)
        return failed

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
        extra = kwargs.get("api_params")

        prepared = [
            (cid, self._format_conversation(msgs, system_message))
            for cid, msgs in conversations
        ]

        self._check_model_override(self.api_params, extra)

        if self._route_to_native_batch(
                tuple_view(conversations), max_tokens, self._output_hint(kwargs)):
            # Results come back by custom_id: a repeated id is refused first.
            require_unique_ids(conversations)
            batch = self._submit_batch(prepared, temperature, max_tokens, extra)
            # Accepted: the spend hold now stays on the batch until it is
            # harvested, whatever happens below.
            self._hold_running_batch(batch.id)
            batch = self._poll_until_done(batch)
            # Files are kept until the answers are back with the caller
            # (close(), or cleanup_batch_chat), so a failure here or in the
            # caller leaves the batch harvestable.
            results_map = self._collect_results(batch, is_test)
            for cid, _ in prepared:
                if cid not in results_map and self._claim_batch_item(batch.id, cid):
                    # e.g. a wholesale-failed batch
                    self._record_batch_item_failure(
                        {"code": f"batch_{batch.status}"}, is_test)
            self._settle_running_batch(batch.id)
            self._answered_batches.append(batch.id)
            logger.info(
                f"{self.SERVICE_NAME} batch {batch.id} answered; its provider files "
                f"are deleted by close() or cleanup_batch_chat('{batch.id}')")
            return [
                (cid, results_map.get(cid, make_mechanism_error(
                    f"missing from batch results (status={batch.status})")))
                for cid, _ in prepared
            ]

        logger.info(
            f"Sending {len(prepared)} requests async (concurrency={self.max_concurrency})"
        )

        async def _run() -> List[str]:
            sem = asyncio.Semaphore(self.max_concurrency)
            stop = asyncio.Event()
            first_error: Optional[Exception] = None

            async def _call(msgs) -> str:
                nonlocal first_error
                try:
                    return await self._one_call(
                        sem, msgs, temperature, max_tokens, is_test, extra, stop)
                except Exception as exc:
                    # Set this before another semaphore waiter can dispatch.
                    # Keep the first raised error, including its type and cause.
                    if first_error is None:
                        first_error = exc
                    stop.set()
                    return ""

            responses = await asyncio.gather(*(_call(msgs) for _, msgs in prepared))
            if first_error is not None:
                raise first_error
            return responses

        responses = asyncio.run(_run())
        return [(cid, resp) for (cid, _), resp in zip(prepared, responses)]

    def chat_structured(
        self,
        prompt: str,
        output_schema: Any,
        system_message: Optional[str] = None,
        *,
        is_test: bool = False,
        **kwargs,
    ) -> Any:
        """One prompt → one `output_schema` instance via `chat.completions.parse`
        (OpenAI structured outputs). Raises on API failure after retries; may
        return None when the model refused or produced no parsable output.

        On OpenAI-COMPATIBLE endpoints support varies by provider: xAI and
        some OpenRouter models accept strict structured outputs, DeepSeek and
        Moonshot do not (their server returns a 400, which raises here)."""
        messages = self._format_conversation([(prompt, None)], system_message)
        params = self._build_api_params(
            messages,
            kwargs.get("temperature", self.temperature),
            kwargs.get("max_tokens", self.max_tokens),
            kwargs.get("api_params"),
        )
        self._check_model_override(self.api_params, kwargs.get("api_params"))
        params["response_format"] = output_schema

        async def _call():
            return await asyncio.wait_for(
                self.async_client.chat.completions.parse(**params),
                timeout=self.call_timeout,
            )

        try:
            response = asyncio.run(self._retry_rate_limit_async(
                _call,
                label=f"{self.SERVICE_NAME} completions.parse ({self.model.model_id})",
            ))
        except Exception as e:
            # The SDK's parser raises these after a billed reply arrived. Only a
            # length cut carries the completion, so its usage is recorded like a
            # success; a content filter stop or a schema validation error carries
            # no usage, so the failure is recorded with its cost unknown.
            usage = (getattr(e.completion, "usage", None)
                     if isinstance(e, LengthFinishReasonError) else None)
            if usage is not None:
                in_tok = usage.prompt_tokens or 0
                out_tok = usage.completion_tokens or 0
                self._record_usage(in_tok, out_tok, self._call_cost(in_tok, out_tok), is_test,
                                   status=STATUS_ERROR, error_class=type(e).__name__)
            else:
                self._record_failure(e, is_test=is_test, cost_unknown=isinstance(
                    e, (LengthFinishReasonError, ContentFilterFinishReasonError,
                        pydantic.ValidationError)))
            self._raise_if_account_fatal(e)
            self._check_fatal_error(e, self.model.model_id)
            raise
        try:
            parsed, parse_error = response.choices[0].message.parsed, None
        except Exception as e:  # noqa: BLE001 (recorded, then raised)
            parsed, parse_error = None, e
        if getattr(response, "usage", None):
            in_tok = response.usage.prompt_tokens or 0
            out_tok = response.usage.completion_tokens or 0
            self._record_usage(in_tok, out_tok, self._call_cost(in_tok, out_tok), is_test,
                               **self._malformed_outcome(parse_error))
        if parse_error is not None:
            raise parse_error
        return parsed

    # ------------------------------------------------------------------
    # Resumable batch API — same contract as ClaudeService: submit / status /
    # harvest as separate calls, so bulk work survives process exits. Persist
    # the batch id anywhere and harvest from a later invocation. Real OpenAI
    # endpoint only (compatible endpoints lack /v1/batches).
    # ------------------------------------------------------------------

    def submit_batch_chat(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        system_message: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Submit a native batch WITHOUT waiting; returns the provider batch id."""
        if self.BASE_URL is not None:
            raise NotImplementedError(
                f"{self.SERVICE_NAME}: /v1/batches exists only on the real "
                f"OpenAI endpoint")
        self._check_model_override(self.api_params, kwargs.get("api_params"))
        prepared = [
            (cid, self._format_conversation(msgs, system_message))
            for cid, msgs in conversations
        ]
        batch = self._submit_batch(
            prepared,
            kwargs.get("temperature", self.temperature),
            kwargs.get("max_tokens", self.max_tokens),
            kwargs.get("api_params"),
        )
        return batch.id

    def batch_chat_status(self, batch_id: str) -> str:
        """The provider's batch status ("validating", "in_progress",
        "completed", "failed", "expired", …)."""
        if self.BASE_URL is not None:
            raise NotImplementedError(
                f"{self.SERVICE_NAME}: /v1/batches exists only on the real "
                f"OpenAI endpoint")
        batch = self._retry_rate_limit_sync(
            lambda: self.sync_client.batches.retrieve(batch_id),
            label=f"{self.SERVICE_NAME} batches.retrieve ({batch_id})",
        )
        return batch.status

    def harvest_batch_chat(
        self, batch_id: str, *, is_test: bool = False,
    ) -> Optional[List[Tuple[str, str]]]:
        """Results of a previously submitted batch, or None while still running.

        Failed/expired entries come back as mechanism-error strings (same
        contract as `batch_chat`); usage/cost is recorded at batch price for
        succeeded entries, labeled with the model each ran. A submitted
        request with no result line comes back as a mechanism error under its
        id (read from the batch's input file), and records one failed-call
        row; when the input file is gone, the rows are still recorded by
        count (``request_counts.total``) and only the present entries return.
        Each item's outcome is recorded once per process, whichever harvest
        (or failed earlier attempt, or blocking ``batch_chat``) reaches it
        first.

        Harvest never deletes the batch's files at the provider: save the
        answers, then call ``cleanup_batch_chat(batch_id)``."""
        if self.BASE_URL is not None:
            raise NotImplementedError(
                f"{self.SERVICE_NAME}: /v1/batches exists only on the real "
                f"OpenAI endpoint")
        batch = self._retry_rate_limit_sync(
            lambda: self.sync_client.batches.retrieve(batch_id),
            label=f"{self.SERVICE_NAME} batches.retrieve ({batch_id})",
        )
        if batch.status not in _BATCH_TERMINAL_STATUSES:
            return None
        results_map = self._collect_results(batch, is_test)
        counts = getattr(batch, "request_counts", None)
        total = getattr(counts, "total", None) or 0
        submitted = self._submitted_ids(batch) if total > len(results_map) else None
        if submitted is not None:
            missing = [cid for cid in submitted if cid not in results_map]
            keys = list(missing)
        else:
            # The ids are unknown here (input file gone), the count is not.
            missing = [None] * max(0, total - len(results_map))
            keys = [("missing", n) for n in range(len(missing))]
        for cid, key in zip(missing, keys):
            if self._claim_batch_item(batch_id, key):
                self._record_batch_item_failure(
                    {"code": f"batch_{batch.status}"}, is_test)
            if cid is not None:
                results_map[cid] = make_mechanism_error(
                    f"missing from batch results (status={batch.status})")
        return list(results_map.items())

    def _submitted_ids(self, batch) -> Optional[List[str]]:
        """The custom ids the batch was submitted with, in order, read from
        its input file; None when the file cannot be read."""
        fid = getattr(batch, "input_file_id", None)
        if not fid:
            return None
        try:
            return [line.get("custom_id") for line in self._download_jsonl(fid)]
        except Exception as e:  # noqa: BLE001 — fall back to counting
            logger.warning(f"batch {batch.id}: input file unreadable "
                           f"({type(e).__name__}); missing items counted, not named")
            return None

    def cleanup_batch_chat(self, batch_id: str) -> None:
        """Delete a finished batch's input, output and error files at the
        provider. Call it once the answers are saved: after this, the batch
        can no longer be harvested.

        Refuses (``ValueError``, nothing deleted) a batch that is not in a
        terminal status: its input file is still being read. Raises
        ``RuntimeError`` naming the files that could not be deleted (each
        file is tried; a file already gone counts as deleted)."""
        if self.BASE_URL is not None:
            raise NotImplementedError(
                f"{self.SERVICE_NAME}: /v1/batches exists only on the real "
                f"OpenAI endpoint")
        batch = self._retry_rate_limit_sync(
            lambda: self.sync_client.batches.retrieve(batch_id),
            label=f"{self.SERVICE_NAME} batches.retrieve ({batch_id})",
        )
        if batch.status not in _BATCH_TERMINAL_STATUSES:
            raise ValueError(
                f"{self.SERVICE_NAME} batch {batch_id} is {batch.status!r}, not "
                f"finished; nothing was deleted. Clean up after it ends.")
        failed = self._cleanup_batch_files(batch)
        if failed:
            raise RuntimeError(
                f"{self.SERVICE_NAME} batch {batch_id}: could not delete files "
                f"{failed}; they remain at the provider")
        if batch_id in self._answered_batches:
            self._answered_batches.remove(batch_id)

    def close(self) -> None:
        """Delete the provider files of the batches this instance's blocking
        ``batch_chat`` answered (their answers are back with the caller).
        A file that cannot be deleted is logged with its batch id, never
        raised: closing always completes."""
        pending, self._answered_batches = list(self._answered_batches), []
        for batch_id in pending:
            try:
                self.cleanup_batch_chat(batch_id)
            except Exception as e:  # noqa: BLE001 (closing never fails)
                logger.warning(f"{self.SERVICE_NAME} batch {batch_id}: files not "
                               f"cleaned up ({redact_secrets(e)})")
        super().close()

    def __exit__(self, exc_type, *args):
        # Leaving a ``with`` block on an exception: the caller may not have
        # saved the answers, so the batch files stay (harvestable).
        if exc_type is not None:
            if self._answered_batches:
                logger.warning(
                    f"{self.SERVICE_NAME}: exiting on an exception; batch files kept "
                    f"for {self._answered_batches} (harvest_batch_chat recovers them)")
            self._answered_batches = []
            return super().close()
        self.close()

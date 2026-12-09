"""
Google Gemini service — two serving routes behind one ``batch_chat``:

- **realtime**: concurrent ``generate_content`` requests (full list price,
  seconds turnaround);
- **native Batch API** with inline requests: ``client.batches.create`` →
  poll to a terminal state → collect ``inlined_responses``, at 50 % price.

``batch_chat`` auto-routes by estimated job cost (``batch_threshold_usd``);
``use_batch_api`` forces either route. ``chat`` is always realtime.
"""
import os
import time
import contextvars
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple, Union

try:  # Pillow is only needed for image messages; text-only use works without it
    import PIL.Image
except ImportError:  # pragma: no cover
    PIL = None
import google.genai as genai

from ..base_llm_service import (
    BaseLLMService, make_mechanism_error, redact_secrets, require_unique_ids,
    same_endpoint, text_or_empty_output,
)
from ..usage_callback import STATUS_TIMEOUT
from ..llm_model import LLMModel, ModelQuirk
from .._logging import get_logger
from .ordered_parts import OrderedParts, is_text, tuple_view

logger = get_logger(__name__)

# Thinking models (THINKING_SHARES_OUTPUT_BUDGET quirk) spend max_output_tokens
# on thought before a word of visible text appears — the caller's max_tokens
# means VISIBLE text, so grant this much extra for the thinking share.
_THINKING_HEADROOM = 8192

# The endpoint Google rows register (the Gemini Developer API).
_GEMINI_API_URL = "https://generativelanguage.googleapis.com/"

# Request-metadata key carrying the caller's item id through a native batch:
# results are matched back by it, never by position.
_ITEM_ID_KEY = "llm_utils_item_id"

_TERMINAL_STATES = frozenset({
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
})


def _usage_tokens(um) -> Tuple[int, int]:
    """(input_tokens, output_tokens) from usage metadata. Thought tokens bill
    and cap as OUTPUT tokens (see the registry quirk note) but Google reports
    them separately from ``candidates_token_count`` — sum both."""
    in_tok = getattr(um, "prompt_token_count", 0) or 0
    out_tok = (getattr(um, "candidates_token_count", 0) or 0) + (
        getattr(um, "thoughts_token_count", 0) or 0)
    return in_tok, out_tok


def _item_id(inline_resp) -> Optional[str]:
    """The item id a batch response carries in its metadata, else None."""
    metadata = getattr(inline_resp, "metadata", None)
    if isinstance(metadata, dict):
        value = metadata.get(_ITEM_ID_KEY)
        return value if isinstance(value, str) else None
    return None


def _google_empty_reason(resp) -> Any:
    """Why a response has no text: the first candidate's ``finish_reason``
    (``SAFETY``, ``RECITATION``, ``MAX_TOKENS``, ...), else the prompt's
    ``block_reason`` when the prompt itself was blocked, else None."""
    candidates = getattr(resp, "candidates", None) or []
    if candidates:
        reason = getattr(candidates[0], "finish_reason", None)
        if reason is not None:
            return reason
    feedback = getattr(resp, "prompt_feedback", None)
    return getattr(feedback, "block_reason", None) if feedback else None


class GoogleService(BaseLLMService):
    """Service for Google Gemini models."""

    # chat goes straight to the realtime API (it overrides the base chat,
    # which funnels through batch_chat), so it is admitted on its own.
    _SPEND_GUARDED = BaseLLMService._SPEND_GUARDED + ("chat",)

    def __init__(self, model: LLMModel, **kwargs):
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
        self.api_key = kwargs.get("api_key") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Google API key not found. Set GOOGLE_API_KEY in .env "
                "or pass api_key parameter"
            )
        self.temperature = kwargs.get("temperature", 0.0)
        self.max_tokens = kwargs.get("max_tokens", 4096)
        self.expected_output_tokens = kwargs.get("expected_output_tokens")
        self.top_p = kwargs.get("top_p", 1.0)
        # Extra generation-config entries merged verbatim into every request
        # (parity with the OpenAI and Claude api_params seam), e.g.
        # {"thinking_config": {"thinking_budget": 1024}} to set the reasoning level.
        self.api_params: Dict[str, Any] = kwargs.get("api_params") or {}

        self.client = genai.Client(api_key=self.api_key)
        logger.info(f"Initialized Google service with {model.model_id}")

    def _supports_native_batch(self) -> bool:
        return True

    def _resolved_destination(self, call_kwargs: dict):
        """The registered endpoint's jurisdiction when the client really
        sends to the Gemini Developer API (not Vertex AI, no base-URL
        override from the environment) and no ``http_options`` in
        api_params moves it; else unresolved."""
        api_client = getattr(self.client, "_api_client", None)
        if api_client is None or getattr(api_client, "vertexai", False):
            return None, "client is not on the Gemini Developer API"
        actual = getattr(getattr(api_client, "_http_options", None), "base_url", None)
        if not same_endpoint(actual, _GEMINI_API_URL):
            return None, f"client base URL {actual!r} is not the registered {_GEMINI_API_URL!r}"
        for params in (self.api_params, call_kwargs.get("api_params")):
            if params is None:
                continue
            scopes = (params, params.get("config")) if isinstance(params, dict) else (params,)
            for scope in scopes:
                # GenerateContentConfig accepts field names and camel-case aliases.
                if ((isinstance(scope, dict)
                     and any(key in scope for key in ("http_options", "httpOptions")))
                        or (isinstance(scope, genai.types.GenerateContentConfig)
                            and scope.http_options is not None)):
                    return None, "api_params http_options can move the request"
        return "us", f"registered endpoint {_GEMINI_API_URL}"

    def _output_budget(self, max_tokens: int) -> int:
        """The effective max_output_tokens: thinking models get headroom so
        thought tokens can't starve the caller's visible-text budget."""
        return max_tokens + self._thinking_headroom()

    def _thinking_headroom(self) -> int:
        """Output tokens reserved for thought. A thinking budget set through
        api_params reserves exactly that budget (0 turns thinking off, -1 is
        Gemini's dynamic thinking); otherwise a thinking model gets the
        default headroom and any other model none."""
        thinking = self.api_params.get("thinking_config") or {}
        budget = thinking.get("thinking_budget")
        if isinstance(budget, int) and budget >= 0:
            return budget
        if budget == -1 or self.model.has_quirk(ModelQuirk.THINKING_SHARES_OUTPUT_BUDGET):
            return _THINKING_HEADROOM
        return 0

    # ------------------------------------------------------------------
    # Message formatting
    # ------------------------------------------------------------------

    @staticmethod
    def _build_content_parts(
        messages: List[Union[Tuple[str, Optional[Any]], OrderedParts]],
    ) -> list:
        """Convert conversation messages to a flat list of content parts
        (strings and PIL images) that Google's API accepts.

        A ``(text, image_or_None)`` tuple renders as today: the tuple's images
        in order, then the text. An ``OrderedParts`` renders its text and image
        parts in exactly the order given (``ordered_parts.py``).
        """
        parts: list = []
        for message in messages:
            if isinstance(message, OrderedParts):
                for part in message.parts:
                    if is_text(part):
                        parts.append(part)
                        continue
                    if PIL is None:
                        raise RuntimeError("image messages need Pillow: uv add pillow")
                    parts.append(part if isinstance(part, PIL.Image.Image)
                                 else PIL.Image.open(str(part)))
                continue
            text, image = message
            if image is None:
                parts.append(text)
            else:
                images = image if isinstance(image, list) else [image]
                if PIL is None:
                    raise RuntimeError("image messages need Pillow: uv add pillow")
                for img in images:
                    if img is None:
                        continue
                    if isinstance(img, PIL.Image.Image):
                        parts.append(img)
                    else:
                        parts.append(PIL.Image.open(str(img)))
                parts.append(text)
        return parts

    def _build_config(
        self,
        temperature: float,
        max_tokens: int,
        system_message: Optional[str],
    ) -> Dict[str, Any]:
        config: Dict[str, Any] = {
            "max_output_tokens": self._output_budget(max_tokens)}
        # Same shared quirk rule as the other providers (Gemini accepts
        # temperature today, so this is normally on — but a future
        # reasoning-only Gemini marked NO_CUSTOM_TEMPERATURE is handled here).
        if self._accepts_temperature():
            config["temperature"] = temperature
            if temperature > 0:
                config["top_p"] = self.top_p
        if system_message:
            config["system_instruction"] = system_message
        if self.api_params:
            config.update(self.api_params)
        return config

    # ------------------------------------------------------------------
    # Realtime route
    # ------------------------------------------------------------------

    def _realtime_one(
        self,
        contents: Any,
        system_message: Optional[str],
        temperature: float,
        max_tokens: int,
        is_test: bool,
    ) -> str:
        """One realtime generate_content call → response text or
        mechanism-error string. Account-fatal / model-404 errors raise."""
        config = self._build_config(temperature, max_tokens, system_message)
        try:
            resp = self._retry_rate_limit_sync(
                lambda: self.client.models.generate_content(
                    model=self.model.model_id, contents=contents, config=config,
                ),
                label=f"Google generate_content ({self.model.model_id})",
            )
        except Exception as e:  # noqa: BLE001 — same contract as batch path
            self._record_failure(e, is_test=is_test)
            self._raise_if_account_fatal(e)
            self._check_fatal_error(e, self.model.model_id)
            logger.error(f"Google API error: {redact_secrets(e)}")
            return make_mechanism_error(redact_secrets(e))
        if hasattr(resp, "usage_metadata") and resp.usage_metadata:
            in_tok, out_tok = _usage_tokens(resp.usage_metadata)
            self._record_usage(in_tok, out_tok, self._call_cost(in_tok, out_tok), is_test)
        return text_or_empty_output(
            resp.text, _google_empty_reason(resp), "[Empty response]",
            legacy_blank_only=True)

    # ------------------------------------------------------------------
    # Native batch helpers
    # ------------------------------------------------------------------

    def _build_inline_requests(
        self,
        prepared: List[Tuple[str, list]],
        temperature: float,
        max_tokens: int,
        system_message: Optional[str] = None,
    ) -> list:
        inline_requests = []
        for item_id, parts in prepared:
            contents = []
            for p in parts:
                if isinstance(p, str) or (PIL is not None and isinstance(p, PIL.Image.Image)):
                    contents.append(p)
                else:
                    contents.append(str(p))
            inline_requests.append({
                "contents": contents,
                "config": self._build_config(
                    temperature, max_tokens, system_message),
                # Carried back on the response: results map by it.
                "metadata": {_ITEM_ID_KEY: str(item_id)},
            })
        return inline_requests

    def _submit_batch(self, inline_requests: list):
        logger.info(f"Submitting Google batch with {len(inline_requests)} inline requests")
        try:
            return self._retry_rate_limit_sync(
                lambda: self.client.batches.create(
                    model=self.model.model_id,
                    src=inline_requests,
                    config={"display_name": f"batch-{self.model.model_id}"},
                ),
                label=f"Google batches.create ({self.model.model_id})",
            )
        except Exception as e:
            # A failed submit is one failed call (no item reached the model).
            self._record_failure(e)
            # Bad key ("API key not valid") / disabled billing surfaces here at
            # submit time and dooms every request — abort fast, don't fail one task.
            self._raise_if_account_fatal(e)
            self._check_fatal_error(e, self.model.model_id)
            raise

    @staticmethod
    def _job_state(batch_job) -> str:
        state = getattr(batch_job, "state", None)
        return getattr(state, "name", None) or "JOB_STATE_UNSPECIFIED"

    def _poll_until_done(self, batch_job):
        """Poll to ANY terminal state and return the job — failed / cancelled
        / expired jobs are returned too, so partial results (already billed)
        can be collected instead of thrown away. The spend hold already
        moved onto the job at submission."""
        elapsed = 0
        while self._job_state(batch_job) not in _TERMINAL_STATES:
            if elapsed >= self.batch_timeout:
                raise TimeoutError(
                    f"Google batch {batch_job.name} not done after "
                    f"{self.batch_timeout}s — it keeps running server-side; "
                    f"recover later with harvest_batch_chat('{batch_job.name}')")
            time.sleep(self.batch_poll_interval)
            elapsed += self.batch_poll_interval
            batch_job = self._retry_rate_limit_sync(
                lambda: self.client.batches.get(name=batch_job.name),
                label=f"Google batches.get ({batch_job.name})",
            )
            logger.info(f"Batch {batch_job.name}: {self._job_state(batch_job)}")
        return batch_job

    @staticmethod
    def _state_class(state: str) -> str:
        """Batch-level error class: JOB_STATE_FAILED → batch_failed."""
        return "batch_" + state.lower().removeprefix("job_state_")

    @staticmethod
    def _request_count(batch_job) -> Optional[int]:
        """How many requests the job was submitted with: the inlined source
        when the job object carries it, else the completion stats; None when
        the API object says neither."""
        src = getattr(batch_job, "src", None)
        inlined_src = getattr(src, "inlined_requests", None) if src else None
        if inlined_src:
            return len(inlined_src)
        stats = getattr(batch_job, "completion_stats", None)
        if stats is not None:
            counts = [getattr(stats, f, None) for f in
                      ("successful_count", "failed_count", "incomplete_count")]
            if any(isinstance(c, int) for c in counts):
                return sum(c for c in counts if isinstance(c, int))
        return None

    @staticmethod
    def _submitted_item_ids(batch_job) -> Optional[List[str]]:
        """The item ids the job was submitted with, in order, when the job
        object carries its inlined requests with their metadata; else None."""
        src = getattr(batch_job, "src", None)
        requests = getattr(src, "inlined_requests", None) if src else None
        if not requests:
            return None
        ids = []
        for req in requests:
            metadata = (req.get("metadata") if isinstance(req, dict)
                        else getattr(req, "metadata", None))
            value = metadata.get(_ITEM_ID_KEY) if isinstance(metadata, dict) else None
            if not isinstance(value, str):
                return None
            ids.append(value)
        return ids

    def _collect_results(
        self,
        batch_job,
        item_ids: List[str],
        is_test: bool,
        record_usage: bool = True,
        positional: bool = False,
    ) -> List[Tuple[str, str]]:
        """One ``(item_id, text)`` per id, matched by the item id each
        response carries in its metadata (``_ITEM_ID_KEY``), never by
        position: an id with no response (count mismatch, a failed or expired
        job with no output) becomes a mechanism error naming the job state,
        never a silent drop or a neighbour's answer. A billed response whose
        id is missing or unknown is recorded, not returned. ``positional``
        is only for jobs submitted by an earlier release, whose requests
        carried no id (``harvest_batch_chat``). Usage (labeled with the
        model the job ran) and failed-call rows are recorded once per item
        per run, unless ``record_usage`` is False."""
        state = self._job_state(batch_job)
        if state != "JOB_STATE_SUCCEEDED":
            logger.error(f"Google batch {batch_job.name} ended {state}")

        dest = getattr(batch_job, "dest", None)
        inlined = (getattr(dest, "inlined_responses", None) or []) if dest else []

        def claim(item: Any) -> bool:
            return record_usage and self._claim_batch_item(batch_job.name, item)

        wanted = set(item_ids)
        by_id: Dict[str, Any] = {}
        stray: List[Tuple[Any, Any]] = []     # (claim key, response) not returned
        if positional:
            by_id = dict(zip(item_ids, inlined))
            stray = [(("extra", n), r) for n, r in enumerate(inlined[len(item_ids):])]
        else:
            for n, inline_resp in enumerate(inlined):
                rid = _item_id(inline_resp)
                if rid in wanted and rid not in by_id:
                    by_id[rid] = inline_resp
                else:
                    stray.append((rid if rid is not None and rid not in wanted
                                  else ("unattributed", n), inline_resp))
        if stray:
            logger.warning(
                f"Google batch {batch_job.name}: {len(stray)} response(s) carry no "
                f"submitted item id; recorded, not returned")

        priced = self._priced_model(getattr(batch_job, "model", None))

        def record_billed(key: Any, resp: Any) -> None:
            if hasattr(resp, "usage_metadata") and resp.usage_metadata and claim(key):
                in_tok, out_tok = _usage_tokens(resp.usage_metadata)
                # Batch mode bills at half the realtime list price, priced
                # and labeled as the model the job ran (not this harvester's row).
                cost = self._call_cost(in_tok, out_tok, priced, self.BATCH_COST_DISCOUNT)
                self._record_usage(in_tok, out_tok, cost, is_test, model=priced)

        for key, inline_resp in stray:
            if getattr(inline_resp, "response", None):
                record_billed(key, inline_resp.response)

        results: List[Tuple[str, str]] = []
        for item_id in item_ids:
            inline_resp = by_id.get(item_id)
            if inline_resp is None:
                if claim(item_id):
                    self._record_failure(
                        "batch_missing" if state == "JOB_STATE_SUCCEEDED"
                        else self._state_class(state),
                        status=STATUS_TIMEOUT if state == "JOB_STATE_EXPIRED" else None,
                        is_test=is_test)
                results.append((item_id, make_mechanism_error(
                    f"missing from batch results (state={state})")))
                continue
            if inline_resp.response:
                resp = inline_resp.response
                text = text_or_empty_output(
                    resp.text, _google_empty_reason(resp), "[Empty response]",
                    legacy_blank_only=True)
                record_billed(item_id, resp)
            else:
                # No inline response = the item errored (a content/safety block
                # instead returns a response with empty text, an EmptyOutput
                # above). So this is a mechanism failure.
                detail = getattr(inline_resp, "error", None)
                if claim(item_id):
                    self._record_failure("batch_item_error", is_test=is_test)
                text = make_mechanism_error(
                    "no response in batch result"
                    + (f": {redact_secrets(detail)}" if detail else ""))

            results.append((item_id, text))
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
        """One prompt → one response, via the REAL-TIME generate_content API.

        Overrides the base (which funnels singles through `batch_chat`) to
        skip the routing estimate entirely: an interactive single call always
        goes realtime."""
        return self._realtime_one(
            prompt,
            system_message,
            kwargs.get("temperature", self.temperature),
            kwargs.get("max_tokens", self.max_tokens),
            is_test,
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
        require_unique_ids(conversations)

        # Per-item formatting guard: one unreadable image path must fail that
        # item, not the whole call (and it fails before any spend).
        prepared: List[Tuple[str, list]] = []
        format_failed: Dict[str, str] = {}
        for cid, msgs in conversations:
            try:
                prepared.append((cid, self._build_content_parts(msgs)))
            except Exception as e:  # noqa: BLE001 — per-item contract
                format_failed[cid] = make_mechanism_error(
                    f"message formatting failed: {e}")

        if prepared and self._route_to_native_batch(
                tuple_view(conversations), max_tokens, self._output_hint(kwargs)):
            inline_reqs = self._build_inline_requests(
                prepared, temperature, max_tokens, system_message
            )
            batch_job = self._submit_batch(inline_reqs)
            # Accepted: the spend hold now stays on the job until it is
            # harvested, whatever happens below.
            self._hold_running_batch(batch_job.name)
            batch_job = self._poll_until_done(batch_job)
            results_map = dict(self._collect_results(
                batch_job, [cid for cid, _ in prepared], is_test))
            self._settle_running_batch(batch_job.name)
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
                        self._realtime_one, parts, system_message,
                        temperature, max_tokens, is_test)
                    for cid, parts in prepared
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

    # ------------------------------------------------------------------
    # Resumable batch API — submit / status / harvest as separate calls.
    # Each inline request carries its id in request metadata, and
    # `harvest_batch_chat` returns results under those ids (as the
    # Claude/OpenAI trios do). Only a job submitted by an earlier release,
    # whose requests carried no id, comes back positionally ("0", "1", …).
    # ------------------------------------------------------------------

    def submit_batch_chat(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        system_message: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Submit a native batch WITHOUT waiting; returns the provider job
        name. Always uses the native Batch API regardless of job size."""
        prepared = [
            (cid, self._build_content_parts(msgs))
            for cid, msgs in conversations
        ]
        inline_reqs = self._build_inline_requests(
            prepared,
            kwargs.get("temperature", self.temperature),
            kwargs.get("max_tokens", self.max_tokens),
            system_message,
        )
        batch_job = self._submit_batch(inline_reqs)
        return batch_job.name

    def batch_chat_status(self, batch_id: str) -> str:
        """The provider's job state ("JOB_STATE_RUNNING",
        "JOB_STATE_SUCCEEDED", …)."""
        batch_job = self._retry_rate_limit_sync(
            lambda: self.client.batches.get(name=batch_id),
            label=f"Google batches.get ({batch_id})",
        )
        return self._job_state(batch_job)

    def harvest_batch_chat(
        self, batch_id: str, *, is_test: bool = False,
    ) -> Optional[List[Tuple[str, str]]]:
        """Results of a previously submitted batch, or None while running.

        Results come back under the ids given at submission, matched by the
        id each response carries in its request metadata, never by position.
        When the job object lists its submitted requests, every submitted id
        gets an entry (never-answered ones as mechanism errors); otherwise
        the answered ids return, and never-answered requests are recorded by
        the job's count. A job submitted by an earlier release (no ids in
        its requests or responses) keeps that release's positional ids
        ("0", "1", … in submission order). Failed entries come back as
        mechanism-error strings; usage/cost (labeled with the model the job
        ran) and one failed-call row per failed or never-answered request
        are recorded once per item per process (a harvest from a different
        process records again). A failed or expired job with no responses
        and no listed requests returns [] and records one row per submitted
        request when the job reports the count, else ONE row for the whole
        job."""
        batch_job = self._retry_rate_limit_sync(
            lambda: self.client.batches.get(name=batch_id),
            label=f"Google batches.get ({batch_id})",
        )
        if self._job_state(batch_job) not in _TERMINAL_STATES:
            return None
        dest = getattr(batch_job, "dest", None)
        inlined = (getattr(dest, "inlined_responses", None) or []) if dest else []
        expected = self._request_count(batch_job)
        submitted = self._submitted_item_ids(batch_job)
        answered = [rid for rid in (_item_id(r) for r in inlined) if rid is not None]
        state = self._job_state(batch_job)
        status = STATUS_TIMEOUT if state == "JOB_STATE_EXPIRED" else None

        if submitted is None and inlined and not answered:
            # Submitted by an earlier release: no ids anywhere, so the
            # earlier positional contract stands for this job.
            item_ids = [str(i) for i in range(max(len(inlined), expected or 0))]
            return self._collect_results(batch_job, item_ids, is_test, positional=True)

        if submitted is not None:
            return self._collect_results(batch_job, submitted, is_test)

        item_ids = list(dict.fromkeys(answered))
        results = self._collect_results(batch_job, item_ids, is_test)
        # Ids unknown here, the count is not: one row per never-answered
        # request (or one for a whole job that reports no count).
        unanswered = (expected - len(item_ids) if expected is not None
                      else (0 if inlined else 1))
        if state != "JOB_STATE_SUCCEEDED" or expected is not None:
            for n in range(max(0, unanswered)):
                if self._claim_batch_item(batch_id, ("missing", n)):
                    self._record_failure(
                        self._state_class(state) if state != "JOB_STATE_SUCCEEDED"
                        else "batch_missing", status=status, is_test=is_test)
        return results

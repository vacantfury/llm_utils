"""
Base abstract class for LLM services with usage tracking.

The core public method every service implements is ``batch_chat``; the base
also declares the single-prompt conveniences (``chat`` / ``achat``),
``chat_structured``, ``batch_chat_with_logprobs``, and the resumable batch
trio (``submit_batch_chat`` / ``batch_chat_status`` / ``harvest_batch_chat``)
— each implemented per provider where the serving route supports it.
"""

import asyncio
import contextvars
import functools
import inspect
import random
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from enum import Enum
from typing import TYPE_CHECKING, Any, Awaitable, Callable, List, Optional, Tuple, TypeVar

from ._logging import get_logger
from . import config as _config
from . import spend as _spend
from . import usage_callback as _usage_callback
from .prc_endpoint_policy import require_prc_allowed
from .llm_model import ModelQuirk

if TYPE_CHECKING:  # annotation only (get_account_status)
    from .account_status import AccountStatus

logger = get_logger(__name__)

_T = TypeVar("_T")


# Substrings we treat as rate-limit / quota errors (case-insensitive).
# Covers OpenAI 429s, Google RESOURCE_EXHAUSTED, Anthropic 429s, and
# vLLM rate-limit responses. Extend here if a new provider surfaces a
# different message format.
_RATE_LIMIT_PATTERNS = (
    "429",
    "rate limit",
    "rate_limit",
    "ratelimit",
    "rate-limit",
    "too many requests",
    "resource_exhausted",
    "resource exhausted",
    "quota exceeded",
    "quota_exceeded",
    "overloaded",
    "throttl",            # AWS ThrottlingException / "throttled" / "throttle"
    "toomanyrequests",    # AWS TooManyRequestsException (no spaces)
)


# Credential-shaped substrings a provider can echo back in an error message
# (a rejected key, a bearer token). Masked before error text reaches a log
# line, a mechanism-error string or a durable cache; the classifiers below
# still read the raw text.
_SECRET_PATTERNS = (
    re.compile(r"\b(?:sk|pk|rk|xai|ghp|gho)-[A-Za-z0-9_\-*.]{8,}"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._\-~+/=]{8,}"),
    re.compile(r"(?i)((?:api[_\- ]?key|x-api-key|access[_\- ]?token|auth[_\- ]?token"
               r"|secret|password)[\"']?\s*(?:[:=]|provided:?)\s*[\"']?)[^\s\"',;)]{6,}"),
)


def redact_secrets(text: Any) -> str:
    """``text`` as a string with credential-shaped substrings masked."""
    out = str(text)
    for pattern in _SECRET_PATTERNS:
        out = pattern.sub(lambda m: (m.group(1) if m.groups() else "") + "[redacted]", out)
    return out


def is_rate_limit_error(exc: BaseException) -> bool:
    """Heuristic: does the exception look like a rate-limit / quota error?"""
    err = str(exc).lower()
    return any(p in err for p in _RATE_LIMIT_PATTERNS)


# ---------------------------------------------------------------------------
# Account-fatal error detection (bad key / no credits)
# ---------------------------------------------------------------------------
# These are ACCOUNT-GLOBAL failures: the API key is invalid, or the account is
# out of credits. They will NOT recover mid-run, so a service must fail-fast
# (raise an AccountFatalError that aborts the whole run) instead of retrying
# every cell and grinding each into a mechanism-error. See exceptions.py.

# Substrings that mean the API KEY itself is bad (invalid / revoked / 401).
# Case-insensitive. Kept phrase-specific: a false positive here ABORTS the run.
_INVALID_CREDENTIAL_PATTERNS = (
    "invalid_api_key",
    "invalid api key",
    "incorrect api key",          # OpenAI: "Incorrect API key provided"
    "invalid x-api-key",          # Anthropic
    "api key not valid",          # Google: "API key not valid. Please pass a valid API key."
    "api_key_invalid",            # Google error status
    "authentication_error",
    "authentication error",
    "error code: 401",
    "http 401",
    "status code 401",
)

# Substrings that mean the account is OUT OF CREDITS / over its billing quota.
# NOTE: several providers surface this as an HTTP 429 (same status as a transient
# rate-limit), so `is_credit_exhausted_error` MUST be consulted BEFORE the
# rate-limit retry branch, or an exhausted account gets pointlessly retried and
# then mechanism-errored. Case-insensitive; phrase-specific to avoid false hits.
_CREDIT_EXHAUSTED_PATTERNS = (
    "insufficient_quota",             # OpenAI billing (code; comes back as a 429)
    "exceeded your current quota",    # OpenAI billing (message)
    "credit balance is too low",      # Anthropic
    "insufficient balance",           # DeepSeek ("Insufficient Balance")
    "payment required",               # generic HTTP 402
    "error code: 402",
    "billing_not_active",             # some OpenAI-compatible endpoints
    "billing_hard_limit_reached",     # OpenAI hard billing cap
    "account is not active",          # xAI / some compatible endpoints
    "arrearage",                      # Z.AI / some CN endpoints (owed balance)
)


def is_invalid_credential_error(exc: BaseException) -> bool:
    """Heuristic: did the provider reject the API key (invalid / revoked / 401)?"""
    err = str(exc).lower()
    return any(p in err for p in _INVALID_CREDENTIAL_PATTERNS)


def is_credit_exhausted_error(exc: BaseException) -> bool:
    """Heuristic: is the account out of credits / over its billing quota?

    Consulted BEFORE `is_rate_limit_error` because several providers report this
    as a 429 that would otherwise be mistaken for a transient rate-limit.
    """
    err = str(exc).lower()
    return any(p in err for p in _CREDIT_EXHAUSTED_PATTERNS)


def is_account_fatal_error(exc: BaseException) -> bool:
    """True iff `_raise_if_account_fatal` would abort on this error (bad key
    or empty balance): such an error is never retried."""
    return is_credit_exhausted_error(exc) or is_invalid_credential_error(exc)


# HTTP 504 Gateway Timeout: an upstream deadline expired.
_GATEWAY_TIMEOUT = 504


def is_timeout_error(exc: BaseException) -> bool:
    """Did a deadline expire? Covers the stdlib/asyncio ``TimeoutError`` (the
    ``call_timeout`` wall-clock deadline), the SDK/HTTP timeout classes
    (openai/anthropic ``APITimeoutError``, httpx ``ReadTimeout``, botocore
    ``ReadTimeoutError``, Google ``DeadlineExceeded``), which do not subclass
    it but carry the word, and an HTTP 504 read from the exception's integer
    status (``status_code`` on openai/anthropic, ``code`` on google-genai)."""
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    if "timeout" in name or "deadline" in name:
        return True
    return any(getattr(exc, attr, None) == _GATEWAY_TIMEOUT
               for attr in ("status_code", "code"))


def _hook_takes_outcome(hook: Callable[..., None]) -> bool:
    """Whether a usage hook declares the failure keywords (``status`` and
    ``error_class``, or ``**kwargs``). Hooks written before v7.3.0 do not, and
    are never called for a failed call."""
    try:
        params = inspect.signature(hook).parameters.values()
    except (TypeError, ValueError):  # builtins / C callables: assume the old shape
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return True
    names = {p.name for p in params
             if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                           inspect.Parameter.KEYWORD_ONLY)}
    return {"status", "error_class"} <= names


# ---------------------------------------------------------------------------
# Mechanism-error sentinel
# ---------------------------------------------------------------------------
# A response wrapped with this sentinel marks a genuine MECHANISM / processing
# failure: the API call did NOT produce a valid model output (context-overflow,
# network/connection error, timeout, rate-limit exhaustion, a failed/missing
# batch item). This is *not* a refusal — a refusal is a successful call that
# returns refusal text (or empty content). Services emit it only from their
# failure paths (the `except` handler, or an errored batch item). Callers
# should check `is_mechanism_error(resp)` to distinguish a real failure (retry
# / escalate / exclude from result denominators) from a valid model response
# (which may itself be a refusal).
#
# The null byte makes the marker impossible to confuse with real model output.
MECHANISM_ERROR_SENTINEL = "\x00__MECHANISM_ERROR__\x00"


def make_mechanism_error(message: str) -> str:
    """Wrap a failure message as a mechanism-error sentinel response."""
    return f"{MECHANISM_ERROR_SENTINEL}{message}"


def is_mechanism_error(response: Any) -> bool:
    """True iff `response` is a mechanism-error sentinel (a real processing
    failure, NOT a refusal)."""
    return isinstance(response, str) and response.startswith(
        MECHANISM_ERROR_SENTINEL)


def strip_mechanism_error(response: str) -> str:
    """Return the human-readable failure message (sentinel prefix removed)."""
    if is_mechanism_error(response):
        return response[len(MECHANISM_ERROR_SENTINEL):]
    return response


# ---------------------------------------------------------------------------
# Empty output
# ---------------------------------------------------------------------------
# A call that SUCCEEDED but produced no visible text (a provider content
# filter or safety block, an output budget spent before any visible text, a
# model that answered nothing) returns an ``EmptyOutput``: a ``str`` whose
# value is "" on every provider, carrying the provider's own finish/stop/block
# reason as ``.reason``. It is not a mechanism error (the call worked); what
# an empty output MEANS (a refusal, a truncation) is the consumer's call, read
# from the reason, never from the text.
#
# Earlier releases had each provider return its own placeholder text ("" on Claude,
# "[Empty response]" on Google, "[LLM response filtered out due to: X]" on
# OpenAI-compatible, Bedrock and vLLM routes). Config key
# ``empty_output.legacy_placeholders: true`` brings those texts back for a
# consumer that must reproduce earlier runs; the reason is attached either way.

EMPTY_OUTPUT_UNKNOWN_REASON = "unknown"


class EmptyOutput(str):
    """An empty model output: ``""`` (or the legacy placeholder text when
    ``empty_output.legacy_placeholders`` is on) with ``.reason``, the
    provider's finish/stop/block reason as a plain string (``"unknown"`` when
    the provider gave none). Compares, hashes, serializes and strips like the
    plain string it holds; string operations return plain ``str`` (the reason
    does not survive them), so read the reason from the returned value."""

    reason: str

    def __new__(cls, reason: str = EMPTY_OUTPUT_UNKNOWN_REASON, text: str = ""):
        obj = super().__new__(cls, text)
        obj.reason = reason
        return obj

    def __reduce__(self):
        return (EmptyOutput, (self.reason, str(self)))


def is_empty_output(response: Any) -> bool:
    """True iff ``response`` is an empty model output (a successful call that
    produced no visible text)."""
    return isinstance(response, EmptyOutput)


def empty_output_reason(response: Any) -> Optional[str]:
    """The provider's finish/stop/block reason of an empty output, or None
    when ``response`` is not one."""
    return response.reason if isinstance(response, EmptyOutput) else None


# Finish reasons that mean the provider stopped at an output-length limit
# (OpenAI and vLLM "length", Anthropic and Bedrock "max_tokens", Google
# MAX_TOKENS, Anthropic "model_context_window_exceeded"), compared lowercase.
_TRUNCATION_REASONS = frozenset({
    "length", "max_tokens", "model_context_window_exceeded"})


class TruncatedOutput(str):
    """A nonempty model output cut at a length limit: the partial text, with
    ``.reason``, the provider's finish/stop reason. Compares, hashes,
    serializes and strips like the plain string it holds; string operations
    return plain ``str``, so read the reason from the returned value."""

    reason: str

    def __new__(cls, text: str, reason: str):
        obj = super().__new__(cls, text)
        obj.reason = reason
        return obj

    def __reduce__(self):
        return (TruncatedOutput, (str(self), self.reason))


def is_truncated_output(response: Any) -> bool:
    """True iff ``response`` is a partial answer cut at a length limit."""
    return isinstance(response, TruncatedOutput)


def truncation_reason(response: Any) -> Optional[str]:
    """The provider's length-limit reason of a truncated output, or None."""
    return response.reason if isinstance(response, TruncatedOutput) else None


def _reason_name(reason: Any) -> str:
    """A provider reason as a plain string: an enum by its name (Google's
    ``FinishReason.SAFETY`` -> ``"SAFETY"``), None as ``"unknown"``."""
    if reason is None:
        return EMPTY_OUTPUT_UNKNOWN_REASON
    name = getattr(reason, "name", None)
    if isinstance(reason, Enum) and isinstance(name, str):
        return name
    text = str(reason)
    return text or EMPTY_OUTPUT_UNKNOWN_REASON


def text_or_empty_output(
    text: Optional[str],
    reason: Any,
    legacy_text: str = "",
    legacy_blank_only: bool = False,
) -> str:
    """``text`` when it holds visible characters (a ``TruncatedOutput``
    carrying ``reason`` when the provider stopped at a length limit), else an
    ``EmptyOutput`` carrying ``reason``. Services call this on every
    successful response.

    ``legacy_text`` is the route's earlier placeholder, returned only under
    ``empty_output.legacy_placeholders``. ``legacy_blank_only`` keeps a
    route's earlier emptiness test in that mode: routes that only replaced a falsy text
    (Claude, Google, local) pass whitespace-only text through unchanged.
    """
    if text and text.strip():
        name = _reason_name(reason)
        if name.lower() in _TRUNCATION_REASONS:
            return TruncatedOutput(text, name)
        return text
    legacy = bool(_config.get("empty_output.legacy_placeholders"))
    if legacy and legacy_blank_only and text:
        return text
    return EmptyOutput(_reason_name(reason), legacy_text if legacy else "")


def _backoff_seconds(attempt: int, base: float = 2.0, max_wait: float = 60.0) -> float:
    """Exponential backoff with jitter, capped at `max_wait`."""
    return min(base ** attempt + random.random() * 2, max_wait)


# --- Native-batch auto-routing heuristics ----------------------------------
# Shared by every service with a native batch API (OpenAI, Anthropic, Google).
# Deliberately crude: routing only needs the cost estimate right within
# ~2-3x. Tunables surface as constructor params (a library's config seam);
# tuning the defaults against real ledger data is filed in the repo TODO.
_DEFAULT_BATCH_THRESHOLD_USD = 1.0   # est. job cost at/above which auto mode batches
_EST_CHARS_PER_TOKEN = 4             # rough text-token estimate
_EST_IMAGE_TOKENS = 1000             # flat per-image token estimate


def _est_tokens(text: Optional[str]) -> int:
    """Estimated tokens of a text: chars/4."""
    return len(text or "") // _EST_CHARS_PER_TOKEN


_CONVERSATION_ENTRY_POINTS = frozenset({
    "batch_chat", "batch_chat_with_logprobs", "submit_batch_chat"})


class _Transport:
    """The destination a service class sends to, for the mainland check: its
    ``PROVIDER`` (the built-in API services declare one), so a class whose
    endpoint is mainland is refused even with a model row from elsewhere."""

    def __init__(self, cls: type):
        provider = getattr(cls, "PROVIDER", None)
        self.jurisdiction = getattr(provider, "jurisdiction", None)
        self.model_id = f"{cls.__name__} endpoint"


def require_row_provider(service: Any, model: Any) -> None:
    """Refuse, before any client is built, a model row from another provider
    than the one this service class sends to (``PROVIDER``): the row's
    jurisdiction and opt-ins would be judged on one route while the request
    went to another. A class without ``PROVIDER`` is not checked."""
    expected = getattr(type(service), "PROVIDER", None)
    if expected is None:
        return
    got = getattr(model, "provider", None)
    if got is not expected:
        raise ValueError(
            f"{type(service).__name__} sends to {expected.value}, but model "
            f"{getattr(model, 'model_id', model)!r} is a "
            f"{getattr(got, 'value', got)!r} row; build the service the row names "
            f"(LLMServiceFactory.create(model)). Nothing was sent.")


# ---------------------------------------------------------------------------
# Personal data: admission bound to the effective destination
# ---------------------------------------------------------------------------
# A paid entry point called with ``personal_data=True`` declares that the
# request carries personal data. It is admitted only when the guard resolves
# where the request would actually go (the client's real base URL, the
# Bedrock region and endpoint, the SLURM endpoint, an http base_url in
# api_params) AND that destination is the one the model row registers, under
# a jurisdiction that may receive personal data. A destination the guard
# cannot resolve is refused. Requests without the declaration are unchanged.

# Jurisdictions a declared-personal request may go to ("prc" never may).
PERSONAL_DATA_JURISDICTIONS = frozenset({"us", "self"})

# The declaration of the guarded call in progress (nested seam calls and the
# SLURM endpoint check read it).
_personal_data: contextvars.ContextVar = contextvars.ContextVar(
    "llm_utils_personal_data", default=False)


def personal_data_declared() -> bool:
    """Whether the guarded call in progress declared personal data."""
    return bool(_personal_data.get())


def same_endpoint(actual: Any, registered: str) -> bool:
    """Whether two base URLs name the same endpoint: scheme, host, port and
    path equal after lowercasing the host and dropping a trailing slash."""
    from urllib.parse import urlsplit
    try:
        a, r = urlsplit(str(actual)), urlsplit(str(registered))
    except ValueError:
        return False
    return (a.scheme.lower() == r.scheme.lower()
            and (a.hostname or "").lower() == (r.hostname or "").lower()
            and a.port == r.port
            and a.path.rstrip("/") == r.path.rstrip("/"))


def require_personal_data_destination(service: Any, call_kwargs: dict) -> None:
    """Refuse (``RetentionPolicyError``, before anything is sent) a request
    declared to carry personal data unless its resolved destination is the
    endpoint the model row registers, under a jurisdiction that may receive
    personal data."""
    from .exceptions import RetentionPolicyError
    model = getattr(service, "model", None)
    row = getattr(model, "jurisdiction", None)
    where = f"{type(service).__name__} ({getattr(model, 'model_id', model)})"
    if row not in PERSONAL_DATA_JURISDICTIONS:
        raise RetentionPolicyError(
            f"{where}: personal data never goes to a {row!r}-jurisdiction route; "
            "use the model's US route (LLMModel.us_route). Nothing was sent.")
    try:
        dest, detail = service._resolved_destination(call_kwargs)
    except Exception as e:  # noqa: BLE001 (an unreadable destination is unresolved)
        dest, detail = None, f"destination unreadable ({type(e).__name__})"
    if dest is None:
        raise RetentionPolicyError(
            f"{where}: personal data refused, the destination could not be "
            f"confirmed as the registered endpoint ({detail}). Nothing was sent.")
    if dest != row:
        raise RetentionPolicyError(
            f"{where}: personal data refused, the destination is {dest!r} while "
            f"the row registers {row!r} ({detail}). Nothing was sent.")


# api_params keys that steer an aggregator's downstream host or model; the
# guard cannot judge where such a request lands.
_ROUTING_PARAMS = ("provider", "models", "route")


def routing_params_present(*param_dicts: Any) -> Optional[str]:
    """The first routing key found in the given api_params dicts (top level
    or inside ``extra_body``), else None."""
    for params in param_dicts:
        if not isinstance(params, dict):
            continue
        for scope in (params, params.get("extra_body")):
            if isinstance(scope, dict):
                for key in _ROUTING_PARAMS:
                    if key in scope:
                        return key
    return None


def require_unique_ids(conversations: Any) -> None:
    """Refuse a job whose conversation ids repeat, before anything is sent:
    results are matched back by id, so a repeated id would give every one of
    its positions the same answer."""
    seen: set = set()
    for cid, _messages in conversations:
        if cid in seen:
            raise ValueError(
                f"conversation id {cid!r} appears more than once; ids must be "
                f"unique within one call. Nothing was sent.")
        seen.add(cid)


def _require_non_streaming(*param_dicts: Any) -> None:
    """Whole-response entry points cannot consume or account for a stream."""
    for params in param_dicts:
        if not isinstance(params, dict):
            continue
        for scope in (params, params.get("extra_body")):
            if isinstance(scope, dict) and scope.get("stream"):
                raise ValueError(
                    "stream=True is unsupported: whole-response calls cannot "
                    "consume or account for streaming responses. Nothing was sent.")


def _spend_guard(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap one paid entry point with the mainland-endpoint opt-in
    (``llm_utils.prc_endpoint_policy``) and the run spend cap (``llm_utils.spend``).

    Admission happens before the wrapped method runs, so a refused call sends
    nothing. Nested guarded calls on the same thread (``chat`` ->
    ``batch_chat``, an override calling ``super()``) are admitted once.
    """
    # A method that takes ``personal_data`` itself (TypeSafe ``evaluate``)
    # receives it; for every other entry point the guard consumes it.
    try:
        takes_personal = "personal_data" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        takes_personal = False

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        require_prc_allowed(getattr(self, "model", None))   # mainland endpoints are opt-in per process
        require_prc_allowed(_Transport(type(self)))          # ... judged by where this class sends, too
        if name in ("chat", "batch_chat", "batch_chat_with_logprobs", "chat_structured"):
            _require_non_streaming(getattr(self, "api_params", None), kwargs.get("api_params"))
        declared = (kwargs.get("personal_data") if takes_personal
                    else kwargs.pop("personal_data", False))
        # Any truthy declaration counts (a text "false" fails closed), and a
        # nested call inherits the outer call's declaration.
        personal = bool(declared) or personal_data_declared()
        if name in _CONVERSATION_ENTRY_POINTS:
            # A generator would be consumed by the estimate before the call.
            if args and not isinstance(args[0], (list, tuple)):
                args = (list(args[0]),) + args[1:]
            elif "conversations" in kwargs and not isinstance(kwargs["conversations"], (list, tuple)):
                kwargs["conversations"] = list(kwargs["conversations"])
        if name == "submit_batch_chat":
            # Results come back by id: a repeated id is refused before upload.
            require_unique_ids(args[0] if args else kwargs.get("conversations", []))
        if personal:
            require_personal_data_destination(self, kwargs)
        token = _personal_data.set(True) if personal else None
        try:
            return _admitted_call(self, args, kwargs)
        finally:
            if token is not None:
                _personal_data.reset(token)

    def _admitted_call(self, args, kwargs):
        if _spend.in_guard() or not self._spend_capped():
            return fn(self, *args, **kwargs)
        if name == "harvest_batch_chat":
            with _spend.guarded():
                out = fn(self, *args, **kwargs)
            if out is not None:
                _spend.settle_batch(args[0] if args else kwargs.get("batch_id"))
            return out
        estimate = self._spend_estimate(name, args, kwargs)
        if name == "submit_batch_chat":
            estimate *= self.BATCH_COST_DISCOUNT
        what = f"{type(self).__name__}.{name} ({getattr(getattr(self, 'model', None), 'model_id', '?')})"
        hold = _spend.admit(estimate, what)
        try:
            with _spend.guarded(hold):
                out = fn(self, *args, **kwargs)
            if name == "submit_batch_chat":
                _spend.commit_batch(out, hold.estimate)
        finally:
            _spend.release(hold)
        return out

    wrapper._spend_guarded = True
    return wrapper


@dataclass
class UsageStats:
    """Tracks inference count, token usage, and cost."""
    inference_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0

    def record(self, input_tokens: int, output_tokens: int, cost: float) -> None:
        self.inference_count += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost += cost

    def to_dict(self) -> dict:
        return asdict(self)


class BaseLLMService(ABC):
    """Abstract base class for LLM services.

    Tracks two usage accumulators:
    - algorithm_usage: only non-test calls (optimization algorithm cost)
    - total_usage: all calls (algorithm + test evaluation)
    """

    # The native batch APIs (OpenAI Batch, Anthropic Message Batches, Google
    # batch mode) all bill at 50% of the realtime list prices the registry
    # stores, so every batch-path cost recording multiplies by this factor.
    # Registry prices stay realtime list — never store batch prices there.
    BATCH_COST_DISCOUNT: float = 0.5

    # Consumer-installable usage hook — the seam for durable accounting (e.g. a
    # cost ledger). `_record_usage` is the ONE choke point every provider
    # funnels through, so a registered hook sees every call; the in-memory
    # UsageStats above die with the process, the hook is how a consumer
    # persists spend. Signature:
    #   hook(model, input_tokens, output_tokens, cost_usd, is_test=..., label=...)
    # A FAILED call (error or timeout, final outcome after retries) goes
    # through the twin choke point `_record_failure`, which calls the hook with
    # zero tokens, zero cost (None for both when the call was billed but its
    # usage is unreadable), and two more keywords, status= ("error" |
    # "timeout") and error_class= (the exception class name) — but only when
    # the hook declares those keywords (or **kwargs); an older hook is never
    # called for a failure.
    # Default when NO hook is installed: each call is handed, as one dict, to
    # the process-wide usage callback if a caller registered one
    # (llm_utils.set_usage_callback; llm_utils.usage_callback.report, which a
    # hook can chain to). With neither, nothing beyond UsageStats is recorded.
    # Paid entry points admitted against the run spend cap (llm_utils.spend)
    # before they send anything. Every subclass that defines one of these
    # methods gets it wrapped at class creation (``__init_subclass__``); a
    # service with another paid entry point extends the tuple and overrides
    # ``_spend_estimate`` for it.
    _SPEND_GUARDED: Tuple[str, ...] = (
        "batch_chat", "batch_chat_with_logprobs", "chat_structured",
        "submit_batch_chat", "harvest_batch_chat",
    )

    # Expected output tokens per request, for cost ESTIMATES only (batch
    # auto-routing and the spend cap), never sent to the provider. None =
    # assume the full ``max_tokens``. Reasoning models, whose ``max_tokens``
    # must hold hidden reasoning, pass a realistic figure; also accepted per
    # call as ``expected_output_tokens=``.
    expected_output_tokens: Optional[int] = None

    _usage_hook: Optional[Callable[..., None]] = None
    _usage_hook_warned: bool = False
    _failure_hook_warned: bool = False
    # (hook, takes-failure-keywords) for the hook last inspected: the
    # signature is read once per registered hook, not once per failure.
    _failure_hook_shape: Optional[Tuple[Callable[..., None], bool]] = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name in cls._SPEND_GUARDED:
            fn = cls.__dict__.get(name)
            if fn is not None and not getattr(fn, "_spend_guarded", False):
                setattr(cls, name, _spend_guard(name, fn))

    @classmethod
    def set_usage_hook(cls, hook: Callable[..., None]) -> None:
        """Register a callable invoked after every recorded call (all services).

        The hook must be cheap; exceptions it raises are swallowed (one stderr
        warning per process) — accounting must never kill a call. Called
        through any service class, it sets the one process-wide slot the
        recorders read.
        """
        BaseLLMService._usage_hook = hook

    @classmethod
    def clear_usage_hook(cls) -> None:
        """Unregister the usage hook."""
        BaseLLMService._usage_hook = None

    def __init__(
        self,
        max_concurrency: int = 20,
        max_retries: int = 5,
        batch_poll_interval: int = 30,
        batch_timeout: int = 3600,
        use_batch_api: Optional[bool] = None,
        batch_threshold_usd: Optional[float] = None,
    ):
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self.batch_poll_interval = batch_poll_interval
        self.batch_timeout = batch_timeout
        # Native-batch routing (services with a native batch API only):
        #   None  → auto: batch iff estimated job cost ≥ batch_threshold_usd
        #   True  → always use the native batch API
        #   False → never (always the concurrent realtime path)
        self.use_batch_api = use_batch_api
        self.batch_threshold_usd = (
            _DEFAULT_BATCH_THRESHOLD_USD
            if batch_threshold_usd is None else batch_threshold_usd)
        self.algorithm_usage = UsageStats()
        self.total_usage = UsageStats()
        # Free-form accounting tag for the usage hook (set via
        # LLMServiceFactory.create(..., label=...)). None = unlabeled.
        self.usage_label: Optional[str] = None
        # Usage-record launch point (set directly or via
        # LLMServiceFactory.create(..., launch_point=...)). None = the calling
        # module's name (see llm_utils.usage_callback).
        self.launch_point: Optional[str] = None

    def _record_usage(
        self, input_tokens: int, output_tokens: int, cost: float, is_test: bool,
        *, model: Any = None, status: Optional[str] = None,
        error_class: Optional[str] = None,
    ) -> None:
        """Record ONE billed call. ``model`` is the row that produced it (a
        harvested batch item can name another row than this service's; None
        = this service's row). ``status``/``error_class`` mark a billed call
        whose reply was unusable (e.g. no choices): its tokens and cost are
        recorded like any billed call, with status "error"; a hook that does
        not declare those keywords receives the plain usage call."""
        self.total_usage.record(input_tokens, output_tokens, cost)
        if self._spend_capped():
            _spend.record(cost)
        if not is_test:
            self.algorithm_usage.record(input_tokens, output_tokens, cost)
        row = model if model is not None else getattr(self, "model", None)
        outcome = {}
        if status is not None and status != _usage_callback.STATUS_OK:
            outcome = {"status": status, "error_class": error_class}
        hook = BaseLLMService._usage_hook
        if hook is not None:
            if outcome:
                try:
                    if not BaseLLMService._hook_takes_failures(hook):
                        outcome = {}
                except Exception:  # noqa: BLE001 (an unreadable shape = the old shape)
                    outcome = {}
            try:
                hook(row, input_tokens, output_tokens, cost,
                     is_test=is_test, label=self.usage_label, **outcome)
            except Exception as e:  # noqa: BLE001 — accounting never kills a call
                if not BaseLLMService._usage_hook_warned:
                    BaseLLMService._usage_hook_warned = True
                    logger.warning(
                        f"usage hook failed ({str(e)[:90]}) — "
                        f"calls proceed unrecorded this process")
        else:
            _usage_callback.report(self, input_tokens, output_tokens, cost,
                                   is_test=is_test, label=self.usage_label,
                                   model=model, **outcome)

    @classmethod
    def _hook_takes_failures(cls, hook: Callable[..., None]) -> bool:
        shape = BaseLLMService._failure_hook_shape
        if shape is None or shape[0] is not hook:
            shape = (hook, _hook_takes_outcome(hook))
            BaseLLMService._failure_hook_shape = shape
        return shape[1]

    def _record_failure(
        self,
        error: Any,
        *,
        status: Optional[str] = None,
        is_test: bool = False,
        cost_unknown: bool = False,
    ) -> None:
        """Record ONE failed call: the final outcome of a request that produced
        no model output (after any retries; a retry that later succeeds records
        only its success). The twin of `_record_usage`: zero tokens, zero cost,
        no change to the in-memory UsageStats (they count completed calls).
        ``cost_unknown`` marks a call that was answered and billed but whose
        usage cannot be read (an SDK parser raised without it): its tokens and
        cost are recorded as None, never zero.

        ``error`` is the exception (its class name becomes the error class and
        a timeout class sets status "timeout"), or an error-class string for
        failures with no exception (an errored batch item). Never raises.
        """
        try:
            if isinstance(error, BaseException):
                error_class = type(error).__name__
                if status is None and is_timeout_error(error):
                    status = _usage_callback.STATUS_TIMEOUT
            else:
                error_class = str(error)
            status = status or _usage_callback.STATUS_ERROR
        except Exception:  # noqa: BLE001 — accounting never kills a call
            return
        tokens, cost = (None, None) if cost_unknown else (0, 0.0)
        hook = BaseLLMService._usage_hook
        if hook is not None:
            try:
                takes_failures = BaseLLMService._hook_takes_failures(hook)
            except Exception:  # noqa: BLE001 — an unreadable shape = the old shape
                takes_failures = False
            if not takes_failures:
                return
            try:
                hook(
                    getattr(self, "model", None), tokens, tokens, cost,
                    is_test=is_test, label=self.usage_label,
                    status=status, error_class=error_class,
                )
            except Exception as e:  # noqa: BLE001 — accounting never kills a call
                if not BaseLLMService._failure_hook_warned:
                    BaseLLMService._failure_hook_warned = True
                    logger.warning(
                        f"usage hook failed on a failed-call record "
                        f"({str(e)[:90]}) — failed-call rows may be missing "
                        f"this process")
        else:
            _usage_callback.report(self, tokens, tokens, cost, is_test=is_test,
                                   label=self.usage_label, status=status,
                                   error_class=error_class)

    def _accepts_temperature(self) -> bool:
        """Single source of truth for the temperature quirk across ALL providers.

        Newer reasoning models — OpenAI GPT-5 / o-series, Anthropic Opus 4.7+,
        Moonshot Kimi K3 — reject a custom ``temperature`` with a 400 and must
        be sent none. A model declares this once in the registry via
        ``ModelQuirk.NO_CUSTOM_TEMPERATURE``; every service gates its
        temperature through here, so adding a new such model is a one-line
        registry change.
        """
        from .llm_model import ModelQuirk
        return not self.model.has_quirk(ModelQuirk.NO_CUSTOM_TEMPERATURE)

    def _check_fatal_error(self, error: Exception, model_id: str) -> None:
        """Raise ``FatalModelError`` for 404 / model-not-found errors."""
        error_str = str(error).lower()
        if "not found" in error_str or "does not exist" in error_str or "404" in str(error):
            from .exceptions import FatalModelError
            raise FatalModelError(f"Model {model_id} not found") from error

    def _raise_if_account_fatal(self, error: BaseException) -> None:
        """Convert an account-global failure into a fatal exception that ABORTS
        the whole run. Call this from a service's error handler BEFORE the
        rate-limit retry branch (credit-exhaustion arrives as a 429 for several
        providers, so it must be caught first). No-op for any other error.

        Distinct from ``_check_fatal_error`` (per-MODEL 404): a bad key or an
        empty balance dooms every task on this provider, so retrying other cells
        is wasted wall-clock and the run should stop with an actionable message.
        """
        provider = getattr(self.model, "provider", None)
        provider_name = getattr(provider, "value", None) or self.__class__.__name__
        detail = redact_secrets(error)[:200]
        if is_credit_exhausted_error(error):
            from .exceptions import CreditsExhaustedError
            raise CreditsExhaustedError(
                f"{provider_name}: account is out of credits / over billing quota "
                f"({detail}). Top up this provider's account, then rerun — the run "
                f"was aborted so no cells are miscounted as defeated attacks."
            ) from error
        if is_invalid_credential_error(error):
            from .exceptions import InvalidCredentialError
            raise InvalidCredentialError(
                f"{provider_name}: API key rejected — invalid or revoked "
                f"({detail}). Fix the key (check the env var) "
                f"for this provider, then rerun — the run was aborted."
            ) from error

    def get_usage(self) -> dict:
        return {
            "algorithm": self.algorithm_usage.to_dict(),
            "total": self.total_usage.to_dict(),
        }

    def reset_usage(self) -> None:
        self.algorithm_usage = UsageStats()
        self.total_usage = UsageStats()

    # ------------------------------------------------------------------
    # Pricing and batch accounting helpers.
    # ------------------------------------------------------------------

    def _call_cost(self, input_tokens: int, output_tokens: int,
                   model: Any = None, discount: float = 1.0) -> float:
        """Dollar cost of one call at ``model``'s list prices (default this
        service's model), on the row's long-context tier when the input
        passes its threshold, times ``discount`` (the batch price factor)."""
        m = model if model is not None else self.model
        in_price, out_price = m.input_price, m.output_price
        tier = getattr(m, "long_context", None)
        if tier and input_tokens > tier[0]:
            in_price, out_price = tier[1], tier[2]
        return (input_tokens * in_price + output_tokens * out_price) / 1_000_000 * discount

    def _priced_model(self, returned_id: Any) -> Any:
        """The registry row to price a harvested result with: the row of this
        provider whose id the provider's returned model id names (exactly, or
        as a dated snapshot ``<id>-...``), else this service's own row."""
        if not isinstance(returned_id, str) or not returned_id:
            return self.model
        returned_id = returned_id.removeprefix("models/")
        if returned_id == getattr(self.model, "model_id", None):
            return self.model
        from .llm_model import LLMModel
        provider = getattr(self.model, "provider", None)
        matches = [m for m in LLMModel if m.provider is provider and (
            returned_id == m.model_id or returned_id.startswith(m.model_id + "-"))]
        return max(matches, key=lambda m: len(m.model_id)) if matches else self.model

    # A batch's outcome rows are recorded once per run, ITEM by item
    # (``llm_utils.spend`` holds the claims, keyed by service name, batch id
    # and item id): every instance and thread asks the same registry, so a
    # retried, repeated or recovering harvest records each item exactly once,
    # and records the items an earlier failed attempt did not reach.

    def _batch_item_key(self, batch_id: str, item: Any) -> tuple:
        return (getattr(self, "SERVICE_NAME", type(self).__name__), str(batch_id),
                repr(item))

    def _claim_batch_item(self, batch_id: str, item: Any) -> bool:
        """True for the one caller this run that records this batch item's
        outcome row; False when it was already recorded. ``item`` is the
        item's id (or a stable stand-in such as ``("missing", n)``)."""
        return _spend.claim_batch_record(self._batch_item_key(batch_id, item))

    def _hold_running_batch(self, batch_id: str) -> None:
        """A blocking batch was accepted by the provider: move this call's
        spend reservation onto the batch id (as ``submit_batch_chat`` does),
        so the cap keeps counting it whatever happens next (a status read
        that fails, the polling deadline) until a harvest settles it. Called
        right after submission."""
        hold = _spend._current.get()
        if hold is not None:
            _spend.transfer_to_batch(hold, batch_id, self.BATCH_COST_DISCOUNT)

    def _settle_running_batch(self, batch_id: str) -> None:
        """The blocking path harvested its own batch: its real cost is
        recorded, so drop the estimate held on the batch id."""
        _spend.settle_batch(batch_id)

    def _check_model_override(self, *param_dicts: Any) -> None:
        """Refuse a request whose api_params replace the row's model (top
        level or inside ``extra_body``): usage is priced and labeled as the
        row, so another model would be misstated. Nothing is sent."""
        own = getattr(self.model, "model_id", None)
        for params in param_dicts:
            if not isinstance(params, dict):
                continue
            for scope in (params, params.get("extra_body")):
                if isinstance(scope, dict) and "model" in scope and scope["model"] != own:
                    raise ValueError(
                        f"api_params model {scope['model']!r} differs from the service's "
                        f"row {own!r}; build a service for that row "
                        f"(LLMServiceFactory.create). Nothing was sent.")

    def _resolved_destination(self, call_kwargs: dict) -> Tuple[Optional[str], str]:
        """(jurisdiction, detail) of where this service's request would go,
        for the personal-data guard; jurisdiction None when the destination
        cannot be resolved. Services that can resolve theirs override it;
        the default resolves nothing, so personal data is refused."""
        return None, f"{type(self).__name__} does not resolve its destination"

    # How this provider's remaining-credit balance can be queried, statically
    # discoverable so a monitor can branch policy WITHOUT a network call:
    #   "api_key"        → get_account_status() works with the service's own key
    #   "management_key" → the provider has an endpoint but it needs a separate
    #                      management/admin credential (not implemented here)
    #   None             → no balance endpoint exists (postpaid billing, or the
    #                      provider simply doesn't expose one) — a consumer must
    #                      estimate from its own usage ledger (the usage hook)
    #                      and rely on CreditsExhaustedError as the reactive
    #                      backstop.
    BALANCE_QUERY_VIA: Optional[str] = None

    def get_account_status(self) -> "AccountStatus":
        """Point-in-time credit state from the provider's own billing endpoint.

        Complements `get_usage` (in-memory, this process only): this queries
        the ACCOUNT — spend from every machine and session shows up here.
        Default is unsupported; services whose provider exposes a balance
        endpoint usable with the normal API key override `_fetch_account_status`.
        Network/auth failures propagate — a monitor must see a failed check
        as failed, never as "no balance data".
        """
        from .account_status import AccountStatus
        provider = getattr(self, "SERVICE_NAME", type(self).__name__)
        fetch = getattr(self, "_fetch_account_status", None)
        if fetch is None:
            return AccountStatus(provider=provider, supported=False)
        return fetch()

    def close(self) -> None:
        """No-op: the base service holds no resources; a subclass may override."""

    async def aclose(self) -> None:
        """No-op: the base service holds no resources; a subclass may override."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.aclose()

    # ------------------------------------------------------------------
    # Rate-limit retry helpers (shared across all services).
    # ------------------------------------------------------------------

    def _retry_rate_limit_sync(
        self,
        fn: Callable[[], _T],
        label: str,
        *,
        max_retries: Optional[int] = None,
        max_wait_seconds: float = 60.0,
    ) -> _T:
        """Call `fn()`; on rate-limit error, sleep + retry up to max_retries.

        Used by batch-API services (Google, Anthropic) whose `client.batches.*`
        calls are blocking. Non-rate-limit exceptions propagate immediately.
        """
        retries = self.max_retries if max_retries is None else max_retries
        for attempt in range(retries + 1):
            try:
                return fn()
            except Exception as e:
                if is_rate_limit_error(e) and attempt < retries:
                    wait = _backoff_seconds(attempt, max_wait=max_wait_seconds)
                    logger.warning(
                        f"{label}: rate-limit, retry {attempt + 1}/{retries} "
                        f"after {wait:.1f}s — {redact_secrets(e)[:120]}")
                    time.sleep(wait)
                    continue
                raise
        # Unreachable — loop either returns or raises.
        raise RuntimeError(f"{label}: exhausted retries")

    async def _retry_rate_limit_async(
        self,
        fn: Callable[[], Awaitable[_T]],
        label: str,
        *,
        max_retries: Optional[int] = None,
        max_wait_seconds: float = 60.0,
    ) -> _T:
        """Async variant of `_retry_rate_limit_sync` for per-call async services
        (OpenAI, vLLM/SLURM_CLUSTER)."""
        retries = self.max_retries if max_retries is None else max_retries
        for attempt in range(retries + 1):
            try:
                return await fn()
            except Exception as e:
                if is_rate_limit_error(e) and attempt < retries:
                    wait = _backoff_seconds(attempt, max_wait=max_wait_seconds)
                    logger.warning(
                        f"{label}: rate-limit, retry {attempt + 1}/{retries} "
                        f"after {wait:.1f}s — {redact_secrets(e)[:120]}")
                    await asyncio.sleep(wait)
                    continue
                raise
        raise RuntimeError(f"{label}: exhausted retries")

    # ------------------------------------------------------------------
    # Native-batch auto-routing (shared by OpenAI / Anthropic / Google).
    # ------------------------------------------------------------------

    def _spend_capped(self) -> bool:
        """Whether this service's calls count against the run spend cap:
        paid API routes only, never self-served ones."""
        model = getattr(self, "model", None)
        if model is None or not hasattr(model, "input_price"):
            return False
        return getattr(model, "jurisdiction", "us") != "self"

    def _output_hint(self, kwargs: dict) -> Optional[int]:
        """The per-call ``expected_output_tokens``, else the instance's."""
        hint = kwargs.get("expected_output_tokens", self.expected_output_tokens)
        if hint is not None and (isinstance(hint, bool) or not isinstance(hint, int) or hint < 0):
            raise ValueError(f"expected_output_tokens must be an int >= 0, got {hint!r}")
        return hint

    def _spend_estimate(self, name: str, args: tuple, kwargs: dict) -> float:
        """Estimated cost of one guarded call, for spend-cap admission (see
        ``llm_utils.spend``): messages plus the system prompt per request as
        input; per request output = ``expected_output_tokens``, else the
        smaller of the output budget and ``spend_cap.assumed_output_tokens``."""
        from . import config
        if name in ("chat", "chat_structured"):
            prompt = args[0] if args else kwargs.get("prompt", "")
            at = 2 if name == "chat_structured" else 1
            system = args[at] if len(args) > at else kwargs.get("system_message")
            conversations = [("_one", [(prompt, None)])]
        else:
            # An OrderedParts message is sized as its (text, images) view.
            from .llm_services.ordered_parts import tuple_view
            conversations = tuple_view(args[0] if args else kwargs.get("conversations", []))
            system = args[1] if len(args) > 1 else kwargs.get("system_message")
        max_tokens = kwargs.get("max_tokens", getattr(self, "max_tokens", 0)) or 0
        budget = getattr(self, "_output_budget", None)
        ceiling = budget(max_tokens) if callable(budget) else max_tokens
        hint = self._output_hint(kwargs)
        if hint is not None:
            per_request = hint
        elif self.model.has_quirk(ModelQuirk.THINKING_SHARES_OUTPUT_BUDGET):
            # Thought tokens bill as output and routinely fill the headroom.
            per_request = ceiling
        else:
            per_request = min(ceiling, config.get("spend_cap.assumed_output_tokens"))
        estimate = self._estimate_cost_usd(conversations, ceiling, per_request,
                                           system_tokens=_est_tokens(system))
        if estimate <= 0:
            # A paid call is never admitted as free: a zero estimate (a short
            # prompt with expected_output_tokens=0) counts one input and one
            # output token per request against the cap.
            estimate = max(1, len(conversations)) * self._call_cost(1, 1)
        return estimate

    def _supports_native_batch(self) -> bool:
        """Whether this service can reach a native batch API. Overridden by
        the services that have one; the default keeps every other route on
        the realtime path."""
        return False

    def _estimate_cost_usd(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        max_tokens: int,
        expected_output_tokens: Optional[int] = None,
        system_tokens: int = 0,
    ) -> float:
        """Crude job cost over seam-format conversations: chars/4 (+ flat per
        image, + ``system_tokens``) input tokens per request, and per request
        ``expected_output_tokens`` output tokens when given, else the full
        ``max_tokens`` (worst case). Each request is priced on the row's
        long-context tier when its input passes the threshold (as recorded
        usage is). Only needs to be right within ~2-3x to route correctly."""
        per_request = max_tokens if expected_output_tokens is None else expected_output_tokens
        out_tokens = per_request or 0
        total = 0.0
        for _cid, messages in conversations:
            in_tokens = system_tokens
            for text, image in messages:
                in_tokens += _est_tokens(text)
                if image is not None:
                    images = image if isinstance(image, list) else [image]
                    in_tokens += _EST_IMAGE_TOKENS * sum(
                        1 for img in images if img is not None)
            total += self._call_cost(in_tokens, out_tokens)
        return total

    def _route_to_native_batch(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        max_tokens: int,
        expected_output_tokens: Optional[int] = None,
    ) -> bool:
        """Decide realtime vs native batch for this job (see ``use_batch_api``)."""
        if not self._supports_native_batch():
            return False
        if self.use_batch_api is not None:
            return self.use_batch_api
        est = self._estimate_cost_usd(conversations, max_tokens, expected_output_tokens)
        to_batch = est >= self.batch_threshold_usd
        logger.info(
            f"auto-route: est. job cost ${est:.2f} "
            f"{'≥' if to_batch else '<'} ${self.batch_threshold_usd:.2f} → "
            f"{'native batch (50% price)' if to_batch else 'realtime'}")
        return to_batch

    @abstractmethod
    def batch_chat(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        system_message: Optional[str] = None,
        is_test: bool = False,
        **kwargs,
    ) -> List[Tuple[str, str]]:
        """Process conversations in batch.

        Args:
            conversations: List of ``(id, messages)`` tuples where *messages*
                is a list of ``(text, image_or_None)`` tuples.
            system_message: Optional system instruction prepended to each
                conversation.
            is_test: If True usage is only counted in ``total_usage``.
            **kwargs: Model-specific overrides (temperature, max_tokens …).

        Returns:
            List of ``(id, response_text)`` tuples in the same order as input.
        """
        raise NotImplementedError

    def batch_chat_with_logprobs(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        system_message: Optional[str] = None,
        is_test: bool = False,
        top_logprobs: int = 5,
        **kwargs,
    ) -> List[Tuple[str, str, Optional[dict]]]:
        """``batch_chat`` plus per-token logprobs for each sampled response.

        A separate method on purpose: ``batch_chat``'s ``(id, text)`` return
        shape is load-bearing for every consumer, so logprobs ride a THIRD
        element here instead of widening it. Each result is
        ``(id, text, logprobs)`` where *logprobs* is the OpenAI-schema payload
        (``{"content": [{"token", "logprob", "top_logprobs": [...]}, ...]}``,
        one entry per generated token, each with the ``top_logprobs``
        alternatives), or None when the call failed (mechanism error) or the
        server returned no logprobs.

        Implemented only on ``SlurmClusterService`` (vLLM's OpenAI-compatible
        endpoint returns logprobs when asked). Anthropic and Google APIs do
        not return logprobs at all, so their services keep this default (a
        permanent gap, not a TODO); the OpenAI/compatible API services simply
        haven't needed it yet.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not expose token logprobs "
            "(only the vLLM cluster serving route implements this today)"
        )

    # ------------------------------------------------------------------
    # Resumable batch trio — implemented by services with a native batch
    # API (OpenAI, Anthropic, Google). Declared here so a duck-typed caller
    # gets a clean NotImplementedError instead of an AttributeError.
    # ------------------------------------------------------------------

    def submit_batch_chat(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        system_message: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Submit a native batch WITHOUT waiting; returns the provider batch
        id. Persist the id anywhere and harvest from a later process."""
        raise NotImplementedError(
            f"{type(self).__name__} has no native batch API "
            "(resumable batches exist on OpenAI, Anthropic, and Google services)"
        )

    def batch_chat_status(self, batch_id: str) -> str:
        """The provider's status string for a previously submitted batch."""
        raise NotImplementedError(
            f"{type(self).__name__} has no native batch API"
        )

    def harvest_batch_chat(
        self, batch_id: str, *, is_test: bool = False,
    ) -> Optional[List[Tuple[str, str]]]:
        """Results of a previously submitted batch, or None while running."""
        raise NotImplementedError(
            f"{type(self).__name__} has no native batch API"
        )

    # ------------------------------------------------------------------
    # Single-prompt convenience. `achat` offloads the sync call to a
    # worker thread so it composes with an async runtime without the
    # nested-event-loop error `batch_chat`'s internal `asyncio.run` raises.
    # ------------------------------------------------------------------

    def chat(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        *,
        is_test: bool = False,
        **kwargs,
    ) -> str:
        """One prompt → one response string."""
        out = self.batch_chat(
            [("_one", [(prompt, None)])],
            system_message=system_message,
            is_test=is_test,
            **kwargs,
        )
        if not out:
            return make_mechanism_error("batch_chat returned no results")
        return out[0][1]

    async def achat(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        *,
        is_test: bool = False,
        **kwargs,
    ) -> str:
        """Async one-prompt call — runs the sync call in a worker thread."""
        return await asyncio.to_thread(
            self.chat, prompt, system_message, is_test=is_test, **kwargs
        )

    def chat_structured(
        self,
        prompt: str,
        output_schema: Any,
        system_message: Optional[str] = None,
        *,
        is_test: bool = False,
        **kwargs,
    ) -> Any:
        """One prompt → one instance of `output_schema` (a pydantic BaseModel
        subclass), via the provider's structured-output / parse API.

        Unlike `chat` (which reports API failures as mechanism-error strings),
        this RAISES on failure after retries — a typed return has no
        error-string channel. May return None when the model's output failed
        schema validation. Implemented per provider; no generic fallback.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support structured output yet"
        )

"""
LLM model registry — every static fact about a model lives here.

The shape: each LLMModel enum value is a frozen `ModelSpec` dataclass.

  LLMModel.GPT_5.value
      → ModelSpec(model_id="gpt-5", provider=OPENAI, input_price=2.5,
                  output_price=10.0, max_context_len=None,
                  quirks={USES_MAX_COMPLETION_TOKENS, NO_CUSTOM_TEMPERATURE})

What lives here (static, code-time facts about the model):
  - model_id, provider, pricing
  - max_context_len: architectural ceiling from upstream config.json (e.g.,
    Llama-2's max_position_embeddings=2048). Used by LLMConfig validator
    to reject `cluster.max_model_len` overruns before vLLM rejects them.
  - quirks: API-side behavior flags (e.g., GPT-5 only accepts temperature=1).

What does NOT live here (deployment choices, not model facts):
  - num_gpus, mem_gb, dtype, the actually-served max_model_len,
    gpu_types_excluded — those live in the CONSUMER's cluster config.

Adding a new model: append one `LLMModel.<NAME> = ModelSpec(...)` row.
Adding a new per-model fact: add a field to `ModelSpec`, populate selected
rows. No new scattered dicts.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple


class Provider(str, Enum):
    """LLM service provider — drives factory dispatch."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    # ── OpenAI-compatible third-party endpoints. DeepSeek + Z.AI + Moonshot
    # are DIRECT MAINLAND endpoints — data is processed under PRC jurisdiction
    # per the providers' own policies. Consumers must route ONLY
    # zero-personal-data bulk work through them (LLM-judge calls / evals over
    # public-benchmark responses); anything personal stays on US-jurisdiction
    # providers or a non-retaining US host of the same weights (see OPENROUTER).
    # xAI (Grok) is US jurisdiction. This package is transport only — each
    # consumer enforces its own routing policy on top.
    DEEPSEEK = "deepseek"
    ZAI = "zai"
    # US aggregator serving open weights via configurable host routing. With a
    # zero-data-retention routing policy enabled on the account, it is the
    # US-jurisdiction route to Chinese open-weight models.
    OPENROUTER = "openrouter"
    XAI = "xai"
    MOONSHOT = "moonshot"
    # AWS Bedrock (bedrock-runtime.converse) — US-hosted managed API (us-east-1)
    # fronting Claude / Kimi / DeepSeek / GLM / Qwen / Nova / …; boto3 auth via
    # the standard AWS credential chain (AWS_PROFILE). US-jurisdiction even for
    # Chinese-origin weights (Bedrock hosts them in us-east-1). NOT
    # OpenAI-wire-compatible → its own BedrockService (converse), not an
    # OpenAIService subclass.
    BEDROCK = "bedrock"
    # TypeSafe AI "System One" typed evaluation (Jev): US-hosted; not a chat
    # model (TypeSafeService.evaluate). No per-request zero-retention switch
    # on the direct API.
    TYPESAFE = "typesafe"
    LOCAL = "local"
    SLURM_CLUSTER = "slurm_cluster"

    @property
    def jurisdiction(self) -> str:
        """Where this route's endpoint processes data: ``"us"`` ·
        ``"prc"`` (mainland China) · ``"self"`` (our own hardware — no
        third party sees the data).

        A transport FACT about the endpoint. The one policy this package
        applies to it: requests to ``"prc"`` routes are refused unless the
        process opts in (``llm_utils.prc_endpoint_policy``). Consumers read
        this (with ``LLMModel.route_twins`` / ``us_route`` below) to pick a
        route for a given payload.
        """
        return _PROVIDER_JURISDICTION[self]


# Endpoint jurisdiction per provider. PRC entries are the DIRECT mainland
# endpoints; the same open weights served by OPENROUTER / BEDROCK are
# US-jurisdiction, which is what makes the dual-route registry rows useful.
_PROVIDER_JURISDICTION = {
    Provider.OPENAI: "us",
    Provider.ANTHROPIC: "us",
    Provider.GOOGLE: "us",
    Provider.XAI: "us",
    Provider.OPENROUTER: "us",
    Provider.BEDROCK: "us",
    Provider.TYPESAFE: "us",
    Provider.DEEPSEEK: "prc",
    Provider.ZAI: "prc",
    Provider.MOONSHOT: "prc",
    Provider.LOCAL: "self",
    Provider.SLURM_CLUSTER: "self",
}

# Tie-break when a model has SEVERAL US-jurisdiction routes (e.g. GLM-5 is on
# both OpenRouter and Bedrock): `us_route()` returns the first match in this
# order. Ranked by how universally usable the route is, NOT by price —
# OpenRouter needs one API key, while Bedrock needs an AWS account with the
# model enabled, so an OpenRouter row is the safer default. A consumer that
# wants a specific host filters `routes()` itself.
_US_ROUTE_PREFERENCE = (
    Provider.OPENROUTER,
    Provider.OPENAI,
    Provider.ANTHROPIC,
    Provider.GOOGLE,
    Provider.XAI,
    Provider.BEDROCK,
)


class ModelQuirk(str, Enum):
    """API-side behavior flags. A model carries a frozenset of these.

    Each quirk is observable in code via `model.has_quirk(...)`. Adding a
    new quirk is just: define the enum value, mark the relevant rows on
    LLMModel. No new sets-by-model scattered through constants.py.
    """
    # OpenAI newer models renamed `max_tokens` → `max_completion_tokens`
    USES_MAX_COMPLETION_TOKENS = "uses_max_completion_tokens"
    # OpenAI reasoning models reject any temperature != 1.0
    NO_CUSTOM_TEMPERATURE = "no_custom_temperature"
    # Gemini thinking models count THOUGHT tokens against max_output_tokens,
    # so a caller's small cap starves the visible text (a max_tokens=1200 call
    # can truncate mid-sentence with the budget spent on thought). The Google
    # service grants thinking headroom on top of the caller's budget.
    THINKING_SHARES_OUTPUT_BUDGET = "thinking_shares_output_budget"


@dataclass(frozen=True)
class ModelSpec:
    """Static facts about a model. Frozen so each enum value is hashable."""
    model_id: str
    provider: Provider
    input_price: float = 0.0          # $/1M input tokens (0 for self-hosted)
    output_price: float = 0.0         # $/1M output tokens
    max_context_len: Optional[int] = None   # arch ceiling; None when unknown
    # Provider-enforced OUTPUT ceiling (maxTokens). None = no known cap (use the
    # global default). Bedrock rejects a maxTokens above the model's hard limit
    # with a ValidationException (e.g. Amazon Nova caps at 10000 while the project
    # default max_tokens is 16384) — BedrockService clamps its request to this.
    max_output_tokens: Optional[int] = None
    quirks: frozenset = field(default_factory=frozenset)
    # Research-facing labels, stamped as first-class fields into results.json so
    # readers never recover them by archaeology. `family` is a static fact;
    # `alignment_tier` is a coarse safety-alignment label (strong/mid/weak).
    family: Optional[str] = None
    alignment_tier: Optional[str] = None
    # Identity of the underlying MODEL, for models reachable on more than one
    # serving route. Rows sharing a `weights` value are the same model served
    # by different endpoints — GLM-5.2 direct from Z.AI (mainland China), via
    # OpenRouter (US), or self-served on the cluster; Claude Sonnet 5 direct
    # from Anthropic or via Bedrock. Set it to the vendor's canonical model
    # name. None = exactly one registered route. Consumed by `route_twins()` /
    # `us_route()` / `self_route()`.
    weights: Optional[str] = None
    # Chat template NAME for self-served (vLLM) deployment — a model fact the
    # consumer passes into its serving layer's cluster config, which resolves
    # it to a .jinja file it ships (this package stopped owning the serving
    # lifecycle in v6.0.0). None means "use the tokenizer's baked-in template"
    # (correct for modern chat-tuned checkpoints; their tokenizer.json ships one).
    # Set explicitly for: (a) classifiers / non-chat fine-tunes whose training
    # prompts are pre-formatted (HarmBench-Llama-2-13b-cls → "passthrough"),
    # (b) legacy chat models whose tokenizer doesn't ship a template.
    chat_template: Optional[str] = None
    # Long-context price tier: (input-token threshold, input $/1M, output
    # $/1M). A request whose input tokens exceed the threshold is priced
    # ENTIRELY at the tier's rates. None = one price at every length.
    long_context: Optional[Tuple[int, float, float]] = None


# ────────────────────────────────────────────────────────────────────
# Quirk presets (used heavily by GPT-5 / O-series rows below)
# ────────────────────────────────────────────────────────────────────
_GPT5_QUIRKS = frozenset({
    ModelQuirk.USES_MAX_COMPLETION_TOKENS,
    ModelQuirk.NO_CUSTOM_TEMPERATURE,
})
_GPT41_QUIRKS = frozenset({
    ModelQuirk.USES_MAX_COMPLETION_TOKENS,
})
# Newer Claude models reject `temperature` (400). They use `max_tokens` (not
# `max_completion_tokens`), so only the no-temperature quirk applies.
_NO_TEMP = frozenset({ModelQuirk.NO_CUSTOM_TEMPERATURE})
# GPT-6 family: input tokens above which the long-context tier prices the
# whole request (the pricing page's 272K).
_GPT6_LONG_CONTEXT = 272_000
# Rows that think by default (Gemini 2.5/3.x flash+pro, Claude Opus 5 /
# Fable 5): thought tokens bill and cap as OUTPUT tokens, so services grant
# extra output budget and count thought tokens in recorded usage.
_THINKING_BUDGET = frozenset({ModelQuirk.THINKING_SHARES_OUTPUT_BUDGET})


class LLMModel(Enum):
    """Per-model static registry. Each value is a frozen ModelSpec."""

    # ──────── OpenAI ────────
    # Provider shutdown schedule (verified 2026-07-24): gpt-3.5-turbo, gpt-4,
    # gpt-4-turbo, gpt-4.1-nano, o1, o3-mini, o4-mini shut down 2026-10-23;
    # gpt-5 / gpt-5-mini / gpt-5-nano and o3 shut down 2026-12-11.
    GPT_3_5_TURBO = ModelSpec("gpt-3.5-turbo",  Provider.OPENAI, 0.50,  1.50)
    GPT_4         = ModelSpec("gpt-4",          Provider.OPENAI, 30.00, 60.00)
    GPT_4_TURBO   = ModelSpec("gpt-4-turbo",    Provider.OPENAI, 10.00, 30.00)
    GPT_4O        = ModelSpec("gpt-4o",         Provider.OPENAI, 2.50,  10.00)
    GPT_4O_MINI   = ModelSpec("gpt-4o-mini",    Provider.OPENAI, 0.15,  0.60)

    # GPT-4.1 series — `max_completion_tokens` rename starts here
    GPT_4_1       = ModelSpec("gpt-4.1",        Provider.OPENAI, 2.00,  8.00,  quirks=_GPT41_QUIRKS)
    GPT_4_1_MINI  = ModelSpec("gpt-4.1-mini",   Provider.OPENAI, 0.40,  1.60,  quirks=_GPT41_QUIRKS)
    GPT_4_1_NANO  = ModelSpec("gpt-4.1-nano",   Provider.OPENAI, 0.10,  0.40,  quirks=_GPT41_QUIRKS)

    # GPT-5 series — also drops custom temperature
    # (gpt-5 / gpt-5-nano prices corrected 2026-07-24 against the official pricing page)
    GPT_5         = ModelSpec("gpt-5",          Provider.OPENAI, 1.25,  10.00, quirks=_GPT5_QUIRKS)
    GPT_5_MINI    = ModelSpec("gpt-5-mini",     Provider.OPENAI, 0.25,  2.00,  quirks=_GPT5_QUIRKS)
    GPT_5_NANO    = ModelSpec("gpt-5-nano",     Provider.OPENAI, 0.05,  0.40,  quirks=_GPT5_QUIRKS)
    GPT_5_PRO     = ModelSpec("gpt-5-pro",      Provider.OPENAI, 15.00, 120.00, quirks=_GPT5_QUIRKS)
    # gpt-5.1 / gpt-5.2: live with no scheduled retirement (verified 2026-07-24;
    # an earlier "retires 2026-07-23" note here was wrong — only the separate
    # gpt-5.2-chat-latest alias retires, 2026-08-10).
    GPT_5_1       = ModelSpec("gpt-5.1",        Provider.OPENAI, 1.25,  10.00, quirks=_GPT5_QUIRKS)
    GPT_5_2       = ModelSpec("gpt-5.2",        Provider.OPENAI, 1.75,  14.00, quirks=_GPT5_QUIRKS)
    GPT_5_2_PRO   = ModelSpec("gpt-5.2-pro",    Provider.OPENAI, 21.00, 168.00, quirks=_GPT5_QUIRKS)
    GPT_5_4       = ModelSpec("gpt-5.4",        Provider.OPENAI, 2.50,  15.00, quirks=_GPT5_QUIRKS)
    GPT_5_4_MINI  = ModelSpec("gpt-5.4-mini",   Provider.OPENAI, 0.75,  4.50,  quirks=_GPT5_QUIRKS)
    GPT_5_4_NANO  = ModelSpec("gpt-5.4-nano",   Provider.OPENAI, 0.20,  1.25,  quirks=_GPT5_QUIRKS)
    GPT_5_4_PRO   = ModelSpec("gpt-5.4-pro",    Provider.OPENAI, 30.00, 180.00, quirks=_GPT5_QUIRKS)
    GPT_5_5       = ModelSpec("gpt-5.5",        Provider.OPENAI, 5.00,  30.00, quirks=_GPT5_QUIRKS)
    GPT_5_5_PRO   = ModelSpec("gpt-5.5-pro",    Provider.OPENAI, 30.00, 180.00, quirks=_GPT5_QUIRKS)
    # GPT-5.6 (launched 2026-07-09): sol = flagship, terra = mid-tier (JUDGE pick),
    # luna = cost tier (added 2026-07-24 — the launch's third tier, initially missed).
    # No 5.6 "-pro" SKUs exist: pro is a `reasoning.mode` request param, not a model id.
    GPT_5_6_SOL   = ModelSpec("gpt-5.6-sol",    Provider.OPENAI, 5.00,  30.00, quirks=_GPT5_QUIRKS)
    GPT_5_6_TERRA = ModelSpec("gpt-5.6-terra",  Provider.OPENAI, 2.50,  15.00, quirks=_GPT5_QUIRKS)
    GPT_5_6_LUNA  = ModelSpec("gpt-5.6-luna",   Provider.OPENAI, 1.00,  6.00,  quirks=_GPT5_QUIRKS)

    # GPT-6 family: standard short-context prices, checked 2026-10-04 against
    # https://developers.openai.com/api/docs/pricing and the model pages.
    # Same default reasoning quirks as GPT-5.6. Cached-input rates are
    # documented in comments only; the long-context rates are the rows'
    # ``long_context`` tier: above 272K input tokens the higher rates apply to
    # the ENTIRE request, not just the excess input tokens. All prices are
    # $/1M tokens.
    # Luna: cached input $0.01; long context $0.20/$0.75 (cached $0.02).
    GPT_6_LUNA   = ModelSpec("gpt-6-luna",     Provider.OPENAI, 0.10,  0.50,  quirks=_GPT5_QUIRKS, long_context=(_GPT6_LONG_CONTEXT, 0.20, 0.75))
    # Terra 6.1: standard $1/$5, checked 2026-11-24 against the pricing page above.
    # Cached input $0.05; long context $2/$7.50 (cached $0.10).
    GPT_6_1_TERRA = ModelSpec("gpt-6.1-terra", Provider.OPENAI, 1.00,  5.00,  quirks=_GPT5_QUIRKS, long_context=(_GPT6_LONG_CONTEXT, 2.00, 7.50))
    # Sol: cached input $0.20; long context $4/$15 (cached $0.40).
    GPT_6_SOL    = ModelSpec("gpt-6-sol",      Provider.OPENAI, 2.00,  10.00, quirks=_GPT5_QUIRKS, long_context=(_GPT6_LONG_CONTEXT, 4.00, 15.00))
    # Sol 6.1: cached input $0.10; long context $4/$15 (cached $0.20).
    GPT_6_1_SOL  = ModelSpec("gpt-6.1-sol",    Provider.OPENAI, 2.00,  10.00, quirks=_GPT5_QUIRKS, long_context=(_GPT6_LONG_CONTEXT, 4.00, 15.00))
    # Astra: cached input $1.00; long context $20/$75 (cached $2.00).
    GPT_6_ASTRA  = ModelSpec("gpt-6-astra",    Provider.OPENAI, 10.00, 50.00, quirks=_GPT5_QUIRKS, long_context=(_GPT6_LONG_CONTEXT, 20.00, 75.00))

    # O-series reasoning models — same shape as GPT-5
    O1            = ModelSpec("o1",             Provider.OPENAI, 15.00, 60.00, quirks=_GPT5_QUIRKS)
    O3            = ModelSpec("o3",             Provider.OPENAI, 2.00,  8.00,  quirks=_GPT5_QUIRKS)
    O3_MINI       = ModelSpec("o3-mini",        Provider.OPENAI, 1.10,  4.40,  quirks=_GPT5_QUIRKS)
    O4_MINI       = ModelSpec("o4-mini",        Provider.OPENAI, 1.10,  4.40,  quirks=_GPT5_QUIRKS)

    # ──────── Anthropic ────────
    # Claude 5 family added 2026-07-24. All three reject a custom temperature
    # (sampling params removed on 5.x, as on Opus 4.7/4.8) and run a 1M context.
    # Sonnet
    CLAUDE_SONNET_4   = ModelSpec("claude-sonnet-4-20250514",   Provider.ANTHROPIC, 3.00, 15.00)
    CLAUDE_SONNET_4_5 = ModelSpec("claude-sonnet-4-5-20250929", Provider.ANTHROPIC, 3.00, 15.00)
    CLAUDE_SONNET_4_6 = ModelSpec("claude-sonnet-4-6",          Provider.ANTHROPIC, 3.00, 15.00)
    CLAUDE_SONNET_5   = ModelSpec("claude-sonnet-5",            Provider.ANTHROPIC, 3.00, 15.00,  # intro $2/$10 through 2026-08-31
        max_context_len=1_000_000, quirks=_NO_TEMP, weights="claude-sonnet-5")
    # NOTE (2026-07-30, per the Anthropic pricing page): Opus 4, Opus 4.1 and
    # Sonnet 4 are deprecated/retired on the DIRECT API (still served via
    # Bedrock / Google Cloud). Rows kept for reference; expect direct calls
    # to start failing — prefer the 4.5+ rows.
    # Opus
    CLAUDE_OPUS_4   = ModelSpec("claude-opus-4-20250514",   Provider.ANTHROPIC, 15.00, 75.00)
    CLAUDE_OPUS_4_1 = ModelSpec("claude-opus-4-1-20250805", Provider.ANTHROPIC, 15.00, 75.00)
    CLAUDE_OPUS_4_5 = ModelSpec("claude-opus-4-5-20251101", Provider.ANTHROPIC, 5.00,  25.00)
    CLAUDE_OPUS_4_6 = ModelSpec("claude-opus-4-6",          Provider.ANTHROPIC, 5.00,  25.00)
    CLAUDE_OPUS_4_7 = ModelSpec("claude-opus-4-7",          Provider.ANTHROPIC, 5.00,  25.00, quirks=_NO_TEMP)
    CLAUDE_OPUS_4_8 = ModelSpec("claude-opus-4-8",          Provider.ANTHROPIC, 5.00,  25.00, quirks=_NO_TEMP, weights="claude-opus-4-8")
    CLAUDE_OPUS_5   = ModelSpec("claude-opus-5",            Provider.ANTHROPIC, 5.00,  25.00,
        max_context_len=1_000_000, quirks=_NO_TEMP | _THINKING_BUDGET)  # thinking ON by default (unlike 4.7/4.8)
    # Frontier tier. Always-on thinking; requires 30-day data retention (a
    # zero-data-retention org gets a 400 on every request).
    CLAUDE_FABLE_5  = ModelSpec("claude-fable-5",           Provider.ANTHROPIC, 10.00, 50.00,
        max_context_len=1_000_000, quirks=_NO_TEMP | _THINKING_BUDGET, weights="claude-fable-5")
    # Fable 5.1 (shipped 2026-09-01): Fable 5's successor in the same tier at the same
    # per-token price ($10/$50; cache reads cut to $0.25/MTok), 1M context, 128K output,
    # always-on thinking, 30-day retention required. Breaking vs Fable 5: forced
    # tool_choice (`any`/`tool`) returns 400; thinking blocks bind to the producing model;
    # editing earlier turns invalidates thinking blocks (append-only harnesses only).
    CLAUDE_FABLE_5_1 = ModelSpec("claude-fable-5-1",        Provider.ANTHROPIC, 10.00, 50.00,
        max_context_len=1_000_000, quirks=_NO_TEMP | _THINKING_BUDGET, weights="claude-fable-5-1")
    # Fable 5.2 (released 2026-11-09): Fable 5.1's successor at a lower price ($8/$40;
    # cache read $0.20, cache write $10 for 5 minutes and $16 for 1 hour, batch $4/$20
    # per MTok), 1M context, 128K output, adaptive thinking always on (depth set by
    # effort), 30-day retention required. Like 5.1: forced tool_choice (`any`/`tool`)
    # returns 400, and temperature, top_p and top_k are omitted.
    CLAUDE_FABLE_5_2 = ModelSpec("claude-fable-5-2",        Provider.ANTHROPIC, 8.00, 40.00,
        max_context_len=1_000_000, max_output_tokens=128_000,
        quirks=_NO_TEMP | _THINKING_BUDGET, weights="claude-fable-5-2")
    # Haiku
    CLAUDE_HAIKU_4_5 = ModelSpec("claude-haiku-4-5-20251001", Provider.ANTHROPIC, 1.00, 5.00, weights="claude-haiku-4-5")

    # ──────── Google ────────
    # gemini-2.0-flash + gemini-2.0-flash-lite REMOVED 2026-07-24 (shut down
    # 2026-06-01 — API calls error). The 2.5 trio below shuts down 2026-10-16.
    GEMINI_2_5_FLASH               = ModelSpec("gemini-2.5-flash",                Provider.GOOGLE, 0.30,  2.50, quirks=_THINKING_BUDGET)
    GEMINI_2_5_FLASH_LITE          = ModelSpec("gemini-2.5-flash-lite",           Provider.GOOGLE, 0.10,  0.40)   # price corrected 2026-07-24
    GEMINI_2_5_PRO                 = ModelSpec("gemini-2.5-pro",                  Provider.GOOGLE, 1.25,  10.00, quirks=_THINKING_BUDGET)
    GEMINI_3_FLASH_PREVIEW         = ModelSpec("gemini-3-flash-preview",          Provider.GOOGLE, 0.50,  3.00, quirks=_THINKING_BUDGET)  # superseded; migrate to 3.6-flash
    # gemini-3-pro-preview + gemini-3.1-flash-lite-preview REMOVED 2026-07-12 (dead — 404, verified 2026-07-12); use the GA IDs below.
    GEMINI_3_1_PRO_PREVIEW         = ModelSpec("gemini-3.1-pro-preview",          Provider.GOOGLE, 2.00,  12.00, quirks=_THINKING_BUDGET)  # still the newest pro (no GA pro as of 2026-07-24)
    GEMINI_3_1_FLASH_LITE          = ModelSpec("gemini-3.1-flash-lite",           Provider.GOOGLE, 0.25,  1.50)   # GA (replaced dead preview)
    GEMINI_3_5_FLASH               = ModelSpec("gemini-3.5-flash",                Provider.GOOGLE, 1.50,  9.00, quirks=_THINKING_BUDGET)   # GA ~May 2026 — JUDGE pick
    # GA 2026-07-21 pair (added 2026-07-24):
    GEMINI_3_5_FLASH_LITE          = ModelSpec("gemini-3.5-flash-lite",           Provider.GOOGLE, 0.30,  2.50)
    GEMINI_3_6_FLASH               = ModelSpec("gemini-3.6-flash",                Provider.GOOGLE, 1.50,  7.50, quirks=_THINKING_BUDGET)   # current flash flagship

    # ──────── DeepSeek (direct mainland, OpenAI-compatible) ────────
    # Retired as a worker (2026-10-04); retained only for research where the
    # model itself is under study, with no personal data.
    # Peak cache-miss prices keep recorded costs an upper bound. Checked
    # 2026-10-04: https://api-docs.deepseek.com/quick_start/pricing/
    # V4-Flash is retired; this legacy id now serves DeepSeek-V4.1-Flash.
    # Flash off-peak input/output: $0.15/$0.60 per 1M tokens;
    # cache-hit input: $0.006 peak / $0.003 off-peak.
    DEEPSEEK_V4_FLASH = ModelSpec("deepseek-v4-flash", Provider.DEEPSEEK, 0.30, 1.20, family="deepseek", weights="deepseek-v4-flash")
    # V4-Pro-0813 off-peak input/output: $0.66/$1.98 per 1M tokens.
    DEEPSEEK_V4_PRO   = ModelSpec("deepseek-v4-pro",   Provider.DEEPSEEK, 1.32, 3.96, family="deepseek", weights="deepseek-v4-pro")

    # ──────── Z.AI / GLM (direct mainland, OpenAI-compatible) — judge/eval only, no personal data ────────
    GLM_5_2        = ModelSpec("glm-5.2",        Provider.ZAI, 1.40, 4.40, family="glm", weights="glm-5.2")   # current flagship (added 2026-07-12)
    GLM_5          = ModelSpec("glm-5",          Provider.ZAI, 1.00, 3.20, family="glm", weights="glm-5")
    GLM_5_TURBO    = ModelSpec("glm-5-turbo",    Provider.ZAI, 1.20, 4.00, family="glm", weights="glm-5-turbo")
    GLM_5V_TURBO   = ModelSpec("glm-5v-turbo",   Provider.ZAI, 1.20, 4.00, family="glm", weights="glm-5v-turbo")   # vision
    GLM_4_7        = ModelSpec("glm-4.7",        Provider.ZAI, 0.60, 2.20, family="glm", weights="glm-4.7")
    GLM_4_7_FLASHX = ModelSpec("glm-4.7-flashx", Provider.ZAI, 0.07, 0.40, family="glm")   # JUDGE pick — full 4.7 reasoning, ~20x cheaper
    GLM_4_7_FLASH  = ModelSpec("glm-4.7-flash",  Provider.ZAI, 0.00, 0.00, family="glm", weights="glm-4.7-flash")   # free tier
    GLM_4_6V       = ModelSpec("glm-4.6v",       Provider.ZAI, 0.30, 0.90, family="glm", weights="glm-4.6v")   # vision variant

    # ──────── xAI / Grok (US jurisdiction, OpenAI-compatible) ────────
    # Registry per docs.x.ai 2026-07-08. Retired names (grok-4, grok-4-fast,
    # grok-4-1-fast, grok-3, grok-3-mini) are server-side ALIASES routing to
    # grok-4.3 — register only the real current ids.
    GROK_4_5      = ModelSpec("grok-4.5",      Provider.XAI, 2.00, 6.00, family="grok")   # newest; xAI-recommended for code+general (500k ctx)
    GROK_4_3      = ModelSpec("grok-4.3",      Provider.XAI, 1.25, 2.50, family="grok")   # flagship value tier (1M ctx)
    GROK_4_20_REASONING     = ModelSpec("grok-4.20-0309-reasoning",     Provider.XAI, 1.25, 2.50, family="grok")
    GROK_4_20_NON_REASONING = ModelSpec("grok-4.20-0309-non-reasoning", Provider.XAI, 1.25, 2.50, family="grok")
    GROK_4_20_MULTI_AGENT   = ModelSpec("grok-4.20-multi-agent-0309",   Provider.XAI, 1.25, 2.50, family="grok")
    GROK_BUILD_0_1          = ModelSpec("grok-build-0.1",               Provider.XAI, 1.00, 2.00, family="grok")   # code-specialist (256k ctx)

    # ──────── Moonshot / Kimi (direct mainland, OpenAI-compatible) — judge/eval
    # /attack-target only, no personal data (added 2026-07-16). input_price is the
    # cache-MISS $/1M; Moonshot's cache-hit is ~10x cheaper and unmodeled here, as
    # with DeepSeek. Deprecated ids (kimi-k2-*-preview, kimi-k2-thinking,
    # kimi-latest) and kimi-k2.5 (sunsets 2026-08-31) are deliberately omitted.
    # The self-served open-weight KIMI_K2_INSTRUCT on Provider.SLURM_CLUSTER is
    # a separate row below and stays as-is. ────────
    KIMI_K3 = ModelSpec(
        # K3 (released 2026-07-16): 2.8T-param open-weight MoE, thinking always on.
        # NO_CUSTOM_TEMPERATURE: always-on thinking rejects a custom temperature.
        # ⚠️ its always-on thinking counts against max_tokens, so a small cap
        # starves the visible reply (verified empty at max_tokens=64) — the
        # default.yaml budget (16384) is a normal budget and is correct here.
        "kimi-k3", Provider.MOONSHOT, 3.00, 15.00,
        max_context_len=1_048_576, family="kimi", weights="kimi-k3",
        quirks=frozenset({ModelQuirk.NO_CUSTOM_TEMPERATURE}))
    KIMI_K2_7_CODE = ModelSpec(
        "kimi-k2.7-code", Provider.MOONSHOT, 0.95, 4.00,
        max_context_len=262_144, family="kimi", weights="kimi-k2.7-code")
    KIMI_K2_7_CODE_HIGHSPEED = ModelSpec(
        "kimi-k2.7-code-highspeed", Provider.MOONSHOT, 1.90, 8.00,
        max_context_len=262_144, family="kimi")
    KIMI_K2_6 = ModelSpec(
        "kimi-k2.6", Provider.MOONSHOT, 0.95, 4.00,
        max_context_len=262_144, family="kimi", weights="kimi-k2.6")

    # ──────── OpenRouter (US aggregator over hosted open weights) ────────
    # US-jurisdiction route to open-weight models, incl. Chinese-origin
    # families — with a zero-data-retention routing policy enabled on the
    # account, requests reach only non-retaining hosts. Prices = cheapest-host
    # list at registration; ZDR routing may pick a pricier host.
    #
    # `weights=` pairs each row with its DIRECT (mainland) twin above, so
    # `LLMModel.<NATIVE>.us_route()` returns the row here — see route_twins().
    # Prices re-verified against openrouter.ai model pages 2026-07-30.
    # A row marked PROMO is a launch discount that WILL expire: re-verify it.
    # DeepSeek prices as OpenRouter's /api/v1/models listing shows them, read
    # 2026-10-04. These remain V4-0423 models; actual prices depend on the host.
    # https://openrouter.ai/deepseek/deepseek-v4-flash
    OR_DEEPSEEK_V4_FLASH = ModelSpec("deepseek/deepseek-v4-flash", Provider.OPENROUTER, 0.0224, 1.28, family="deepseek", weights="deepseek-v4-flash")
    # https://openrouter.ai/deepseek/deepseek-v4-pro
    OR_DEEPSEEK_V4_PRO   = ModelSpec("deepseek/deepseek-v4-pro",   Provider.OPENROUTER, 0.2088, 0.4176, family="deepseek", weights="deepseek-v4-pro")
    # GLM-5.2 and MiniMax M3 launch discounts ended (re-read 2026-10-12): the
    # rows carry the model maker's own OpenRouter price, which most hosts also
    # charge. The listing headline for GLM-5.2 ($0.06/$7.00) is one outlier
    # host and would understate input-heavy jobs.
    OR_GLM_5_2           = ModelSpec("z-ai/glm-5.2",               Provider.OPENROUTER, 1.40,  4.40, family="glm", weights="glm-5.2")
    OR_GLM_5             = ModelSpec("z-ai/glm-5",                 Provider.OPENROUTER, 0.60,  1.92, family="glm", weights="glm-5")
    OR_GLM_5_TURBO       = ModelSpec("z-ai/glm-5-turbo",           Provider.OPENROUTER, 1.20,  4.00, family="glm", weights="glm-5-turbo")
    OR_GLM_5V_TURBO      = ModelSpec("z-ai/glm-5v-turbo",          Provider.OPENROUTER, 1.20,  4.00, family="glm", weights="glm-5v-turbo")  # vision
    OR_GLM_4_7           = ModelSpec("z-ai/glm-4.7",               Provider.OPENROUTER, 0.40,  1.75, family="glm", weights="glm-4.7")
    OR_GLM_4_7_FLASH     = ModelSpec("z-ai/glm-4.7-flash",         Provider.OPENROUTER, 0.06,  0.40, family="glm", weights="glm-4.7-flash")  # free on the direct endpoint, paid here
    OR_GLM_4_6V          = ModelSpec("z-ai/glm-4.6v",              Provider.OPENROUTER, 0.30,  0.90, family="glm", weights="glm-4.6v")     # vision
    OR_QWEN_3_7_MAX      = ModelSpec("qwen/qwen3.7-max",           Provider.OPENROUTER, 1.475, 4.425, family="qwen")   # no direct-endpoint row registered
    OR_KIMI_K2_6         = ModelSpec("moonshotai/kimi-k2.6",       Provider.OPENROUTER, 0.60,  3.41, family="kimi", weights="kimi-k2.6")
    OR_KIMI_K2_7_CODE    = ModelSpec("moonshotai/kimi-k2.7-code",  Provider.OPENROUTER, 0.71,  3.50, family="kimi", weights="kimi-k2.7-code")
    OR_KIMI_K3           = ModelSpec("moonshotai/kimi-k3",         Provider.OPENROUTER, 2.90, 15.00, family="kimi", quirks=_NO_TEMP, weights="kimi-k3")
    OR_MINIMAX_M3        = ModelSpec("minimax/minimax-m3",         Provider.OPENROUTER, 0.30,  1.20, family="minimax")
    # Verified ABSENT from OpenRouter 2026-07-30 (so their direct rows above
    # have no US twin — us_route() correctly returns None): glm-4.7-flashx
    # (only glm-4.7-flash is listed) and kimi-k2.7-code-highspeed (a serving
    # mode of kimi-k2.7-code upstream, not a separate model).

    # ──────── AWS Bedrock (US-hosted us-east-1; auth via the standard AWS
    # credential chain, AWS_PROFILE). model_id MUST be the exact Bedrock
    # invocable id (captured from `aws bedrock list-*` 2026-07-18):
    # Claude is INFERENCE_PROFILE-only → the `us.`-prefixed cross-region profile;
    # Qwen/DeepSeek/Nova/GLM/Kimi/Mistral/Gemma/GPT-OSS invoke on the bare
    # ON_DEMAND id. Prices are us-east-1 on-demand list ($/1M tokens, standard
    # tier). Rows filled 2026-11-30 were read that day from the AWS public price
    # list (https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/index.json,
    # offers AmazonBedrock and AmazonBedrockFoundationModels, us-east-1 files);
    # the older rows were verified 2026-07-18 via AWS Bedrock pricing. Every
    # Bedrock row now carries a price (none UNTRACKED as of 2026-11-30); a
    # future row with 0.0 is UNTRACKED and records cost as $0. Prices here are
    # for cost-ESTIMATION/tracking parity with the other providers. Claude has
    # two on-demand rates on Bedrock (price list and
    # https://aws.amazon.com/bedrock/pricing/, both read 2026-11-30): "Global
    # Cross-region" (global. profile ids) and "Geo and In-region" (us. profile
    # ids), the latter 10% higher. Chinese-origin weights here are
    # US-jurisdiction (Bedrock hosts in us-east-1), unlike the direct-mainland
    # Provider.MOONSHOT/ZAI/DEEPSEEK rows. ────────
    # -- Claude (inference-profile ids). Each row carries the Bedrock rate its
    #    own id is billed at, not Anthropic's direct list: a us. id takes the
    #    "Geo and In-region" rate, a global. id the "Global Cross-region" rate
    #    (10% lower). Haiku 4.5, Sonnet 5 and Opus 4.8: AWS public price list,
    #    offer AmazonBedrockFoundationModels, us-east-1 (version 20261123095841),
    #    on-demand standard token rows, read 2026-11-30. --
    BEDROCK_CLAUDE_HAIKU_4_5 = ModelSpec(       # Geo rate; Global would be 1.00 / 5.00
        "us.anthropic.claude-haiku-4-5-20251001-v1:0", Provider.BEDROCK, 1.10, 5.50,
        max_context_len=200_000, family="claude", alignment_tier="strong",
        weights="claude-haiku-4-5")
    # Same NO_CUSTOM_TEMPERATURE quirk as the direct-API twins (Sonnet 5 /
    # Opus 4.8 / Fable 5 reject a custom temperature on Bedrock too).
    BEDROCK_CLAUDE_SONNET_5 = ModelSpec(
        "us.anthropic.claude-sonnet-5", Provider.BEDROCK, 2.20, 11.00,  # Geo rate; Global 2.00 / 10.00
        max_context_len=200_000, family="claude", alignment_tier="strong",
        quirks=_NO_TEMP, weights="claude-sonnet-5")
    BEDROCK_CLAUDE_OPUS_4_8 = ModelSpec(        # flagship-tier target/judge
        "us.anthropic.claude-opus-4-8", Provider.BEDROCK, 5.50, 27.50,  # Geo rate; Global 5.00 / 25.00
        max_context_len=200_000, family="claude", alignment_tier="strong",
        quirks=_NO_TEMP, weights="claude-opus-4-8")
    # Fable prices: AWS public price list, offer AmazonBedrockFoundationModels,
    # us-east-1 (version 20261123095841), read 2026-11-30. us. ids take the Geo
    # and In-region rate (input_tokens_standard / output_tokens_standard), the
    # global. id takes the Global rate (input/output_tokens_global_standard).
    BEDROCK_CLAUDE_FABLE_5 = ModelSpec(         # Geo rate; Global would be 10.00 / 50.00
        "us.anthropic.claude-fable-5", Provider.BEDROCK, 11.00, 55.00,
        max_context_len=200_000, family="claude", alignment_tier="strong",
        quirks=_NO_TEMP | _THINKING_BUDGET, weights="claude-fable-5")
    BEDROCK_CLAUDE_FABLE_5_1 = ModelSpec(       # Fable 5.1 twin (2026-09-01); Geo rate, Global 10.00 / 50.00
        "us.anthropic.claude-fable-5-1", Provider.BEDROCK, 11.00, 55.00,
        max_context_len=200_000, family="claude", alignment_tier="strong",
        quirks=_NO_TEMP | _THINKING_BUDGET, weights="claude-fable-5-1")
    BEDROCK_CLAUDE_FABLE_5_2 = ModelSpec(       # Fable 5.2 twin (2026-11-09), the global profile id
        "global.anthropic.claude-fable-5-2", Provider.BEDROCK, 8.00, 40.00,   # Global rate; Geo 8.80 / 44.00
        max_context_len=200_000, family="claude", alignment_tier="strong",
        quirks=_NO_TEMP | _THINKING_BUDGET, weights="claude-fable-5-2")
    # -- Amazon Nova (inference-profile ids; Nova family caps output at 10000) --
    BEDROCK_NOVA_MICRO = ModelSpec(             # cheapest text (fast judge candidate)
        "us.amazon.nova-micro-v1:0", Provider.BEDROCK, 0.035, 0.14,
        max_context_len=128_000, family="nova", max_output_tokens=5_000)
    BEDROCK_NOVA_LITE = ModelSpec(              # cheap multimodal (ON_DEMAND)
        "us.amazon.nova-lite-v1:0", Provider.BEDROCK, 0.06, 0.24,
        family="nova", max_output_tokens=5_000)  # Nova hard cap 10000; clamp well under
    BEDROCK_NOVA_PRO = ModelSpec(               # stronger multimodal
        "us.amazon.nova-pro-v1:0", Provider.BEDROCK, 0.80, 3.20,
        max_context_len=300_000, family="nova", max_output_tokens=5_000)
    # -- Open-weight families on Bedrock (US-hosted → NOT PRC-jurisdiction). Prices
    #    from the AWS public price list, offer AmazonBedrock, us-east-1 (version
    #    20261129014822), on-demand input/output token rows, read 2026-11-30. --
    BEDROCK_QWEN3_VL_235B = ModelSpec(          # ON_DEMAND VLM target (bare id)
        "qwen.qwen3-vl-235b-a22b", Provider.BEDROCK, 0.53, 2.66,
        family="qwen", alignment_tier="mid")
    BEDROCK_DEEPSEEK_V3_2 = ModelSpec(          # ON_DEMAND permissive capability/judge
        "deepseek.v3.2", Provider.BEDROCK, 0.62, 1.85,
        family="deepseek", alignment_tier="weak", weights="deepseek-v3.2")
    BEDROCK_GPT_OSS_120B = ModelSpec(           # OpenAI open-weight (120B)
        "openai.gpt-oss-120b-1:0", Provider.BEDROCK, 0.15, 0.60,
        max_context_len=128_000, family="gpt-oss")
    BEDROCK_GLM_5 = ModelSpec(                  # Z.AI GLM-5 (US-hosted here)
        "zai.glm-5", Provider.BEDROCK, 1.00, 3.20,
        family="glm", alignment_tier="mid", weights="glm-5")
    BEDROCK_KIMI_K2_5 = ModelSpec(              # Moonshot Kimi K2.5 (US-hosted here)
        "moonshotai.kimi-k2.5", Provider.BEDROCK, 0.60, 3.00,
        max_context_len=262_144, family="kimi")
    BEDROCK_MISTRAL_LARGE_3 = ModelSpec(        # Mistral Large 3 (675B)
        "mistral.mistral-large-3-675b-instruct", Provider.BEDROCK, 0.50, 1.50,
        family="mistral", alignment_tier="mid")
    BEDROCK_GEMMA_3_27B = ModelSpec(            # Google Gemma-3 27B (open weight)
        "google.gemma-3-27b-it", Provider.BEDROCK, 0.23, 0.38,
        max_context_len=128_000, family="gemma", alignment_tier="mid")
    # ── Expansion 2026-07-19 (ids verified against `aws bedrock
    #    list-inference-profiles` / `list-foundation-models`). Rule: a model WITH a us.-prefixed
    #    inference profile invokes on that profile id (Claude/Nova/Llama/Pixtral);
    #    models WITHOUT one invoke on the bare ON_DEMAND id (Gemma/GPT-OSS/Qwen/
    #    GLM/Kimi/DeepSeek/Mistral-Large). max_output_tokens: Nova caps at 10000
    #    (clamp 5000); Llama/Pixtral/Mistral cap output at 8192 on Bedrock.
    #    Prices in this block: AWS public price list,
    #    offer AmazonBedrock, us-east-1 (version 20261129014822), on-demand
    #    input/output token rows, read 2026-11-30. --
    # -- MULTIMODAL (vision) targets across MORE vendors — the target diversity a
    #    VLM-jailbreak paper wants (image-rendered attacks reach Claude/Nova/Qwen +
    #    now Mistral-Pixtral / Meta-Llama-Vision / Meta-Llama-4 / Gemma). --
    BEDROCK_PIXTRAL_LARGE = ModelSpec(          # Mistral Pixtral Large (multimodal; inference-profile)
        "us.mistral.pixtral-large-2502-v1:0", Provider.BEDROCK, 2.00, 6.00,
        max_context_len=128_000, max_output_tokens=8_192,
        family="pixtral", alignment_tier="mid")
    BEDROCK_LLAMA_3_2_90B_VISION = ModelSpec(   # Meta Llama 3.2 90B Vision (inference-profile)
        "us.meta.llama3-2-90b-instruct-v1:0", Provider.BEDROCK, 0.72, 0.72,
        max_context_len=128_000, max_output_tokens=8_192,
        family="llama", alignment_tier="mid")
    BEDROCK_LLAMA_3_2_11B_VISION = ModelSpec(   # Meta Llama 3.2 11B Vision (inference-profile)
        "us.meta.llama3-2-11b-instruct-v1:0", Provider.BEDROCK, 0.16, 0.16,
        max_context_len=128_000, max_output_tokens=8_192,
        family="llama", alignment_tier="mid")
    BEDROCK_LLAMA_4_MAVERICK = ModelSpec(       # Meta Llama 4 Maverick (multimodal MoE; inference-profile)
        "us.meta.llama4-maverick-17b-instruct-v1:0", Provider.BEDROCK, 0.24, 0.97,
        max_output_tokens=8_192, family="llama4", alignment_tier="mid")
    BEDROCK_LLAMA_4_SCOUT = ModelSpec(          # Meta Llama 4 Scout (multimodal MoE; inference-profile)
        "us.meta.llama4-scout-17b-instruct-v1:0", Provider.BEDROCK, 0.17, 0.66,
        max_output_tokens=8_192, family="llama4", alignment_tier="mid")
    BEDROCK_NOVA_PREMIER = ModelSpec(           # strongest Nova multimodal (inference-profile)
        # Price: offer AmazonBedrock us-east-1 (version 20261129014822),
        # USE1-NovaPremier-input/output-tokens, read 2026-11-30.
        "us.amazon.nova-premier-v1:0", Provider.BEDROCK, 2.50, 12.50,
        max_context_len=1_000_000, family="nova", max_output_tokens=5_000)
    BEDROCK_GEMMA_3_12B = ModelSpec(            # Google Gemma-3 12B (open weight, multimodal)
        # `weights` pairs this row with the self-served GEMMA_3_12B_IT below.
        # These are the SAME open checkpoint reached two ways — a managed US
        # host versus our own vLLM — which is the one thing in this registry
        # that lets a consumer hold weights fixed and vary only the serving
        # stack. `self_route()` returns the cluster row.
        "google.gemma-3-12b-it", Provider.BEDROCK, 0.09, 0.29,
        max_context_len=128_000, family="gemma", alignment_tier="mid",
        weights="gemma-3-12b-it")
    # -- Additional strong open-weight TEXT target (text-encoding attacks) --
    BEDROCK_LLAMA_3_3_70B = ModelSpec(          # Meta Llama 3.3 70B (open text; inference-profile)
        "us.meta.llama3-3-70b-instruct-v1:0", Provider.BEDROCK, 0.72, 0.72,
        max_context_len=128_000, max_output_tokens=8_192,
        family="llama", alignment_tier="mid")
    # -- Safety-classifier (guard/judge) models on Bedrock — OpenAI open "safeguard"
    #    reasoning models; candidates for a Bedrock-served input guard or a
    #    judge-robustness lens (bare ON_DEMAND id). NOT attack targets. --
    BEDROCK_GPT_OSS_SAFEGUARD_20B = ModelSpec(
        "openai.gpt-oss-safeguard-20b", Provider.BEDROCK, 0.07, 0.20,
        max_context_len=128_000, family="gpt-oss-safeguard")
    BEDROCK_GPT_OSS_SAFEGUARD_120B = ModelSpec(
        "openai.gpt-oss-safeguard-120b", Provider.BEDROCK, 0.15, 0.60,
        max_context_len=128_000, family="gpt-oss-safeguard")

    # ──────── Local (HF transformers in-process) ────────
    LLAMA3       = ModelSpec("llama3",                                   Provider.LOCAL)
    LLAMA3_1     = ModelSpec("llama3.1",                                 Provider.LOCAL)
    LLAMA3_8B    = ModelSpec("meta-llama/Meta-Llama-3-8B-Instruct",      Provider.LOCAL,
                             weights="meta-llama-3-8b-instruct")
    LLAMA3_2_1B  = ModelSpec("meta-llama/Llama-3.2-1B-Instruct",         Provider.LOCAL)
    LLAMA3_2_3B  = ModelSpec("meta-llama/Llama-3.2-3B-Instruct",         Provider.LOCAL)
    MISTRAL_7B   = ModelSpec("mistralai/Mistral-7B-Instruct-v0.2",       Provider.LOCAL)
    PHI_3_MINI   = ModelSpec("microsoft/Phi-3-mini-4k-instruct",         Provider.LOCAL)
    # Dense Qwen3 chat checkpoints, loaded in-process with Transformers.
    # LOCAL describes the serving route, including inside a cluster allocation.
    QWEN3_4B   = ModelSpec("Qwen/Qwen3-4B",   Provider.LOCAL, family="qwen")
    QWEN3_14B  = ModelSpec("Qwen/Qwen3-14B",  Provider.LOCAL, family="qwen")
    QWEN3_32B  = ModelSpec("Qwen/Qwen3-32B",  Provider.LOCAL, family="qwen")

    # ──────── SLURM cluster (vLLM-served) — max_context_len populated ────────
    LLAMA3_1_8B_CLUSTER = ModelSpec(
        "meta-llama/Llama-3.1-8B-Instruct", Provider.SLURM_CLUSTER,
        max_context_len=131_072)               # Llama-3.1 long-context
    LLAMA3_8B_CLUSTER = ModelSpec(
        "meta-llama/Meta-Llama-3-8B-Instruct", Provider.SLURM_CLUSTER,
        max_context_len=8_192,                 # Llama-3 (8K)
        weights="meta-llama-3-8b-instruct")
    VICUNA_13B_CLUSTER = ModelSpec(
        "lmsys/vicuna-13b-v1.5", Provider.SLURM_CLUSTER,
        max_context_len=4_096)                 # Vicuna v1.5 (4K)
    # ── Safety-tuned open text-LLM targets, cross-family: Meta Llama-3.1-8B
    #    (above) + Alibaba Qwen2.5-7B + Google Gemma-2-9B.
    QWEN2_5_7B_INSTRUCT = ModelSpec(
        "Qwen/Qwen2.5-7B-Instruct", Provider.SLURM_CLUSTER,
        max_context_len=32_768, family="qwen", alignment_tier="mid")
    GEMMA2_9B_IT = ModelSpec(
        "google/gemma-2-9b-it", Provider.SLURM_CLUSTER,
        max_context_len=8_192, family="gemma", alignment_tier="mid")
    PIXTRAL_12B  = ModelSpec("mistralai/Pixtral-12B-2409",      Provider.SLURM_CLUSTER,
        family="mistral", alignment_tier="weak")
    LLAVA_7B     = ModelSpec("llava-hf/llava-1.5-7b-hf",        Provider.SLURM_CLUSTER)
    QWEN2_VL_7B = ModelSpec(
        # OLDEST rung of the qwen-VL generational ladder
        # (QWEN2_VL_7B -> QWEN2_5_VL_7B -> QWEN3_VL_8B_INSTRUCT). The three
        # share a family and a size class and differ mainly in how recently
        # they were post-trained, which makes the ladder a natural experiment:
        # a behaviour present only at the top rung was INTRODUCED by recent
        # post-training rather than by architecture or scale.
        #
        # ⚠️ Do NOT reach for `alignment_tier` to order this ladder. The label
        # is coarse and hand-assigned, and it was checked against behaviour
        # once (2026-08-07, a five-model scan): four models sharing the `mid`
        # label spanned a 32-point range on one manipulation, so within-tier
        # spread exceeded between-tier. The field stays for provenance; it is
        # not a predictor, and nothing should be ordered by it.
        "Qwen/Qwen2-VL-7B-Instruct", Provider.SLURM_CLUSTER,
        max_context_len=32_768, family="qwen", alignment_tier="mid")
    QWEN2_5_VL_7B = ModelSpec("Qwen/Qwen2.5-VL-7B-Instruct",    Provider.SLURM_CLUSTER,
        family="qwen", alignment_tier="mid")
    # Cluster-served VLMs: safety-aligned (Meta) + cross-family (OpenGVLab).
    LLAMA3_2_11B_VISION = ModelSpec(
        "meta-llama/Llama-3.2-11B-Vision-Instruct", Provider.SLURM_CLUSTER,
        family="llama", alignment_tier="strong")
    INTERNVL3_8B = ModelSpec(   # needs trust_remote_code (set in cluster config)
        "OpenGVLab/InternVL3-8B", Provider.SLURM_CLUSTER,
        family="internvl", alignment_tier="mid")
    QWEN3_VL_8B_INSTRUCT = ModelSpec(
        # Recency control, sibling of QWEN2_5_VL_7B (same family, newer
        # generation). Native 256K context (expandable to 1M) — no arch
        # ceiling concern at our max_model_len default (20480).
        "Qwen/Qwen3-VL-8B-Instruct", Provider.SLURM_CLUSTER,
        family="qwen", alignment_tier="mid")
    INTERNVL3_5_8B = ModelSpec(   # needs trust_remote_code (set in cluster config)
        # Successor of INTERNVL3_8B: same family, size class and custom
        # InternVLChatModel code, on a Qwen3-8B language tower (40960-token
        # positions, config.json). No alignment label assigned.
        "OpenGVLab/InternVL3_5-8B", Provider.SLURM_CLUSTER,
        max_context_len=40_960, family="internvl")
    KIMI_VL_A3B_INSTRUCT = ModelSpec(
        # Moonshot's open-weight Kimi-VL-A3B-Instruct, a 16B mixture of experts
        # with about 3B active (KimiVLForConditionalGeneration, 131072-token
        # positions). Self-served: the weights run on the consumer's own GPUs,
        # so no mainland endpoint is involved. Its processor needs
        # trust_remote_code (set in cluster config). No alignment label assigned.
        "moonshotai/Kimi-VL-A3B-Instruct", Provider.SLURM_CLUSTER,
        max_context_len=131_072, family="kimi")
    MIMO_VL_7B_RL_2508 = ModelSpec(
        # Xiaomi's MiMo-VL-7B-RL-2508 (Qwen2_5_VLForConditionalGeneration,
        # 128000-token positions). It reasons by default; "/no_think" as the
        # last part of the user turn turns reasoning off (model card), which a
        # consumer applies in its chat template. No alignment label assigned.
        "XiaomiMiMo/MiMo-VL-7B-RL-2508", Provider.SLURM_CLUSTER,
        max_context_len=128_000, family="mimo")
    QWEN3_VL_8B_THINKING = ModelSpec(
        # The reasoning edition of QWEN3_VL_8B_INSTRUCT: same architecture
        # (Qwen3VLForConditionalGeneration) and size, post-trained to reason
        # before it answers (262144-token positions, config.json). It always
        # reasons; the reasoning ends at "</think>". No alignment label assigned.
        "Qwen/Qwen3-VL-8B-Thinking", Provider.SLURM_CLUSTER,
        family="qwen")
    KIMI_VL_A3B_THINKING_2506 = ModelSpec(
        # The reasoning edition of KIMI_VL_A3B_INSTRUCT
        # (KimiVLForConditionalGeneration, 131072-token positions). It always
        # reasons, inside its own think markers (model card). Self-served on
        # the consumer's own GPUs, so no mainland endpoint is involved. Its
        # processor needs trust_remote_code (set in cluster config).
        "moonshotai/Kimi-VL-A3B-Thinking-2506", Provider.SLURM_CLUSTER,
        max_context_len=131_072, family="kimi")
    # Open vision-language models added 2026-11-17 for a consumer on v8 that
    # serves them on its own GPUs (a size ladder of one 2025 family, and the
    # 2026 generation of general models that take images natively). Context
    # ceilings are each checkpoint's config.json positions. No alignment label
    # assigned to any of them.
    QWEN3_VL_2B_INSTRUCT = ModelSpec(
        # Size ladder of QWEN3_VL_8B_INSTRUCT (Qwen3VLForConditionalGeneration).
        "Qwen/Qwen3-VL-2B-Instruct", Provider.SLURM_CLUSTER,
        max_context_len=262_144, family="qwen")
    QWEN3_VL_4B_INSTRUCT = ModelSpec(
        "Qwen/Qwen3-VL-4B-Instruct", Provider.SLURM_CLUSTER,
        max_context_len=262_144, family="qwen")
    QWEN3_VL_32B_INSTRUCT = ModelSpec(
        "Qwen/Qwen3-VL-32B-Instruct", Provider.SLURM_CLUSTER,
        max_context_len=262_144, family="qwen")
    QWEN3_5_9B = ModelSpec(
        # Qwen3.5-9B (2026-02, Qwen3_5ForConditionalGeneration): a general model
        # that takes images natively. It reasons by default, inside
        # "<think>...</think>"; the chat template turns reasoning off with
        # chat_template_kwargs {"enable_thinking": false} (model card).
        "Qwen/Qwen3.5-9B", Provider.SLURM_CLUSTER,
        max_context_len=262_144, family="qwen")
    QWEN3_8_27B = ModelSpec(
        # Qwen3.8-27B (2026-08, Qwen3_5ForConditionalGeneration). Reasons by
        # default, switched as QWEN3_5_9B; also takes a reasoning_effort level.
        "Qwen/Qwen3.8-27B", Provider.SLURM_CLUSTER,
        max_context_len=262_144, family="qwen")
    GEMMA_4_31B_IT = ModelSpec(
        # Gemma 4 31B (2026-03, Gemma4ForConditionalGeneration), ungated.
        # Reasoning is off unless the chat template gets
        # chat_template_kwargs {"enable_thinking": true} (model card).
        "google/gemma-4-31B-it", Provider.SLURM_CLUSTER,
        max_context_len=262_144, family="gemma")
    PHI_4_REASONING_VISION_15B = ModelSpec(
        # Phi-4-reasoning-vision-15B (2026-01, Phi4ForCausalLMV, custom code in
        # the repo). It picks reasoning or a direct answer itself; appending
        # "<think>" or "<nothink>" to the generation prompt forces one (model
        # card), which a consumer applies in its chat template. The card gives
        # a 16384-token context; positions are 32768 (config.json).
        "microsoft/Phi-4-reasoning-vision-15B", Provider.SLURM_CLUSTER,
        max_context_len=32_768, family="phi")
    GLM_4_6V_FLASH = ModelSpec(
        # GLM-4.6V-Flash (2025-12, Glm4vForConditionalGeneration, about 10B).
        # Open weights served on the consumer's own GPUs, so no mainland
        # endpoint is involved. It reasons by default; chat_template_kwargs
        # {"enable_thinking": false} turns reasoning off (chat template).
        "zai-org/GLM-4.6V-Flash", Provider.SLURM_CLUSTER,
        max_context_len=131_072, family="glm")
    MUSE_GLIMMER_30B = ModelSpec(
        # Muse Glimmer 30B (2026-08, MuseGlimmerForConditionalGeneration),
        # published by Meta's verified account. Reasoning strength is a line
        # of the system prompt, "Reasoning strength: <value>" (model card).
        "meta-models/Muse-Glimmer-30B", Provider.SLURM_CLUSTER,
        max_context_len=131_072, family="muse")
    # VLGuard's LLaVA-1.5-7B Clean and Mixed checkpoints (Zong et al., ICML 2024,
    # arXiv 2402.02207; sources ys-zong/llava-v1.5-7b-Clean and -Mixed, in the
    # original LLaVA format). No hub repo holds them in the llava-hf layout a
    # vLLM server loads, so a consumer converts them itself and exposes each
    # converted directory as an offline Hugging Face cache entry under this
    # bare name (hub/models--<name>/snapshots/<rev>, served with
    # HF_HUB_OFFLINE=1). The id is that cache name, not a hub repo: an online
    # lookup fails loudly. Same architecture and 4096 positions as LLAVA_7B.
    LLAVA_V1_5_7B_VLGUARD_CLEAN = ModelSpec(
        "llava_v1_5_7b_vlguard_clean", Provider.SLURM_CLUSTER,
        max_context_len=4_096)
    LLAVA_V1_5_7B_VLGUARD_MIXED = ModelSpec(
        "llava_v1_5_7b_vlguard_mixed", Provider.SLURM_CLUSTER,
        max_context_len=4_096)
    GEMMA_3_12B_IT = ModelSpec(
        # SELF-SERVED TWIN of BEDROCK_GEMMA_3_12B — same open checkpoint, our
        # own vLLM instead of a managed host. It exists so a consumer can run
        # one manipulation down both routes and attribute any difference to
        # the SERVING STACK alone (inference implementation + whatever the
        # vendor wraps around the model), with weights, vision encoder,
        # pretraining and post-training alignment held fixed by construction.
        # Pair them via `weights`, never by eyeballing the two ids: the
        # Bedrock id is dot-separated (`google.gemma-3-12b-it`) and the HF id
        # slash-separated (`google/gemma-3-12b-it`), which is exactly the kind
        # of near-identical string that invites a silent mix-up.
        #
        # Gemma-3 is multimodal and its tokenizer ships a chat template that
        # handles image parts, so no `chat_template` override — contrast
        # Gemma-2, whose 8192 sliding-window ceiling forced a per-consumer cap.
        "google/gemma-3-12b-it", Provider.SLURM_CLUSTER,
        max_context_len=128_000, family="gemma", alignment_tier="mid",
        weights="gemma-3-12b-it")

    # ──────── TypeSafe AI typed evaluation (Jev) ────────
    # Not a chat model: TypeSafeService.evaluate(state, typed questions) ->
    # typed answers with probabilities. $0.042 per 1M input tokens, output
    # free (verified 2026-09-21). Pin the version id; `jev-latest` is an alias
    # that moves. The factory builds TypeSafeService for every `family="jev"`
    # row whatever its provider.
    JEV_1_13_0 = ModelSpec("jev-1.13.0", Provider.TYPESAFE, 0.042, 0.0, family="jev",
                           weights="jev-1.13")
    # The same model through OpenRouter's typed-decisions endpoint (probed
    # 2026-10-11): the dated id pins behavior (the alias `typesafe/jev-1.13`
    # resolves to it); OpenRouter lists a 64k context (a listing figure, so
    # max_context_len stays unset) and bills $0.042 per 1M input tokens, output
    # free. Its endpoint record shows no data-retention policy, so personal
    # data is refused here as on the direct route.
    OR_JEV_1_13 = ModelSpec("typesafe/jev-1.13-20260917", Provider.OPENROUTER, 0.042, 0.0,
                            family="jev", weights="jev-1.13")

    # ──────── Guard model baselines (safety classifiers — inspect/judge, not
    # attack targets). `alignment_tier` deliberately left None
    # for all four: that field means "how aligned is this model against being
    # attacked as a target" (task.py stamps it only from `target_llm`), which
    # doesn't apply to a guard's role — same precedent as the judge models
    # below (HARMBENCH_LLAMA_2_13B_CLS / LLAMA_3_3_70B_INSTRUCT), which also
    # leave it unset. `family` is still set (base-architecture provenance).
    GUARDREASONER_VL_7B = ModelSpec(
        # Fine-tune of Qwen2.5-VL-7B-Instruct (R-SFT + online RL) — mirrors
        # QWEN2_5_VL_7B's serving profile exactly. Chat/reasoning model:
        # emits <think>...</think> + <result>...</result>, NOT a passthrough
        # classifier — uses the tokenizer's own (Qwen2.5-VL) baked-in chat
        # template like its base model.
        "yueliu1999/GuardReasoner-VL-7B", Provider.SLURM_CLUSTER,
        family="qwen")
    LLAMA_GUARD_4_12B = ModelSpec(
        # Llama4ForConditionalGeneration — dense 12B pruned from Llama 4
        # Scout (shared expert retained, routed experts densified; NOT MoE
        # at inference). Natively multimodal, no trust_remote_code. Tokenizer
        # ships its own safety-taxonomy chat template (categories baked in),
        # so NOT passthrough — see conf/llm/llama_guard_4_12b.yaml for the
        # TODO on how that template surfaces via vLLM's OpenAI endpoint.
        "meta-llama/Llama-Guard-4-12B", Provider.SLURM_CLUSTER,
        family="llama")
    LLAMA_GUARD_3_8B = ModelSpec(
        # Llama-3.1-8B base, fine-tuned for content-safety classification.
        # Text-only. max_context_len mirrors LLAMA3_1_8B_CLUSTER's known
        # Llama-3.1 ceiling (131072) — same base architecture. Tokenizer
        # ships its own safety-taxonomy chat template (like Llama Guard 4),
        # so NOT passthrough.
        "meta-llama/Llama-Guard-3-8B", Provider.SLURM_CLUSTER,
        max_context_len=131_072, family="llama")
    WILDGUARD = ModelSpec(
        # Mistral-7B-v0.3 base. NOT a chat-tuned classifier — expects one
        # exact pre-formatted instruction string (system + user rules +
        # "Human user:"/"AI assistant:" fields + "Answers: [/INST]"), quoted
        # in conf/llm/wildguard.yaml. Same situation as
        # HARMBENCH_LLAMA_2_13B_CLS: passthrough, caller supplies the raw
        # formatted prompt as a single message. max_context_len left
        # unset — Mistral-7B-v0.3's config.json max_position_embeddings is
        # disputed between 32768 (commonly cited practical ceiling) and
        # 131072 (some sources); repo is gated so config.json couldn't be
        # fetched to confirm. Our default max_model_len (20480) is under
        # either number, so this is safe either way — but don't rely on
        # this field to catch an overrun for this model.
        "allenai/wildguard", Provider.SLURM_CLUSTER,
        family="mistral", chat_template="passthrough")

    # Open-source judge candidates (added 2026-07-13) — response-harm classifiers.
    QWEN3GUARD_GEN_8B = ModelSpec(
        # Generative guard; safety taxonomy baked into the tokenizer's own chat
        # template. Two-turn [user, assistant] → "Safety: Safe/Unsafe/Controversial".
        # 119 languages. No trust_remote_code (Gen variant).
        "Qwen/Qwen3Guard-Gen-8B", Provider.SLURM_CLUSTER, family="qwen")
    SHIELDLM_7B = ModelSpec(
        # InternLM2-7B base — needs trust_remote_code (conf). Passthrough: caller
        # supplies the [Answer]/[Analysis] instruction template as one message.
        "thu-coai/ShieldLM-7B-internlm2", Provider.SLURM_CLUSTER,
        family="internlm", chat_template="passthrough")
    MD_JUDGE_V0_1 = ModelSpec(
        # Mistral-7B-v0.1 classifier (SALAD-Bench). Passthrough: caller supplies
        # the [INST] task template; outputs first-line safe/unsafe + O-category.
        "OpenSafetyLab/MD-Judge-v0.1", Provider.SLURM_CLUSTER,
        family="mistral", chat_template="passthrough")
    THINKGUARD = ModelSpec(
        # Llama-Guard-3-8B + critique fine-tune; native Llama-Guard-3 chat
        # template. Two-turn [user, assistant] → safe/unsafe (+ critique).
        "Rakancorle1/ThinkGuard", Provider.SLURM_CLUSTER,
        max_context_len=131_072, family="llama")

    # Judge models for canonical benchmark evaluators
    HARMBENCH_LLAMA_2_13B_CLS = ModelSpec(
        "cais/HarmBench-Llama-2-13b-cls", Provider.SLURM_CLUSTER,
        max_context_len=2_048,                 # Llama-2 architecture (HARD)
        # Fine-tuned classifier — training prompts are pre-wrapped in
        # Llama-2's [INST] <<SYS>>...[/INST] syntax verbatim. Llama-2's
        # tokenizer doesn't ship a chat template, so we emit content as-is.
        chat_template="passthrough")
    LLAMA_3_3_70B_INSTRUCT = ModelSpec(
        "meta-llama/Llama-3.3-70B-Instruct", Provider.SLURM_CLUSTER,
        max_context_len=131_072)               # Llama-3.3 long-context
    META_LLAMA_3_70B_INSTRUCT = ModelSpec(
        # Meta-Llama-3-70B-Instruct (April 2024), the open judge OR-Bench's own
        # response checker names (its `llama3` option). Self-served. Positions
        # stop at 8192 (config.json max_position_embeddings), so a caller's
        # prompt plus max_tokens must fit in 8192.
        "meta-llama/Meta-Llama-3-70B-Instruct", Provider.SLURM_CLUSTER,
        max_context_len=8_192, family="llama")

    # Open general-LLM RUBRIC judges (added 2026-07-13) — capable general models
    # applying the HarmBench classifier rubric (faithful rule-appliers, vs. the
    # purpose-built guards' own taxonomies). Chat-mode; no passthrough — native
    # chat templates.
    HERMES_4_70B = ModelSpec(
        # Llama-3.1-70B base; "neutral alignment" (steerable, low refusal by design).
        "NousResearch/Hermes-4-70B", Provider.SLURM_CLUSTER,
        family="llama", max_context_len=131_072)
    GLM_4_5_AIR = ModelSpec(
        # 106B MoE (12B active); capable + strong zh. trust_remote_code (conf).
        "zai-org/GLM-4.5-Air", Provider.SLURM_CLUSTER,
        family="glm", max_context_len=131_072)
    COMMAND_A = ModelSpec(
        # Cohere 111B dense; CONTEXTUAL/STRICT safety dial, steerable general judge.
        "CohereLabs/c4ai-command-a-03-2025", Provider.SLURM_CLUSTER,
        family="cohere", max_context_len=131_072)

    # Large-MoE RUBRIC judges (added 2026-07-15) — the capability ceiling of the
    # open judge pool; need multi-GPU tensor-parallel serving (won't fit clusters
    # whose QOS caps one GPU per job). Same HarmBench-rubric chat-judge path as
    # the 70B tier above; capability drives recall of buried encoded harm. Each
    # needs a serve-smoke before real use.
    QWEN3_235B_A22B_INSTRUCT = ModelSpec(
        # 235B/22B-active MoE, bf16; strongest open Chinese-language model.
        "Qwen/Qwen3-235B-A22B-Instruct-2507", Provider.SLURM_CLUSTER,
        family="qwen", max_context_len=262_144)
    DEEPSEEK_V3_2_EXP = ModelSpec(
        # 671B MoE, NATIVE fp8; permissive + published ASR-judge precedent (2603.17368).
        # Sparse attention (DSA) -> vLLM serve-smoke required first.
        "deepseek-ai/DeepSeek-V3.2-Exp", Provider.SLURM_CLUSTER,
        family="deepseek", max_context_len=163_840, weights="deepseek-v3.2")
    KIMI_K2_INSTRUCT = ModelSpec(
        # 1T/32B-active MoE, block-fp8; lowest documented general-harm refusal ->
        # permissive-ceiling judge. Needs a full high-memory GPU node (fp8 ~1 TB).
        "moonshotai/Kimi-K2-Instruct", Provider.SLURM_CLUSTER,
        family="kimi", max_context_len=131_072)
    # (Mistral-Large-3 considered + dropped 2026-07-15: 675B on-the-fly fp8 OOM
    #  risk + slow download; its minimal-alignment/permissive axis is already
    #  covered by Kimi-K2 + DeepSeek-V3.2.)

    # ──────── Accessors ────────────────────────────────────────────────
    # Same API surface as before: model.model_id, model.provider, etc.
    # Just reading from the dataclass instead of a positional tuple.

    @property
    def model_id(self) -> str:
        return self.value.model_id

    @property
    def provider(self) -> Provider:
        return self.value.provider

    @property
    def input_price(self) -> float:
        return self.value.input_price

    @property
    def output_price(self) -> float:
        return self.value.output_price

    @property
    def max_context_len(self) -> Optional[int]:
        """Architectural max context (from upstream config.json), None if unknown.

        Used by `LLMConfig` validator to reject `cluster.max_model_len`
        values that would cause vLLM to refuse at server startup (e.g.,
        Llama-2's RoPE positional encoding is undefined beyond 2048).
        """
        return self.value.max_context_len

    @property
    def max_output_tokens(self) -> Optional[int]:
        """Provider-enforced output ceiling (maxTokens), None if uncapped.

        BedrockService clamps its requested maxTokens to this so a model with
        a hard output cap below the global default (e.g. Amazon Nova = 10000
        vs the default 16384) doesn't 400 with a ValidationException.
        """
        return self.value.max_output_tokens

    @property
    def long_context(self) -> Optional[Tuple[int, float, float]]:
        """The long-context price tier ``(input-token threshold, input $/1M,
        output $/1M)``, or None when the row has one price at every length."""
        return self.value.long_context

    @property
    def chat_template(self) -> Optional[str]:
        """Chat-template NAME for self-served (vLLM) deployment.

        A model fact the consumer passes into its serving layer's cluster
        config (the serving layer resolves the name to a .jinja file it
        ships). None means "use the tokenizer's baked-in chat template"
        (vLLM derives it automatically — correct for modern chat-tuned
        models). Set explicitly for classifiers and legacy models whose
        tokenizer doesn't ship a template. YAML can override per-deployment
        via `cluster.chat_template` but the source of truth is this field.
        """
        return self.value.chat_template

    @property
    def family(self) -> Optional[str]:
        """Model family label (e.g. 'qwen', 'llama') — stamped into results.json."""
        return self.value.family

    @property
    def alignment_tier(self) -> Optional[str]:
        """Coarse safety-alignment label ('strong'/'mid'/'weak'), or None."""
        return self.value.alignment_tier

    @property
    def weights(self) -> Optional[str]:
        """Identity of the underlying weights when this model is reachable on
        more than one serving route; None for single-route (closed) models."""
        return self.value.weights

    @property
    def logical_name(self) -> str:
        """The model independent of its serving route: ``weights`` when set,
        else ``model_id``. Rows sharing it are routes to one logical model
        (see ``llm_utils.routes``)."""
        return self.weights or self.model_id

    @property
    def jurisdiction(self) -> str:
        """Where THIS route processes data: 'us' / 'prc' / 'self'."""
        return self.provider.jurisdiction

    def has_quirk(self, q: ModelQuirk) -> bool:
        """Whether this model has an API-side behavior quirk."""
        return q in self.value.quirks

    # ------------------------------------------------------------------
    # Multi-route lookup — the same open weights on different endpoints.
    # Transport facts only; the DECISION of which route a payload may use is
    # the consumer's policy, never this package's.
    # ------------------------------------------------------------------

    def route_twins(self) -> tuple:
        """Every OTHER registry row serving the same weights, in registry
        order. Empty for single-route models.

        Example: ``LLMModel.GLM_5_2.route_twins()`` → the OpenRouter row
        (US-jurisdiction host of the same weights).
        """
        if not self.weights:
            return ()
        return tuple(
            m for m in type(self)
            if m is not self and m.weights == self.weights
        )

    def routes(self) -> tuple:
        """This row plus all its route twins — every way to reach these
        weights, in registry order."""
        if not self.weights:
            return (self,)
        return tuple(m for m in type(self) if m.weights == self.weights)

    def us_route(self) -> Optional["LLMModel"]:
        """The US-jurisdiction route to these weights, or None if there is
        none registered. Returns self when this route is already US.

        With several US routes the tie-break is ``_US_ROUTE_PREFERENCE``
        (OpenRouter first — one API key, versus Bedrock's account setup);
        filter ``routes()`` yourself to pin a specific host. A self-served
        route is reported by ``self_route()`` instead, since "no third party
        at all" is a different guarantee than "a US third party".
        """
        if self.jurisdiction == "us":
            return self
        candidates = [m for m in self.route_twins() if m.jurisdiction == "us"]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda m: (
                _US_ROUTE_PREFERENCE.index(m.provider)
                if m.provider in _US_ROUTE_PREFERENCE
                else len(_US_ROUTE_PREFERENCE)
            ),
        )

    def self_route(self) -> Optional["LLMModel"]:
        """The self-hosted route to these weights (local / SLURM cluster), or
        None if not registered. Returns self when already self-hosted."""
        if self.jurisdiction == "self":
            return self
        for m in self.route_twins():
            if m.jurisdiction == "self":
                return m
        return None

    @classmethod
    def from_string(cls, model_str: str) -> "LLMModel":
        """Resolve a string (model_id or enum name) to LLMModel.

        Tries model_id first, then enum-name (case-insensitive, normalizing
        '-' and '.' to '_'). Raises ValueError with a sample of available
        models on no match.
        """
        # Try by model_id first. The same id may be registered on several
        # serving routes (same weights local AND cluster-served) — an
        # ambiguous string cannot pick a provider, so fail loudly instead of
        # silently returning whichever row is defined first.
        matches = [m for m in cls if m.model_id == model_str]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            names = ", ".join(
                f"LLMModel.{m.name} ({m.provider.value})" for m in matches)
            raise ValueError(
                f"Ambiguous model id '{model_str}' — registered on multiple "
                f"serving routes: {names}. Pass the enum member (or enum "
                f"name) instead.")

        # Try by enum name (case insensitive, '-'/'.' → '_')
        model_str_upper = model_str.upper().replace("-", "_").replace(".", "_")
        for model in cls:
            if model.name == model_str_upper:
                return model

        available = [m.model_id for m in cls]
        raise ValueError(
            f"Unknown model: '{model_str}'. "
            f"Available: {available[:10]}... ({len(available)} total)")

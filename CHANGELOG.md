# Changelog

All notable changes to the public seam are recorded here. Versioning follows
semver: MAJOR = breaking seam change · MINOR = new capability · PATCH = fix.

## [Unreleased]

**Added (MINOR):**

- `LocalLMService.batch_chat_with_logprobs` returns per-token log probabilities
  and sorted top-k alternatives from HuggingFace generation scores, with the
  existing batch, sampling and chat-template options. Padding after EOS is
  excluded from the payload and token usage.

## v11.0.1 — 2026-11-30 (PATCH: empty-output reads tolerate a missing finish_reason)

**Fixed:**

- The OpenAI and SLURM-served vLLM routes read a response's `finish_reason`
  only if it has one, as they did before v11.0.0; a response without it no
  longer fails as a vLLM API error.
- The v11.0.0 entry for `BEDROCK_CLAUDE_FABLE_5_2` said its price was
  untracked; it has carried a price since v11.0.0's Bedrock price fill.

## v11.0.0 — 2026-11-30 (MAJOR: one empty-output value on every provider)

**Changed (BREAKING, so the next release that carries it is MAJOR):**

- **One empty-output value on every provider.** A call that succeeds but
  produces no visible text (a content filter or safety block, an output
  budget spent before any visible text, a model that answered nothing) now
  returns `""` on every route, as an `EmptyOutput`. Before, each route had its
  own text: `""` on Claude and local models, `"[Empty response]"` on Google,
  and `"[LLM response filtered out due to: X]"` on OpenAI, the
  OpenAI-compatible routes (DeepSeek, Z.AI, xAI, Moonshot, OpenRouter),
  Bedrock and SLURM-served vLLM. Whitespace-only text now counts as empty on
  every route too (OpenAI, Bedrock and vLLM already did this; Claude, Google
  and local now do).
- **Reading the reason.** `llm_utils.empty_output_reason(response)` returns
  the provider's own reason as a plain string, or None when the response is
  not empty: Claude `stop_reason` (`"refusal"`, `"max_tokens"`, ...); Google
  the first candidate's `finish_reason` name (`"SAFETY"`, `"RECITATION"`,
  `"MAX_TOKENS"`, ...), or the prompt's `block_reason` name
  (`"PROHIBITED_CONTENT"`, ...) when the prompt itself was blocked; OpenAI,
  the compatible routes and vLLM `finish_reason` (`"content_filter"`,
  `"length"`, ...); Bedrock `stopReason` (`"guardrail_intervened"`, ...).
  The value is `"unknown"` when the provider gave none, and always on local
  models. `llm_utils.is_empty_output(response)` tells an empty output apart
  from text, and `response.reason` holds the same value. An empty output is
  not a mechanism error (`is_mechanism_error` stays False): the call worked.
  Whether it is a refusal is for the consumer to decide from the reason.
  `EmptyOutput` is a `str`, so it compares, hashes, strips and
  JSON-serializes as `""`, and pickles with its reason. String operations
  return a plain `str`, so read the reason from the returned value before
  transforming it.
- **The old texts stay available.** Setting
  `empty_output: {legacy_placeholders: true}` in a project's `llm_utils.yaml`
  (or `llm_utils.config.configure(empty_output={"legacy_placeholders": True})`)
  brings back each route's earlier text and its earlier emptiness test
  exactly. The reason is attached in that mode too. A consumer whose judge
  treats only `""` as empty, and sends the old texts to the model, counts
  Google and OpenAI-family empty outputs differently after this change. To
  reproduce earlier runs, set the switch before moving to this release.

**Added:**

- `EmptyOutput`, `is_empty_output`, `empty_output_reason` on the public seam,
  and the config key `empty_output.legacy_placeholders` (default `false`).

- **`CLAUDE_FABLE_5_2`**: `claude-fable-5-2` on `ANTHROPIC`, released 2026-11-09 as
  Fable 5.1's successor. $8/$40 per MTok (cache read $0.20, cache write $10 for
  5 minutes and $16 for 1 hour, batch $4/$20), 1M context, 128K output
  (`max_output_tokens=128_000`), adaptive thinking always on, 30-day retention
  required. Same quirks as 5.1: no custom temperature, thinking shares the output
  budget; forced `tool_choice` (`any`/`tool`) returns 400. `weights="claude-fable-5-2"`.
  Facts read from Anthropic's pricing and model pages on 2026-11-30.
- **`BEDROCK_CLAUDE_FABLE_5_2`**: `global.anthropic.claude-fable-5-2`, the Bedrock twin,
  with the id Anthropic's model page lists (a global profile, where the earlier
  Fable twins use `us.` profiles). Priced with the other Bedrock rows (below).

**Fixed:**

- **PATCH: Bedrock price corrections** (USD per million input/output tokens):
  `BEDROCK_NOVA_PREMIER` is $2.50/$12.50; the `us.` profiles
  `BEDROCK_CLAUDE_SONNET_5`, `BEDROCK_CLAUDE_HAIKU_4_5`, and
  `BEDROCK_CLAUDE_OPUS_4_8` use Geo and In-region rates of $2.20/$11.00,
  $1.10/$5.50, and $5.50/$27.50, respectively. Prices were read from the AWS
  public price list for us-east-1 on 2026-11-30, offers `AmazonBedrock`
  version `20261129014822` and `AmazonBedrockFoundationModels` version
  `20261123095841`. The Claude block comment now describes prices by profile
  route instead of claiming parity with Anthropic's direct list prices.

- **Bedrock prices for the 19 rows that were UNTRACKED** (USD per million
  input/output tokens, us-east-1 on-demand): `BEDROCK_CLAUDE_FABLE_5` and
  `BEDROCK_CLAUDE_FABLE_5_1` $11.00/$55.00 (Geo and In-region rate),
  `BEDROCK_CLAUDE_FABLE_5_2` $8.00/$40.00 (Global rate), and the open-weight
  rows (Qwen, DeepSeek, gpt-oss, GLM, Kimi, Mistral, Pixtral, Gemma, Llama)
  at their list rates. Same AWS public price list and offer versions as the
  corrections above, read 2026-11-30. No Bedrock row is UNTRACKED now.

## v10.3.0 — 2026-11-25 (MINOR: grouped and time-ordered judge splits)

**Added:**

- Judge backend evaluation accepts `split_strategy="grouped"` with a
  configurable `group_key` row field, or `split_strategy="time_ordered"`
  with a configurable `time_key`. Group splits keep groups intact; the
  chronological mode scores one later holdout and keeps equal timestamps
  together. Split metadata is checked before backend calls. Random
  stratified splitting remains the default with the same seeded indices.
- Judge scores include `recall_per_class` in probability-column order,
  with zero for labels absent from the test set. Evaluation reports expose
  mean per-class recall by label in JSON and Markdown.

**Fixed:**

- `SlurmClusterService` derives each request's read timeout from its final
  output budget: by default, 300 seconds for queue/prefill plus 0.1 seconds
  per token (3,576.8 seconds for 32,768 tokens). Both allowances and the
  existing 4,096-token route default live in the `slurm_cluster` config
  section. Missing/None request budgets use the service's configured maximum,
  then the route default. Connect stays at 60 seconds, write/pool at 600.
  Explicit `api_params["timeout"]` values still win, including None, with
  batch-call values taking precedence over service values. Request timing
  logs expose elapsed time and output tokens for tuning the allowances.

## v10.2.0 — 2026-11-24 (MINOR: forward-ported rows and reasoning levels, additive)

- Forward-port from v8.9.0 on the 8.x maintenance line. **Two rows** on `SLURM_CLUSTER`: `LLAVA_V1_5_7B_VLGUARD_CLEAN` and
  `LLAVA_V1_5_7B_VLGUARD_MIXED`, VLGuard's LLaVA-1.5-7B checkpoints as a consumer converts them to the llava-hf layout and
  serves them from an offline Hugging Face cache entry of the same bare name. Registry-only, additive.
- Forward-port from v8.8.0 on the 8.x maintenance line. **Nine open vision-language rows** on `SLURM_CLUSTER`: `QWEN3_VL_2B_INSTRUCT`, `QWEN3_VL_4B_INSTRUCT`, `QWEN3_VL_32B_INSTRUCT`,
  `QWEN3_5_9B`, `QWEN3_8_27B`, `GEMMA_4_31B_IT`, `PHI_4_REASONING_VISION_15B`,
  `GLM_4_6V_FLASH` and `MUSE_GLIMMER_30B`
  (`max_context_len` from each checkpoint's config.json positions; families `qwen`,
  `gemma`, `phi`, `glm`, `muse`), for a consumer on v8 that serves them on its own
  GPUs. Each row's comment records how the checkpoint's reasoning is switched.
  Registry-only: no service, request or existing row changes.

**Added** (forward-ported from v8.7.0 on the 8.x maintenance line):

- **`META_LLAMA_3_70B_INSTRUCT`** on `SLURM_CLUSTER`
  (`meta-llama/Meta-Llama-3-70B-Instruct`, `max_context_len` 8192 from its
  config.json, family `llama`): the open judge OR-Bench's own response checker
  names. Registry-only.

**Added** (forward-ported from v8.6.0 on the 8.x maintenance line):

- **`GoogleService` takes `api_params`**, merged verbatim into every
  generation config, realtime and native batch; a Gemini reasoning level is
  `api_params={"thinking_config": {"thinking_budget": N}}` (0 off, -1
  dynamic), and a set budget is reserved on top of the caller's `max_tokens`.
- **Claude extended thinking through `api_params`** (or a call's `extra`):
  `{"thinking": {"type": "enabled", "budget_tokens": N}}` adds the budget on
  top of `max_tokens` and sends no temperature, as Anthropic requires.
- **Registry rows** `QWEN3_VL_8B_THINKING` and `KIMI_VL_A3B_THINKING_2506` on
  `SLURM_CLUSTER`.

With `api_params` unset every Google and Claude request is built as before.

**Added:**

- **`GPT_6_1_TERRA`**: `gpt-6.1-terra` on `OPENAI`, $1/$5 per MTok, with the
  existing GPT reasoning quirks. Registry-only, additive. (This entry was
  written at v11.0.0; the v10.2.0 tag shipped without a changelog entry.)

## v10.1.0 — 2026-11-11 (MINOR: ordered message parts, additive)

MINOR: new capability, additive. The same change as v8.5.0 on the 8.x maintenance line, forward-ported.

**Added:**

- **`OrderedParts`** (exported from the seam): a user message given as an
  ordered sequence of parts, each a `str` (text) or one image (a `PIL.Image`
  or a `pathlib.Path`), placed in the message slot of a conversation in place
  of the `(text, image_or_None)` tuple:
  `batch_chat([(conv_id, [OrderedParts([image, "question"])])], ...)`. Every
  service renders the parts in exactly the order given: SLURM / vLLM, OpenAI
  and the OpenAI-compatible services (content blocks), Claude (content
  blocks), Google (the flat parts list) and Bedrock (`converse` content
  blocks). The local text-only service keeps the text parts in order (joined
  by a newline) and drops the images, as it drops a tuple's. The native-batch
  cost estimate reads an ordered message as its text and images.
  `OrderedParts` is a type of its own and not iterable, so code that only
  knows the tuple form fails loudly on it; a plain list in the message slot is
  read as a tuple, as before.

**Unchanged:** the `(text, image_or_None)` tuple keeps each provider's
rendering byte for byte (text before images on SLURM, OpenAI, the
OpenAI-compatible services and Bedrock; images before text on Claude and
Google), as do conversation ids and every return shape.

## v10.0.1 — 2026-11-11 (PATCH: OpenAI services build on openai 3.x)

### Fixed

- **`OpenAIService` and every OpenAI-compatible service build again in an
  environment without `httpx`.** Since v9.3.0 the no-keep-alive client imported
  `httpx` by name, but openai 3.x builds its client on `httpx2` and no longer
  installs `httpx`, so a fresh install failed at construction with
  `ModuleNotFoundError: No module named 'httpx'`. The limits now come from the
  SDK's own default type, which works on openai 2.x and 3.x alike. Environments
  that already had `httpx` were not affected.

## v10.0.0 — 2026-11-11 (MAJOR: usage callback, mainland endpoints opt-in, broker removed)

### Removed (breaking)

- **`llm_utils.call_ledger`**, the optional import of an outside call ledger,
  and its `call_ledger:` config block (`attribution_ttl_s`). Usage now goes to
  a callback the caller registers (Added, below), so this package imports no
  consumer.
- **The credential-broker transport:** `llm_utils.broker`, the
  `LLM_UTILS_BROKER_URL` switch, `BrokerError`, `BrokerModeUnsupportedError`
  and route availability's broker-mode answers. The broker service it talked
  to was retired on 2026-09-26. Direct mode (keys from environment variables)
  is unchanged.

### Changed (breaking)

- **Mainland-China endpoints are opt-in per process.** Every paid entry point
  refuses a route whose `jurisdiction` is `"prc"` (the direct DeepSeek, Z.AI
  and Moonshot endpoints) with `PRCEndpointNotAllowed` before it sends
  anything, unless the process sets `LLM_UTILS_ALLOW_PRC_ENDPOINTS=1`. Setting
  it declares that the process sends only public or synthetic data. Building a
  service and balance lookups stay allowed. US routes to the same weights
  (`LLMModel.us_route`, e.g. OpenRouter) are not affected.

### Added

- **`set_usage_callback(fn)`** and `llm_utils.usage_callback`: one function per
  process receives a fresh dict for each completed or failed call (launch point
  and its source, caller file, model, purpose, tokens, cost, `is_test`, status,
  error class). `set_usage_callback(None)` removes it. With no callback
  registered nothing is built. A callback that raises is swallowed with one
  warning per process.
- **`PRCEndpointNotAllowed`**, `PRC_ENDPOINTS_ALLOW_ENV`, `is_prc_route()`,
  `prc_endpoints_allowed()`.
- **`INTERNVL3_5_8B`, `KIMI_VL_A3B_INSTRUCT`, `MIMO_VL_7B_RL_2508`** on
  `SLURM_CLUSTER`: registry-only, additive. The same change as v8.4.0 on the
  8.x maintenance line, forward-ported so the main line does not lose the rows.

### Migration

- A process that imported `llm_utils.call_ledger` registers its own recorder
  with `set_usage_callback(...)`.
- A launcher that calls DeepSeek, Z.AI or Moonshot directly with only public
  or synthetic data sets `LLM_UTILS_ALLOW_PRC_ENDPOINTS=1`. A call that carries
  anything about a person moves to the model's US route.
- A process that set `LLM_UTILS_BROKER_URL` unsets it and passes provider keys
  as plain environment variables.

## v9.3.0 — 2026-10-12 (MINOR: split-question judgments, Jev through OpenRouter)

### Added

- **Jev through OpenRouter (t23):** `LLMModel.OR_JEV_1_13` (the dated id
  `typesafe/jev-1.13-20260917`, $0.042 per million input tokens, output free)
  is a second route of `TypeSafeService`, at OpenRouter's
  `/api/alpha/decisions` with `OPENROUTER_API_KEY`. The row's provider picks
  the route. `JEV_1_13_0` now carries `weights="jev-1.13"`, so the two rows are
  route twins. Every `family="jev"` row is built as a `TypeSafeService`
  whatever its provider (`LLMServiceFactory.service_class_for`), and route
  availability does not report it usable in broker mode. On this route a
  question without instructions raises `ValueError` before sending, an HTTP
  400 raises `ValueError`, and the billed `usage.cost` is recorded as is.
  Personal data is refused as on the direct route.
- **Split-question judgments (`llm_utils.judge`, t23):** question sets in
  YAML (every question has instructions, every choice question offers
  `unknown`), backends for Jev and for any text model, one feature mapping, a
  logistic-regression combiner with per-label thresholds fitted out of fold
  and a pure-Python `decide` (`act` / `drop` / `escalate`), and
  `eval_backends`, which answers labeled rows with a resumable cache and
  compares backends on the same splits. New `judge` config block and
  `llm_utils[judge]` extra (scikit-learn), needed for fitting and the eval
  only.

### Fixed

- **Second call on a new event loop (t22):** `OpenAIService` and its
  OpenAI-compatible subclasses kept idle connections in the SDK's pool, but
  each call runs in its own event loop, so a service's next call reused a
  connection from the previous, closed loop. The read then failed (`Event loop
  is closed`, raised as `APIConnectionError`); with the SDK's default retries
  the call still succeeded by resending a request the provider had already
  received, a likely paid duplicate. The direct route now keeps no idle
  connections, as the broker route already did; timeouts, redirects and the
  connection ceiling stay the SDK's defaults.

- **Expired OpenRouter launch prices (t3):** `OR_GLM_5_2` moves from the
  launch discount $0.36/$0.75 to $1.40/$4.40 and `OR_MINIMAX_M3` from
  $0.24/$0.96 to $0.30/$1.20 per million tokens (the model makers' own
  OpenRouter prices, which most hosts also charge; read 2026-10-12). Costs
  recorded for these rows since the discounts ended were understated.

## v9.2.0 — 2026-10-07 (MINOR: call-ledger attribution during an outage)

### Fixed

- **Call-ledger attribution during an oikos-map outage (t21):** when
  agent_manager's `census.resolve` refuses the lookup (`OikosUnavailable`, an
  `AgentManagerError`, since agent_manager 1.27.0), the call row is still
  written but its `error_class` carries `attribution_unavailable:<error class>`
  (after the call's own class on a failed call), instead of reading as a lookup
  that found no repo. Only successful resolutions are reused, each for
  `call_ledger.attribution_ttl_s` seconds (new config key, default 600), so a
  refusal is never kept and a newly published map reaches long-running
  processes. One lookup now serves both the launch point and the repo.
  `census_id.cache_clear` / `repo_of.cache_clear` still work; `clear_cache()`
  is the new name.

## v9.1.0 — 2026-10-04 (MINOR: new models)

**Added:** the GPT-6 family on the OpenAI provider: `GPT_6_LUNA` (`gpt-6-luna`,
$0.10/$0.50), `GPT_6_SOL` (`gpt-6-sol`, $2/$10), `GPT_6_1_SOL` (`gpt-6.1-sol`,
$2/$10), `GPT_6_ASTRA` (`gpt-6-astra`, $10/$50), all per million tokens with the
GPT-5 reasoning quirks; cached-input and long-context rates (above 272K input
tokens the whole request bills higher) are documented in comments only.
GPT-6 Luna is the estate's model for small tasks that would otherwise pay per
call (global law cost-discipline, owner order 2026-10-04).

**Changed (prices):** `DEEPSEEK_V4_FLASH` $0.30/$1.20 (DeepSeek retired V4-Flash;
the id is served by V4.1-Flash; peak price, off-peak $0.15/$0.60),
`DEEPSEEK_V4_PRO` $1.32/$3.96 (peak; off-peak $0.66/$1.98),
`OR_DEEPSEEK_V4_FLASH` $0.0224/$1.28 and `OR_DEEPSEEK_V4_PRO` $0.2088/$0.4176
(OpenRouter's models listing, 2026-10-04). Recorded DeepSeek costs before this
release were understated. DeepSeek is retired as a worker and kept for research
where the model is under study.

## v9.0.0 — 2026-09-27 (MAJOR: breaking default)

**Changed (breaking):** paid API calls are capped per process. Every paid entry
point (`batch_chat`, `chat`, `achat`, `chat_structured`,
`batch_chat_with_logprobs`, `submit_batch_chat`) is admitted before sending
against `spend_cap.max_usd_per_run`, default **$5.00**: recorded spend plus
in-flight estimates plus unharvested batch estimates plus this call's estimate
(messages and system prompt as input; per request `expected_output_tokens`,
else the smaller of the output budget and `spend_cap.assumed_output_tokens`,
default 1024; thinking models count their full output budget, headroom
included).
Past it the call raises `SpendCapExceededError` (subclass of
`AccountFatalError`) and nothing is sent. Self-served routes (local, SLURM)
are never capped or counted.

**Migration:** a process meant to spend more than $5 of API calls sets
`LLM_UTILS_MAX_USD_PER_RUN=<dollars>` (or `none`) in its launcher, or
`spend_cap: {max_usd_per_run: <dollars>}` in the project's `llm_utils.yaml`.
Reasoning-model callers with a large `max_tokens` pass
`expected_output_tokens` so the pre-call estimate is realistic. Test suites
that record fake costs call `reset_run_spend()` between tests or set the env
var to `none`.

**Added:**

- `llm_utils.spend` and seam exports `SpendCapExceededError`, `SpendStatus`,
  `spend_status()`, `max_usd_per_run()`, `reset_run_spend()`;
  `spend.settle_batch(batch_id)` drops a submitted batch's held estimate when
  it is harvested by another process or abandoned.
- `expected_output_tokens` (service constructor kwarg or per-call kwarg): the
  per-request output size used by cost ESTIMATES (native-batch auto-routing
  and the spend cap); never sent to the provider. Unset = `max_tokens`, so
  existing routing does not move.
- `llm_utils.testing` (explicit import, not a pytest plugin): `FakeService`,
  `FakeCall`, `use_fake_service(...)` (patches `LLMServiceFactory.create`),
  `check_exception_contract(expected=None)` (pass your own
  `{"Name": "Base"}` copy of the parts you rely on) and `EXCEPTION_CONTRACT`.
- `[tool.pytest.ini_options]`: `testpaths`, markers `live`/`slow`/`eval`/
  `quarantine`, excluded by default.
- **TypeSafe Jev typed evaluation:** `Provider.TYPESAFE` (jurisdiction `us`),
  `LLMModel.JEV_1_13_0` ($0.042 per 1M input tokens, output free),
  `TypeSafeService.evaluate(state, questions, *, personal_data=False)` /
  `aevaluate`, question builders `noul_question` / `choice_question` /
  `score_question`, answer types `Evaluation` / `NoulAnswer` /
  `ChoiceAnswer` / `ScoreAnswer`, and `RetentionPolicyError` (personal data
  refused unless the service was built with `zero_retention=True`). Raw
  HTTP, no SDK dependency; env `TYPESAFE_API_KEY`; usage and cost recorded
  like every other service; the spend cap applies. `route_status` probes it
  at `GET /v1/models`, and reports broker mode as unusable for it.

## v8.3.0 — 2026-09-27 (MINOR: new capability, additive)

**Added:**

- **Route availability** (`llm_utils.routes`, exported from the seam):
  `routes_for(logical)` returns the route names (provider values) registered
  for a logical model; `route_models`, `logical_models`, `route_status`,
  `route_statuses`, `usable_routes` and `RegistryRouteResolver` answer which
  routes this process can use. The default check reads configuration only
  (key variable, Claude API opt-in, broker mode, installed extras, a registered
  SLURM endpoint manager); `probe=True` sends one unbilled request per API
  route (a model listing; OpenRouter's per-key endpoint; an AWS identity call
  for Bedrock). HTTP 401/403 (400 on Google), 402 and a quota 429 read as
  unusable. The Bedrock configuration check never resolves the credential
  chain (no instance-metadata call, no credential_process). An unknown
  logical model raises `ValueError`, never an empty set; `route_status` given
  a logical name that covers several routes raises `ValueError` too.
- `LLMModel.logical_name`: `weights` when set, else `model_id`.
- `llm_utils.config`: packaged `defaults.yaml` plus a per-project override
  (`LLM_UTILS_CONFIG` or an upward-found `llm_utils.yaml`) and
  `configure(...)`; unknown keys and wrong value types raise. First knob:
  `routes.probe_timeout_s`.
  New core dependency: `pyyaml`.

**Changed:**

- `LLAMA3_8B` (local) and `LLAMA3_8B_CLUSTER` now share
  `weights="meta-llama-3-8b-instruct"`, so each lists the other in
  `route_twins()`.
- `contract.yaml` declares the full `__all__` (the Claude API opt-in names and
  the broker exceptions were missing) and lists the three v6.0.0 removals
  (`ClusterModelServerManager`, `cluster_server_manager`,
  `MAX_SLURM_TIME_LIMIT`) with where each went, for consumers still on v5.x.

## v8.2.0 — 2026-09-25 (MINOR: new capability, backward compatible)

**Added:** an optional loopback credential-broker mode (`llm_utils.broker`, no extra dependency). When `LLM_UTILS_BROKER_URL` is set to `http://127.0.0.1:<port>`, every provider (OpenAI and the OpenAI-compatible providers, Anthropic, Google, Bedrock through a narrow Converse facade) obtains a short-lived surrogate and a fixed route base URL from the broker and never reads a provider key; SDK retries, environment proxies and redirects are off; batch/file APIs and account-status or management-key lookups raise `BrokerModeUnsupportedError`. Unset: behavior is unchanged. The Claude API opt-in (`LLM_UTILS_ALLOW_CLAUDE_API`) applies in both modes.

## v8.1.0 — 2026-09-24 (MINOR: narrower refusal, backward compatible)

**Changed:** the opt-in covers only the Anthropic API itself (provider ANTHROPIC, `ClaudeService`).
Claude served by Bedrock or by an OpenAI-compatible router is no longer refused: those routes bill
their own accounts. `BedrockService` construction no longer checks `LLM_UTILS_ALLOW_CLAUDE_API`.
`is_claude_model()` stays as a helper; the policy no longer uses it.

## v8.0.0 — 2026-09-24 (MAJOR: breaking default)

**Changed (breaking):** paid Claude API calls are opt-in per process. Building a service for a
Claude-family model on any paid API route (Anthropic direct, Bedrock, an OpenAI-compatible router
serving Claude) raises `ClaudeAPINotAllowed` unless the process sets `LLM_UTILS_ALLOW_CLAUDE_API=1`.
The check runs in `LLMServiceFactory.create` and in `ClaudeService` / `BedrockService` construction,
before any request. Only the exact value `1` opts in.

**Migration:** export `LLM_UTILS_ALLOW_CLAUDE_API=1` in the launchers of the processes that are
meant to spend on the Claude API; leave it unset everywhere else. Test suites that build Claude
services set it in a fixture.

**Added:** `ClaudeAPINotAllowed`, `claude_api_allowed()`, `is_claude_model()`, `CLAUDE_API_ALLOW_ENV`.

## v7.3.0 — 2026-09-24 (MINOR: new capability, additive)

**Added:**

- **Failed calls are recorded.** A call whose final outcome is a failure (an
  exception, a returned mechanism error, the `call_timeout` deadline, retries
  exhausted, an account-fatal or model-404 abort, an errored or missing native
  batch item, a failed batch submit) now records ONE row through a new choke
  point beside `_record_usage`: `BaseLLMService._record_failure`. The row has
  zero tokens and zero cost, `status` `error` or `timeout` (a timeout class:
  `TimeoutError`, SDK `APITimeoutError`, httpx `ReadTimeout`, Google
  `DeadlineExceeded`, …; an HTTP 504 read from the exception's integer
  `status_code` or `code`; a batch item or job that expired), and
  `error_class` (the exception class name, or a batch code such as
  `batch_errored`, `batch_expired`, `batch_failed`, `http_500`,
  `batch_item_error`, `batch_missing`). A rate-limit retry that later
  succeeds records only its success. A billed response whose body cannot be
  read (e.g. no choices) is ONE ok row plus a mechanism-error return, never a
  second failure row (OpenAI realtime, Bedrock). In-memory
  `UsageStats` are unchanged: they count completed calls. Wired into every
  service: OpenAI and the OpenAI-compatible endpoints, Anthropic, Google,
  Bedrock, the SLURM cluster route, and local models (final sequential
  failure only). A batch poll that times out is not recorded: the batch keeps
  running server-side and its harvest records the real outcome.
- **Whole-batch failures on the resumable path.** `harvest_batch_chat` of a
  wholesale-failed OpenAI batch records one row per submitted request
  (`request_counts.total`, class `batch_<status>`). A failed, cancelled or
  expired Google job records one row per request it never answered, counted
  from the job's inlined source or `completion_stats`; when the job object
  reports no count, ONE row for the whole job (class `batch_failed` /
  `batch_expired` / …, expired = timeout).
- **Repeat harvests record once per process** on OpenAI and Google too (the
  per-process guard `ClaudeService` already had): a second harvest of the same
  batch id returns results but writes no completed or failed rows.
- **`call_ledger.record_call`** gains `status` (default `"ok"`) and
  `error_class`; it is the default recorder for failures too. New constants
  `STATUS_OK`, `STATUS_ERROR`, `STATUS_TIMEOUT`.
- **Usage hooks opt in to failures by signature.** A registered hook is
  called for a failure only if it declares `status` and `error_class` (or
  `**kwargs`), read once per hook with `inspect.signature`; it then receives
  `hook(model, 0, 0, 0.0, is_test=..., label=..., status=..., error_class=...)`.
  An older hook is never called with keywords it would reject, a hook whose
  signature cannot be read counts as the older shape, and a hook error on the
  failure path never touches the completed-call path. `_record_failure`
  never raises. Note: a
  hook that already takes `**kwargs` starts receiving these zero-cost failure
  calls; it should skip or mark rows whose `status` is not `ok`.
- **`is_account_fatal_error`, `is_timeout_error`** helpers in
  `base_llm_service` (classification only, not exported).

## v7.2.0 — 2026-09-23 (MINOR: new capability, additive)

**Added:**

- **`call_timeout`** (seconds, default 600) on `OpenAIService` and every
  OpenAI-compatible subclass (OpenRouter, DeepSeek, Z.AI, xAI, Moonshot): a
  wall-clock deadline on ONE realtime request (`chat`/`batch_chat` and
  `chat_structured`). Expiry returns a mechanism error like any transport
  failure. Why: the SDK timeout is per read, and OpenRouter keeps a slow
  non-streaming request alive with whitespace, which reset that timer forever;
  a personal_trade intake leg hung 1h40m on one call and held its release lock.

## v7.1.0 — 2026-09-23 (MINOR: new capability, additive)

**Added:**

- **Default usage record to a call ledger.** When no consumer usage hook is
  installed and the optional `agent_manager` package is importable,
  `BaseLLMService._record_usage` appends one row per call to its call ledger
  (surface `llm_api`, host `api`, model id, tokens, cost, `purpose` = the
  service's `usage_label`). `agent_manager` is NOT a dependency: without it the
  default is inert. Recording never raises into the caller.
- **`launch_point`** — a new `BaseLLMService` attribute and
  `LLMServiceFactory.create(..., launch_point=...)` kwarg naming the call site in
  the ledger. Unset, it resolves from the calling module: the census row
  covering that file, else the module's dotted name, else `llm_utils.library`.
- **`llm_utils.call_ledger`** — the recorder module; `record_call(service,
  input_tokens, output_tokens, cost, is_test=..., label=...)` lets a consumer
  that installs its own hook chain to the default row.

## v6.3.0 — 2026-09-01

Registry-only, additive. The same change as v5.5.0 on the 5.x maintenance line,
forward-ported so the v6 line does not lose the rows (ship-model workflow, Fable 5 → Fable 5.1).

**Added:**

- **`CLAUDE_FABLE_5_1`** — `claude-fable-5-1` on `ANTHROPIC`, Fable 5's successor in the
  same tier at the same per-token price ($10/$50; cache reads cut to $0.25/MTok), 1M
  context, always-on thinking, 30-day retention required. Same quirk set as Fable 5.
  Breaking API changes vs Fable 5 (noted on the row): forced `tool_choice` returns 400;
  thinking blocks bind to the producing model; edited history invalidates thinking
  blocks. `weights="claude-fable-5-1"`.
- **`BEDROCK_CLAUDE_FABLE_5_1`** — `us.anthropic.claude-fable-5-1`, the Bedrock twin
  (price UNTRACKED like `BEDROCK_CLAUDE_FABLE_5`); the twin-quirk test covers the pair.

## v6.2.0 — 2026-08-08

Registry-only, additive. The same change as v5.4.0 on the 5.x maintenance
line, forward-ported so the v6 line does not lose the row.

**Added:**

- **`QWEN2_VL_7B`** — `Qwen/Qwen2-VL-7B-Instruct` on `SLURM_CLUSTER`, the
  oldest rung of the qwen-VL generational ladder
  (`QWEN2_VL_7B` → `QWEN2_5_VL_7B` → `QWEN3_VL_8B_INSTRUCT`). The three share
  a family and a size class and differ mainly in post-training recency, so a
  consumer can use them as a natural experiment isolating post-training from
  architecture and scale. A test pins the invariants that claim rests on:
  same `family`, all self-served, three distinct checkpoints, no `weights`
  twins.

**Note (documentation, no code change):** `alignment_tier` now carries an
explicit warning against ordering models by it. The label was checked against
behaviour for the first time on 2026-08-07 in a five-model scan and did not
predict — four models sharing the `mid` label spanned a 32-point range on one
manipulation, so within-tier spread exceeded between-tier. The field remains
for provenance only.

## v6.1.1 — 2026-08-07

**Fixed:**

- **`__version__` is now read from the installed distribution** instead of a
  hardcoded literal. The literal was a second source of truth beside
  `pyproject.toml` and had drifted: v6.0.0 and v6.1.0 both shipped with it
  still reading `"5.2.0"`. Consumers print this string into experiment
  provenance records, so a stale value silently misattributes which code
  produced a result — caught by a consumer's run-identity line reporting
  5.2.0 against a verified 5.3.0 install. Two tests now pin it to the
  distribution version.

## v6.1.0 — 2026-08-07

Registry-only, additive. The same change as v5.3.0 on the 5.x maintenance
line, forward-ported so the v6 line does not lose the row.

**Added:**

- **`GEMMA_3_12B_IT`** — `google/gemma-3-12b-it` on `SLURM_CLUSTER`, the
  self-served twin of the existing `BEDROCK_GEMMA_3_12B`. Both rows now carry
  `weights="gemma-3-12b-it"`, so `BEDROCK_GEMMA_3_12B.self_route()` returns
  the cluster row and `route_twins()` pairs them.

  The registry's first managed-vs-self-served pair on an OPEN **multimodal**
  checkpoint. It lets a consumer run one manipulation down both routes and
  attribute any difference to the serving stack alone — weights, vision
  encoder, pretraining and post-training alignment held fixed by
  construction. The two ids differ only by `.` versus `/`, so `weights`, not
  string similarity, is the join key.

## v6.0.0 — 2026-08-05

The SLURM serving lifecycle moves out of the provider seam: this package now
covers the CLIENT side of cluster serving only. Cluster topology / fleet
knowledge in the provider seam was a verified layering violation; the
lifecycle machinery lives with the consumer's device-management layer.

**Removed (breaking):**

- **`ClusterModelServerManager`** (and its module `cluster_server_manager`) —
  the vLLM-on-SLURM lifecycle manager (sbatch generation/submission, endpoint
  pool, health monitoring, job ledger) is no longer part of this package.
- **`chat_templates/`** (`passthrough.jinja`, `vicuna_v1.1.jinja`) — the
  .jinja files ship with the serving layer that consumes them.
  `LLMModel.chat_template` (the NAME, a model fact) stays in the registry.
- **`MAX_SLURM_TIME_LIMIT`** constant — the fail-safe wall cap belongs to the
  sbatch generator and moved with it.

**Changed (breaking):**

- The injected server manager's contract is now duck-typed on plain strings:
  `acquire_endpoint(model_id: str) -> base_url` /
  `release_endpoint(model_id: str, endpoint: str)`. `SlurmClusterService`
  passes `model.model_id`, no longer the `LLMModel` enum member.
  `LLMServiceFactory.set_server_manager()` accepts any object implementing
  the contract; its missing-manager error now says "No cluster server
  manager registered".

**Migration:** construct the lifecycle manager from your device/cluster layer
(same class name, string-keyed API) and hand it to
`LLMServiceFactory.set_server_manager()` as before. Configs are unchanged
except `chat_template`, which now takes a template name shipped with the
serving layer or a path to a `.jinja` file.

## v5.2.0 — 2026-08-04

Account-status seam. Additive.

**Added:**

- **`AccountStatus`** — per-provider credit-balance queries (DeepSeek /
  Moonshot / OpenRouter via normal keys; OpenRouter management-key upgrade
  path), `BALANCE_QUERY_VIA` capability markers on every service.
- Pure spend math: `burn_rate`, `days_to_empty`. Endpoints doc-verified
  2026-08-04; 15 new offline tests.

## v5.1.0 — 2026-08-02

`ClusterModelServerManager` hardening to the family cluster-job standard §5
(teardown & zombie prevention). Additive: the public seam is unchanged;
existing configs keep working (all new config keys have fail-safe defaults).

**Added:**

- **Upfront config validation (T1):** every required key for every instance
  is checked BEFORE the first sbatch, and all instances' sbatch scripts are
  generated before any submission — a bad config (missing key, missing chat
  template) now fails with zero jobs up instead of dying mid-batch. All
  missing keys are reported at once.
- **Durable job ledger (T2):** every submitted job id is persisted to
  `<log_dir>/slurm_jobs_<run_id>.json` at submission time (atomic writes),
  so even a SIGKILL'd orchestrator leaves a reap list. At the next run's
  first `start_server`, unclosed ledgers from prior runs are reaped —
  scancel only when the owning orchestrator is provably dead (same host,
  pid gone); a live pid (concurrent run) is left alone and a foreign-host
  ledger is reported, never guessed at. `reap_orphans: false` = report-only.
- **Graceful-death teardown (T3):** atexit + SIGTERM/SIGINT handlers scancel
  owned jobs (previously only `__del__` tried, which Python does not
  guarantee). Handlers chain to whatever was installed before;
  `install_signal_handlers: false` keeps atexit only.
- **Eviction hysteresis + recovery (T4):** a pool endpoint is evicted only
  after `eviction_failure_threshold` (default 3) CONSECUTIVE health-check
  failures (was: one failed ping = permanent eviction), with a structured
  `EVICTION …` log line as the threshold's tuning-data stream. Evicted
  endpoints whose SLURM job is still alive are re-probed on the maintenance
  cadence and re-added on recovery; once the job leaves the queue they are
  dropped for good. `acquire_endpoint`/`wait_for_first_server` no longer
  report "all failed" while an eviction is pending recovery;
  `get_server_status` gains `num_evicted`.
- **Per-model timeouts (T5):** `slurm_cmd_timeout`, `health_check_timeout`,
  and `health_recheck_interval` now come from each model's OWN config
  (was: first-registered-config-wins for every model).
- **Run-scoped log subdir:** `run_scoped_logs: true` nests sbatch
  stdout/stderr in `<log_dir>/run_<run_id>/` so concurrent runs from one
  CWD don't interleave; `log_dir` (default `logs`) is now configurable.
  Ledgers always stay in the base dir so later runs can discover them.

**Fixed:**

- The pool's Event-as-condvar (`_pool_changed`) replaced with a real
  `threading.Condition` — the old check-then-wait pattern could miss a
  wakeup slipped between a waiter's check and its wait under concurrent
  acquire/release (bounded by the poll timeout, now gone entirely).
- `sbatch` submission now retries transient NON-timeout failures too
  (e.g. "Socket timed out on send/recv operation" exits nonzero), with a
  short backoff; previously only `subprocess.TimeoutExpired` retried and
  any nonzero exit killed the run on the first blip.

36 new offline tests (`tests/test_cluster_manager.py`); suite total 113.

## v5.0.0 — 2026-07-30

Full-system audit release: every serving route audited against the base
contract; defects fixed, the batch seam made symmetric across the three major
providers, and a 60-test offline suite added (`tests/`, `uv run pytest`).

**BREAKING:**

- `ClaudeService.batch_chat` and `GoogleService.batch_chat` now auto-route
  exactly like OpenAI's: jobs under `batch_threshold_usd` (default $1) run
  CONCURRENT REALTIME (full price, seconds) instead of always queuing on the
  native batch API. Bulk callers keep 50% batch pricing automatically (big
  jobs still batch); pass `use_batch_api=True` to force native batch always.
  The routing seam (`use_batch_api`, `batch_threshold_usd`, estimator) moved
  to `BaseLLMService` — shared by all three.
- `LLMModel.from_string` now RAISES ValueError on a model id registered on
  multiple serving routes (e.g. `meta-llama/Meta-Llama-3-8B-Instruct` = local
  AND cluster) instead of silently returning the local row; enum names still
  resolve every row unambiguously.
- Recorded Gemini output tokens now include THINKING tokens (billed as output
  by Google but reported separately) — recorded costs on thinking Gemini
  models go UP; they were silently understated before.
- `GoogleService` no longer raises on failed/cancelled/expired batch jobs:
  terminal non-success states return per-item results — partial (already
  billed) results are collected, missing items become mechanism errors.
- Bedrock's `BedrockCredentialsError` / `BedrockAccessError` moved into the
  package exception hierarchy (`InvalidCredentialError` / `FatalModelError`
  subclasses respectively) so account-fatal handlers catch expired AWS creds.
- Removed the dead `config=None` constructor parameter from every service,
  and the never-used `OLLAMA_*` / `DEFAULT_API_BATCH_SIZE` constants.
- `LocalLMService` prompts now go through `tokenizer.apply_chat_template`
  when the tokenizer ships one (correct role markers for instruct models;
  outputs will differ from the old newline-join, which remains the fallback).

**Added:**

- **Dual-route registry for Chinese models** — every mainland-endpoint model
  that OpenRouter also serves now has a US-hosted twin row, and the routes are
  linked: `Provider.jurisdiction` (`"us"` / `"prc"` / `"self"`),
  `ModelSpec.weights` identifying the underlying model, and
  `LLMModel.route_twins()` / `routes()` / `us_route()` / `self_route()` to move
  between routes without hardcoding ids. 12 of 14 mainland rows resolve to a
  verified OpenRouter twin (`glm-4.7-flashx` and `kimi-k2.7-code-highspeed`
  are genuinely absent there, so they report no US route). New OpenRouter
  rows: GLM-5, GLM-5-turbo, GLM-5V-turbo, GLM-4.7, GLM-4.7-flash, GLM-4.6V,
  Kimi-K2.7-code. Claude direct↔Bedrock and DeepSeek-V3.2 Bedrock↔cluster are
  linked the same way. Jurisdiction is a transport FACT — the routing policy
  stays with consumers.
- Resumable batch trio on `GoogleService` (`submit_batch_chat` /
  `batch_chat_status` / `harvest_batch_chat`) — all three major providers now
  have it; base-class stubs give every other service a clean
  `NotImplementedError`. Google results are positional ("0", "1", … — its
  inline batch has no custom_id; keep your own id list).
- All eleven service classes + `ClusterModelServerManager` exported from the
  public seam (previously only four services were importable from
  `llm_utils`).
- `api_params` pass-through on `ClaudeService` and `SlurmClusterService`
  (parity with the OpenAI family); temperature quirk gating unified through
  `_accepts_temperature` on Bedrock and the cluster service.
- Thinking-headroom handling on `ClaudeService` for always-thinking models
  (Opus 5 / Fable 5, now marked `THINKING_SHARES_OUTPUT_BUDGET` in the
  registry) — thought tokens no longer starve the visible-text budget.
- Offline test suite: 60 tests over routing, cost math (batch discount on all
  three providers), registry integrity, factory dispatch, usage hook,
  mechanism-error contract. Registry prices spot-verified against official
  provider pages 2026-07-30: all 38 checked rows MATCH.

**Changed:** OpenRouter row prices re-verified against openrouter.ai
2026-07-30 and corrected — `OR_GLM_5_2` $0.93/$3.00 → $0.36/$0.75 (launch
promo), `OR_KIMI_K3` → $2.90/$15.00, `OR_KIMI_K2_6` → $0.60/$3.41,
`OR_QWEN_3_7_MAX` → $1.475/$4.425, `OR_MINIMAX_M3` → $0.24/$0.96 (promo).
Promo rows are marked in the registry: they will expire and need re-checking.

**Fixed:**

- `LocalLMService` crashed at construction on CUDA (`device_map="auto"` +
  pipeline `device=` conflict); batch-fallback double-generated and
  double-recorded usage for items that had already completed; images were
  silently dropped (now warned); HF token read at import time (now at load
  time, `HF_TOKEN` accepted as alias).
- Bedrock Claude 5.x registry rows lacked `NO_CUSTOM_TEMPERATURE` — every
  request to them 400'd; Bedrock retry now uses the shared case-insensitive
  rate-limit classifier with capped backoff, and 404s raise `FatalModelError`.
- `ClaudeService`: multi-block responses no longer truncate to the first text
  block; the batch result stream is retry-wrapped (was the one unwrapped
  network call); `harvest_batch_chat` no longer re-records usage on repeat
  harvests in the same process; batch item errors carry the provider's error
  detail.
- `GoogleService`: response-count mismatches fill with mechanism errors
  instead of silently truncating via `zip`; Optional SDK fields guarded.
- OpenAI/vLLM realtime retry matched any error containing "rate" (e.g.
  "failed to generate") — now uses the shared classifier;
  `batch_chat_status`/`harvest_batch_chat` guard compatible endpoints.
- `SlurmClusterService` leaked one `AsyncOpenAI`+httpx2 client per call
  (now closed in the event loop).
- `ClusterModelServerManager`: monitor thread no longer dies permanently on a
  teardown race (exception-guarded, shutdown-race guard on pool appends); a
  transient `squeue` failure no longer permanently blackholes a live server;
  sbatch `logs/` is pre-created (SLURM opens the log files before the script
  body runs); wall-time clamping compares numerically (lexicographic compare
  mis-clamped unpadded specs).
- API keys on Claude/Google read at construction (was import-time snapshot).

Migration notes: latency-sensitive small `batch_chat` jobs on Claude/Google
get FASTER but bill at full realtime price — pass `use_batch_api=True` to
keep forcing 50% batch pricing. Callers resolving the ambiguous local/cluster
Llama-3-8B id by string must switch to the enum member or enum name.

## v4.0.0 — 2026-07-30

**BREAKING (behavior, not signatures):** `OpenAIService.batch_chat` on the
real OpenAI endpoint now auto-routes big jobs through the native **Batch API**
(50% price, 24h completion window — usually much faster). Small jobs keep the
concurrent realtime path, so under-threshold behavior is unchanged.

- **Added:** cost-threshold auto-routing on `OpenAIService.batch_chat` —
  jobs whose estimated worst-case cost (chars/4 input estimate, `max_tokens`
  output ceiling) is ≥ `batch_threshold_usd` (default $1) go through the
  Batch API; below, the realtime concurrent path. Constructor overrides:
  `use_batch_api=None` (auto) / `True` (always batch — note `chat` funnels
  through `batch_chat`, so forcing True queues singles too) / `False` (never).
  The JSONL transport is in-memory (Files API upload, no disk); batch files
  are deleted after harvest. OpenAI-COMPATIBLE endpoints (DeepSeek, Z.AI,
  xAI, Moonshot, OpenRouter) have no `/v1/batches` and always run realtime.
- **Added:** resumable batch trio on `OpenAIService` — `submit_batch_chat` /
  `batch_chat_status` / `harvest_batch_chat`, same contract as
  `ClaudeService`'s (persist the batch id, harvest from any later process).
  A poll timeout in blocking `batch_chat` raises with the batch id in the
  message; the batch keeps running server-side and stays harvestable.
- **Fixed:** `.env` loading now finds a FIFO `.env` — secret managers that
  mount the file without plaintext on disk (1Password Environments) serve it
  as a FIFO, which python-dotenv's own `find_dotenv` (`isfile`) skips; the
  CWD-upward search is now ours and accepts regular files and FIFOs alike.
- **Fixed:** batch-path cost recording on `ClaudeService` and `GoogleService`
  overstated spend 2× — both recorded realtime list prices while the batch
  APIs bill at 50%. All batch paths now apply
  `BaseLLMService.BATCH_COST_DISCOUNT` (0.5); registry prices stay realtime
  list. Realtime paths (`chat`, `chat_structured`) were and remain full price.

Migration note for consumers: bump deliberately. If a run needs realtime
turnaround regardless of size, pass `use_batch_api=False` at construction.

## v3.1.0 — 2026-07-24

- **Added:** `batch_chat_with_logprobs(conversations, system_message=...,
  top_logprobs=5)` — `batch_chat` plus the OpenAI-schema per-token logprob
  payload as a third tuple element: `(id, text, logprobs)`, where *logprobs*
  is `{"content": [{"token", "logprob", "top_logprobs": [...]}, ...]}` or None
  on mechanism error / when the server sent none. A separate method on
  purpose: `batch_chat`'s `(id, text)` return shape is load-bearing for every
  consumer and stays untouched. Implemented on `SlurmClusterService` (vLLM's
  OpenAI-compatible endpoint returns logprobs when asked); the base default
  raises `NotImplementedError` — Anthropic and Google APIs do not expose
  logprobs at all, so their services keep the default (a permanent gap, not a
  TODO). Motivating consumer: safety-guard threshold calibration — binary
  `safe`/`unsafe` verdicts have no dial to sweep, the verdict token's
  confidence is that dial.

## v3.0.0 — 2026-07-24

Privacy scrub + model-registry refresh. **BREAKING:** the cluster serving route
is renamed to generic SLURM terms — `Provider.SLURM_CLUSTER`
(`"slurm_cluster"`), `SlurmClusterService`, module
`llm_services/slurm_cluster_service.py` (previously site-named identifiers).
Site-specific cluster/account details were removed from committed files; the
package was always config-driven, so runtime behavior is unchanged.

- **Added:** Claude 5 family on the Anthropic provider — `CLAUDE_OPUS_5`
  ($5/$25), `CLAUDE_SONNET_5` ($3/$15; intro $2/$10 through 2026-08-31),
  `CLAUDE_FABLE_5` ($10/$50). All three reject a custom temperature and run a
  1M context; Fable 5 requires 30-day data retention.
- **Added:** `GPT_5_6_LUNA` ($1/$6 — the 5.6 launch's third tier);
  `GEMINI_3_6_FLASH` ($1.50/$7.50) + `GEMINI_3_5_FLASH_LITE` ($0.30/$2.50),
  both GA 2026-07-21.
- **Removed:** `GEMINI_2_0_FLASH`, `GEMINI_2_0_FLASH_LITE` — the provider shut
  them down 2026-06-01; calls error.
- **Fixed:** prices — `GPT_5` input $1.25 (was $2.50), `GPT_5_NANO` $0.05/$0.40
  (was $0.20/$1.25), `GEMINI_2_5_FLASH_LITE` $0.10/$0.40 (was $0.075/$0.30).
  A wrong "retires 2026-07-23" warning on `GPT_5_1`/`GPT_5_2` removed (both
  live with no scheduled retirement, verified 2026-07-24).
- **Docs:** provider shutdown schedules annotated in the registry (OpenAI
  2026-10-23 and 2026-12-11 batches; Gemini 2.5 trio 2026-10-16).

## v2.4.0 — 2026-07-24

Migration-campaign release: capabilities the remaining consumers needed to
drop their hand-rolled SDK clients.

- **Added:** `chat_structured(prompt, output_schema, system_message=...)` —
  one prompt → one validated pydantic instance via the provider's parse API
  (`chat.completions.parse` on OpenAI-family services, `messages.parse` on
  Claude). Raises on API failure after retries (a typed return has no
  mechanism-error-string channel); may return None on schema-validation
  failure. Base declares it; OpenAI + Claude implement it.
- **Added:** resumable batch API on `ClaudeService` — `submit_batch_chat`
  (returns the provider batch id without waiting), `batch_chat_status`,
  `harvest_batch_chat` (None while running, results once ended). Persist the
  id anywhere and harvest from a later process; `batch_chat` remains the
  blocking composition of the same pieces.
- **Added:** `api_params` pass-through on `OpenAIService` (constructor and
  per-call kwarg) — extra request params (`response_format`, `seed`, `top_p`,
  …) merged verbatim into the API call. Applies to all OpenAI-compatible
  subclasses.
- **Added:** mechanism-error helpers (`is_mechanism_error`,
  `make_mechanism_error`, `strip_mechanism_error`) exported from the public
  seam (previously only importable via the `base_llm_service` submodule).
- **Changed:** `ClaudeService` without an explicit/env API key now falls back
  to the SDK's own credential resolution (auth token, CLI-login keychain)
  before failing; still raises `ValueError` at construction when nothing
  resolves. `anthropic` floor raised to >=0.116 (verified `messages.parse`
  support).

## v2.3.0 — 2026-07-23

Reconciliation release: generic improvements from a consumer's deliberate fork
merged up. Consumer-specific meaning (cost-ledger destination, routing-policy
bands) stays consumer-side as adapters.

- **Added:** `chat()` / `achat()` single-prompt convenience on
  `BaseLLMService`; `ClaudeService.chat` and `GoogleService.chat` override
  with the REAL-TIME APIs (Messages / generate_content) — the batch APIs
  queue singles for minutes.
- **Added:** consumer-installable usage hook (`BaseLLMService.set_usage_hook`)
  at the `_record_usage` choke point + `label=` accounting tag on
  `LLMServiceFactory.create` — the seam for durable cost ledgers.
- **Added:** `OpenRouterService` + `Provider.OPENROUTER` + `OR_*` model rows
  (US aggregator over hosted open weights); `OPENROUTER_API_KEY` /
  `OPENROUTER_API_URL`.
- **Added:** `ModelQuirk.THINKING_SHARES_OUTPUT_BUDGET` + thinking headroom in
  `GoogleService` (thought tokens no longer starve the caller's visible-text
  budget); quirk set on Gemini 2.5/3.x flash+pro rows.
- **Added:** registry rows — `CLAUDE_OPUS_4_8`, `GLM_5_TURBO`, `GLM_5V_TURBO`,
  `GROK_4_20_*` trio, `GROK_BUILD_0_1`. `ModelQuirk` and `UsageStats` now
  exported from the seam.
- **Fixed:** `CLAUDE_OPUS_4_7` marked `NO_CUSTOM_TEMPERATURE` (it rejects a
  custom temperature with a 400); Claude batch requests now gate temperature
  through the shared quirk rule (`BaseLLMService._accepts_temperature`).
- **Fixed:** `constants.py` loads `.env` via CWD-upward search (`load_dotenv()`)
  — the old path relative to the module file pointed into site-packages once
  installed as a dependency.
- **Changed:** `OpenAIService`-family key lookup via `API_KEY_ENV` class
  attribute (`os.getenv` at construction) instead of the import-time `API_KEY`
  constant. Migration note: any subclass overriding `API_KEY` must switch to
  `API_KEY_ENV` (no known consumer does; verified against all three).
- **Changed:** Pillow is now optional for `GoogleService` text-only use
  (image messages raise a clear error if Pillow is absent).

## v2.2.0 — 2026-07-23

Reconciliation release: a second host repo's vendored copy diffed against this
trunk — the trunk is a strict superset, no deltas to merge.

- **Fixed:** `exceptions.py` hierarchy restored to the hosts' original —
  `AccountFatalError` base class reinstated, with `InvalidCredentialError` and
  `CreditsExhaustedError` inheriting from it (the v2.1.0 extraction had
  flattened all three to bare `Exception`, breaking consumers that catch
  `AccountFatalError`).
- **Added:** exceptions exported from the public seam (`llm_utils.FatalModelError`,
  `AccountFatalError`, `InvalidCredentialError`, `CreditsExhaustedError`).
- **Changed (decoupling):** `LLMServiceFactory` no longer imports the host
  repo's `src.experiment.config.load_conf`. Per-model default params now come
  from an injectable loader: consumers call
  `LLMServiceFactory.set_config_loader(loader)` at startup; with no loader,
  services are built from caller kwargs alone. This removes the last host
  coupling — the package now stands fully alone.
- **Changed (deps):** `httpx` → `httpx2>=2.9` (owner tooling standard);
  `openai` floor raised to `>=2.47`, the verified version accepting
  `httpx2.AsyncClient` as `http_client`.

## v2.1.0 — 2026-07-23

First standalone release: extracted from the owner's research repos (seeded
from the most-current vendored copy among the host repos). See
`text_docs/design.md` for the founding record.

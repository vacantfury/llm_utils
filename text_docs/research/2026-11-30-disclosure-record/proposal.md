# Disclosure record per provider call: design proposal (llm_utils t27)

Date: 2026-11-30. Status: proposal for the owner's review, revised the same day after a code review (section 15),
extended 2026-12-04 (section 2's note on the personal-data gate built since, sections 16 to 18: the settled choices
and rejected alternatives, recording failure in one place, the split with the call ledger's paired task). It waits
for the owner's read. Nothing is built: no code, config or test change.
Home: this repo's AGENTS.md names no home for dated design proposals, so this file sits where the brief placed it.
Consumers that pair with this design are described by role here; which projects they are, their task records, the
caller census and the cross-repo citations stay in this repo's gitignored `text_docs/private/`.

## 1. The problem in one example

A script asks a model to summarize a note about a friend. It picks the Z.AI route because that route is cheap.
The process has the mainland-endpoint opt-in set, because it also runs public evals. The note goes to a
mainland-China endpoint. Nothing stops it, because the opt-in is per process, not per payload. Nothing records it
either. If the first two sends hit rate limits and the third succeeds, no durable record shows that three sends left.

The same gap has quieter forms. A request on a US gateway can be forwarded to a host that retains it. A judge wrapper
can receive "this is personal" and drop it before the service sees it. A process can die after the body left and
before any line was written.

## 2. What exists today

- Usage recording is optional. `usage_callback.report` returns without building anything when no callback is
  registered (`src/llm_utils/usage_callback.py:122-123`). The task's pointer `call_ledger.py`
  is stale: commit 4ca31bf removed that file and replaced it with this callback.
- A custom usage hook replaces the callback. `_record_usage` calls the hook, else the callback, never both
  (`base_llm_service.py:381`). A hook without `status`/`error_class` keywords never sees a failure.
- Failures are written once, after retries (`_record_failure`, `base_llm_service.py:414`). A rate-limited attempt
  that is retried leaves a log warning (`openai_service.py:240`) and no durable usage row
  (`_retry_rate_limit_sync` and `_retry_rate_limit_async`, `base_llm_service.py:575` and `:604`).
- Hidden attempts exist. The OpenAI and Anthropic clients are built without `max_retries`, so the installed SDKs
  retry twice on their own. The code says so: "the SDK's retry resends a request that was already sent"
  (`openai_service.py:55`). The OpenAI SDK also retries a generic exception raised inside its transport and rewraps it
  as a connection error. llm_utils sees none of these resends.
- The PRC gate is per process and covers only the guarded entry points. `_spend_guard` (`base_llm_service.py:214`)
  calls `require_prc_allowed`, then reserves spend (`:243`), for the names in `_SPEND_GUARDED` (`:310`) plus
  TypeSafe's `evaluate`. Claude's and Google's `chat` call their realtime path directly (`claude_service.py:345`,
  `google_service.py:379`), so they pass neither the PRC gate nor the spend cap; both routes are US, so only the
  cap is missed today. The opt-in `LLM_UTILS_ALLOW_PRC_ENDPOINTS=1` declares the whole process public or synthetic
  (`prc_endpoint_policy.py`). A refusal raises and writes nothing. Balance lookups are deliberately exempt from the
  opt-in so credit monitors work.
- Jurisdiction is a registry fact per provider: `us`, `prc` or `self` (`Provider.jurisdiction` in `llm_model.py`).
  It is never checked against what a request actually reaches. Three inputs can move the real destination away from
  that fact: `api_params` can replace the registered model in the request (`openai_service.py:156`); a Bedrock
  service takes its region at run time (`bedrock_service.py:94`), and a `global.` inference profile id may be served
  from more than one region; OpenRouter's retention and upstream hosts depend on the account's routing policy
  (`openai_compatible_services.py:126`). A SLURM endpoint URL comes from an injected server manager
  (`slurm_cluster_service.py:233`). Endpoint URLs: `constants.py:61-70`.
- Personal-data declarations exist in several places, all defaulting to "not personal": `TypeSafeService.evaluate`
  and `aevaluate` (`typesafe_service.py:283`, `:325`), and the judge layer (`judge/backends.py:56`, `:81`, `:332`;
  `judge/evaluate.py:619`). TypeSafe refuses a personal payload without a zero-retention statement
  (`typesafe_service.py:296`, `RetentionPolicyError`, exported at `__init__.py:174`). `LLMBackend.evaluate` accepts
  `personal_data` and calls the service without it (`judge/backends.py:332` to `:347`), and `LLMBackend` can run an
  arbitrary completion function instead of a service.
- The Claude API gate refuses at build time, in the factory (`llm_service_factory.py:209`) and in the service
  constructor (`claude_service.py:53`), and writes nothing.
- Content-free requests are never recorded. Balance lookups go through `_bearer_get`
  (`openai_compatible_services.py:36`), route probes through `_http_probe` and an AWS identity call in `routes.py`.
  Batch polls, downloads and deletes go through the provider SDKs (for OpenAI: `openai_service.py:346`, `:358`,
  `:441`).
- Batches have several physical sends per logical operation: OpenAI uploads a file, then creates a batch
  (`openai_service.py:315`, `:320`); Claude and Google send every item inline in one create call
  (`claude_service.py:263`, `google_service.py:246`). Usage is recorded per harvested item (`openai_service.py:401`).

**Since this section was written (read 2026-12-04).** Line numbers above are as of 2026-11-30 and have drifted: in
`base_llm_service.py` today `_spend_guard` is at line 498, `_SPEND_GUARDED` at 620, `_record_usage` at 693,
`_record_failure` at 743, and the rate-limit retry loops at 988 and 1017. Work landed the same day after this text
(t66, commits cbd6f58 and 9a55fae) built a per-call personal-data gate inside `_spend_guard`:
- A guarded entry point takes `personal_data=`; a nested call inherits the outer declaration through a context
  variable (`personal_data_declared`, `base_llm_service.py:420`).
- A declared-personal request is admitted only when the service resolves where it would actually go
  (`_resolved_destination`, overridden by the OpenAI-family, Claude, Google, Bedrock, SLURM, local and TypeSafe
  services; the base resolves nothing) and that destination is the row's registered endpoint under `us` or `self`
  (`require_personal_data_destination`, `:439`; `PERSONAL_DATA_JURISDICTIONS`, `:412`). Otherwise it raises
  `RetentionPolicyError`, and nothing is sent.
- The PRC gate also judges the service class's own `PROVIDER` (`_Transport`, `:372`), and a row from another provider
  is refused at build (`require_row_provider`).

What that gate does not do, and this design still adds: omission still means "not personal" (the guard reads
`personal_data` with default `False`); a refusal raises and writes nothing; the check is per logical call at
admission, not per physical send, so SDK resends and redirect hops are unseen; Claude's and Google's `chat` still call
their realtime path directly and pass neither gate (`claude_service.py:371`). The build reuses `_resolved_destination`
as rule 2's admission-time resolver instead of writing a second one, and treats `personal_data=True` as the call-level
declaration of class `personal` (section 7).

## 3. Survey of existing tools (from memory; no source opened, all unverified)

- **OpenTelemetry GenAI semantic conventions.** One span per model operation, with attributes such as the provider
  name, request model, input and output token counts, `server.address`, `server.port` and `error.type`. Prompt and
  completion content are opt-in events. The HTTP conventions count resends (`http.request.resend_count`). Nothing
  for jurisdiction or a declared data class. Worth borrowing: the attribute names, so a later export is a mapping.
- **LiteLLM logging callbacks.** Success and failure callbacks receive a standard logging payload (model, API base,
  tokens, cost, status, caller metadata). Per-request metadata passes through to callbacks. Message content is
  logged unless turned off. The proxy has a pre-call hook that can reject a request. Records are per logical call;
  router retries are not each a row. Worth borrowing: per-call metadata as the place a caller declares a class.
- **Langfuse.** Traces and generations with input, output, usage, cost and metadata, sent to its own server
  (cloud or self-hosted). Built around content for debugging and evals, not around egress.
- **Helicone.** A proxy gateway that logs each request passing through it, with custom properties in request
  headers; it stores bodies unless told not to. It is itself one more outside destination.
- **Conclusion.** None records destination jurisdiction or a declared data class, all lean toward content, and two
  add a third party. Adopt none as a dependency; borrow the OpenTelemetry names for shared fields.

## 4. The design in one paragraph

Every public entry point opens one logical operation: it resolves the data class, mints `call_id`, reserves spend
once and refuses early what it can already see. Every physical send on a transport the package observes (section 8
names the ones it does not) then passes through a recording transport that
resolves the effective destination for that send (model, host, processors, retention), applies the refusal rules
again with the real facts, durably appends an intent line with a fresh `attempt_id`, sends, and appends the outcome
under the same id. A required fact that cannot be established refuses. Records never hold content. One store per
machine holds them, readers ship before writers, and enforcement ships last. The guarantee that no send leaves
without its intent line holds for observed transports once enforcement is on; in observe mode a failed intent
write only warns.

## 5. The record

Five kinds of line, all in one store. Never content, never a hash of content, never headers or keys.

- `op`: one per logical operation, written at admission.
- `intent`: one per physical send, written before any external I/O.
- `outcome`: one per physical send, written after it ends, under the intent's `attempt_id`.
- `refusal`: one per refusal, at admission, at build or at a send. One that stands alone (no operation was
  admitted) carries the op fields resolved by then: `entry_point`, `launch_point`, `route`, `data_class`,
  `class_source`.
- `link`: one per fact learned after an op line was written. Lines are never rewritten, so a batch submission
  appends `link` with its `call_id` and the `provider_batch_id` once the provider returns it.

An intent and its outcome count as one attempt. An intent with no outcome means the outcome and the bytes sent are
unknown.

| name | kinds | type | who sets it | example |
|---|---|---|---|---|
| `record_id` | all | str (uuid hex) | writer | `"5b0c9e..."` |
| `kind` | all | `op` / `intent` / `outcome` / `refusal` / `link` | writer | `"intent"` |
| `ts` | all | str, ISO 8601 UTC, time of writing | writer | `"2026-11-30T15:02:11Z"` |
| `call_id` | all | str (uuid hex), one per logical operation; null only when a send had no context | entry point | `"a41f..."` |
| `parent_call_id` | op | str or null: the enclosing operation, or for a harvest the submission | entry point | `"77c2..."` |
| `attempt_id` | intent, outcome, send-time refusal | str (uuid hex) | recording transport | `"e90d..."` |
| `request_index` | intent, outcome | int, position in the batch (0 for `chat`) | service request loop | `17` |
| `attempt` | intent | int, 1-based sends for this request, SDK resends and redirect hops included | recording transport | `3` |
| `entry_point` | op, standalone refusal | str | entry point | `"batch_chat"`, `"harvest_batch_chat"`, `"balance"`, `"build"` |
| `launch_point` | op | str | today's logic (`usage_callback.py:129-136`) | `"evals.run_judge"` |
| `route` | op, intent | str, provider value | registry | `"openrouter"` |
| `model` | intent | str, the model the request names after every override | built request parameters | `"z-ai/glm-5"` |
| `destination_host` | intent | str, from the actual request URL of this hop | recording transport | `"openrouter.ai"`, `"in-process"` |
| `processors` | intent | list of jurisdictions that may read or store the payload, or `["unknown"]` | section 6, rule 2 | `["us"]` |
| `retention` | intent | `none` / `retains` / `unknown` | section 6, rule 2 | `"none"` |
| `facts_source` | intent | `registry` / `declared` / `observed` | section 6, rule 2 | `"declared"` |
| `data_class` | op; intent when the send has no operation or its class differs from the operation's (a `control` poll inside a batch) | `personal` / `nonpersonal` / `public` / `synthetic` / `control` | caller declares; resolved per section 7 | `"public"` |
| `class_source` | op; intent wherever it carries `data_class` | `call` / `service` / `process` / `fallback` / `library` | resolver | `"call"` |
| `residency_need` | op | list of jurisdictions or null | caller declares | `["us"]` |
| `coverage` | op, intent | `observed` / `unobserved` / `external` (section 8) | recording boundary | `"observed"` |
| `bytes_attempted` | intent | int or null: request body length when known before sending | recording transport | `18234` |
| `bytes_sent` | outcome | int or null: the body length only when the transport itself established that the whole body was written (a response can arrive after a body-write error, so a response alone proves nothing); 0 if no connection opened; null otherwise | recording transport | `18234` |
| `outcome` | outcome, refusal | `ok` / `error` / `timeout` / `rate_limited` / `cancelled` / `refused` | transport or decision point | `"rate_limited"` |
| `error_class` | outcome | str or null | recording transport | `"RemoteProtocolError"` |
| `refusal_rule` | refusal, and outcome in observe mode | str or null (section 6) | decision point | `"prc_class"` |
| `provider_batch_id` | link (submit), op (harvest, which knows it at admission) | str | batch submit and harvest | `"batch_68f..."` |
| `is_test` | op | bool | caller (existing flag) | `false` |

The field is `destination_host`, not `host`: the usage record already uses `host` for the literal `"api"`
(`usage_callback.py:46`).

**Where it is written.** A new module `llm_utils.disclosure` owns one append-only JSONL store per machine, at a fixed
path the deployment provisions before any writer ships (question 6). The intent line is one `O_APPEND` write under a
file lock, checked for a short write, and completed before the send starts (question 4 covers whether it is also
flushed to disk). A short write or a crash mid-line can leave half a line at the end of the file: before each
append, under the same lock, the writer checks that the file ends with a newline and closes an incomplete last line
with one, so the next line stays readable and the reader reports the broken line as one unreadable record. If the
intent write fails, a send to any destination other than an established self destination does not happen: the
operation raises a local `RecordingUnavailable` error and prints one stderr line, and no record of that refusal can
reach the same store (section 17 has every failure case). An outcome write that fails prints one stderr line and the
call's result stands; its intent then reads as unknown. A
consumer may add sinks with `add_disclosure_sink(fn)`; sinks are extra and can never replace the store. No usage
hook or usage callback touches this channel, so no hook can make a send unrecorded.

**Reading it.** `llm_utils.disclosure.read(since=...)` returns operations (with their `link` facts folded in),
attempts with each intent paired to its outcome and unmatched intents marked unknown, and refusals, including one
that stands alone: an admission or build refusal has no intent and may have no usage row, and it must still be
readable. Consumers read through it rather than parsing the file.

## 6. The decision rules

The rules run twice. At admission, once per logical operation, with the facts known then (route, class, residency,
process opt-in), so an obvious refusal sends nothing and reserves no spend. At the recording transport, once per
physical send, with the real request (the effective model, the URL of this hop). A refusal at the transport is
terminal for the whole operation: it is latched on the operation's context, every later send in that operation is
refused without I/O, and the service re-raises the latched refusal instead of whatever the SDK wrapped it in. This
stops an SDK from retrying a policy refusal as if it were a network fault.

1. **Resolve the class** (section 7).
2. **Resolve the effective destination, per send.** From the request actually built and the URL actually reached:
   - the model the request names after `api_params` and per-call overrides, and its weights origin (a new registry
     fact per weights family; an unregistered model id has origin `unknown`);
   - the host of this hop, redirects included. A host the package knows (its own endpoint constants and registry)
     takes that host's facts whatever route was asked for, so a redirect to a known mainland host is `prc`, not
     `unknown`. Any other host is `unknown`;
   - for Bedrock, the region the client actually calls and the profile type of the model id: an in-region id is that
     region; a `us.` profile is the US region set; a `global.` profile is the region set the registry records from
     AWS's documentation, and `unknown` until one is recorded (question 5);
   - for content-reading intermediaries (OpenRouter), the intermediary plus the upstream hosts its account routing
     permits, and the retention that routing guarantees. These are account facts the package cannot see, so they are
     `unknown` unless the deployment declares them (`facts_source=declared`, question 9);
   - `self` only as section 8 establishes it, never from a supplied URL alone.
3. **Verified controls pass.** A library-defined, fixed-purpose, content-free operation (balance lookup, route probe,
   AWS identity check, batch poll, result download or file delete by id) is recorded with class `control` and
   allowed on every route, with or without the PRC opt-in, as today. "Verified" means the operation is one the library
   defines, its URL path is fixed, and the only caller-controlled values in it are ids and keys; a request is never
   `control` just because it has no body. Callers cannot declare `control`.
4. **Self passes when established.** A destination section 8 establishes as self is allowed for every class, subject
   to rule 7.
5. **PRC processors.** If any processor is `prc`, the send is allowed only for `public` or `synthetic` payloads in a
   process with the opt-in. A `personal` or `nonpersonal` payload is refused (`prc_class`) whatever the opt-in says;
   a public payload without the opt-in is refused (`prc_opt_in`, today's rule).
6. **Unknown processors** count as possibly PRC: refused for `personal` and `nonpersonal` (`destination_unknown`),
   and allowed for `public` and `synthetic` only under the opt-in (`destination_unknown` otherwise). This keeps the
   opt-in meaning what it means today: this process may talk to mainland hosts with public data.
7. **Retention and residency.** A `personal` payload to Chinese-origin weights (or weights of unknown origin) needs
   `retention=none` established and every processor in the United States, whether or not the caller declared a
   residency need (the owner's rule names a US host that does not retain); otherwise refused (`retention`, or
   `residency` for a processor outside the US). TypeSafe's existing personal-data check is the same
   rule on that route and stays. A declared `residency_need` must contain every processor's jurisdiction; an
   `unknown` processor fails it (`residency`).
8. **Recording.** The intent write must succeed (section 5); otherwise `RecordingUnavailable`, nothing sent. An
   established self destination proceeds with one stderr line instead (section 17).
9. **Spend** is admitted once per logical operation, at admission (today's `_spend.admit`, `spend_cap` on refusal),
   never per send.
10. **Send**, then write the outcome.

Every refusal writes one `refusal` line before raising, except a recording refusal, which cannot. Rules 5 and 6
raise `PRCEndpointNotAllowed`; rule 7 raises `RetentionPolicyError` for retention and a new
`DestinationRefused(PermissionError)` for residency; rule 9 keeps `SpendCapExceededError`. The Claude API build-time
refusal, in the factory and in the constructor, writes one `refusal` with `entry_point="build"` and rule
`claude_api`.

## 7. The data class

**Vocabulary.** `personal` (anything about a person), `nonpersonal` (private material the caller states holds no
personal data; question 8), `public`, `synthetic`, and `control` (library operations only). The declaration covers the
whole request: system message, images, tool definitions and arguments, and every item of a batch.

**Resolution.** The per-call `data_class=` keyword, else the service's `data_class` (factory keyword), else the
process's `LLM_UTILS_DEFAULT_DATA_CLASS`, else the undeclared default (below). A broader process or service default is
for a launcher that builds every payload it sends from one class; a mixed workload declares each payload where it is
assembled.

**Omission is preserved.** Every wrapper passes "not declared" through as not declared; none turns omission into
"not personal". `TypeSafeService.evaluate`, `aevaluate`, the judge backends' `evaluate` and `judge.evaluate` change
`personal_data: bool = False` to an optional value whose omission means undeclared; `True` maps to `personal` and an
explicit `False` to `nonpersonal`. `LLMBackend` passes the declaration to the service call it makes, and an
`LLMBackend` built on a bare completion function records its operation as `external` (section 8).

**Nesting.** The class lives in the operation's context, so it follows nested entry points, worker pools (the Claude
and Google pools already copy context), `asyncio.to_thread`, tools and retries. An explicit declaration overrides a
service or process default. Two explicit call-level declarations that differ in one chain are a conflict and raise
before anything is sent; the more restrictive one is never taken silently. A batch carries the most restrictive class
of its items; a caller with mixed items splits the batch or declares that class.

**The undeclared default.** Only rules 5, 6 and 7 read the class, so the default matters for PRC routes, unknown
destinations, and personal sends to Chinese-origin weights or to TypeSafe.

| option | what the owner gains | what it costs him |
|---|---|---|
| A. undeclared counts as `personal` | The rule holds without anyone remembering it. | Safety: none lost. Time: each launcher that sends to a PRC route, an undeclared OpenRouter account, or TypeSafe without a declaration adds one keyword or env line, once; until then those calls are refused (loud, not silent). Attention: one review. Money: none. |
| B. undeclared counts as `public` | Nothing breaks. | Safety: the rule rests on caller memory, as today. A forgotten declaration sends personal data to a mainland endpoint. |
| C. refuse every undeclared call, on every route | Every record carries a real declaration. | Time: every consumer edits every call site. Little added safety on US routes. |
| D. the PRC opt-in implies `public` | No new variable. | Safety: a project-level switch decides per-payload questions, which the rule forbids. |

Recommendation: A (question 1). Every op line carries `class_source`, so an audit can count how many calls rode on a
default rather than a call-level declaration.

## 8. Recording boundaries and coverage

One logical operation is opened at every public entry point: `chat`, `achat`, `batch_chat`,
`batch_chat_with_logprobs`, `chat_structured`, `submit_batch_chat`, `batch_chat_status`, `harvest_batch_chat`,
TypeSafe's `evaluate` and
`aevaluate`, `get_account_status`, the route probes, and service construction where it can refuse. Today's
`_spend_guard` becomes this admission wrapper and is applied to every one of these, which brings Claude's and Google's
`chat` under the spend cap. A nested entry point joins the enclosing operation instead of opening a new one. A send
that arrives with no context (a caller using an exposed SDK client directly) is still recorded and decided, with
`call_id` null and its class resolved by the fallback (`class_source=fallback`, so `personal` under option A),
both written on the intent line since there is no op line; the transport never mints a fresh `call_id`, which would split retries and drop
restrictions.

The recording transport wraps each transport invocation, not request and response event hooks: an event hook never
fires its response half when a partial upload is reset, and a response that starts well can still fail while its
stream is read. The wrapper writes the intent before the transport call, and writes the outcome when the call raises,
is cancelled, or returns and its response stream is closed.

| adapter | operations | boundary | coverage |
|---|---|---|---|
| OpenAI family (OpenAI, xAI, DeepSeek, Z.AI, Moonshot, OpenRouter, SLURM) | realtime, structured, files and batches | a wrapping transport on the HTTP client the package builds, for whichever HTTP library the installed SDK uses (the rule `_no_keepalive_async_http_client` already applies), sync batch client included | observed, SDK resends and redirects included |
| Anthropic | realtime, streams, batches | a package-built HTTP client handed to the SDK (today the SDK builds its own) | observed |
| Google | realtime, batches | package-built sync and async clients injected through the SDK's HTTP options (the installed SDK accepts both); the package builds with an API key, not the Vertex mutual-TLS path that ignores them | observed |
| TypeSafe | evaluate | the package's own client | observed |
| Bedrock | converse, batch | botocore's request events (event names unverified); region from the resolved endpoint | observed once the events are confirmed |
| balance lookups, route probes, AWS identity check | control | the same wrapping transport, or botocore events | observed |
| local in-process models | generation | the op line; one intent and outcome with `destination_host="in-process"`, no bytes | observed |
| local model download from a model hub | secondary send (model id, token) | the hub client's transport, if it can be wrapped (unverified) | a stated gap until then |
| provider-executed tools (web search, URL fetch at the provider) | forwarding by the provider | the provider's processor set must include the tool hops; otherwise `unknown` and rule 6 applies | hops `unobserved` |
| SDK-run tools (the Google SDK's automatic function calling, MCP tool sessions) | caller code and secondary sends inside the SDK | the package turns automatic function calling off unless the caller enables it (whether it is on by default is unverified); a caller tool executor joins the operation's context | caller tool sends `external` |
| providers registered with `register_provider`, `LLMBackend` on a bare function | anything | the op line from the admission wrapper; sends are observed only if built on the package's client factory (`llm_utils.disclosure.http_client()`) | `external` otherwise |
| services a consumer layers on top (CLI-backed, subprocess) | anything | outside this package | a gap until that boundary writes records with the same field names |

**Self-hosting.** A SLURM or local endpoint counts as `self` only when the deployment declares it: a list of
self-hosted endpoints (hosts or networks) and the jurisdiction where that hardware sits, read from the environment.
A URL a server manager returns that is not on the list is resolved like any other host under rule 2: a host the
package knows keeps that host's facts (a manager returning a known mainland URL is `prc`) and any other is
`unknown`, so a manager pointing at an outside host cannot make a personal request look self-hosted. A declared `residency_need` is checked against the declared placement.

## 9. Batches

A batch has two logical operations, possibly on different machines and days, joined by a persisted identity.

- **Submit.** One op line. Its sends are separate attempts: for OpenAI the file upload (whose bytes are the whole
  batch file) and the batch create; for Claude and Google the one inline create carrying every item. The provider's
  batch id arrives after the op line is written, so the submit appends a `link` line with it.
- **Harvest.** One op line whose `parent_call_id` is the submission's `call_id`, found by `provider_batch_id` in the
  store; when the submission ran on another machine, the reader joins by `provider_batch_id` instead. Polls,
  downloads and deletes are `control` attempts under the harvest.
- **Cost.** Only usage records carry cost. Item usage records carry the harvest's `call_id` and the provider batch id;
  attempts carry none. The reader sums item usage per `call_id` before it joins usage to attempts, so two items and
  three attempts give one cost figure for the operation, never six rows.

## 10. Pairing with the call ledger

The disclosure store and a consumer's call ledger have different grains. The ledger (owned by a private consumer)
holds one row per logical call with attribution and cost; the store holds attempts. They share one key.

| field family | owner | where it lives |
|---|---|---|
| destination host, processors, retention, class, class source, residency need, bytes, per-attempt outcome, refusal rule, attempt identity | llm_utils | the disclosure store only |
| repo, task, session, launch-point attribution, cost, tokens, logical status | the call ledger's owner | the call ledger only |
| `call_id` | llm_utils mints it | both: the one join key |

The usage record gains `call_id`. The store is the one authoritative copy of each attempt and is enumerable per
machine on its own, without starting from usage rows, because a process with no usage callback, or with a hook that
replaces it, still writes attempts. The ledger owner's read surface presents the disclosure fields by joining,
including attempts with no usage row, refusals that stand alone, and machines whose store could not be read. Whether the ledger also copies the
fields is question 3. The joined estate check over this store and the other boundaries' records (device transfers,
mail crossings) belongs to the owner's audit layer; those boundaries write their own records with the same field
names.

## 11. Migration in small steps

Readers and the store come first, writers next, enforcement last. Consumers that track the main branch pick up
intermediate commits on a dependency refresh; consumers that pin a version are exposed at their upgrade. Tests run in
CI after the push; none run locally (owner rule).

1. **Schema and reader.** `llm_utils.disclosure` with the record schema, the reader and the store path rule; nothing
   writes. Readback: an offline test reads a fixture with a matched pair, an unmatched intent and an op line, and gets
   one attempt, one unknown attempt and the op.
2. **Consumers and store (outside this repo).** The deployment provisions and declares each machine's store; the call
   ledger's owner ships a reader that accepts `call_id` and joins the store, and hook adapters that pass `call_id`
   through. Readback: the consumer's scratchpad smoke script, never committed.
3. **Writers, observe mode.** The admission wrapper on every entry point, the recording transports, intent and
   outcome lines, op lines, batch identity, `call_id` on the usage record. No new refusal: where a rule would refuse,
   the outcome line carries `refusal_rule` and the send proceeds; a failed intent write warns. Spend stays as today.
   Readback: a stub transport answering 429, 429, 200 yields three attempts with one `call_id`, attempts 1 to 3,
   outcomes `rate_limited`, `rate_limited`, `ok`; a stub that resets mid-upload yields an attempt with outcome `error`
   and `bytes_sent` null.
4. **Declarations.** `data_class` and `residency_need` keywords, the optional `personal_data` through TypeSafe and the
   judge layer, conflict detection, the self and account-fact declarations. The callers that observe mode shows would
   be refused declare their classes, and the deployment declares its self endpoints and account facts. Readback: a
   judge call with `personal_data=True` on a fake PRC route yields an op line with class `personal` and
   `class_source=call`.
5. **Enforcement, MAJOR release.** The rules of section 6 refuse; the recorder rule refuses; every entry point is under
   the spend cap. Affected: undeclared calls to PRC routes in opted-in processes, undeclared TypeSafe calls, personal
   calls through an undeclared OpenRouter account or a `global.` Bedrock profile without a recorded region set,
   self-hosted endpoints not declared, and any non-self send on a machine whose store is not writable. Balance polls
   to PRC routes keep working without the opt-in. Readbacks: a fake PRC route with an undeclared class raises, writes
   one `refusal` with rule `prc_class`, and the stub transport saw zero requests; a balance lookup on a PRC route
   without the opt-in passes and writes a `control` attempt; an unwritable store raises `RecordingUnavailable` with
   zero requests.
6. **CHANGELOG and release tag.**

## 12. Open questions for the owner

1. **Undeclared default.** Recommendation: personal (option A). A broader process default only for a launcher that
   builds every payload from one class. Gain: the mainland rule holds without memory. Cost: a few launchers add one
   declaration each, and are refused loudly until they do.
2. **Recorder unwritable.** Refuse every non-self send when the intent line cannot be written, or send with a
   warning? Recommendation: refuse. Gain: no send ever leaves without a line. Cost: a full disk or a missing store
   stops API calls on that machine until fixed.
3. **Ledger shape.** The ledger joins the store through `call_id` in its read surface, or copies the disclosure field
   families into its own rows? Recommendation: join. Gain: one authoritative copy per attempt, no second truth to
   reconcile, attempts without usage rows still visible. Cost: the read surface must read the store, and report a
   machine whose store it cannot read.
4. **Crash gap.** Recommendation changed: write the intent before the send (the design above). The remaining choice is
   its durability: a completed write, which survives a process crash, or a flush to disk per send, which also
   survives power loss. Recommendation: completed write. Gain: no disk flush on the hot path of a thousand-request
   batch. Cost: a power loss can lose the last lines, which the unmatched-intent rule cannot show.
5. **Bedrock `global.` inference profiles.** Recommendation changed: record in the registry the region set AWS
   documents for each `global.` profile and evaluate sends against it; until that is recorded, the profile's
   processors are `unknown`, so personal and residency-bound sends to it are refused. The earlier `multi` value is
   dropped: it settled nothing. Gain: no personal send rests on an unverified region claim. Cost: one documentation
   read per profile, and the Fable 5.2 Bedrock row is refused for personal payloads until it is done.
6. **Store home.** Recommendation changed: one fixed per-machine path (the XDG state default) that the deployment
   provisions and declares as a store before any writer ships; the environment override is honored only for tests.
   Gain: a reader can always find every machine's attempts. Cost: a process cannot choose its own store.
7. **Content-free requests.** Recommendation changed in part: record verified library controls as `control`, and keep
   today's exemption that lets balance monitors run without the PRC opt-in. Gain: the record shows which accounts talk
   to which hosts, and no monitor breaks. Cost: a few extra lines per poll.
8. **Class vocabulary.** Recommendation changed: start with `personal`, `nonpersonal`, `public`, `synthetic` and
   library-only `control`. Existing callers already state "not personal" about private material that is not public;
   `nonpersonal` lets that stay truthful, and it is refused on mainland and unknown destinations. Gain: no caller has
   to call private material public. Cost: one more value to explain.
9. **Account facts (new).** OpenRouter's upstream hosts and retention depend on the account's routing policy, which
   the package cannot read. May the deployment declare them (for example "zero-retention routing on, mainland
   providers excluded"), with records marked `facts_source=declared`? Recommendation: yes, one declaration per
   account in the deployment's environment. Gain: the US non-retaining route for Chinese-origin weights keeps working
   for personal payloads. Cost: the package trusts a statement it cannot check; a wrong declaration is the operator's
   error, visible in every record that relied on it.

## 13. Deliberately not built

- Nothing in this change: no code, config, test or CHANGELOG edit.
- No content, no content hash, no headers, no keys in any record.
- No payload classifier. The class is declared by the caller; judging the payload stays the caller's job.
- No OpenTelemetry exporter, no proxy or gateway, no third-party logging service.
- No change to SDK retry counts. Recording makes SDK resends visible; whether to turn them off is a separate choice.
- No retention, rotation or archive for the store; that is the deployment's data lifecycle.
- No records for sends made outside this package; those boundaries write their own with the same field names.
- No joined estate view; that is the owner's audit layer.

## 14. Unverified points carried into the build

- Botocore's event names for Bedrock request and response.
- Whether the Google SDK enables automatic function calling by default when tools are passed.
- Whether a model hub client's transport can be wrapped.
- The region set behind each `global.` Bedrock profile.
- Every survey claim in section 3.

## 15. Review record

A code review of the first draft (commit 55cd9bd) raised nine findings, citation corrections and a rollout
correction. Each was checked against the code before a verdict.

1. Destination host does not establish processor or retention: accepted. Section 6 rule 2 (effective model, redirect
   hops against known hosts, Bedrock region and profile, intermediaries, account facts), rules 6 and 7, question 5
   rewritten (`multi` dropped), question 9 added.
2. Class lost through wrappers: accepted. Section 7 (omission preserved, explicit personal survives nesting,
   conflicts raise, `control` library-only, whole-request declaration, batch most-restrictive), question 8 revised.
3. Writable handle does not guarantee a record: accepted. Section 5 (intent before I/O, outcome under the same
   `attempt_id`, unmatched means unknown, `RecordingUnavailable`), section 6 rule 8, questions 2 and 4 revised.
4. Admission wrapper misses entry points and could reserve spend twice: accepted. Section 8 (one operation at every
   public entry point, Claude and Google `chat` included, no fresh id at the transport), section 6 rule 9 (spend once).
5. Event hooks cannot establish outcomes or bytes: accepted. Section 8 (wrapped transport invocation and stream
   lifecycle, Google client injection confirmed, service-loop fallback removed), section 6 (refusals latched and
   terminal), section 5 (`bytes_sent` may be null).
6. Pluggable services and secondary destinations escape: accepted. Section 8 coverage table (registered providers,
   bare-function backends, SDK tools, provider tools, model downloads, consumer-layered services as stated gaps).
7. `self` trusted from configuration; controls refused: accepted. Section 8 "Self-hosting" (declared endpoints and
   placement), section 6 rule 3 (verified controls keep today's exemption), question 7 revised.
8. Batch identities differ: accepted. Section 9 (submit and harvest operations joined by `provider_batch_id`, cost
   only in usage records), section 7 (most restrictive item).
9. Ledger join drops records: accepted. Section 10 (store enumerable on its own, read surface shows attempts without
   usage rows and unreadable machines, joined check assigned to the audit layer), section 11 (readers first),
   question 3 revised. Whether the ledger also copies fields stays the owner's question 3.
- Citation corrections: accepted after checking each. Section 2 rewritten: retries leave a warning and no durable
  usage row; the PRC gate covers only guarded entry points; several personal-data keywords exist; the exception's
  export line; the constructor's Claude gate; batch polls go through the SDKs; TypeSafe's retention refusal applies
  on a US route (section 7's option table). The joined view was assigned to the wrong owner in the first draft;
  section 10 corrects it. Cross-repo citations moved to the private consumer record.
- Rollout correction: accepted. Section 11 reordered: schema and reader, consumers and store, writers in observe
  mode, declarations, enforcement.

**Fixes-only review (the second and last round, same day).** It found the first round's fixes sound in direction and
asked for these changes, all made in this text:
- Finding 1: rule 7 now requires US processing for personal data on Chinese-origin weights even with no declared
  residency need.
- Finding 3: an incomplete last line is closed before the next append and read as one unreadable record (section 5).
- Finding 4: `batch_chat_status` joins the entry-point list (section 8).
- Finding 5: `bytes_sent` is a number only when the transport established the whole body was written (section 5).
- Finding 8: a `link` line carries the provider's batch id after the op line; item usage is summed per operation
  before the join (sections 5 and 9).
- Finding 9: the reader returns refusals that stand alone (sections 5 and 10).
- New contradictions closed: a known mainland host keeps its jurisdiction when a server manager returns it
  (section 8); `fallback` is a class source, and an intent carries class and source when it has no operation or
  differs from it (sections 5 and 8); a standalone refusal may carry `entry_point` (section 5); the overview's
  guarantee is scoped to observed transports under enforcement (section 4).

## 16. Settled choices and rejected alternatives (one line each)

Each line is a choice the design makes, its reason, and what it rejects.

- **Per-call runtime records, not static edge declarations.** A declaration says what may flow, a record says what
  did. Rejected: declaring each edge ("this repo may call that route") once in config, which the earlier
  cross-examination of this question settled against.
- **One record per physical send, not per logical call.** A retry or SDK resend discloses the body again. Rejected: one
  row per call with a retry count, the LiteLLM and usage-ledger grain, which hides resends to another hop.
- **Intent before the send, outcome after.** A crash after the body left still leaves a line. Rejected: one row after
  the call ends, which is lost on a crash and misses a reset mid-upload.
- **No content, no content hash.** A short personal text can be confirmed by hashing guesses. Rejected: hashing
  prompts for deduplication or audit matching.
- **Wrap the transport invocation.** It sees SDK resends, redirect hops and stream failures. Rejected: HTTP event hooks,
  whose response half never fires on a reset upload, and recording in the service loop, which cannot see SDK resends.
- **Its own channel, beside the usage hook and callback.** The usage hook replaces the callback, so a hook could
  silence it. Rejected: extending the usage record into the disclosure record.
- **The store lives in llm_utils, not in the call ledger.** The package never imports a consumer (4ca31bf removed that
  import). The ledger's writer rule is "recording never breaks the caller", which is the opposite of a fail-closed
  disclosure rule. Rejected: writing disclosure rows into the consumer's ledger.
- **The ledger joins by `call_id`, it does not copy fields.** One authoritative copy per attempt, at the attempt
  grain. Rejected: ledger columns for host, jurisdiction, class, bytes, outcome and retry identity (question 3).
- **The caller declares the class.** Only the caller knows what the payload is. Rejected: a payload classifier in the
  transport, which guesses and must read content.
- **An undeclared class counts as `personal`.** The rule then holds without anyone remembering it. Rejected: options
  B, C and D in section 7's table.
- **An unknown destination counts as possibly PRC.** Unknown hosts include mainland ones. Rejected: treating an
  unregistered host as US.
- **The PRC opt-in stays per process, and the class is decided per payload.** A process switch cannot know each
  payload. Rejected: letting the opt-in imply `public` (option D).
- **Established self passes every class.** Data on the owner's own hardware, at its declared placement, leaves no
  jurisdiction. Rejected: trusting any URL a server manager returns as self.
- **Spend is admitted once per logical operation.** A resend is not a new purchase decision. Rejected: a spend
  reservation per send, which double-counts retries.
- **No third-party tool.** The surveyed tools record no jurisdiction or class, lean toward content, and two add a
  destination (section 3). Rejected: adopting any of them as a dependency.
- **Readers first, enforcement last.** Observe mode shows who would be refused before anyone is. Rejected: one release
  that adds writers and refusals together.

## 17. When recording itself fails (every case in one place)

The disclosure store fails closed for sends that leave the machine and open for everything else, because a send with
no line is the one thing this design exists to prevent.

| failure | enforcement mode | observe mode |
|---|---|---|
| intent write fails (store missing, unwritable, disk full, lock timeout, short write), send to a non-self destination | refused before any I/O: `RecordingUnavailable`, one stderr line, nothing sent | one stderr line, the send proceeds |
| intent write fails, send to an established self destination (in-process model, declared self endpoint) | the send proceeds, one stderr line: nothing leaves the owner's hardware | the same |
| outcome write fails | the result stands, one stderr line; the reader shows the intent as an attempt with unknown outcome and bytes | the same |
| refusal line cannot be written | the refusal still raises; one stderr line names the rule; a store that refuses its own refusal line also refuses every non-self send (the first row) | the same |
| op or link line cannot be written | an operation to a non-self destination is refused before any send, because its sends' intents go to the same store and would fail too; a `link` failure after the provider accepted a batch keeps the provider batch id in the stderr line, and the harvest's op line carries it again | one stderr line, the operation proceeds |
| an added sink (`add_disclosure_sink`) raises | ignored after one stderr line per process; sinks are extra and never gate a send | the same |
| a power loss | a completed write can lose the last lines; the unmatched-intent rule cannot show those (question 4) | the same |
| the reader meets a broken line or an unreadable store | the broken line is one unreadable record; an unreadable store is a warning naming the machine, never an empty result | the same |

The call ledger's own failure is a different matter: a missing ledger row loses cost and attribution, never a
disclosure, so the ledger keeps its rule that recording never breaks the caller (section 18).

## 18. The split with the call ledger's paired task

The paired ledger task (in the call ledger owner's repo; its number is in the private consumer record) was written
before this design. It asked for disclosure fields as new ledger columns, in the ledger's schema, its status surface
and its public call reader, and for the behavior when recording fails. With the join recommended in question 3, that
task becomes smaller. The ledger owner's own redesign already keeps the call ledger for usage and cost and moves each
agent call's outcome elsewhere, so a disclosure copy in the ledger would cut across it.

| work | owner | notes |
|---|---|---|
| record schema, the per-machine store writer, `llm_utils.disclosure.read`, recording transports, the admission wrapper, the decision rules, refusal lines, recording-failure behavior (section 17) | llm_utils | sections 5 to 9 and 11 |
| `call_id` on the usage record handed to the usage hook and callback | llm_utils | additive; an older ledger drops it unseen, because its usage adapter selects named fields |
| `call_id` as one new call-ledger field, accepted by the ledger's row builder (which refuses unknown fields today) and selected by its usage adapter | the ledger's owner | the only schema change; ships before or with llm_utils' writers (section 11 step 2) |
| the ledger's public call reader and status surface show disclosure facts by joining the store through `llm_utils.disclosure.read` on `call_id`: attempts with no usage row, refusals that stand alone, and a machine whose store it cannot read (as a warning) | the ledger's owner | its reader already returns warnings; it reads the store only through llm_utils' reader, never by parsing the file |
| the ledger's own recording-failure behavior | the ledger's owner | unchanged: recording never breaks the caller, because the disclosure guarantee lives in the store |
| provisioning and declaring each machine's store path, self endpoints and account facts | the deployment (device layer and data declaration) | questions 6 and 9 |
| the joined estate check across this store and the other boundaries' records | the owner's audit layer | section 10 |

If the owner chooses to copy fields into the ledger (question 3 answered "copy"), the second and third rows grow to
the field families of section 10's table, and the ledger must say which copy wins when they disagree; this design
recommends against it.

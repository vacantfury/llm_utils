# Disclosure record per provider call: design proposal (llm_utils t27)

Date: 2026-11-30. Status: proposal for the owner's review. Nothing is built: no code, config or test changes.
Home: this repo's AGENTS.md names no home for dated design proposals, so this file sits where the brief placed it.
Paired task: agent_manager t274 (call ledger fields). Waiting on this design: courier t109, audit t41.

## 1. The problem in one example

A script asks a model to summarize a note about a friend. It picks the Z.AI route because that route is cheap.
The process has the mainland-endpoint opt-in set, because it also runs public evals. The note goes to a
mainland-China endpoint. Nothing stops it, because the opt-in is per process, not per payload. Nothing records it
either. If the first two sends hit rate limits and the third succeeds, there is no record that three sends left.

## 2. What exists today

- Usage recording is optional. `usage_callback.report` returns without building anything when no callback is
  registered (`src/llm_utils/usage_callback.py:122-124`). The task's pointer `call_ledger.py:3` is stale: commit
  4ca31bf removed that file and replaced it with this callback.
- A custom usage hook replaces the callback. `_record_usage` calls the hook, else the callback, never both
  (`src/llm_utils/base_llm_service.py:389-405`). A hook without `status`/`error_class` keywords never sees a
  failure at all (`base_llm_service.py:440-447`).
- Failures are written once, after retries. `_record_failure` records "the final outcome ... after any retries"
  (`base_llm_service.py:414-423`). A rate-limited attempt that is retried leaves no trace (`openai_service.py:224-248`,
  `_retry_rate_limit_sync` and `_async` at `base_llm_service.py:575-631`).
- Hidden attempts exist. The OpenAI and Anthropic clients are built without `max_retries`
  (`openai_service.py:125-128`, `claude_service.py:78`), so the SDKs retry on their own. The code says so: "the SDK's
  retry resends a request that was already sent" (`openai_service.py:55-56`). llm_utils sees none of these.
- The PRC gate is per process, not per payload. `_spend_guard` calls `require_prc_allowed` before every paid entry
  point (`base_llm_service.py:214-224`); the opt-in `LLM_UTILS_ALLOW_PRC_ENDPOINTS=1` declares the whole process
  public or synthetic (`prc_endpoint_policy.py:1-14, 36-44`). A refusal raises and writes nothing.
- Jurisdiction is a registry fact per provider: `us`, `prc` or `self` (`llm_model.py:67-97`). Local and SLURM are
  `self`. It is never checked against the host a request actually reaches. Endpoint URLs: `constants.py:61-70`.
- A per-call personal-data declaration exists once: `TypeSafeService.evaluate(..., personal_data=False)` refuses
  personal data without a zero-retention statement (`typesafe_service.py:284-300`). Its default is "not personal".
  `RetentionPolicyError` is exported for it (`exceptions.py:68`).
- The Claude API gate refuses at service build time (`llm_service_factory.py:209`) and writes nothing.
- Content-free requests (balance lookups, route probes, batch polls) go through `_bearer_get`
  (`openai_compatible_services.py:36`) and `routes.py` and are never recorded.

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

## 4. The record

One record per wire attempt, and one per refusal. Never content, never a hash of content, never headers or keys.

| name | type | who sets it | example |
|---|---|---|---|
| `record_id` | str (uuid hex) | llm_utils writer | `"5b0c9e..."` |
| `ts` | str, ISO 8601 UTC, attempt end | llm_utils writer | `"2026-11-30T15:02:11Z"` |
| `call_id` | str (uuid hex), one per entry-point call | admission wrapper | `"a41f..."` |
| `request_index` | int, position in the batch (0 for `chat`) | service request loop | `17` |
| `attempt` | int, 1-based wire sends for this request, SDK resends included | transport hook | `3` |
| `entry_point` | str | admission wrapper | `"batch_chat"`, `"submit_batch_chat"`, `"balance"`, `"build"` |
| `launch_point` | str | llm_utils (today's logic, `usage_callback.py:129-136`) | `"evals.run_judge"` |
| `route` | str, provider value | registry | `"zai"` |
| `model` | str | registry | `"glm-5"` |
| `destination_host` | str, from the actual request URL | transport hook | `"api.z.ai"`, `"in-process"` |
| `jurisdiction` | `us` / `prc` / `self` / `unknown` | llm_utils: route fact, checked against the host | `"prc"` |
| `data_class` | `personal` / `public` / `synthetic` / `control` | caller declares; llm_utils resolves | `"public"` |
| `class_source` | `call` / `service` / `process` / `fallback` / `content_free` | llm_utils | `"call"` |
| `residency_need` | list of jurisdictions or null | caller declares | `["us"]` |
| `bytes_attempted` | int, request body length built | transport hook | `18234` |
| `bytes_sent` | int or null: body length once written; 0 if refused or never connected; null if unknown | transport hook | `18234` |
| `outcome` | `ok` / `error` / `timeout` / `rate_limited` / `refused` | transport hook or decision point | `"rate_limited"` |
| `error_class` | str or null | transport hook | `"RateLimitError"` |
| `refusal_rule` | str or null (section 5) | decision point | `"prc_personal"` |
| `is_test` | bool | caller (existing flag) | `false` |

The field is `destination_host`, not `host`: the usage record and the call ledger already use `host` for the literal
`"api"` (`usage_callback.py:46`).

**Where it is written.** A new module `llm_utils.disclosure` owns one append-only JSONL file per machine: the path
in `LLM_UTILS_DISCLOSURE_LOG`, else `$XDG_STATE_HOME/llm_utils/disclosure.jsonl` (XDG's default state folder). One
line per record, one `O_APPEND` write under a file lock, the same writer rule agent_manager's ledger uses. A
consumer may add sinks with `add_disclosure_sink(fn)`; sinks are extra and can never replace the file. No usage
hook or usage callback touches this channel.

## 5. The refusal rule and the decision order

Rules, in the order applied at the admission wrapper (per entry-point call) and again at the transport hook (per
wire attempt, with the real host):

1. **Resolve the class.** The per-call `data_class=` keyword, else the service's `data_class` (factory keyword),
   else the process's `LLM_UTILS_DEFAULT_DATA_CLASS`, else the fallback (section 6). Requests that carry no payload
   (balance, probe, batch poll) are `control`.
2. **Resolve the destination.** Jurisdiction from the route. At the wire, if the request host is not one the route
   declares (its base URL, its Bedrock region endpoint, the configured local or SLURM endpoint), jurisdiction becomes
   `unknown`. This catches an endpoint override from the environment or a redirect.
3. **Self routes pass.** `self` (local, SLURM) is allowed for every class (`llm_model.py:67`). Go to rule 8.
4. **PRC and personal: refuse** (`prc_personal`). The process opt-in does not lift it. This is the owner's rule on
   mainland-China endpoints: judge the payload, not the project.
5. **PRC without the process opt-in: refuse** (`prc_opt_in`). Today's rule, kept.
6. **Unknown destination and personal: refuse** (`destination_unknown`). A declared `residency_need` that does not
   contain the destination's jurisdiction: refuse (`residency`).
7. **Recorder not writable, destination not self: refuse** (`record_unwritable`). Checked as "the file handle is
   open and writable", which is cheap.
8. **Spend cap admission** (today's `_spend.admit`): refuse (`spend_cap`).
9. **Send.** After the attempt ends (in a `finally`), write its record.

Every refusal writes one record (`outcome=refused`, `bytes_sent=0`) before raising. Rules 4 and 5 raise
`PRCEndpointNotAllowed`; rules 6 and 7 raise a new `DestinationRefused(PermissionError)`; rule 8 keeps
`SpendCapExceededError`. The Claude API build-time refusal writes one record with `entry_point="build"` and rule
`claude_api`.

## 6. The undeclared-class default

Only rules 4 and 6 read the class. So the default matters only for PRC routes and unknown destinations; a US route
behaves the same under every option.

| option | what the owner gains | what it costs him |
|---|---|---|
| A. undeclared counts as `personal` | The rule holds without anyone remembering it. | Safety: none lost. Time: each launcher that uses a PRC route adds one env line or keyword, once; until then its PRC calls are refused (loud, not silent). Attention: one review. Money: none. |
| B. undeclared counts as `public` | Nothing breaks. | Safety: the rule rests on caller memory, as today. A forgotten declaration sends personal data to a mainland endpoint. |
| C. refuse every undeclared call, on every route | Every record carries a real declaration. | Time: every consumer and research repo edits every call site. Little added safety on US routes. |
| D. the PRC opt-in implies `public` | No new variable. | Safety: a project-level switch decides per-payload questions, which the rule forbids. |

**Recommendation: A**, plus the process-level declaration `LLM_UTILS_DEFAULT_DATA_CLASS=public` for launchers whose
whole workload is public (research evals, judge sweeps). Every record carries `class_source`, so an audit can count
how many calls rode on a default rather than a call-level declaration. TypeSafe's `personal_data=False` default
(`typesafe_service.py:284`) folds into the same rule: its keyword maps to `data_class`, undeclared means personal,
and it stays allowed on its US route unless the zero-retention check refuses it.

## 7. How every attempt, retry and refusal is covered

- **Every wire attempt.** The transport hook sits on the HTTP clients llm_utils builds: httpx2 event hooks on the
  OpenAI sync and async clients, the SLURM client, TypeSafe, route probes and `_bearer_get`; the Anthropic client
  given an httpx2 client built the same way; botocore's send events for Bedrock (event names unverified). Each SDK
  resend is a separate request through the same client, so it gets its own record and `attempt` increments.
- **Context.** The admission wrapper (today `_spend_guard`) sets a context variable with `call_id`, class, residency
  need, entry point and launch point. Each service's per-request coroutine sets `request_index`. asyncio tasks and
  `asyncio.to_thread` copy the context. A request that arrives with no context (a bare thread pool) is still
  recorded and still decided: class `fallback`, a fresh `call_id`.
- **Retries.** Rate-limited attempts write `outcome=rate_limited`; the retry is the next `attempt`. Nothing waits for
  the final outcome. `_record_failure` keeps its current job (one usage row per failed call).
- **Refusals.** Written at the decision point, before the raise, for every rule in section 5.
- **Usage hooks.** Untouched and irrelevant: `set_usage_hook` and `set_usage_callback` keep their spend role, and the
  disclosure channel is separate, so a hook can no longer make a call unrecorded.
- **Batches.** The upload is one attempt whose bytes are the whole batch file, with the call's class. Status polls
  and the harvest download are `control` attempts. Batch items have no wire attempts of their own.
- **In-process local models.** One record per generation, `destination_host="in-process"`, `jurisdiction=self`,
  `bytes_sent=0`.
- **Google.** Whether the google-genai client accepts an injected HTTP client is unverified. If it does not, its
  records are written in the service loop (`google_service.py:195-213`). Then SDK-internal resends on that route
  stay invisible, and its `attempt` counts only llm_utils' own sends.
- **Known gap.** A process killed mid-attempt loses that attempt's record. Refusals do not have this gap: they are
  written before anything is sent. See question 4.

## 8. Pairing with agent_manager's call ledger

The two records have different grains. The call ledger holds one row per logical call, written after retries,
with attribution and cost (`agent_manager config/agent_manager.yaml:886-890`); it rejects unknown fields
(`agent_manager src/agent_manager/fleet/ledger.py:58-64`) and already allows `status=refused` (`:910`). The
disclosure record holds one row per wire attempt.

| field family | owner | where it lives |
|---|---|---|
| destination host, jurisdiction, class, class source, residency need, bytes, per-attempt outcome, refusal rule, retry identity | llm_utils | the disclosure file only |
| repo, task, session, census launch point, cost, tokens, logical status | agent_manager | the call ledger only |
| `call_id` | llm_utils mints it | both: the one join key |

So the usage record gains one field, `call_id`, and the ledger gains one field, `disclosure_call_id`. agent_manager's
status surface and `read_calls` join on it and read the disclosure file for the rest. A refused call also produces a
usage record with `status=refused`, so the ledger counts it; the rule's name stays in the disclosure record only.
This is narrower than t274's text, which lists all six field families for the ledger; see question 3. courier's
joined view (the handoff's shape) reads disclosure files from llm_utils and, later, devices.

## 9. Migration in small steps

Each step lands alone. Tests run in CI after the push; none run locally (owner rule).

1. **Writer only.** Add `llm_utils.disclosure`: record builder, file writer, sink list. Nothing calls it.
   Readback: an offline test writes one record to a temp file and reads back exactly the section 4 field set.
2. **Context and declaration.** The admission wrapper mints `call_id` and sets the context; paid entry points and
   the factory accept `data_class` and `residency_need`. One record per entry-point call, nothing refused.
   Readback: a fake service call yields one record carrying the declared class and `class_source=call`.
3. **Transport hooks.** Per-attempt records from each client. Readback: a stub transport answering 429, 429, 200
   yields three records with one `call_id`, attempts 1 to 3, outcomes `rate_limited`, `rate_limited`, `ok`.
4. **Refusal rules 4, 6, 7 and the default.** MAJOR release, because undeclared PRC calls in opted-in processes now
   fail. Readback: a fake PRC route with an undeclared class raises, writes one `refused` record with rule
   `prc_personal`, and the stub transport saw zero requests; a `self` route with `personal` passes.
5. **Usage record `call_id`, CHANGELOG, release tag.** Readback: one call's usage record and its disclosure
   records share `call_id`.
6. **Consumers (outside this repo).** agent_manager t274 adds the join key and the reader; each launcher that uses
   PRC routes sets `LLM_UTILS_DEFAULT_DATA_CLASS=public`; the deployment sets `LLM_UTILS_DISCLOSURE_LOG` to a
   declared store. Readback: one scratchpad smoke script per consumer, never committed.

## 10. Open questions for the owner

1. **Undeclared default.** Recommendation: personal (option A), with the process-level declaration.
2. **Recorder unwritable.** Refuse every non-self send (rule 7), or send with a warning? Recommendation: refuse. A
   full disk then stops API calls, but no send goes unrecorded.
3. **Ledger shape.** One join key (`disclosure_call_id`) or all six field families copied into the ledger as t274
   says? Recommendation: the join key. The grains differ, and copies would be a second truth.
4. **Crash gap.** Add a pre-send intent line, making two lines per attempt? Recommendation: not now; one line per
   attempt, and revisit if an audit finds sends with no record.
5. **Bedrock global inference profiles.** Rows with a `global.` id (for example the Fable 5.2 Bedrock row) may be
   served from any commercial AWS region (unverified), yet the registry marks every Bedrock row `us`.
   Recommendation: a fourth jurisdiction value `multi` for those rows, refused for a `["us"]` residency need and
   allowed for personal data (it is not PRC).
6. **Record file home.** Recommendation: the environment variable with the XDG default; the owner's deployment
   points it at a store its data layer declares.
7. **Content-free requests.** Record balance lookups, probes and polls as `control`? Recommendation: yes; they still
   reveal which accounts talk to which hosts, and they are cheap.
8. **Class vocabulary.** Start with `personal`, `public`, `synthetic`, `control`? Recommendation: yes; add a class
   (for example third-party confidential) only on a named need.

## 11. Deliberately not built

- Nothing in this change: no code, config, test or CHANGELOG edit.
- No content, no content hash, no headers, no keys in any record.
- No payload classifier. The class is declared by the caller; judging the payload stays the caller's job.
- No OpenTelemetry exporter, no proxy or gateway, no third-party logging service.
- No change to SDK retry counts. Recording makes SDK resends visible; whether to turn them off is a separate choice.
- No retention, rotation or archive for the file; that is the deployment's data lifecycle.
- No coverage of calls made outside this package (`claude -p`, devices transfers, courier); those boundaries write
  their own records with the same field names.
- No joined view; that is courier's.

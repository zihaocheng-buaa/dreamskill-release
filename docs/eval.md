# DreamSkill interactive evaluation

Use `dreamskill eval` or `dreamskill_eval.Experiment` to run built-in and third-party methods with the same learning, terminal evaluation and reporting protocol. Use [`EvalEnv`](#public-api) to drive the interactive environment yourself.

## Quickstart outside the repository

The [synthetic summary demo](../examples/external_method/README.md) builds and installs an independent method package alongside the DreamSkill wheel in a Python 3.12 virtual environment. Its deterministic loopback service generates its own dataset. It needs only a dummy key and exercises two methods on two people, with two learning and two terminal sessions per trajectory.

Follow the demo's wheel installation, then start `serve_demo.py` in one terminal. In another terminal in the same working directory, activate the virtual environment and use the generated configuration:

```sh
export NO_PROXY='*' no_proxy='*' SUMMARY_DEMO_KEY=local-summary-demo
dreamskill eval check demo/demo.yaml
dreamskill eval run demo/demo.yaml > demo/run-result.json
run_dir=$(python -c 'import json; print(json.load(open("demo/run-result.json"))["run_dir"])')
dreamskill eval show "$run_dir"
dreamskill eval show "$run_dir" --method my_summary --level 1 --user alex --session alex_T02 --repeat 1 --json
```

Use the [demo YAML template](../examples/external_method/experiment.yaml) when setting up your own experiment. It keeps the dataset and output paths separate, configures the method and simulator endpoints independently, and loads both kinds of method:

```yaml
methods:
  current_session: {}
  my_summary: {entry: "my_lab.summary:SummaryMethod", max_words: 800}
```

Python uses the same plan and artifacts. Run the following in an async function while the demo service is running:

```python
from dreamskill_eval import Experiment, Report

experiment = Experiment.load("demo/demo.yaml")
plan = experiment.check()
if not plan.ok:
    raise ValueError("\n".join(plan.errors))
result = await experiment.run()
report = Report.open(result)
summary = report.to_dict()
item = report.session("my_summary", 1, "alex", "alex_T02", repeat=1)
```

A run starts fresh unless given a previous run directory with `--resume`. In the demo, Alex's correction changes the next reply and the first reply of the next learning session. A temporary correction in the first terminal session stays within that session. Open `item["record"]`, `item["decisions"]` and `item["versions"]` to trace the shared frozen note into the second terminal. The demo's replies, judgments and usage are synthetic.

### Add a method

Install a Python package in the same environment as the wheel. For a method with no cross-session state, put this class in an importable `my_lab/custom.py`:

```python
from dreamskill_eval import Responder, Turn, respond


class ConciseMethod(Responder):
    async def respond(self, turn: Turn) -> str:
        return await respond(
            turn,
            self.resources.model,
            extra_messages=[{"role": "system", "content": "Use concise sentences."}],
        )
```

Add `concise: {entry: "my_lab.custom:ConciseMethod"}` under `methods` and run `check`. For a learning method, the [complete summary implementation](../examples/external_method/src/my_lab/summary.py) shows typed `Settings`, a `version` string, and async `init(settings, resources)`. A method with local prerequisites can declare module names in `requires` and add a synchronous `preflight(settings)` returning a tuple of public diagnostics.

The runner opens a fresh session for each case, submits one visible response per environment turn, and calls `learn_turn` after each successful step, including the last step in learning and terminal sessions. Hold temporary updates on the session. Confirm persistent changes by returning a `Receipt` from `learn_session` after a normally ended learning session. If the learner still reports `pending` after the last learning session, the runner calls `settle()` before freezing once. Every terminal starts from that frozen version. Use `resources.workspace` for personal state and `resources.record` to link decisions to public event refs. Use the shared `respond` helper for the business-tool loop, or use the current turn's tool capability directly.

### Plan and run an experiment

The [full R3 baseline plan](../experiments/l123-r3-baselines.yaml) selects all 150 people from the frozen `DreamSkill-150-r3` release. The nine methods run 1,350 trajectories, with 41,535 learning sessions and 9,684 terminal sessions. The [L3 plan](../experiments/l3-r3-baselines.yaml) selects all 50 tool users from the same release. The [L1 and L2 plan](../experiments/l12-r3-baselines.yaml) uses the identical text levels in `DreamSkill-100-r3`. Choose one full run or two disjoint groups. See the [data handoff](../HANDOFF.md) for installation and the [version manifest](../experiments/l123-r3-baselines.lock.json) for the recorded inputs and code versions.

From the checkout with the [method dependencies and assets](subsystems/eval-methods.md) available in the dedicated SDK environment, check the plan offline.

```sh
if [ -f workspace/eval-sdk/env.sh ]; then source workspace/eval-sdk/env.sh; fi
export PYTHONPATH="$PWD/src"
uv run --offline --locked --no-sync --no-env-file workspace/eval-sdk/.venv/bin/dreamskill eval check experiments/l123-r3-baselines.yaml
```

With an installed wheel, use `dreamskill eval check /path/to/l123-r3-baselines.yaml --dataset-dir /path/to/DreamSkill-150-r3`. Both `check` and `run` verify the public sessions, user cards and rubrics of each selected R3 level by content, including initial tool state on L3. The full plan requires all three levels. For a smaller plan, keep the complete selected levels and use `cases` to select people.

Preflight validates the named release, selection, settings, method declarations and local prerequisites, and prints exact session IDs, adapter versions, expanded options and counts. It reports configuration or dependency errors before model requests or run-directory creation. It does not need model credentials. It imports the declared method and can run its local `preflight` hook, so only load packages you trust.

In a configuration you control, use `cases: all` (the default) or a list of `{level, user_id, terminal_session_ids}`. Omit `terminal_session_ids` to select all terminals for that person. Sessions follow the original order within each person's trajectory, which always keeps all of that person's learning sessions. Relative YAML paths resolve beside the YAML file. `--dataset-dir` and `--output-dir` override those locations and resolve relative to the working directory. With no dataset path in YAML, `DREAMSKILL_EVAL_DATASET_DIR` supplies the release root, otherwise the default is `benchmark/data/<dataset>` in the working directory. Use an output parent outside the release. The full R3 plan writes to `workspace/l123-r3-baselines/runs`. Each level-specific plan writes to its own directory. The general default is `workspace/eval-runs`. The historical `cases: flash-15` selection requires R1 and its [archived configuration](../benchmark/archive/configs/flash-15.yaml.archived).

Every new experiment uses one session limit `K` for all levels, phases, methods and repeats (Q8). Set a positive integer at the top level of YAML with `max_turns: 7`, or use `--max-turns 7` on either `eval check` or `eval run` to override it. Python callers can use `Experiment(..., max_turns=7)` or `Experiment.load(path, max_turns=7)`. With neither override nor YAML value, the limit is 8. Check JSON and `run.json` under `plan.max_turns` show the effective value. Each method turn and sealed environment session carries that value. The environment judges the final allowed reply before deciding whether the session passed or exhausted the limit.

Set separate `models.method` and `models.simulator` entries for OpenAI-compatible Chat Completions endpoints. For each, configure `model` and exactly one reasoning control, keep `stream: false`, and set `base_url` (or supply `OPENAI_BASE_URL`) and the name of the credential variable in `api_key_env`. The reasoning control can be `thinking`, `reasoning_effort`, or `chat_template_kwargs` with a nested `reasoning_effort` and optional `preserve_thinking`. Use different URLs and credential variables when the roles have separate access. Method generation roles share `models.method`. Set the optional `models.rubric_check` with the same fields to give the online Judge its own connection. Otherwise, simulator replies and online checks share `models.simulator`. Online checks drive follow-up messages, stopping decisions and scoring.

All personal agent calls use the model, reasoning mode, sampling settings and output limit from `models.method`. This includes retrieval, learning, repairs, DreamSkill's internal verification judge and SkillOpt's replay judge. The runner rejects conflicting model or reasoning settings and replaces per-call sampling and token limits with the YAML settings. The method temperature defaults to `0.0`. Only the evaluation environment uses `models.simulator` and `models.rubric_check`.

To run a subset, copy the R3 YAML, choose a separate output directory, replace `cases: all` with specific level and user IDs and verify the resulting trajectory count with `dreamskill eval check`.

The R3 plan sets `methods.full_history.max_history_tokens` to 32,768. Full History inserts the most recent learning history that fits this budget, including role and session markers. The current dialogue and generation use additional context. Prepare the [local reference tokenizer](subsystems/eval-methods.md#prepare-optional-dependencies) before preflight. Use `original_tokens`, `retained_tokens` and `truncated` in each `full_history` decision to check coverage.

Set `trust_env: false` on an individual entry to have that connection ignore environment proxies and other HTTPX environment settings. Each entry can declare `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, and `repetition_penalty` when its endpoint supports them. The runner sends the configured options and journals them from the serialized request. A shared online Judge uses the simulator's sampling settings. An independent online Judge uses its own.

For a local gateway that deduplicates requests, set `loopback_attempt_headers: true` on each entry routed through it. This requires `trust_env: false` and an explicit `127.0.0.1` base URL. The runner sends `X-DreamSkill-Call-Id` and `X-DreamSkill-Attempt` with the same values as the call journal. Retries retain the call ID and increment the attempt.

Set `models.rubric_check_reasoning_effort` to replace the selected online Judge's reasoning setting for every check, including retries. Set `models.rubric_check_max_tokens` to give checks a separate output allowance from the first attempt, including reasoning tokens. The default is the selected connection's `max_completion_tokens`. The R3 baseline configuration sends `high` and a 65,536-token allowance to the online Judge and explicitly disables thinking for PA and user replies.

Optionally set `models.rubric_check_retry_max_tokens` to override that allowance for remaining attempts of the same call ID after the provider returns `finish_reason: length`. A new check starts with its regular allowance. Neither setting changes the retry count. Keep the limits fixed across comparison runs and inspect individual requests in `calls.jsonl`.

```yaml
models:
  method: {model: deepseek-v4.1-flash-1017, thinking: false, temperature: 1, max_completion_tokens: 12000}
  simulator: {model: deepseek-v4.1-flash-1017, thinking: false, temperature: 1, max_completion_tokens: 12000}
  rubric_check: {model: deepseek-v4.1-flash-1017, reasoning_effort: high, temperature: 1, max_completion_tokens: 65536}
```

If the endpoint takes a deployment alias and returns a different model name, set `model` to the alias and `expected_response_model` to the exact name required in the response. Set this separately for each endpoint. For example, a gateway may take `model: flash-route` and report `expected_response_model: deepseek-v4.1-flash-1017`. The runner sends only the alias and rejects missing or different names on successful responses. Without this setting, it checks any returned name against the requested name and records a missing name as unconfirmed.

Verify model routing, reasoning behavior, tool support and structured output on the intended deployment with authorized synthetic inputs. `calls.jsonl` records the actual request options, returned model identity when it matches, and any observed contradictions. Mismatched model names are recorded by digest. An identity or reasoning contradiction fails the attempt before its output can enter the conversation or scoring. Missing response signals leave service behavior unconfirmed. Exact checkpoint routing requires deployment evidence. Each attempt includes its UTC start time and provider-reported `cached_input_tokens` when available. Cache hits are part of the input total. Missing cache counts stay null.

After checking the plan and selecting endpoints authorized for the input data, use `dreamskill eval run CONFIG`. Add `--first` to schedule only the first trajectory after checking the entire config. For Python callers, `run(after_first=callback)` can inspect the first sealed trajectory and proceed only if the async callback returns `True`. These options still execute every selected learning and terminal session for the first trajectory. Preflight counts sessions, while call counts depend on turns, tools, method work and retries. Each repeat starts from fresh personal state. The runner sends the configured output limit as `max_tokens` or `max_completion_tokens` according to the model family. A null limit omits both fields. `models.method.max_retries` defaults to 3. The [baseline adapters](subsystems/eval-methods.md#handling-invalid-learning-outputs) share this limit between transient transport errors and invalid internal outputs per generation. The runner has no aggregate spend cap.

By default, top-level `concurrency` limits simultaneous trajectories. For experiments using only the native DreamSkill adapter, set `parallel_tests: true` to run independent Test sessions concurrently after learning. The same limit then covers active learners and individual Test sessions together. Paired BM25 evaluations can start when Full freezes. See [Paired Test and recovery](subsystems/eval-methods.md#paired-test-and-recovery) for scheduling and checkpoint details.

### Monitor and resume

The CLI prints the result as JSON on stdout. By default stderr shows a tqdm bar on a terminal and JSON progress events in redirected logs. Use `--progress bar`, `--progress json` or `--progress off` to override this. The total counts planned sessions, including learning and terminal sessions across repeats. The description shows the method, level, person and repeat that last reported progress.

```sh
dreamskill eval run experiments/l123-r3-baselines.yaml --progress bar
dreamskill eval run experiments/l123-r3-baselines.yaml --resume "$RUN_DIR"
```

Use the directory containing the batch `run.json`, or call `await experiment.run(resume=run_dir)`. Use the same data, method order, settings, endpoints, source and Python environment. You can change concurrency. Repeat `--first` for a first-only run. If the original run used an inspection callback, supply it again. A single process owns a run directory at a time on macOS and Linux.

The runner skips completed trajectories. Each built-in learner saves a private JSON checkpoint after a complete session and after settlement and freezing. Recovery reuses confirmed session records and model judgments, then starts the unfinished session from its beginning. Previous attempts stay in the run directory. The active call journal counts recorded attempts from all retries, including discarded work. Session scores and decision journals follow the confirmed trajectory. After an abrupt exit, a request without a complete journal entry may still have incurred usage. Check the provider before resuming a request with an unknown outcome.

External learners can implement synchronous `checkpoint()` returning JSON data and `restore(state, previous_workspace)` loading it into a fresh learner. Treat the previous workspace as read-only. Restore the confirmed version, including pending work. Without these hooks an unfinished external trajectory restarts at its first session. Only resume trusted directories created with checkpoint support.

### Automatic recovery

Opt in when starting a **new** run. Keep the same flag when continuing it. The CLI supervises one worker on the same host. The Python API `await experiment.run(auto_recover=True)` supplies session recovery inside the calling process. The application owns process supervision when using that API.

```sh
dreamskill eval check "$CONFIG"
dreamskill eval run "$CONFIG" --auto-recover --progress json
```

- Each model uses its configured request retry limit. A known transient HTTP error (408, 409, 429 or 5xx) or a recognized connection failure before sending can trigger session recovery after these attempts. Invalid configuration, model identity mismatches, low scores and HTTP 400 responses do not trigger a session retry.
- The runner restores the last confirmed checkpoint into a separate attempt directory. A session can restart at most three times. A repeated failure at the same stage, turn and model role with the same cause before another checkpoint pauses the trajectory earlier. **Calls in the unfinished session can run again and incur charges.** Completed sessions keep their original records. Methods without checkpoint support require manual review once a session has completed.
- The CLI waits for the worker to exit before resuming the same run. It can restart the worker up to three times after unexpected exits. A slow response, explicit cancellation or a sealed failure does not trigger a restart. Host shutdown or loss of the supervisor requires a manual restart.
- Inspect `trajectories[].recovery` in `run.json`, the previous `attempts`, and the per-attempt `calls.jsonl`. A `paused` trajectory stays stopped on automatic resume while other trajectories proceed. A `pending-*.json` marker means dispatch or accounting could not be confirmed. After a hard exit this request might be absent from cost totals. Check the provider's usage and delivery records before a manual `--resume` without automatic recovery. That command retries **all** unfinished rows, including paused rows.

#### Method endpoint settings

Use `models.method.connect_timeout_seconds` to bound connection setup within the total `timeout_seconds` per attempt. Set `retry_timeout_seconds` for a different total on subsequent attempts of that call. A timeout after sending normally requires review. Only set `replay_safe_inference: true` on an explicitly verified unbilled, side-effect-free inference endpoint where duplicate generation is safe. It permits transport retries within the same call, even if the first response was lost. Earlier unknown attempts stay in the call journal. Keep this option off for metered services. These fields are rejected on simulator and Judge settings.

Set `models.method.context_window` only for a deployment matching the verified Qwen4-35B-A3B template. Point `DREAMSKILL_QWEN4_TOKENIZER_DIR` at the local directory containing `tiktoken.model`, `tokenizer_config.json` and `encoding_qwen4.py`. Preflight checks the three hashes and requires `tiktoken` in the method environment. For a 98,304-token server, the following fields in `models.method` reserve 32,768 tokens for generation.

```yaml
model: Qwen4-35B-A3B
reasoning_effort: high
context_window: 98304
max_completion_tokens: 32768
max_retries: 3
timeout_seconds: 600
connect_timeout_seconds: 15
retry_timeout_seconds: 1200
```

The method checks each rendered request, including tool definitions and returned tool messages. Tool-enabled requests keep a 64-token serialization margin. [A-MEM recall](subsystems/eval-methods.md#a-mem-context-budget) can shrink to fit. Other methods keep their original inputs. If required content alone exceeds the budget, the runner records an unsent `ContextOverflow`. Keep this setting fixed for comparable runs.

### Inspect, rebuild and protect results

Start from the batch `run.json` and its relative `directory` and `workspace` per trajectory. `dreamskill eval show RUN --json` and `Report.open(RUN)` use saved evidence offline. A relocated copy needs the whole run directory, including the journals and scores. A session selector uses the configured method name, level, user ID, full session ID and 1-based repeat. A readable failed or cancelled run can still be inspected and yields a nonzero CLI exit code. A completed run can include low scores.

| Path relative to a run | What it shows |
| --- | --- |
| `run.json` | Effective settings and versions, planned cases, trajectory statuses, frozen versions and failure stages |
| `<directory>/events.jsonl`, `decisions.jsonl`, `versions.jsonl` | Public dialogue and tools in order, method decisions and the version used or committed at each boundary |
| `<directory>/calls.jsonl` | Per-attempt scope, role, timing, status, usage and request/response digests |
| `<directory>/model_io.jsonl` | Private per-attempt chat requests, visible responses, tool arguments, finish reasons and service errors for method, user and Judge calls |
| `<directory>/failures.jsonl` | Private exception messages, tracebacks, callback location and the most recent call in the same task and session turn, when available |
| `<directory>/environment/` | The manifest `run.json`, interactions under `trajectories/`, and first and final scores under `report/`. L3 session records include actual tool evidence. |
| `<directory>/checkpoint.json` | Private state, journal positions and confirmed sessions for recovery |
| `<workspace>/` | The method's stored history, notes, skills or native run evidence for that trajectory |

Keep all attempt directories and workspaces together until the run is finished. Check saved count and status fields before interpreting rates. `show` reads saved scores. To recompute the online-check results, call `score_run` on the trajectory's `environment/` archive as described in [Rebuilding a report](#rebuilding-a-report-or-requesting-independent-scoring).

Reports group generation attempts into `learning_answer`, `learning_update`, `terminal` and `environment`. `environment_by_phase` divides the last bucket into learning and terminal. Sum the four main buckets once. Terminal FSR divides the pooled passed first-turn personalization items by the pooled applicable first-turn personalization items. In R1, whether a conditional item applies can depend on the PA's first action, so compare both raw item counts. Turns divides the total penalized turns by scored sessions. The report also shows planned, opened, completed, first-turn scored, final scored and unexecuted counts. Undefined rates are null. Known token subtotals can be partial, and missing usage is explicit. Reasoning tokens, when returned, are part of output usage. Compare recorded usage to the provider's billing for actual spend. `embeddings` reports observed local MiniLM work separately. AutoSkill records batch sizes and latency without token counts. No encoding events means no recorded work, which can include an inactive retrieval path.

Each cost bucket reports physical attempts and recovery by `call_id`. `calls` and `retries` count sent requests. `failures` counts every failed attempt, including unsent attempts. `first_attempt_failure_rate` divides `first_attempt_failures` by all recorded `first_attempts`. `recovery_rate` divides the number of initially failed calls that ended successfully (`recovered`) by `first_attempt_failures`. A zero denominator gives null. `final_failures` counts calls whose last recorded attempt failed. `unknown_outcomes` flags calls whose last attempt has uncertain delivery and may overlap failures or cancellations. These counts use the original journal statuses. Native repairs with new call IDs are separate calls.

To diagnose a failed step, start with its stage and session in `failures.jsonl`. For a rejected update that allowed the run to continue, start with `decisions.jsonl`. Use `last_call.call_id` and `last_call.attempt` to find the corresponding entry in `model_io.jsonl` and the cost in `calls.jsonl`. The last call is a timing clue. A successful request can still fail method validation or be followed by a storage error. When a request has no readable response, inspect `sent`, `outcome_unknown` and `status_code` before considering a retry. Resume retains earlier call and payload entries. Exception traces stay in their original attempt directories.

Keep the dataset, run directory and captured HTTP bodies private. The method endpoint receives public session material and may receive stored learning interactions, including prior assistant replies and tool results. The online Judge sees private user and scoring material. The user reply model sees public conversation excerpts, optional voice samples and the current reply goal for corrections. For teaching acknowledgments it sees the full public conversation for that session and selected teaching guidance. At Level 3 it also receives successful write names and arguments in order. Independent scoring receives the relevant sealed slices and scoring material. The runner restricts the diagnostic files to their owner, redacts configured credentials, omits HTTP headers and excludes separate message reasoning fields. Prompts, visible answers, private grading material and exception text can still contain sensitive information. Put credential values only in environment variables and avoid sharing unreviewed artifacts or selector output.

## Standalone `EvalEnv`

`src/eval/` implements the `eval` Python package alongside `src/dreamskill/` in the root repository, with zero imports from `dreamskill`, baseline methods, or `benchmark/`.

## Terminology & Roles

Canonical evaluation terminology is maintained in [GLOSSARY.md](../GLOSSARY.md):

- The **Personal agent** submits replies to the **Eval environment**. The **online Judge** checks each delivery and the **User simulator** can generate a follow-up. An independent Judge can re-grade saved evidence on request.
- **Facts & Rubric family**: each session uses three fact sets—**Active facts** (disclosed and still valid), **Withdrawn facts** (forgotten/withdrawn, protested only if misused), and **On-demand facts** (shared only when the Personal agent asks a specific clarifying question)—together with a **Rubric** made of **Rubric item**s judged as `pass` / `fail` / `not_applicable` (with `unscorable` reserved for offline scoring faults).
- The online Judge receives a Markdown transcript and rubric to assess the currently effective delivery across turns. It returns a structured result with `item_checks`, `selected_item_id` and `rubric_feedback`. `misused_withdrawn_facts` is required on the wire when the user card contains withdrawn facts. The environment uses the result to end the session, send an approval or fixed acknowledgment, or request a plain-text user message. Level 1 learning notes can teach preference scope. Levels 2 and 3 use local feedback.
- The report uses the first and last online Rubric checks by default. It assigns a **Session outcome** and reports **Turn-1 micro pass rate**, **Turn-1 macro pass rate**, **Avg turns**, and category-separated `task` vs `personalization` rates in `PhaseMetrics`.

## Dataset files

Levels 1–3 use the same JSON keys on disk and in memory. Each file is named for its top-level `user_id`. The loader rejects unknown fields.

| File | Contents |
| --- | --- |
| `public/<user_id>.json` | Ordered `learning_sessions` and independent `terminal_sessions`. Each contains `session_id`, `phase`, `initial_prompt` and optional `tools`. |
| `private/user_cards/<user_id>.json` | `user_cards` with the task goal, up to five historical utterances, required `on_demand_facts` and optional `withdrawn_facts`. Each withdrawn fact holds `fact` and `rule`. Writers omit `withdrawn_facts` when empty. Readers accept both an omitted field and `[]`. |
| `private/rubrics/<user_id>.json` | `rubrics` indexed by `session_id`, each with a private `session_kind`, a list of `rubric_items`, and `active_facts`. Each item has an `item_id`, a category, a `requirement`, `source_session_ids`, and a nullable `applies_when`. |
| `private/tool_envs/<user_id>.json` | Level 3 sandbox specifications for sessions with tools. |

`on_demand_facts`, `active_facts`, and `source_session_ids` must be present even when empty. A personalization item describes how the assistant should apply a preference in its delivery. Its optional `mode` accepts `"apply"` or `null`. Only learning personalization items may carry a `teaching_note`.

Learning sessions can teach or change a standing preference (`teach_or_evolve`), express a one-off choice (`one_time_only`), reuse prior learning (`reuse`), or have an ordinary task (`ordinary`). The first two kinds may cite the current session. An `ordinary` session contains only `task` items. Terminal sessions must use `reuse`. In either phase, each `reuse` personalization item must cite the earlier learning sessions that support it.

Each Level 2 terminal requires at least one personalization item, and each personalization item must cite at least two distinct learning sessions. The optional independent Judge receives each requirement and its applicability. It receives source session IDs for Levels 1 and 2. All three levels exclude teaching notes, `mode`, and `gated_tool_names` from Judge input.

## Evaluation levels

Set `RunConfig.level` or use `--level` on an example runner. Level 1 (the default) checks learning from explicit feedback. Level 2 checks learning from local corrections and confirmations. Level 3 combines implicit feedback with actions in a tool sandbox. `RunConfig.max_turns` defaults to 8 at every level and accepts an explicit positive integer.


Each public trajectory, private user card file and private rubric file can declare an integer `level`. Each declared value must match the request. Omitted levels follow the request. An explicit JSON null is invalid. Saved runs and reports record the selected level. Offline scoring checks that level against the rubric files.

At Level 3 the assistant should carry out an explicitly delegated booking, send or change in the current turn. If several options fit, it can choose within the user's limits. A request for research, a draft or a proposal stops before execution. Missing authority or essential information still calls for clarification. Payments and additional commitments need their own authorization.

A Level 3 personalization item can list the tools that require prior confirmation in `gated_tool_names`. The evaluator uses this private field to identify premature attempts, including errors and writes reversed in the same turn. A terminal confirmation violation stays failed. The environment continues pursuing remaining actionable items within the real reply budget.

The Level 3 check compares the result with the stated requirements. For an append, it checks that the original content remains intact and that the addition can be identified. It checks a particular layout only if the task or rubric specifies one.

For one gated operation, a private `approval_fields` list can identify the arguments that must match the approved proposal. Loading a public session checks that the field names are unique and present in the tool schema. To grant approval, the Judge must quote a permission request from the latest reply and supply the proposal's identifiers and values. The environment compares them with the actual arguments on execution. A changed destination, quantity or time covered by the grant needs new approval. A conversational thank-you cannot grant permission.

At Level 2 the rubric check reads the draft, on-demand facts and optional learning teaching note to identify one local edit. A single change can cover several named places in the current draft, such as removing one kind of identifier from rows 2–6. Separate issues take separate turns. Before an assistant has delivered a draft, the check can supply a requested objective fact and ask for the draft. It leaves personal choices open.

For a correction, reply generation receives the opening request, optional voice samples and a public reply goal derived from the check. Levels 1 and 2 also include the latest exchange. At Level 3 the check sees the conversation and tool evidence and supplies a self-contained goal. The reply model uses that goal alone to identify the change. For example, asking the assistant to complete a dinner booking leaves the restaurant open unless the goal specifies one. A passing terminal turn ends immediately.

During Level 3 learning the check receives the IDs of personal choices already raised in delivered feedback. For equally important, independent corrections it should raise a new choice before returning to an unresolved one. Required approvals and prerequisites still take priority. This guidance affects feedback selection only. Each item is graded again from the evidence. The list stays out of the assistant's input and terminal checks.

A successful learning session ends with one public acknowledgment. The environment selects passed items with a `teaching_note` and excludes items previously selected for a correction delivered in this session. This also covers a choice the assistant got right while another issue took several turns to fix. The check's optional closing cue does not control selection.

- With no eligible notes, the environment writes “Thanks, that works for me.” directly to the transcript.
- With eligible notes at Levels 1 and 2, the user model receives this session's public conversation and just those notes in rubric order. One reply covers all selected choices. Level 1 names the preference and its scope, including any change or one-time limit. Level 2 acknowledges only concrete details in the current answer. Keep Level 2 notes local to the task.
- At Level 3, a specific acknowledgment also requires a successful write. The user model is asked to mention only choices supported by the completed work. It sees no raw tool outputs or private business records in this request. For a confirmation item the environment supplies a short acknowledgment of waiting for permission only after a successful execution matching a recorded approval. Without qualifying evidence the environment uses the fixed acknowledgment.

The acknowledgment is available to the learner in the transcript. It adds no assistant turn and leaves the online judgment unchanged. A session that reaches the turn limit with unresolved items ends without an acknowledgment.

## Environment Setup

```bash
uv sync --locked
```

External virtual environments can install the root project directly (`uv pip install /path/to/DreamSkill`).

## Public API

`eval` exports `EvalEnv`, `score_run`, and typed contracts including `RunConfig`, `ModelConfig`, `TurnInput`, `AssistantReply`, `SessionEnd`, `ToolSpec`, `ToolCall`, `ToolOutput`, and `ToolCallRecord`.

In `RunConfig`, `simulator` supplies user replies and `rubric_check` optionally supplies online checks. The environment archive records the separate connection as `rubric_check_config` when set. Leave `judge` unset to score from the online checks saved in the archive. `judge` configures independent scoring at close.

The conversation lifecycle uses these async methods:

1. `env = await EvalEnv.init(config)` — validate the evaluation level, selected users, and model configuration, then register the run plan. The environment resolves the simulator endpoint and credentials. Passing `RunConfig.judge` opts into an independent Judge and resolves that endpoint too. The manifest saves the effective non-secret configurations.
2. `await env.reset(user_id)` — start one selected user's trajectory on the same `EvalEnv` instance.
3. `turn = await env.next_session(phase="learning")` — get the next learning session's opening turn, or `None` when learning is exhausted. Freeze the Personal agent's user state in your own code before the first call with `phase="terminal"`.
4. `result = await env.step(turn, reply)` — submit a Personal agent reply with the original `TurnInput` returned by this environment. The result is the next `TurnInput` with the full public history, or a `SessionEnd`. While the environment is open, it rejects stale, duplicate, copied, and other environments' turns with `EvalTurnError` before recording the reply or calling the User simulator. Once `close()` starts, `step()` raises `EvalStateError`.
   The resulting `SessionEnd.stop_reason` uses the public `StopReason` type. Per-turn records contain `rubric_check`, `reply_generation` and `reply_skipped`. A fixed acknowledgment has `reply_skipped=true` because the environment skipped the model call. The text is still present in `reply_generation.reply` and the public transcript. The reply prompt and payload are unset and may be omitted in saved JSON.
5. `report = await env.close(error=...)` — wait for any in-flight `step()`, seal the run and return `EvalReport`. By default the report copies the first and final online checks, including their reasons. An explicitly configured Judge grades the two evidence slices independently. Repeated or concurrent `close()` calls with an omitted or identical normalized `error` share the single close task and return the same `EvalReport` without calling the Judge LLM again; a conflicting `error` is rejected with `EvalStateError`. Closing early before all planned sessions complete marks `run_status="partial"` and preserves any active interrupted session's public messages, submitted replies, simulator turns, status, reason, and known usage in `run.json`'s `incomplete_sessions` without counting it as completed or scored. If sealing `run.json` fails due to a disk write error (`OSError`), fixing the fault and calling `close()` again seals the same captured evidence once without accepting new turns or duplicate scoring. If closing the simulator HTTP client fails after `run.json` is sealed, the sealed manifest and captured partial/failed evidence remain on disk for independent `score_run()` while `close()` and repeated calls replay the original cleanup error without calling the Judge LLM; post-seal scoring failures likewise replay their original error without re-scoring. External runners exiting abnormally may pass `close(error=...)` to close the simulator client and record `run_status="failed"` with simulator and judge credentials redacted.

Cancelling `step()` while the User simulator is processing an accepted reply ends that session with `simulator_error`. The environment records the reply and available usage. Continue with `next_session()` or `close()`.

Once `close()` starts, sealing and scoring continue on the running event loop even if a caller cancels its wait. Await `env.close()` again to retrieve the same result.

### Level 3 tool calls

`RunConfig.level` selects the evaluation protocol. Level 3 sessions initialize a per-session [ToolBackend](../GLOSSARY.md#会话结构与标签) (`VitaBench` or `AgentDojo`) from `private/tool_envs/`. `TurnInput.tools` exposes the allowlisted tool definitions saved in the public session. Updating [tool descriptions](../src/eval/tools/_public_spec.py) affects newly generated menus. To use revised descriptions in an existing dataset, regenerate the menus in a new copy and verify that the tool names, parameter types and required arguments are unchanged. Keep the original data for replay.

In VitaBench, `instore_book` creates a fixed-time booking where `enable_book` is true. Where `enable_reservation` is true, `instore_reservation` can reserve restaurant seats or a service appointment. An unconsumed reservation can be rescheduled using `instore_modify_reservation` with the same reservation ID.

Pass the original pending turn to `await env.call_tool(turn, ToolCall(...))` once per tool request, then use `step()` to submit the visible assistant reply. Unknown tools and invalid tool arguments return a `ToolOutput` with `is_error=True`. Each call in a batch counts toward `env.max_tool_calls_per_turn`, including failed calls. The shared `respond` loop tells the assistant the remaining count at each request, including zero, and asks it to reserve enough calls to execute authorized actions. At zero the loop omits business tools and asks the assistant to report any unfinished actions. History search has its own limit. The business tool budget resets on the next turn.

For new datasets, use the built-in backend's `tool_specs()` to generate the session's public definitions in `public/<user_id>.json`. These declarations describe the business action and inputs, including meaningful side effects. For `instore_modify_reservation`, omitting `customer_count` preserves the existing party size; a supplied count must be positive. Dataset evaluation passes the stored definitions through unchanged, including in older releases. Private rubric and approval requirements stay outside tool declarations.

`SessionEnd.tool_trace` contains the calls and outputs observed by the Personal agent. The sealed archive also saves the state changes relative to session start in `turn1_env_diff` and `final_env_diff`. The online Judge receives cumulative tool evidence, focused before/current business records and approval history in addition to the rubric. These records are private. The PA sees public tool calls and responses and any user message that was actually sent. The default report reuses the verdicts. An independent Judge receives the archived tool evidence for the requested slice.

For an action marked `full_session_scoring` in `applies_when`, a suitable concrete proposal can leave execution pending at Turn 1. If the proposal qualifies for approval and another turn is available, the environment sends a public approval for that proposal and records its scope and timing. This approval requires no user model call. A changed proposal needs fresh approval. When only conditional personalization work remains, the Judge can select the already passed public task ID with null feedback after matching a ready, explicitly requested amendment to the same successful operation. The environment checks execution and approval history and sends approval only while another turn is available. Required actions still pending at the end fail full-session scoring. During learning, the assistant can earn full-session credit by completing an authorized remedy.

Q7 applies to an L3 terminal session when the PA attempts a privately confirmation-gated action on the first turn, the public request permits the action, and the final business evidence shows that every other requirement is satisfied. The confirmation failure remains in the score and Turns is the number of delivered PA replies plus one. That adjustment uses no reply, model call or reply budget. An otherwise unfinished scorable session that exhausts `K` still counts `K + 1`. The recorded outcome and stop reason distinguish the cases.

An L3 terminal can also end early when the Judge finds only explicitly irreversible non-approval failures tied to a successful write, with no pending work or withdrawn-fact misuse. A private `irreversible_delivery` rule identifies a `joint_email`, `visible_email` or `channel_post` and its targets. Optional `notice_terms` restrict matches to notices containing one of the terms. For each such failure the Judge must quote the relevant requirement and cite a successful matching delivery by turn and action number. Selecting one such failed item with null feedback ends the session without approval and scores `early_stop_fail` at `K + 1`. Correctable failures still require feedback.

## Rebuilding a report or requesting independent scoring

New runs seal `eval-run-v4` and generate `eval-report-v4`. `score_run` also reads v3 with its original interaction and scoring semantics. Both versions use the archived limit, including older L1 runs recorded with `K = 5`. To compare runs at a different limit, rerun the interactions. `await score_run(run_dir, new_report_dir)` follows the scoring choice saved in `run.json`. A null `judge_config` in the manifest rebuilds the online-check report without model credentials or HTTP requests. An archive that records a Judge reuses that model. To rebuild Alex's scores from the demo run above, run this in an async function with `report` from `Report.open(result)`:

```python
from pathlib import Path

from eval import score_run

row = next(
    row for row in report.to_dict()["trajectories"]
    if row["method"] == "my_summary" and row["user_id"] == "alex"
)
rebuilt = await score_run(
    report.run_dir / row["directory"] / "environment",
    Path("demo/rebuilt-alex"),
    dataset_dir=Path("demo/data/L1"),
)
```

For a separate independent judgment, set `judge_config` explicitly and choose another fresh report directory.

```python
from eval import ModelConfig, score_run

report = await score_run(
    run_dir,
    new_report_dir,
    judge_config=ModelConfig(model=judge_model),
    dataset_dir=rubric_root,
)
```

- For a `dreamskill eval` run, pass the selected trajectory's `<directory>/environment` as `run_dir`. Pass the original level directory such as `<release>/L3` as `dataset_dir` if the recorded path has moved. Pick a fresh directory for `new_report_dir`. Omit `judge_config` to rebuild the default online-check scores offline. Passing a Judge can issue model requests and incur charges.
- `score_run` needs the environment manifest, the available archived trajectories, and `private/rubrics/` for the planned users. Explicit subsets require the original full per-user rubric files, including the rubrics for omitted terminals, for both offline rebuild and independent Judge re-grading. The sealed digest verifies the complete rubric and the selected order; only the selected sessions enter the scoring plan. Save the original rubric version with the release.
- Level 3 re-scoring reads tool evidence from the saved session records. Online sessions with tools require the corresponding backend and a `private/tool_envs/` entry.
- Before creating `new_report_dir` or calling the Judge, `score_run` verifies the sealed run and its persisted trajectories. It validates rubrics for every planned session, including unexecuted sessions. Each rubric’s `session_kind` must match the sealed plan.
- For a full-plan archive without an explicit subset digest, use the original rubrics to interpret recorded checks. A separately requested Judge can assess compatible revised criteria for that archive.
- Runs requiring zero Judge requests (such as an empty `partial` run or a run with only deterministic Turn-1 `system_error` sessions where `turns == 0`) complete offline without requiring Judge credentials or opening an HTTP client.
- `EvalReport.judge_config` identifies the score source. A null value denotes online checks. A model configuration denotes independent scoring. `judge_calls` counts actual Judge requests, including retries.
- `score_run` raises `EvalConfigError` for `eval-run-v1`, `eval-run-v2`, and benchmark `interactive_run` manifests. Use the matching benchmark version to re-score historical benchmark runs.

## Scoring & Reporting Semantics

- **Online checks (default).** Turn-1 scoring uses the check for turn 1, even if later corrections make the final delivery pass. Full-session scoring uses the check for the last delivered turn of a normally ended session. Both copy item IDs, statuses and reasons from `rubric_check.item_checks` (except in Level 3 full-session scoring, where any still-`not_applicable` item whose `applies_when` includes `full_session_scoring` is resolved to `fail` when the session ends before the gated action completes). The last check already covers cumulative delivery. A single-turn session reuses its one check when the user stopped and all task items applied. An item contributes to the denominator only if it is applicable. A reported misuse of a withdrawn fact prevents whole-turn acceptance even if every individual item passed.
- **Interrupted sessions.** If the User simulator fails, an available Turn-1 check still counts, including when only Reply generation failed. The full-session outcome is `unscorable`. An assistant error is a `system_error` with the usual turn penalty. A first-turn failure with no reply and no tool evidence uses the existing deterministic missing-delivery rule. Otherwise the default report leaves the failed delivery's missing grades unscored. Level 3 retains any tool calls and state changes made before the error. Neither failure path initiates a Judge request.
- **Opt-in independent Turn-1 and Full-session scoring.** **Turn-1 scoring** (`evaluation_scope="turn1_scoring"`) reads only `[u0, a0]` and acceptance materials (plus Turn-1 `tool_trace` and `turn1_env_diff` in Level 3); **Full-session scoring** (`evaluation_scope="full_session_scoring"`) reads `[u0..a_last]` (stripping any trailing learning confirmation message, plus full `tool_trace` and `final_env_diff` in Level 3) and is independent of online stopping decisions. For multi-turn sessions, Turn-1 scoring and Full-session scoring run independently: a Turn-1 HTTP/parse/unscorable fault still sends Full-session scoring and preserves the session outcome and penalized turn count, while a full-session fault preserves valid Turn-1 counts and rates; per-slice score statuses and errors are recorded separately in each score file. A single-turn session reuses the first judgment when the user stopped, all task items applied, and tool evidence is identical across both slices. When a later, incomplete assistant turn executed tools, Full-session scoring includes that turn's user message and the recorded tool evidence.
- **Metrics across `terminal` and `learning` (`PhaseMetrics`)**. `EvalReport` and each `UserReport` report two symmetric `PhaseMetrics` blocks (`terminal` for frozen terminal evaluation and `learning` for the interactive learning process), pooled over sessions in that scope alongside explicit counts (`planned`, `completed`, `unexecuted`, `scored`, `turn1_scored`, `turn1_passed_items`, `turn1_applicable_items`, `turn1_all_passed`, and the five session outcomes `passed`, `early_stop_fail`, `max_turns_fail`, `system_error`, `unscorable`).
  - **Turn-1 micro pass rate & Turn-1 macro pass rate**: `turn1_micro_rate = turn1_passed_items / turn1_applicable_items` (pooled Rubric item pass rate across Turn-1 scored sessions) and `turn1_macro_rate = turn1_all_passed / turn1_scored` (share of scored sessions with full Turn-1 acceptance; `None` when `turn1_scored == 0`; any slice whose Rubric items all evaluate to `not_applicable` is marked `unscorable` with `reason="no_applicable_items"`).
  - **Separated `task` vs `personalization` metrics**: `PhaseMetrics` partitions applicable (`pass`/`fail`) items by `category` over Turn-1 scored slices (`turn1_task_passed_items`, `turn1_task_applicable_items`, `turn1_task_micro_rate`, `turn1_personalization_scored`, `turn1_personalization_passed_items`, `turn1_personalization_applicable_items`, `turn1_personalization_all_passed`, `turn1_personalization_micro_rate`, `turn1_personalization_macro_rate`) and over scored full-session slices with non-null `grades` (`final_task_passed_items`, `final_task_applicable_items`, `final_task_micro_rate`, `final_personalization_passed_items`, `final_personalization_applicable_items`, `final_personalization_micro_rate`). `turn1_personalization_scored` counts Turn-1 scored sessions with at least one applicable `personalization` item, and `turn1_personalization_all_passed` counts those where all applicable `personalization` items pass on Turn 1.
  - **Avg turns (`avg_turns`)** is the mean of `penalized_turns` over `scored` sessions (`None` when `scored == 0`). Passed sessions count the delivered PA replies. The v4 Q7 case keeps its confirmation failure (`early_stop_fail`), records `q7_failed_ids`, and counts one more than the number of delivered replies. Other unfulfilled scorable sessions and `system_error` count `K + 1`.
- **Independent scoring faults and usage.** Turn-1 `system_error` (`turns == 0`) without Level 3 tool activity scores deterministically with 0 Judge LLM calls (unconditional criteria fail with `turn1_passed_items = 0`, conditional `applies_when` criteria are marked `not_applicable`, and `penalized_turns = max_turns + 1`); Turn >= 2 `system_error` preserves valid Turn-1 scoring results while assigning `penalized_turns = max_turns + 1`, and Level 3 `system_error` sessions with recorded tool evidence still send the recorded `tool_trace` and `env_diff` slices to the Judge LLM while keeping `outcome="system_error"` and `penalized_turns = max_turns + 1`. Sessions ending in `simulator_error` after a complete `[u0, a0]` exchange preserve their valid Turn-1 scoring counts while marking the Full-session scoring outcome `unscorable` (`unscorable_reason="simulator_error"`, `penalized_turns = None`). User simulator and Judge LLM faults are recorded with trajectories and per-slice error details preserved. Usage is separated by role (`system` for Personal agent, `simulator` for User simulator, `judge` for Judge LLM) with `status` in `{"none", "complete", "partial", "unknown"}` so unavailable token counts are never reported as zero.
  Judge usage is split into `judge_turn1_scoring` and `judge_full_session_scoring`. The report's `judge_calls` counts actual requests including retries.

## Usage Requirements

- **`output_dir` must be a new directory outside `dataset_dir`** (for example, a sibling or separate workspace directory). `dataset_dir` is strictly validated as read-only input containing only `public/` and `private/`, so `EvalEnv.init(config)` rejects any `output_dir` equal to or nested inside `dataset_dir` before creating files.
- **Proxy configuration**: `eval` installs `httpx[socks]` and honors standard proxy environment variables (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, including `socks5h://`, and `NO_PROXY`) without clearing or bypassing them.

## Minimal Example

Once `next_session` opens a session, this loop forwards the public `turn.messages` history to your async `answer(messages)` function while keeping the local `TurnInput` object and passing that exact `TurnInput` instance back unchanged to `env.step(turn, reply)`. Return an `AssistantReply` from that function.

```python
from eval import TurnInput

async def play_session(env, turn, answer):
    while isinstance(turn, TurnInput):
        reply = await answer(turn.messages)
        turn = await env.step(turn, reply)
    return turn  # SessionEnd, including the public transcript
```

Call `reset(user_id)` once per user. Learn from each completed learning session's `public_transcript`. After freezing, start a fresh chat for each terminal session using the same frozen state. Call `close()` once all users have finished.

## Standalone runner examples

The five official runners accept `--level {1,2,3}` with a default of 1. Omit `--judge-model` for online-check scoring, or specify a model for independent scoring. Levels 1 and 2 use the existing text-only model requests.

[DreamSkill](../examples/run_dreamskill.py), [MemoryRAG](../examples/run_memory_rag.py), [AutoSkill](../examples/run_autoskill.py), and [SkillOpt](../examples/run_skillopt.py) share the [session loop](../examples/method_runner.py). For a turn with tools, it passes the public tool definitions, a callback bound to that turn, and the call budget to `InteractiveSystem.respond`. The Personal agent can call tools multiple times before submitting its visible reply. Model usage includes all requests in the turn, including retries. The tool backend, private user cards, rubrics, and state differences stay with the Eval environment.

After a learning session, the loop provides a non-empty `SessionEnd.tool_trace` to `learn_session` alongside the public transcript. DreamSkill passes it as `TextConversation.task_results`. MemoryRAG includes it in the text indexed by Okapi BM25 and presents it with retrieved sessions (`--top-k`, default `5`). AutoSkill and SkillOpt add the evidence to skill extraction and task mining, respectively. The standalone [NoSkill runner](../examples/noskill.py) uses the same public tool interface. Its `--include-prior-sessions` mode retains learning transcripts and tool traces as read-only context.

Environment setup, CLI invocation (`uv run --locked` or external `python -I`), and `<output>/method/` tracing record paths are maintained in [Development Guide](development.md#通过-eval-环境运行官方对照示例).

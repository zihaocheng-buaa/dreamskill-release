# Run an external summary method offline

This example installs `my_lab.summary:SummaryMethod` alongside the DreamSkill wheel. It runs Current Session and the external method on two synthetic people, each with two learning sessions and two terminal sessions. A local server generates all replies and rubric judgments with deterministic rules. The report records the integration exercise. Its scores and response text provide no measurement of model or benchmark performance.

## Install from wheels

Use Python 3.12 and uv with a DreamSkill wheel that includes `dreamskill_eval`. Copy this example directory outside the DreamSkill checkout. In the commands below, `/path/to/external_method` is that copy. For an offline install, populate the uv cache with the DreamSkill wheel's runtime dependencies and the example's build requirements ahead of time.

```sh
cd /path/to/external_method
uv build --offline --wheel --out-dir dist
cd /path/to/working-directory
uv venv --offline --python 3.12 .venv
uv pip install --offline --python .venv/bin/python \
  /path/to/dreamskill-0.1.0-py3-none-any.whl \
  /path/to/external_method/dist/dreamskill_summary_example-0.1.0-py3-none-any.whl
```

The example's only runtime dependencies are DreamSkill and Pydantic, which DreamSkill also uses. The demo inputs are generated locally. The service binds to `127.0.0.1` and uses the literal dummy key in the commands below.

## Start and run the demo

In the working directory, start the service in one terminal. It prints the absolute config path when ready. Choose a new directory name if `demo` already exists.

```sh
env -i PATH=/usr/bin:/bin NO_PROXY='*' no_proxy='*' SUMMARY_DEMO_KEY=local-summary-demo \
  .venv/bin/python -I /path/to/external_method/serve_demo.py "$PWD/demo"
```

In another terminal in the same directory, check and run the generated configuration. Either run entry point creates a fresh run directory under `demo/results/`. Stop the local service with Ctrl+C when finished.

```sh
env -i PATH=/usr/bin:/bin NO_PROXY='*' no_proxy='*' SUMMARY_DEMO_KEY=local-summary-demo \
  .venv/bin/dreamskill eval check demo/demo.yaml
env -i PATH=/usr/bin:/bin NO_PROXY='*' no_proxy='*' SUMMARY_DEMO_KEY=local-summary-demo \
  .venv/bin/dreamskill eval run demo/demo.yaml
env -i PATH=/usr/bin:/bin NO_PROXY='*' no_proxy='*' SUMMARY_DEMO_KEY=local-summary-demo \
  .venv/bin/python -I /path/to/external_method/run_demo.py demo/demo.yaml
```

The [config template](experiment.yaml) points to the class in the independent package. The package's `SummarySettings` validates `max_words` as a positive integer. For example, `max_word` reports an unknown parameter during the offline check. The same check identifies a missing package or class before any model call.

```yaml
methods:
  current_session: {}
  my_summary: {entry: "my_lab.summary:SummaryMethod", max_words: 800}
```

## Follow the visible changes

Each summary learner starts empty. The first learning reply uses the plain layout. When the synthetic user replies with `Summary note: bullets for status notes` (Alex) or `Summary note: headline for status notes` (Sam), the next reply applies that layout. The learner saves the latest note at the end of the learning session and uses it on the first reply to the second learning session.

The first terminal starts from the frozen note, then receives a temporary request for an action-first layout. The next terminal opens from the frozen note again. Current Session can respond to each correction in the current conversation and starts each new conversation with the plain layout.

Open a run's `run.json` to find each person's relative `directory` and `workspace`. In the trajectory directory, `environment/trajectories/` contains the visible conversation, `decisions.jsonl` records the note made available to each response, and `versions.jsonl` shows commits and freeze. The note saved by the external method is in `summary.txt` inside that person's workspace. Read `environment/report/report.json` and `environment/report/scores/` for the synthetic scoring evidence. The demo service saves the actual request bodies in `demo/http-requests.jsonl`.

The [method](src/my_lab/summary.py) uses tagged public feedback so readers can follow the lifecycle. It creates a fresh session on every open and uses the same `respond` implementation during learning and terminal sessions. The word limit applies to the saved note. The assistant uses the framework's shared `respond` function, which handles the response request and any available business tools. The fixture exercises L1 text sessions.

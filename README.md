# Finding the Fault: Error-Controlled Agent

A small fab simulator, the methods that watch it (waiting for sort, SPC, commonality, a
fixed script, a simulated engineer, and an LLM agent team) and the scorer, at most
15,000 lines of product code (`src/ai_semi/` and `app/`). Every command below runs from
the repo's root.

## Run the demo

The Gradio app replays a recorded run in the browser. It makes no LLM calls and needs
only gradio and pandas. `requirements-demo.txt` pins both (gradio 6.32.0, pandas 3.1.1)
and every package they install. It was run with Python 3.12; its pins also resolve for
3.13 and 3.14 on Linux, macOS and Windows.

```bash
git lfs install                # once: the recorded runs are Git LFS files
git clone https://github.com/caseyjlevine/ai_semi.git
cd ai_semi
python3 -m venv .venv          # Debian or Ubuntu without python3-venv: uv venv --seed
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-demo.txt
python app/app.py lfs/runs     # then open http://127.0.0.1:7860 (Ctrl+C stops it)
```

Pick a run and a method, then move the clock. The first run in the list,
`206462365b62`, is the one behind the reported results. In a clone made without Git
LFS, run `git lfs pull` first; without those files the app stops with a JSON error.
Everything below is for running the simulator, the agents and the tests, which need the
full setup.

## Setup

```bash
uv sync                                  # a fresh clone: makes .venv/ from uv.lock (torch included)
PY=.venv/bin/python                      # or the Python of any venv with pyproject.toml's packages
export PYTHONPATH=src PYTHONUNBUFFERED=1
$PY -c "import ai_semi.job; print('ok')"
cp local.example.toml local.toml         # only if the inputs live outside the repo (see Data)
```

- **Without uv:** in a new venv, `pip install -r requirements.txt` installs the versions
  `uv sync` does. The file is `uv.lock` with every package pinned
  (`uv export --frozen --no-hashes --no-emit-project -o requirements.txt`; export it
  again when the lock changes). Every pin has a ready-made wheel on Linux (x86-64 and
  arm64), Windows (x86-64) and Apple-silicon Macs with macOS 15; Intel Macs have none
  for torch.
- **`PYTHONPATH=src`:** keep it on every command, including the tests. The tests'
  `conftest.py` imports `ai_semi`, and a venv made elsewhere doesn't install it. Don't
  run Python with `-I`, which drops it.
- **Shared machine:** run one heavy job at a time (a job, a suite, a smoke), with at
  most 4 worker processes. On Linux, start it in a memory-capped scope, so a runaway job
  is killed instead of the desktop:
  `HEAVY="systemd-run --user --scope -p MemoryMax=16G -p CPUQuota=800% nice -n 10"`.
  The commands below use `$HEAVY`; leave it empty elsewhere.
- **`uv run`:** don't use it while a long job runs, because it can reinstall packages
  under that job.

## Data

Every job loads four datasets at the start (`configs/adapters.toml`). They aren't in the
repo. By default they are read from `data/` in the repo (git ignores it). To read them
elsewhere, name the folders in `local.toml` (untracked; `local.example.toml` lists the
keys).

| Dataset | Path | Source |
|---|---|---|
| BOSCH plasma etch | `<data>/raw/bosch/Si_Oxide_etch_9_points.csv` | Sayyed et al., TU Chemnitz and Fraunhofer ENAS; Zenodo, DOI [10.5281/zenodo.17122442](https://doi.org/10.5281/zenodo.17122442), CC BY 4.0. After a simulated clean, a BOSCH lot's offsets from its own wafers 8–10 (the first wafers etch about 2% deeper) are added to the etch value; nothing is fitted. |
| Course virtual metrology | `<course>/Module 7 Virtual Metrology/data/` (`vm_features.csv`, `vm_labels.csv`, `vm_feature_dictionary.csv`, `vm_traces_subset.csv`) | The ECE 8803-AI4 course site's `AI4Semi/notebooks` folder (coursework use only). `course` defaults to `<data>/course`. |
| WM-811K patterns | `<data>/fitted/wm811k_patterns/<LATEST.txt>/wm811k_patterns.npz` | Failed-die masks by defect class, built from the course's WM-811K subset (`wm811k_dev.npz`) by the earlier code's fit script. Copy it with the data. |
| SECOM | `<data>/raw/secom/` (`secom.data`, `secom_labels.data`) | UCI Machine Learning Repository, [SECOM](https://archive.ics.uci.edu/dataset/179/secom), CC BY 4.0 |

Wafer-sort parametric data is synthetic (`[wafer_sort]` in `adapters.toml`); there is
no public set.

**`local.toml` keys** (all optional; a relative path is from the repo):

| Key | What | Default |
|---|---|---|
| `data` | The input data above (read only) | `data` |
| `course` | The course site's notebooks folder | `data/course` |
| `results` | Where new results go: run folders, the LLM cache, the cost basis, explorer pages. `AI_SEMI_RESULTS` overrides it. | `results` |
| `earlier_results` | Earlier results folders, read in order: recorded runs, the LLM cache, the cost basis. Finished runs move to the first. | none |
| `archive` | Earlier code, for the WM2-against-archive test | none |

New results go to the `results` folder (by default `results/` in the repo, which git
ignores). A script that reads a finished run, a job that continues one, and the LLM cache
look there first, then in each `earlier_results` folder.

- **On the project's VM:** `results` is on the VM's own disk, because the shared folder
  is slow, and the repo's `results/` is the first `earlier_results` folder.
- **Finished runs:** they are moved to the repo's `results/runs/` after they finish,
  checked byte for byte, with the VM copy set aside in `moved_to_shared/` (`run_jobs.py`).
- **Stopped runs:** they go to the repo's `results/archive/`, with a line in its
  `README.md`.

## Run a job

A job is one fab and seed, with every arm (method) run on it, then scored. A job file
is a small TOML of settings that override the defaults in `configs/`. Several
ready-made ones are in `configs/jobs/`.

| What | Command |
|---|---|
| Quick dev run (stub model, 2 days, all five arms; 39 s) | `$HEAVY $PY scripts/run_jobs.py configs/jobs/dev_stub.toml` |
| Waiting for sort, the human baseline and the agents on one fab (dev only) | `$HEAVY $PY scripts/run_jobs.py configs/jobs/dev_human.toml` |
| A job's id, without running it | `$PY scripts/run_jobs.py --ids configs/jobs/dev_stub.toml` |
| Continued run (put that id in `continue_from` in `dev_stub_b.toml` first) | `$HEAVY $PY scripts/run_jobs.py configs/jobs/dev_stub_b.toml` |
| Several jobs, 2 at a time (two 1-day jobs: 76 s) | `$HEAVY $PY scripts/run_jobs.py configs/jobs/sweep/*.toml --workers 2` |
| Every 2nd file from the 1st (split jobs across machines) | `$HEAVY $PY scripts/run_jobs.py configs/jobs/sweep/*.toml --shard 1/2` |
| Full MVP run on the real model (Colab GPU, below) | `$HEAVY $PY scripts/run_jobs.py configs/jobs/mvp_a.toml` |
| Its 21-day continuation (`continue_from` = A's id) | `$HEAVY $PY scripts/run_jobs.py configs/jobs/mvp_b.toml` |

The two `dev_stub` files set `dev = true`: two features they use, `past_work` and
`world_model_tool`, are built but not signed off ("Sign-off", below).

Each job prints `file: job_id` and writes `results/runs/<job_id>/`:

| File | What it holds |
|---|---|
| `provenance.json` | The resolved settings, code version, signed-off features, machine and model server URL (never the token) |
| `events.jsonl` | Everything every arm did, one event a line |
| `rows.jsonl.gz` | Every row released to each arm |
| `score.json` | Wafers counted per fault, wrong inspections, false leads and $ saved, per arm |
| `explorer_run.json` | The explorer page's file (when `explorer = true`) |
| `<arm>/state.pkl` | The method and ranker at the end, so a continued run can carry on |
| `<arm>/sealed/` | The fab's hidden truth and its state (read by the scorer, the explorer export, the continuation check and a continued block's simulator; never by methods or agents). |
| `<arm>/traces/` | Append-only 100-step 1 Hz float32 etch traces (`traces.f32`, `index.jsonl`) when `[fab.traces] enabled = true` |
| `agents/library/`, `agents/cases/` | The agents' tool library and past cases |

- **Reuse:** the job id is a hash of the settings and the code. A finished job is
  reused, never overwritten. To run again, change something, such as the seed.
- **Unfinished jobs:** `run_jobs.py` archives an unfinished job's folder under
  `results/archive/` when rerun, moves each finished run to the shared folder, and
  `run_jobs.py --move <job id>` moves the run's log once the job has exited.
  `run_jobs.py --stop <job id>` (or `SIGTERM`) stops a job cleanly at the next fab-day
  save so a new job with `continue_from = "<stopped id>"` resumes from that day.
- **Continued runs:** a continued run carries on each arm's fab, method, ranker,
  library and cases. It also keeps all the history those parts had already seen (a `wm2`
  ranker may also continue a run saved before `wm2` existed). Only faults that start in
  the new run are scored.

## Models: Gemini for the agents, Colab for their fits

- **The agents' LLM:** block runs use Google Gemini through the signed-in Antigravity
  CLI (`agy`) on the machine. Set `llm = "gemini"` under `[agents.team]`, the model
  under `[agents.gemini]`, and each role's model under `[agents.role_llm]`. A run
  checks `agy -p "/usage"` and pauses, never crashing, at `max_usage_frac` (0.90) of
  the 5-hour or weekly limit. Replies are cached like any other model's.
- **Model claims (`model_claims`):** a claim may carry code with `fit(tables)` and
  `value(frame, state)`. The fit runs once, at claim time. The checker then tests
  `value` only on windows after the fit. The sandbox jail has torch and scikit-learn.
- **GPU fits (`gpu_fit`):** the fit runs on a Colab GPU, started on demand at the
  run's first fit, never at its start; scoring stays in the VM's jail. A probe checks
  that numpy, pandas, scipy and scikit-learn there match the VM's, and pins them if not.
  Each fit is charged `gpu_fit_s` on the fab clock. Only a fit that returns a fitted
  scikit-learn or torch model goes to the GPU. One that returns numbers or a
  dict (a statistic) stays on the VM, and the claim and the kept record name which.
- **Open-weight models:** `llm = "ollama"` still works, with `colab_llm.sh up` serving
  Ollama on Colab (below). No block run uses it.

```bash
scripts/colab_llm.sh up                 # start the runtime (A100, then H100, then L4) and the model server
eval "$(scripts/colab_llm.sh env)"      # point the agents at it (URL and token)
scripts/colab_llm.sh status             # check it is up and how many units are left
scripts/colab_llm.sh down               # ALWAYS run this when done: an idle runtime spends units
```

- **Ollama models:** set `llm = "ollama"` under `[agents.team]` in the job file.
  The model is `[agents.llm] model` (default `gpt-oss:20b`).
- **The token:** it is sent with each call but never stored. Logs, events, provenance
  and the cache never contain it.
- **Replays:** replies are cached in `llm_cache/` in the results folder (earlier
  replies are read from the `earlier_results` folders), so a replayed job makes no new
  calls.
- **Colab CLI:** the launcher uses `.venv-colab/bin/colab` in the repo, else `colab`
  on the PATH; set `COLAB_CLI` to use another. Its sign-in is the CLI's own.

## What the agents' code leaves behind

- **The kept record:** `<arm>/kept/` holds every code call whole: the code,
  its inputs, output, errors, `/tmp` files, seed, times, and each claim's fitted state.
- **Rerun it:** `$HEAVY $PY scripts/rerun_agent_code.py <run folder> [--call ID |
  --since ID] [--gpu]`. This writes `reruns/<time>_<job id>_<arm>/report.json` and
  prints matches and mismatches.
- **Past work (`past_work`):** in a continued run, the agents can list and
  reuse earlier blocks' models, code and outcomes (the `past` tool, and `run_python`'s
  `model` argument).
- **Transcripts:** `$PY scripts/transcript.py <job id> [...]` builds one page of the
  agents' conversations in `transcripts/` in the results folder.

## Settings

| File (`configs/`) | What it controls |
|---|---|
| `run.toml` | The job (below), the orchestrator loop, the rankers (`[ranker]`, `[ranker.wm2]`) and the simulated engineer |
| `agents.toml` | The team (model, roles, on/off pieces), tools per role, budgets, monitors, sandbox limits, LLM server and token rates |
| `roles/*.md` | Each agent role's instructions (at most 4 paragraphs) |
| `methods.toml` | SPC, the alarm-level rule, commonality, the checker and the fixed script |
| `fab.toml` | The simulated fab: layout, timing, maintenance, measurements, spec, products, fault settings |
| `adapters.toml` | Where the datasets come from (course VM, BOSCH, WM-811K, SECOM, wafer sort) |
| `costs.toml` | Wafer cost, tool-hour cost, inspection prices (low–high) |
| `features.toml` | Every feature, its plug-ins, its tests and its sign-off status |
| `jobs/*.toml` | Ready-made job files |

The keys you'll change most go in a job file:

| Key | Table | Meaning |
|---|---|---|
| `days`, `seed` | `[run.job]` | Run length and the fab's seed. A new seed gives an unseen fault plan. |
| `scenario` | `[run.job]` | `single_bad_chamber`, `confounded_tool_pair`, `post_wet_clean_defects`, `scanner_drift`, `gauge_offset`, `gauge_drift` or `none` |
| `arms` | `[run.job]` | Any of `status_quo`, `spc`, `commonality`, `fixed_script`, `agents`, `human` (SPC, the script and commonality in one copy; built, not signed off) |
| `ranker` | `[run.job]` | `throughput` or `wm2` (the world model; `throughput` is the comparison without it) |
| `hide` | `[run.job]` | Data to hide from every arm, e.g. `["sensor"]` or `["defect.edge_count"]` |
| `continue_from` | `[run.job]` | A finished job's id, to carry it on |
| `explorer` | `[run.job]` | Write `explorer_run.json` |
| `dev` | `[run.job]` | `true` lets features that are not signed off run (development only) |
| `llm` | `[agents.team]` | `stub` (no calls, for tests), `gemini` (the block runs) or `ollama` |
| `model` | `[agents.gemini]`, `[agents.llm]` | The Gemini model, e.g. `gemini-4-neon-medium`; the Ollama model, e.g. `gpt-oss:20b` |
| search, test, critic, compact | `[agents.role_llm]` | One role's provider and model, e.g. `test = {llm = "gemini", model = "gemini-4-neon-medium"}` |
| `features` | `[agents.team]` | The agents' on/off pieces: `monitors`, `tool_library`, `case_memory`, `think_time`, `llm_cache`, plus `watch_2sigma`, `carried_context`, `model_claims`, `gpu_fit` and `past_work` (built) |
| `engineers_per_machine` | `[run.engineer]` | 0: one engineer for the whole fab (the MVP runs). n >= 1: n per machine, every arm (built; `human` needs it) |
| `roles` | `[agents.team]` | Team size: `["search", "test", "critic"]`, or `["solo"]` |

- **Sign-off:** a job refuses to start if it uses a plug-in whose feature is not
  `status = "signed_off"` in `features.toml`, unless `dev = true`. New features land as
  `"built"`, and you switch them to `"signed_off"`.

## Tests

```bash
$HEAVY $PY -m pytest tests -q -n 2 --dist loadfile -m "not slow and not smoke"
$HEAVY $PY -m pytest tests -q -m slow
$HEAVY $PY -m pytest tests -q -m smoke
```

| Suite | What | Tests | Timed on Nov 21 |
|---|---|---|---|
| fast | Contract and unit tests for every part | 366 | 283 s for that day's 180 tests |
| slow | The world models (torch), each in a child process | 2 | 268 s for that day's 2 tests |
| smoke | Real jobs end to end: an 8-day all-feature job (throughput ranker) and its continuation, a WM2 job and its continuation, a 4-day human-mode job, plus short job, continued-run, worker-pool, stop-and-resume and run-and-move checks | 9 | 410 s for that day's 5 tests |

**Skipped in a fresh clone** (a skip is not a pass). These read recorded runs or earlier
code that only `local.toml` names:

| Test | Needs |
|---|---|
| `tests/test_events.py::test_recorded_runs_keep_event_invariants` (4 cases) | The recorded MVP runs (`runs/86382e3fc141`, `runs/49ad49850d1a`) and smoke runs (`mvp_smoke/20261118-044002_smoke`) in an `earlier_results` folder |
| `tests/test_viz_explorer.py::test_real_runs_each_arm_matches_score` | Scored runs under the folders in `VIZ_RUN_ROOTS` (for example `results/runs`) |
| WM2's own tests that read its fixtures: `test_wm2_data.py`, `test_wm2_online.py`, `test_wm2_model.py`, `test_api.py` (the ones using its WM2 child) and `test_matches_archive.py`, all in `src/wm2/tests/` | The fixture set in `lfs/wm2_fixtures/` (Git LFS; below) |
| `src/wm2/tests/test_matches_archive.py` | Also `archive` in `local.toml`, holding `v5_code_53f8d3ac30a2/src` |
| `tests/test_kept.py::test_block_3s_saved_state_restores_under_this_code_and_keeps_a_wake` and `tests/test_past.py::test_block_3s_state_restores_and_the_store_opens_with_blocks_1_to_3` | Block 3's recorded run (`runs/bb190d49020a`) in a results folder |

**Known failures** at this commit (the code is left as committed):

| Test | Why |
|---|---|
| `tests/test_config.py::test_repo_has_no_workspace_path_and_no_absolute_paths` | Two files name a machine's path, the shared-folder mount: `scripts/viz_adapt.py` (a path filter) and `tests/test_viz_explorer.py` (a test string). |
| `tests/test_conversation.py::test_summary_replaces_the_history_and_the_next_request_fits`, and 4 of the 5 cases of `test_failed_compaction_keeps_the_newest_wakes_and_logs_an_error` | The compaction call finds no room in the tests' small window ("no room to compact"), so it never writes the summary these tests expect. |
| `tests/test_traces.py::test_agent_lstm_trace_claim_colab_incremental_sync_and_rerun` and `src/wm2/tests/test_wm2_workers.py::test_worker_pool_heartbeats_keep_a_long_job_alive` | Time limits. The first trains a small LSTM within the sandbox's limits (60 s, and 300 s for the GPU fit); the second needs a spawned worker, which imports torch, ready within 9 s. Both failed here on a machine busy with other jobs; the second also passed here. |

WM2's own tests are outside the suites above: `$HEAVY $PY -m pytest src/wm2/tests -q`.

**Large files (Git LFS):** everything large is under `lfs/`, stored with Git LFS
(`.gitattributes`). A clone without Git LFS holds small pointer files there, and the
tests that need them skip, saying so. To get the data: install Git LFS, then run
`git lfs pull`. `lfs/wm2_fixtures/` holds five simulated episodes' released tables and
`configs.json`, built once by `src/wm2/tests/make_fixtures.py` from the archived
simulator (it needs `archive` and `data` from `local.toml`).

## Replay app

```bash
GRADIO_ANALYTICS_ENABLED=False $PY app/app.py   # replays every explorer_run.json under results/runs
```

- **No live calls:** the app reads recorded runs only.
- **Controls:** pick a run and a method, then move the clock.
- **Shipped runs:** `$PY app/app.py lfs/runs` replays the runs the notebook uses.

## Notebook

`notebooks/walkthrough.ipynb` walks through the project in the six CRISP-DM phases and
ends by starting the replay app. It reads only the run files in `lfs/runs/` (Git LFS),
listed with their labels in `configs/notebook.toml`, so a fresh clone runs it with no
`results/` folder, no LLM and no network.

```bash
$PY -m jupyter nbconvert --execute --to notebook --inplace notebooks/walkthrough.ipynb
$PY scripts/build_notebook.py   # rewrites it from its cells; nobody edits it by hand
```

`scripts/prepare_notebook_runs.py` made the run files once, where the finished runs are:
it rescores each run with this code's scorer, stops unless that equals a reference score
(each run's own `score.json` for the shipped runs), and exports it. Building the notebook never runs it.

## Reproducing the report's runs

The report's runs continue one simulated fab from its day-84 state, run `00d225e1caaf`,
which development code made over days 1–84. That state is not in this repository. With
it at `results/runs/00d225e1caaf`, these job files rerun the runs:

| Run | Job file (`configs/jobs/`) | Recorded job id | Fab and methods |
|---|---|---|---|
| Rerun 1 | `ctx_gemini_053_5a.toml`, resumed by `ctx_gemini_053_5a_r1.toml` | `1724bcecbc55`, then `206462365b62` | Seed 454772, a single bad chamber; waiting for sort, the human baseline and the agents |
| 50-fab comparison | `rep/*.toml` | 50 ids, not listed ("Job ids", below) | 50 fabs: 20 with a single bad chamber, 10 each with no fault, a confounded tool pair and defects after a wet clean; waiting for sort and the human baseline, with WM2 ranking leads |
| The same, world model off | `rep_nowm/*.toml` | 50 ids, not listed ("Job ids", below) | The same 50 fabs and methods, with the throughput ranker |

```bash
$HEAVY $PY scripts/run_jobs.py configs/jobs/rep/*.toml configs/jobs/rep_nowm/*.toml --workers 2
```

- **Rerun 1:** job `1724bcecbc55` stopped at 2,193 h on a `KeyError` in `past.py`, which
  this code fixes, and `206462365b62` resumed it from its day saves on the fixed code
  (`f0229bdaea0e`). The
  baselines and the agents' first 168 h are `1724bcecbc55`'s, made on the earlier code
  (`bafc0c75e8cd`). Here, run `ctx_gemini_053_5a.toml`; `_r1` only resumes that job.
- **Job ids:** a job's id is a hash of its settings and of the code's text, comments
  included. The recorded runs were made on code version `f0229bdaea0e`. This commit is
  that code with only comments and docstrings edited, which changes the version, so
  `scripts/run_jobs.py --ids` prints other ids here than the recorded ones for the same
  job files. The two batches' recorded ids are not listed in this repository.
- **What the agents need:** Gemini through a signed-in `agy`, and a Colab GPU for their
  model fits (see "Models" above). The batch needs neither.
- **Reruns are close, not identical:** Gemini's replies and WM2's training are not
  repeatable bit for bit, so a rerun's numbers come out close to the recorded ones. The
  agents' kept code does rerun: `scripts/rerun_agent_code.py` reran 738 of rerun 1's 739
  kept code calls with the same output; the other, a GPU fit, never ran in the run itself.

**On a new fab, from day 1:** a job file without `continue_from` starts a new fab at day
1, so no recorded state is needed.

```bash
$HEAVY $PY scripts/run_jobs.py configs/jobs/dev_stub.toml          # stub model, 2 days: checks the setup
$HEAVY $PY scripts/run_jobs.py configs/jobs/ctx_gemini_036_1.toml  # the agents on Gemini, days 1-21
```

To run a job file above on a new fab, copy it and delete its `continue_from` line.

## See the results in the explorer

The explorer is one web page. It shows each arm's events on a timeline, next to the
score, for finished runs and for runs still going. A finished run is read from its
`explorer_run.json` (set `explorer = true` in the job file), and a running one from its
`events.jsonl` and `rows.jsonl.gz`. It never opens a sealed folder.

```bash
# Build the page from job ids (found under results/runs and local.toml's results folders)
$PY scripts/viz_explorer.py --job <job_id> --job <job_id> --label <job_id>="Block 1"
# Add one run to the newest page (scripts/run_jobs.py does this when a run finishes)
$PY scripts/viz_explorer.py --add <job_id>
# Serve the newest build, then open http://127.0.0.1:8000/ (Ctrl+C stops it)
python3 -m http.server 8000 --bind 127.0.0.1 \
  --directory results/viz/explorer/$(cat results/viz/explorer/LATEST.txt)
```

- **Names:** `--label <job_id>=<text>` names a run in the picker. `--add` keeps the
  newest page's runs and labels. Adding a run that is already there as a live
  snapshot rebuilds it; a scored one is left as is.
- **Where it writes:** each build goes to a new folder,
  `results/viz/explorer/<time>_<code hash>/`, with `index.html`, `runs/<job_id>.json`,
  `manifest.json` and `provenance.json`. `LATEST.txt` names the newest, and each
  build's provenance names the one it supersedes. Nothing is overwritten. `--out`,
  `--root` and `--meanings` override the defaults.
- **Code:** `scripts/viz_adapt.py` turns a run into the page's `viz_bundle/1` file
  (standard library only). `viz_build.py`, `viz_schema.py` and `viz_template.html`
  are the page, and know nothing of fabs. `viz_input_meanings.json` explains each
  setting.
- **Why serve it:** the page fetches its run files, and browsers block that from a
  `file://` page.

**The replay app** is a second way to view a run, and the one planned for the demo:

```bash
# Then open http://127.0.0.1:7860 (Ctrl+C stops it)
GRADIO_ANALYTICS_ENABLED=False $PY app/app.py results/mvp_smoke/20261118-044002_smoke
```

It lists every `*/explorer_run.json` one level under the folder you give. With no folder,
it reads `results/runs`. `GRADIO_ANALYTICS_ENABLED=False` stops Gradio from sending
usage data.

**Reading the explorer:**

- **Run and method:** the picker chooses a run and the buttons a method (Waiting for
  sort, Human, Agents). The link (`#r-<job_id>` or `#r-<job_id>-<arm>`) keeps both.
- **Chips:** days, seed, scenario, the run it continues, code version, model claims by
  kind, and Running or Stopped for a run still going. Hover for detail.
- **Timeline:** lanes ask "What was found?", "What was tested?", "What was fitted?" and
  so on, then one row per machine. Bands show when a fault is armed or counting and
  when a machine is inspected, held, wet-cleaned, rerouted or repaired. The legend
  gives each colour one meaning: red is a true fault, green a found fault or accepted
  claim, magenta a wrong inspection.
- **Zoom and filters:** "Full run" and "Fault N" set the range, or drag the sliders.
  The pills hide lanes, kinds of mark or actors.
- **Marks:** hover for a summary; click to pin the details, with the claim's data
  chart and its linked steps.
- **Wafers and data:** wafers counted per arm (scorer), the acceptance bar, and which
  data sources arrived each hour.
- **Outcome:** each arm's faults caught, wafers per fault, wrong inspections, false
  leads (rank-1 episodes) and dollars saved against waiting for sort, as the scorer's
  low-to-high range. Click a row for the detail.
- **Ledger and Inputs:** claims with reach, expiry and model kind; leads, fits and
  machines; and every setting, flagged where it differs from the run's own defaults.

## AI-use disclosure

The research ideas, question, design decisions and conclusions are the author's own.
Claude Code sessions (Claude Opus 5.5, Fable 5.2, Fable 5.1 and Sonnet 5.5) wrote most of
the code and drafted the planning documents, the slides and the report. The agent team's
language models are the subject of the study and were not used to write it.

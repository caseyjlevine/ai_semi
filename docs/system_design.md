# System design

Normative system specification aligned to the Block 5 architecture.

The diagrams and docs are meant to be complete enough, and at a high enough level, that
anyone could recreate the system from them with the code, inputs and outputs as
reference, without getting into detailed implementation.

- **How to use this:**
  - Each section matches one block diagram, with the same component names.
  - The settings are in `configs/`. The "Code" column names where to look, not how it
    is written.
- **Companion specifications:**
  - `docs/datasets.md`: simulator input datasets and trace profiles;
  - `docs/agent_tools.md`: agent tools, sandbox, ML methods and checker;
  - `docs/world_model.md`: WM2 architecture and decision rules;
  - `docs/ml_tools_from_course.md`: course ML and sequence-model reference.

## 1. Full system

A simulated fab runs lots for 21 days per block. Three **arms** watch copies of the same
fab, built from the same seed, and each decides which machine an engineer inspects first.
No arm sees the planted faults. After the run, the **scorer** counts the wafers that
ran through a faulty machine before the first inspection request on it, and prices each
arm in dollars against waiting for sort.

| Component | Job | Takes in | Gives out | When | Runs on | Code / config |
|---|---|---|---|---|---|---|
| Job runner | Runs one job: its arms in parallel processes on one seed with daily saves, then the scorer, automatic move to the shared folder, and `viz_explorer.py --add` | Job file | Verified run folder in shared `results/runs/<id>/` | Once per job | VM | `scripts/run_jobs.py`, `job.py`, `arms.py`, `saves.py`, `moves.py`; `configs/jobs/`, `run.toml` |
| Fab simulator | Moves lots through the line and releases each value when it becomes known. Generates 1 Hz etch traces when `[traces] enabled`. Carries out holds, inspections and metrology. | Datasets, the sealed fault plan, actions | Released rows, `<arm>/traces/`; sealed truth at the end | Every step | VM | `fab/`, `adapters/`; `fab.toml`, `adapters.toml` |
| Loop (one per arm) | Each 1 h step: due actions, advance the fab, hand new rows to the arm, rank, send requests | Rows, the arm's decision | Requests, `events.jsonl` | Every step | VM | `orchestrator.py`; `run.toml [orchestrator]` |
| Arm | Decides what to inspect (section 3) | New released rows, `<arm>/traces/` (agents), verdicts | Ranked requests, thinking time | Every step | VM (agents call Gemini and Colab) | `methods/`, `agents/`; `methods.toml`, `agents.toml` |
| Ranker (WM2) | Orders leads by predicted wafers saved. Picks hold, reroute or wet clean. Guides metrology. Serves the agents' `world_model` tool. | The 8 core released `SOURCES`, leads | Ranked leads, protective requests | Every step; refits at most once a day | VM | `wm2_ranker.py`, `src/wm2/`; `run.toml [ranker.wm2]` |
| Engineer | Queues inspections. Holds the machine during one. The fab answers with a verdict. | Requests | Timed actions; verdict rows (via the fab) | On each request; 2 h per inspection, 4 h per gauge study | VM | `engineer.py`; `run.toml [engineer]` |
| Scorer | Counts wafers and false leads per arm against the sealed truth, paired across arms | Events, sealed truth | `score.json` | Run end | VM | `scoring/`; `costs.toml` |
| Explorer export | Writes one summary file per run; `--add` builds a timestamped explorer page folder | Events, score, truth, rows, provenance | `explorer_run.json`, `viz/explorer/<stamp>/` | Run end | VM | `explorer.py`, `scripts/viz_explorer.py` |
| Gemini | The agents' language model | Prompts | Replies (compact capped at 13,107 tokens) | Each agent turn | Google, via the `agy` CLI | `agents/gemini/`; `agents.toml [gemini]` |
| Colab GPU | Trains an agent's learned `scikit-learn` or `torch` model | Fit code plus released views and delta `<arm>/traces/` up to `fit_cutoff_h` | Fitted state | Each learned model claim's fit | Colab L4 | `agents/gpu.py`, `scripts/colab_*` |
| LLM cache | Keeps every reply by request hash, so a rerun makes no new calls | Prompts, replies | Cached replies | Each LLM call | VM, under the results root | `agents/llm.py`; `agents.toml [llm] cache_dir` |
| Demo app | Replays a recorded run locally with no live LLM calls | `explorer_run.json` | Gradio page | On demand | VM | `app/app.py` |

**Boundaries:**
- **To Gemini:** prompts (role text, released-data summaries, tool results). Back come
  replies.
- **To Colab:** fit code, released parquet views up to `fit_cutoff_h`, and compact
  `float32` traces from `<arm>/traces/` up to `fit_cutoff_h` (delta upload of new rows,
  checked by count and hash). Back comes the fitted state.
- **Never leaves the VM:** the sealed plan, sealed truth, statistics (non-ML fits) and
  scoring.

**Timing:**
- **Every step (1 h of fab time):** the loop.
- **Every fab day (24 h):** each arm writes an atomic resumable save in
  `<arm>/saves/<hour>/`.
- **Thinking:** an arm's thinking time moves the fab clock on. Rows released meanwhile
  wait for the next step.
- **Each 24 h shift:** one agent sweep. Monitor or watch-chart trips wake the agents
  between sweeps.
- **Each 24 h window:** the checker tests open claims.
- **Run end:** truth, score, explorer file, byte-verified move to
  `gitclone/ai_semi/results/runs/<job id>/`, and `viz_explorer.py --add <job id>`.

**How the parts plug together:** every part is a plug-in of one of seven kinds, picked by
name in the config files. A job file names its source, arms, ranker and settings.

| Kind | What it must do | Implementations |
|---|---|---|
| Adapter | Read one dataset into the shared table shape | Course VM (plus 1 Hz trace profiles and noise SDs), BOSCH, SECOM, WM-811K, wafer sort |
| Source | Advance time and return only rows that have become known. Carry out actions. Write the sealed truth at the end. | The fab simulator |
| Method (an arm) | Take the new rows and return ranked requests and its thinking time. Keep state that a continued run restores. | Status quo, SPC, commonality, fixed script, human, agent team |
| Ranker | Order requests by wafers at risk. Keep state. | Throughput, WM2 |
| Tool | One agent tool: a name, a description, parameters, and a call that returns text | The eight in section 4, plus library tools |
| LLM | One chat call | Gemini, Ollama, a no-call stub |
| Maintenance policy | Say when a chamber is due a clean | Scheduled |

- **Feature switch:** each plug-in belongs to a feature, and runs for real only once that
  feature is signed off.
- **Data mask:** a job can hide whole sources or single columns from a method (for the
  data-types experiment). IDs, times and verdicts are never hidden.

## 2. Fab simulator

**Line:**
- **Steps:** each lot goes deposition, then litho, then etch.
  - 3 deposition tools;
  - 3 scanners;
  - 4 etch tools × 2 chambers, so 8 chambers.
- **Gauges:** 2 metrology gauges take the film, ADI CD and etch depth readings.
- **Single-wafer machines:** litho and etch run one wafer at a time.
- **Lots:** 25 wafers each; about 27 start a day (Poisson), so etch runs about 80% busy.
- **Confounded pair:** each deposition tool prefers one etch chamber.

**Inputs** (`docs/datasets.md`):

| Line role | Dataset | Real? | Supplies |
|---|---|---|---|
| Etch sensors, traces, depth, CDs | Course virtual metrology (Module 7) | Synthetic, made by the course. CD measured on 465 of 1,200 wafers; the rest filled by a fitted model. | 5 per-wafer sensor means, CD, gauge spread; when `[traces] enabled = true`, the 60-wafer 1 Hz step profile and step noise SDs (`vm_traces_subset.csv`) and the 40 step summary definitions (`trace_stats`) |
| Post-clean seasoning | BOSCH plasma etch | Real (70 wafers across 7 complete lots) | The first 10 wafers after a clean |
| Deposition values | SECOM | Real | 8 sensor features |
| Defect maps | WM-811K (Module 3) | Real | 3,770 pattern maps, 32×32 |
| Sort parametrics | Wafer-sort generator | Synthetic | Vt offset, leakage |

**How dataset rows become wafers** (`fab/layout.py`, `fab/wafers.py`):
- **Etch:** after each clean, a chamber picks one of the course data's source chambers
  and one of its clean starts at random. It then walks that sequence in run order, one
  row per wafer (5 sensor values and the etch value), each with jitter of 0.3 SD.
- **After a clean:** the first 10 wafers get one real BOSCH lot's offsets added to the
  etch value. An offset is a wafer's depth as a fraction off its lot's wafers 8–10.
- **Litho:** the scanner's CD is drawn at random from the 465 measured CDs, with jitter.
- **Final CD:** the mean CD × (1 + etch value + the scanner's shift). Both are fractions
  off the mean. The scanner's shift is zero unless a scanner event moved its CD.
- **Deposition:** each tool walks the SECOM rows in time order from a random start,
  with jitter. Film is assumed, since no dataset has it: 0.5 µm × (1 + 1% × one SECOM
  feature).
- **Defects:** every wafer has random background defects (0.4% of dies, and a 2% chance
  of a background pattern). A defect fault adds a WM-811K pattern map.
- **Sort:** die yield is the product's base, plus the supplier's offset and noise, less
  the failed-die share × the supplier's sensitivity. Parametrics are drawn from the
  generator.
- **Readings:** a depth or ADI CD reading is target × (1 + value + gauge noise), with
  the noise SD from the course's gauge study. A gauge fault moves depth readings only.
  Film readings carry no gauge noise.
- **Pairing:** every draw is keyed by seed and wafer, so the arms' fabs match until an
  action makes them differ.

**What an arm sees** (the released views):

| View | What | When it becomes known |
|---|---|---|
| lot_history | Lot routes and times | As each step ends |
| dep, sensor, litho | Machine values per wafer | At the step's end |
| trace_stats | 40 sensor step statistics per etched wafer: 5 sensors × main etch and over-etch × mean, SD, slope, range (35 new beyond the 5 means) | At etch's end, when `[traces] enabled = true` |
| trace | Index table of etched wafers (`wafer_uid`, lot, chamber, tool, product, `known_at_h`) paired with `load_traces(uids)` -> `(N, 100, 5)` `float32` | At etch's end, when `[traces] enabled = true` (agents only) |
| metrology | Film, ADI CD and etch depth readings, each taken by one of the 2 gauges | Film: every wafer, 2–6 h after deposition. ADI CD: slots 1 and 13, 2–6 h after litho. Etch depth: slots 1 and 13, 2–6 h after etch, plus requested readings, up to 20 a day. |
| defect | In-line defect counts and a 32×32 map | Slots 2, 7, 12, 17 and 22, 1–3 h after etch |
| sort | Die yield, pass or fail, failing-die map, parametrics | 120–168 h after etch |
| maintenance | Wet cleans, repairs, engineer verdicts | When they happen |

**Derived views** (built from the released rows; the charts, the screens and most claims
use these):
- **depth:** etch depth with `depth_dev`, and `depth_resid`, which removes each chamber's
  wet-clean cycle with a quadratic refitted daily.
- **film and adi_cd:** film and ADI CD readings joined to their deposition tool or
  scanner.

**Time-step traces** (`[fab.traces]`): when `enabled = true`, every etched wafer gets a
`100 × 5` `float32` trace at 1 Hz (stabilize 20 s, main etch 55 s, over-etch 25 s) stored
append-only in `<arm>/traces/` (`traces.f32` and `index.jsonl`).
- **A normal trace:** the shared 100-step profile from the course's 60 traced wafers
  (`vm_traces_subset.csv`, synthetic), plus the wafer's level set last so its main-etch
  mean equals the reported sensor value, plus fresh per-wafer noise at the measured
  time-step SD (never reusing the 60 traces whole).
- **Shapes (assumed, marked in `fab.toml`):** any process change—a fault, recipe change,
  new product, post-clean shift, or chamber drift—adds one of five course Module 2 FDC
  shapes (noise burst, overshoot, spike, plateau droop, slow ramp) inside the main etch
  on one sensor it moves, with peak amplitude `shape_k` (default `1.0`, swept with `0` as
  control) times the event's own level move. Drift's form and sensor are fixed per
  chamber for the run. A recalibration changes the reading rather than the process, so it
  shifts the level and adds no shape.
- **Which faults show:** only the two that move etch sensors, the single bad chamber and
  the confounded pair's culprit. Post-wet-clean defects, scanner drift and gauge faults
  add no trace shape.
- **By arm:** the agents read both `trace_stats` and the raw traces via `tables["trace"]`
  and `load_traces(uids)`, and GPU fits receive `<arm>/traces/` up to `fit_cutoff_h`. The
  human arm's SPC charts and fixed script read `trace_stats` with each chamber's
  wet-clean cycle removed (section 3).
- **WM2 and RNG isolation:** `[fab.traces] enabled` defaults to `false` in `fab.toml` for
  averages-only blocks and is enabled in Block 5 (`ctx_gemini_036_5.toml`) and fresh
  trace chains; trace draws use separate keyed RNG streams so all 8 core `SOURCES` match
  row for row on the same seed; and `WM2` never reads `trace_stats` or `<arm>/traces/`.

**Maintenance:**
- **Wet clean:** every 400 wafers ± 15%, for 6 h.
- **Repair:** 8 h.
- **Status quo:** with nobody looking, a fault is repaired 24 h after sort shows a bad
  lot. A bad lot is above a p chart's 3-sigma limit, at a 5% healthy fail rate.

**Harmless events** (on by default):
- chamber drift of 0.05–0.25 nm per 100 wafers;
- recalibrations: an offset on one sensor of one etch chamber (no gauge is ever
  recalibrated);
- recipe changes;
- post-clean shifts;
- new products;
- a customer-mix switch at 35–65% of each block, bringing new products and suppliers.

**Faults** (the sealed plan):
- **Six types:**
  - single bad chamber;
  - confounded tool pair (an innocent deposition tool often routed with a bad chamber);
  - defects after a wet clean;
  - scanner drift;
  - gauge offset;
  - gauge drift.
- **Which type:** the job's `scenario` names the first fault's type, or `none` for a
  fault-free block. After the mix switch, a new first fault is drawn from the three
  named types (the first three above). Blocks 1–5 set single bad chamber.
- **Order:** first, recurrence, first, recurrence. The first onset falls at 8–30% of
  the block.
- **Size:** 0.5–4 nm of CD, as a step or a ramp.
- **Sensors:** two sensors move 0.5 SD for each CD SD the CD moves. The confounded
  pair's culprit moves them half as much (0.25 SD).
- **Gauge faults:** they change depth readings only, not wafers.
- **Spec:** a wafer passes sort only if its final CD is within 45 ± 2 nm and its die
  yield is at least 80%. A CD outside the spec adds a failing map. A defect fault fails
  wafers through die yield.

**Verdicts:**
- **A faulty machine:** inspecting it gives "repaired", and the fault ends.
- **Otherwise:** a wrong inspection. The machine stops for nothing and can't be
  inspected again for 48 h.

**Blinding:**
- **Sealed:** the fault plan and each wafer's truth are written only to the arm's sealed
  folder. No arm reads it. The scorer, the explorer export, the continuation check and a
  continued block's simulator do.
- **No imports:** arm and agent code can't import the fault modules (a required test).
- **Seeds:** drawn after the code is frozen.

## 3. The three arms and the ranker (WM2)

| Arm | How it decides | Output |
|---|---|---|
| Status quo | It doesn't. Faults are found at sort. | Nothing; the price reference |
| Human | SPC EWMA charts (3 sigma: 5 sensor means + `depth_resid`, or when traces are on, 40 clean-cycle-removed `trace_stats` charts at `5/40` Bonferroni split + unsplit `depth_resid`), a fixed screening script every 8 h through the checker (6 core screens sharing 3 places, plus when traces are on an independent clean-cycle-removed `trace_stats` screen with its own 3 places), and commonality analysis of low-yield lots. The engineer takes their leads in turn. | Inspection requests; 3 GP-EI depth readings per script sweep |
| Agents | The agent team (section 4), with its 2-sigma watch charts, monitors, raw traces, real ML models and WM2 | Inspection and metrology requests |

**The ranker, WM2** (full specification: `docs/world_model.md`):
- **Inputs:** only the 8 core released `SOURCES` (`lot_history`, `dep`, `sensor`,
  `litho`, `metrology`, `defect`, `sort`, `maintenance`)—never `trace_stats` or
  `<arm>/traces/`.
- **Health:** a learned 16-number state for each deposition tool and etch chamber,
  updated from that machine's own events, actions and wafers processed. Weights are
  shared by machine type. No messages pass between machines.
- **Lot head:** predicts a lot's sort failures, depth deviation and defects by adding
  its deposition tool's and etch chamber's contributions to its product's and
  supplier's.
- **Flow:** an hourly model of where wafers go under an action (none, hold, reroute,
  wet clean), from recent routing and capacities, with wafers conserved.
- **Wafers lost:** the flow's wafers through the machine × the lot head's fail
  probability. A lead's wafers saved is the loss under "do nothing" less the loss under
  the action.
- **Learning during the run:** the first fit comes at 48 h, then a warm-started refit
  every 24 h on all data released up to that hour. An ensemble of 5 seeded members
  predicts by its mean, and its spread guides metrology requests.
- **Prediction regimes:** a flow heuristic before the first fit; depth and CD readings
  through the spec until 50 lots are sorted; then the learned fail head (plus scanner CD
  link and gauge-bias attribution).

**Shared by the human and agent arms:**
- **The threshold rule:** alarm bars move during the run, aiming at 0.5 wrong
  inspections a week from observed engineer verdicts. Nothing is tuned before a run.
  - **How:** each method starts at its textbook alarm rate. Once a day, the log of that
    rate moves by a fixed step times (the target for the day less the day's wrong
    inspections), within bounds (adaptive conformal inference, Gibbs and Candès 2021).
    More wrong inspections than the target make it stricter, fewer make it looser.
- **Also shared:** the checker, the WM2 ranker and one engineer per machine.
- **Hold or not:** a lead holds its machine during inspection when the expected loss
  (P(real) × wafers at risk × wafer cost) beats the idle cost (2 h × \$300).
- **Cool-downs:**
  - an entity isn't re-requested within 24 h;
  - after a wrong inspection it's barred for 48 h.

## 4. Agent team

**Wakes:**
- **Sweep:** one per 24 h shift.
- **Trip wake:** when a watch chart or a monitor trips, at most 28 a week.

**Roles:**
- **Order:** search, then test, then critic, on each wake. Each role has:
  - its fixed role text (`configs/roles/`, at most 4 paragraphs and 350 words including
    its tool lines);
  - its tools;
  - its own conversation (`65,536`-token window), carried through the run.
- **Role methods** (`configs/roles/search.md`, `configs/roles/test.md`; reference
  `docs/ml_tools_from_course.md`): the roles use `tables["trace"]` with
  `load_traces(uids)` (`(N, 100, 5)` 1 Hz `float32` traces) and `tables["trace_stats"]`
  alongside the core views, fitting lot-split models on peers in `torch` or
  `scikit-learn`—sequence models (`LSTM`, `GRU`, `Conv1d`) on traces and series, virtual
  metrology (`MLP`, `Ridge`, `HistGradientBoostingRegressor`) predicting depth from
  sensors, product and supplier, `Conv2d` CNNs predicting sort die yield from `32×32`
  defect maps, and autoencoders or PCA (`T²` / SPE) flagging unusual sensors, traces or
  maps—in addition to `world_model` (`WM2`) and `past`.
- **Compact:** when a conversation reaches 80% of its window, the compact role shrinks it
  to 20% in a separate `agy` process.
  - **Stream cap:** `_AgyStream.send` counts output characters as they stream and stops
    `agy` at the `13,107`-token compact cap (`cut_at_cap: true`). After a cut,
    compaction skips the retry and trims immediately, preserving the latest messages.
  - **Compact instructions:** `configs/roles/compact.md` states that the limit is hard,
    puts the most important items first, copies machine IDs, claim numbers and hours
    exactly, and keeps one line of evidence per item (reading, direction and z-score),
    never whole tables or tool outputs.

**Each role's input:**
- what woke the team: trips and the sweep;
- open claims and recalled past cases;
- the WM2 brief;
- the last five verdicts;
- the tool library;
- the earlier roles' replies in this wake, and their top compare findings. `run_python`
  output isn't passed on.

**Tools** (details in `docs/agent_tools.md`):

| Tool | Roles | Does |
|---|---|---|
| compare | all | z of each entity's change in a column against its earlier level, less the fleet's |
| run_python | all | The agent's own Python on `tables` (including `trace` and `trace_stats`), `load_traces(uids)` -> `(N, 100, 5)`, and `decode_wafer_map(hex)`, in a jail with no network (60 s CPU, 4 GB; numpy, pandas, scipy, scikit-learn, torch) |
| claim | test | Registers a lead for the checker on any view (including `trace` and `trace_stats`), with optional `script`, `value`, `fit` + `value`, or `model=<claim id>` (sections 5 and 6) |
| world_model | all | WM2's what-if wafers saved for inspect, reroute or clean |
| request_metrology | search | Extra depth readings on one chamber |
| set_threshold | test | Moves an alarm bar within bounds, with a reason |
| review | critic | Keeps or rejects a pending claim |
| past | all | Earlier blocks' claims, models, code and inspections, with the agents' own outcomes |

**Budgets:**
- **Tool calls:** search 6, test 8, critic 3.
- **Shift and wake:** 128 LLM calls a shift, 64,000 tokens a wake.
- **Thinking time:** tokens at fixed per-model rates. It is charged on the fab clock, and
  each GPU fit adds 60 s.

**Output:**
- **Claims:** test registers them, and a monitor trip opens one.
- **Leads:** the critic keeps or rejects new claims. The checker accepts or rejects the
  rest, and accepted claims become leads.

**Guards:**
- **Agent errors:** an error in a tool call, registration, check or wake is recorded,
  marks the item invalid, and the run goes on.
- **Infrastructure errors:** the fab, the scorer, the jail or an LLM that stays down
  stop the run.
- **Quota:** at 90% of the Gemini quota, the run pauses.

## 5. Claims and the checker

**A claim:**
- **What it says:** one column of one view (including `trace` and `trace_stats`) moved in
  one direction on one entity since a given hour (`since_h`).
- **Optional code:**
  - `script` names a library tool that makes the derived column;
  - `value` makes a derived column (for `trace`, one number per wafer from its trace);
  - `fit` plus `value` makes a model claim;
  - `model` reuses a past block's model as is or refit.

**Commit, then reveal** (POPPER, Huang et al.):
- **Fresh data only:** a claim is registered first. Then each later 24 h window of newly
  released lots tests it once, and evidence is never reused.
- **Each window:**
  - **Test:** the entity's change in the window against its level in the 168 h before
    the claimed start, less the fleet's.
  - **Value slice:** `value` receives rows from `since_h - 504 h` onward (`336 h` of
    lookback null windows plus the first null window's `168 h` baseline) so sequence
    models stay well within the `60 s` CPU limit.
  - **Null:** the same test on every entity of that type over the 336 h before the
    claimed start, joined by the claimed entity's peers in each tested window.
  - **p-value:** where the claim's z falls in that null.
  - **E-value:** Vovk's calibrator turns p into one, capped per window.
- **Decision:**
  - **Combining:** E-values multiply across windows.
  - **Accept:** at E ≥ 1/α, where α is the threshold rule's current bar. P(real) =
    E/(1+E).
  - **Reject:** 120 h after the null is big enough to allow a pass, or 336 h after
    registration at the latest.
- **Model claims and pre-lookback fit split:** the null uses only windows after the
  model's fit cutoff (`fitted_h`). When at least 200 rows precede `since_h - 336 h` on
  the claim's view, `fit(tables)` receives a snapshot cut at `fit_cutoff_h = since_h -
  336 h` (`fitted_h` set there), preserving the full 336 h out-of-sample lookback null at
  registration; when fewer prior rows exist, `fit` uses data up to registration and the
  null builds from peer windows after the fit.
- **Closing:** a verdict or repair on the machine closes its open and accepted claims,
  which also ends their leads.

**What happens next:**
1. **Leads:** an accepted claim becomes a lead for 72 h.
2. **Ranking and request:** the WM2 ranker orders the leads, and the loop sends an
   inspection request.
3. **Verdict:** the engineer inspects and the fab answers.
4. **Learning:**
   - **Case memory:** a record of the claim and its verdict;
   - **Tool library:** a repaired claim's code is kept;
   - **Monitor:** one is built from a confirmed lead. It watches the machine and its
     sister chambers. If the signature returns, it opens a claim and wakes the team;
   - **Threshold:** the rule moves the bars.

## 6. Model fit path

1. **Claim call:** the test agent calls `claim` with `fit` and `value`. When `>= 200`
   rows precede `since_h - 336 h`, the snapshot for `fit` is cut at `fit_cutoff_h =
   since_h - 336 h`. The fit and a trial `value` run come first; the claim is registered
   only if both succeed.
2. **Learned model or statistic** (`sandbox_server.model_kind`):
   - **Check:** the fit runs in the VM jail first, and `model_kind` inspects the returned
     state up to two containers deep.
   - **Learned model:** the state holds a fitted `scikit-learn` estimator (named by
     public class, e.g. `sklearn.ensemble.GradientBoostingRegressor`) or a `torch`
     `nn.Module` or tensor state dict. Only these—plus VM trials that fail with
     CUDA/nvidia/MemoryError/timeout—go to the Colab GPU.
   - **Statistic:** anything else (dicts, scalars, arrays, or unfitted estimators) runs
     on the VM CPU as `"statistic"`, never touches Colab, and tells the agent: `"This
     fit returned no fitted scikit-learn or torch model, so it ran as a statistic on the
     VM, not on the GPU."`
   - **Counts:** `explorer_run.json` (`model_claims`) and the transcript header count
     claims by kind (learned by class, statistic) and where each fit ran (`gpu` vs `vm`).
3. **GPU fit:**
   - **Start:** the first learned fit starts Colab, under a lock (up to 1,800 s, off the
     fab clock; port forward up to 900 s). One fit may take up to 900 s.
   - **Versions:** a probe checks `numpy`, `pandas`, `scipy` and `scikit-learn` against
     the VM's, and a pin job installs the VM's versions if needed.
   - **Fit:** the fit runs on the L4, caching the compact trace store across fits and
     receiving only delta trace rows since the last fit (verified by row count and hash),
     and returns the fitted state to the VM.
4. **Value:** `value` runs in the VM jail on each checker window (sliced from
   `since_h - 504 h`), with the fitted state.
5. **Kept record:** every code run is kept whole in `<arm>/kept/`, with its inputs,
   outputs, `outputs.model`, state, seed, and trace-store cutoff pointer (without copying
   the trace history), so `scripts/rerun_agent_code.py` reruns it identically.
6. **Colab down:** taken down by hand when the run ends (`scripts/colab_llm.sh down`).

**What crosses to Colab:**
- **Sent:** the fit code, released parquet views up to `fit_cutoff_h`, and delta
  `float32` traces from `<arm>/traces/` up to `fit_cutoff_h`.
- **Back:** the fitted state, its log and the package versions.
- **Never sent:** sealed data or non-ML statistics.

## 7. Memory across blocks

**A block:**
- **What it is:** a 21-day job. Block n names block n−1 with `continue_from`.
- **What carries:** each arm's fab, and the line keeps running from where it stopped.
- **What's new:** a sealed fault segment.

**Carried for each arm** (`<arm>/state.pkl`):
- the method's state:
  - checker claims;
  - threshold bars;
  - watch charts;
  - monitors;
  - the role conversations;
- the arm's cumulative released rows, verdicts and budget counts (a method's state is all
  its attributes);
- the ranker's state: WM2's fitted models, their history and the refit clock;
- the loop's queue and cool-downs.

**Continuation rule:** a block can continue another only if every arm of it finished
and the `fab` and `methods` settings match—with `Job._in_todays_form` allowing a
continuation from an averages-only block to enable `[fab.traces]` (and `fixed_script`'s
`trace_claims_per_sweep`) while keeping `WM2` and all carried stores.

**Stop and resume** (`saves.py`, `arms.py`):
- **Daily save:** after the step crossing each fab day, each arm writes a temporary save
  and renames it atomically to `<arm>/saves/<hour>/` (`state.pkl`, `save.json` with event
  and row counts and appended file byte sizes, and `sealed/line.pkl`), replacing the
  previous day's save. A finished job drops its day saves after scoring.
- **Clean stop:** `run_jobs.py --stop <id>` or `SIGTERM` writes `STOP`; each arm stops
  after its next day save, writes `stopped.json` with no `score.json`, and exits with
  code 5. A kill loses at most one fab day.
- **Resume on new code:** a job with `continue_from = "<stopped id>"` restores each arm's
  last save on the new code, copies the stopped job's events, rows, appended stores and
  `<arm>/traces/` up to their saved sizes, scores the whole block as if uninterrupted,
  and records `resumed_from`, `resumed_at_h` and `code_versions` in `provenance.json`.
- **Carried blobs:** kept call blobs stay in the stopped job's folder; `rerun.py` finds
  them in `runs/<id>` or, after the stopped job is archived, in `archive/<id>*` by sha256.

**Carried as stores:**
- **Trace store** (`<arm>/traces/`): each block keeps its own append-only `float32` store
  (`~28 MB` per arm per block); readers follow `continue_from` to earlier blocks without
  copying them forward.
- **Tool library** (`library/`): scripts of repaired claims, with the top 8 shown to
  every role.
- **Case memory** (`cases/`): claims and verdicts. The 3 most similar are recalled in
  each wake.
- **Past-work store** (`past/`): earlier blocks' claims, models, code and inspections.
  - **Import:** brought in at the block's start.
  - **Reading it:** the agents read it with `past`.
  - **Reuse:** they reuse a model by its claim id, as it is or refit.
  - **Outcomes:** the agents' own checker results and verdicts, never the truth.

**5-block continuous evaluation chain:**
- **Blocks 1–4 (`Days 1–84`, 21 days each):** continuous fab line and carried `state.pkl`,
  `WM2`, `library/`, `cases/`, and `past/` across sequential 21-day segments via
  `continue_from` (averages-only sensor history).
- **Block 5 (`configs/jobs/ctx_gemini_036_5.toml`, `Days 85–105`):** continues Block 4
  with `[fab.traces] enabled = true`, 100-step 1 Hz etch traces (`<arm>/traces/`) and 40
  `trace_stats` features, real `scikit-learn` and `torch` ML / `LSTM` GPU fits,
  pre-lookback out-of-sample fit cutoffs, daily saves, and `WM2`.

## 8. Scoring in dollars

**Wafers lost per fault:**
- **Counted:** the wafers through the culprit from its first changed wafer until the first
  inspection request on it, at or after onset.
- **Stopped:** at the fault's end, which is a repair, the status quo's sort repair, or
  the run's end.
- **Paired:** arms are matched by fault (segment, kind, occurrence).

**False leads:**
- **False lead:** a rank-1 episode on an entity with no fault.
- **Wrong inspection:** an inspection that found no fault, counted per week.

**Money:**
- **An arm's cost:** wafers lost, wafers that wrongly held machines would have run, and
  every inspection.
  - **Inspection prices:** tool down time, SEM, FIB, wafers destroyed and engineer hours.
  - **Low and high:** each is priced at both ends of a sourced range (`costs.toml`).
  - **Wafers:** \$1,000–\$17,000 each.
- **Saving:** the status quo's cost less the arm's.

## 9. Where results go

| When | Where |
|---|---|
| While running | `<results>/runs/<job id>/` on the VM disk, where `<results>` is the `results` folder in `local.toml`; logs in `run_logs/` |
| Finished | `moves.py` copies the run folder, logs (`run_logs/`) and rerun reports (`reruns/`) into `gitclone/ai_semi/results/.partial/`, verifies every file byte for byte, renames into `gitclone/ai_semi/results/runs/<job id>/` (plus `run_logs/` and `reruns/`), and sets the VM copy aside in `moved_to_shared/` (exit code 4 if a move fails; `run_jobs.py --move <id>` moves the runner's own log after exit) |
| Broken (stopped early, no save) | Archived to `gitclone/ai_semi/results/archive/<job id>/` (and VM `archive/`), with a row added to `archive/README.md` |
| Stopped at a day save | Stays on the VM (`<arm>/saves/<hour>/`, `stopped.json`, no `score.json`, exit code 5) while its resuming job runs; moves to `gitclone/ai_semi/results/archive/<job id>/` (`"resumed by <id>"`) once the resuming job finishes and moves |
| Reruns of agent code | `reruns/<stamp>_<job id>_<arm>/` (moved to shared `results/reruns/` for finished runs) |
| LLM cache | `llm_cache/` under the results root |
| Explorer page | After moving a finished run, `run_jobs.py` calls `scripts/viz_explorer.py --add <job id>`, writing `gitclone/ai_semi/results/viz/explorer/<stamp>/` and updating `LATEST.txt`; a session republishes that folder to the fixed link |

**A run folder:**

| File | What |
|---|---|
| `provenance.json` | Job settings, `code_version` (and `resumed_from`, `resumed_at_h`, `code_versions` when resumed), seed, machine |
| `events.jsonl` | Every arm's events: steps, leads, requests, actions, verdicts, wakes, tool calls, claims, checks, errors |
| `rows.jsonl.gz` | Every released row, as each arm saw it |
| `score.json` | Each arm's per-fault wafers, false leads and dollars (absent on a stopped run, which has `stopped.json` instead) |
| `explorer_run.json` | The explorer page's file, including `model_claims` counts by learned class vs statistic |
| `<arm>/state.pkl` | What a continued block restores (while running, daily saves live in `<arm>/saves/<hour>/` and are removed at finish) |
| `<arm>/traces/` | Append-only 1 Hz etch traces (`traces.f32` and `index.jsonl`, `float32`), when `[traces] enabled = true` |
| `agents/transcript.jsonl` | Every agent message, word for word |
| `agents/library/`, `cases/`, `past/` | The carried stores |
| `agents/kept/` | Every agent code run, rerunnable (`index.jsonl` and `blobs/`) |
| `<arm>/sealed/` | Truth and the fab's state. Never read by an arm. |

## 10. Rules the system keeps

- **No look-ahead:**
  - an arm sees a value or trace only once it is known;
  - each checker window uses only newly released lots, and pre-lookback model fits are
    cut at `since_h - 336 h` when `>= 200` prior rows exist.
- **Splits:** by lot or chamber, never by wafer.
- **Real ML only on GPU:** `sandbox_server.model_kind` classifies fitted states; only
  fitted `scikit-learn` or `torch` models go to Colab, while statistics stay on the VM.
- **Blinding:** fault plans are seeded and sealed, seeds are drawn after the freeze, and
  no arm reads the truth.
- **Pairing:** every arm of a job runs on one seed and one machine.
- **Calibration in the run:** nothing is tuned beforehand. Bars start at textbook
  values and move with verdicts.
- **Never overwrite:**
  - **Job ids:** content-addressed;
  - **Files:** created in exclusive mode;
  - **Moves and reruns:** stage in `.partial/` and set old or VM copies aside.
- **Agent output is untrusted:** a guard sits on every agent-facing boundary.
- **Feature sign-off:** a plug-in runs for real only once its feature is signed off
  (`configs/features.toml`).
- **Size limits:** product code stays under 15,000 lines, each module under 400 lines,
  and each class under 200 lines (`tests/test_size.py`).
- **Agent text:** each role's fixed text, with its tool lines, fits 4 paragraphs and 350
  words (`tests/test_size.py`).

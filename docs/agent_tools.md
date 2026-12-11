# Agent Tools, Sandbox, and ML Methods

CRISP-DM phase 4 (Modeling).

Grounded in the [AI for Semiconductors course](https://aikhan123.github.io/khan-lab-website/ai-semiconductors-course.html)
and its notebooks (`github.com/aikhan123/khan-lab-website/tree/main/AI4Semi/notebooks`),
following the course's agentic lab pattern (site Module 4,
`agentic_etch_lab_ECE8803_AI4_2.ipynb`): typed JSON tool schemas, explicit per-wake and
per-shift budgets, a deterministic sandbox for agent-written Python and ML models, and
POPPER-style sequential error control. Module citations below are written as
**site / syllabus** (for example, `VM 6/6`).

## 1. Role Tools, Prompts, and Budgets

The agent team wakes on each 24 h shift sweep and on 2-sigma watch-chart or monitor trips
(up to 28 trip wakes per week), running **search → test → critic** in order
(`configs/agents.toml`, `src/ai_semi/agents/tools.py`, `past.py`).

| Tool | Roles | What it does |
|---|---|---|
| `compare` | search, test, critic | Computes the peer-adjusted z-score of each entity's change in `column` of `view` over `window_h` against its earlier 168 h baseline, less the fleet median |
| `run_python` | search, test, critic | Runs agent-written Python in the isolated sandbox on `tables` (all released views including `trace` and `trace_stats`), `load_traces(uids)` -> `(N, 100, 5)` `float32`, `decode_wafer_map(hex)` -> `(32, 32)`, `compare`, `torch`, and `scikit-learn` (`60 s` CPU, `4 GB` RAM) |
| `claim` | test | Commits a directional hypothesis (`direction` `+1` or `-1` on `entity_id` since `since_h`) on any view (`sensor`, `depth`, `trace`, `trace_stats`, `defect`, `dep`, `film`, `adi_cd`, `sort`), with optional `script` (library tool), `value(frame)`, `fit(tables)` + `value(frame, state)`, or `model=<claim id>` (`refit=true/false`) |
| `world_model` | search, test, critic | Queries `WM2` for counterfactual wafers saved (`inspect_repair`, `reroute_2h`, `reroute_12h`, `hold_2h`, `wet_clean`), ensemble spread, pending-lot sort fail risk, and stage blame |
| `request_metrology` | search | Requests extra `etch_depth` readings on `k` (`1–10`) recent wafers of a chamber (`"auto"` picks highest `WM2` uncertainty, within the fab's 20/day budget) |
| `set_threshold` | test | Adjusts the `checker` or `watch` alarm `alpha` within configured bounds, logging the reason |
| `review` | critic | Keeps or rejects an open or accepted claim (`decision="keep"|"reject"`) with a logged reason |
| `past` | search, test, critic | Searches and inspects earlier blocks' claims, fitted models, code, and engineer inspections, showing only the agents' own checker results and verdicts (never sealed truth) |
| `<library_tool>` | search, test, critic | Up to 8 promoted scripts from earlier confirmed repairs (`library/`), callable directly as tools |

**Budgets and conversation management:**
- **Role prompts:** each role's fixed instructions (`configs/roles/*.md`), together with
  its tool descriptions, fit within **4 paragraphs and 350 words** (`tests/test_size.py`).
- **Tool and token budgets:** `search` 6 tool calls, `test` 8 tool calls, `critic` 3 tool
  calls per wake; `128` LLM calls per 24 h shift; `64,000` tokens per wake; `100` scripted
  claims per run.
- **Fab-clock latency:** prompt, output, and thinking tokens are charged on the fab clock
  at fixed per-model rates, and each Colab GPU fit adds `60 s`.
- **Carried context and compaction (`agents/conversation.py`):** each role maintains a
  `65,536`-token carried conversation across wakes. At `80%` full, the `compact` agent
  summarizes it toward `20%` in an isolated `agy` process:
  - `_AgyStream.send` enforces a hard `13,107`-token stream cap (`cut_at_cap: true`); if
    cut, compaction skips retry and trims immediately so recent turns are preserved.
  - `configs/roles/compact.md` places critical items first, copies machine IDs, claim
    numbers, and hours verbatim, and keeps a single line of evidence per item (reading,
    direction, z-score), never copying raw tables.

## 2. Sandbox and Data Interface

Agent code in `run_python`, `fit`, and `value` executes in a forked child of
`src/ai_semi/agents/sandbox_server.py`:

- **Isolation:** no network access, read-only `/data` snapshot, isolated `/tmp` workspace
  (files `<= 64 MB` hashed and tracked for deterministic reruns), and zero import or
  filesystem path to `fab/faults.py`, `data/sealed_plans/`, or `<arm>/sealed/`.
- **Limits and preloads:** `60 s` CPU / `60 s` wall limit and `4,096 MB` address-space
  headroom past preloaded `torch`, `sklearn.linear_model`, and `sklearn.ensemble` (plus
  `numpy`, `pandas`, `scipy`). Every call seeds `random`, `numpy`, and `torch`.
- **In-scope helpers and views:**
  - `tables`: dictionary of DataFrames containing only rows with `known_at_h <= now_h`
    (`lot_history`, `sensor`, `trace`, `trace_stats`, `metrology`, `depth`, `defect`,
    `dep`, `film`, `adi_cd`, `litho`, `sort`, `maintenance`).
  - `load_traces(uids)` -> `np.ndarray` of shape `(N, 100, 5)` (`float32`): reads the 1 Hz
    etch traces (stabilize 20 s, main etch 55 s, over-etch 25 s across the 5 etch sensors)
    from `<arm>/traces/` (following `continue_from` across earlier blocks without copying)
    for any requested `wafer_uid` sequence with `known_at_h` within the snapshot cutoff.
  - `decode_wafer_map(hex_str)` -> `(32, 32)` binary failed-die array for `defect` and
    `sort` maps.
  - `compare(...)` and `saved_state()` (for inspecting or wrapping a reused `past` model).
  - Guard against cross-entity leakage: lag or rolling operations (`.diff`, `.shift`,
    `.rolling`, `.ewm`, `.pct_change`) without `groupby(<entity_col>)` are rejected before
    registration.

## 3. Course-Grounded ML and Sequence Methods

Rather than hard-coding narrow detectors, `search` and `test` write and train
lot-grouped (`GroupKFold` / `GroupShuffleSplit` by `lot_id`, leaving target machines out
or fitting on peer machines) `torch` and `scikit-learn` models (`docs/ml_tools_from_course.md`):

| Category | Course methods (`torch` / `scikit-learn`) | Views & inputs | Claimed per-wafer / per-row signal (`value`) | Course module |
|---|---|---|---|---|
| **Sequence models on 1 Hz traces & series** | `torch.nn.LSTM`, `nn.GRU`, `nn.Conv1d` (supervised VM or healthy-trace sequence autoencoder), dynamic PCA, DTW / landmark trace alignment | `tables["trace"]` + `load_traces(uids)` `(N, 100, 5)`, `tables["trace_stats"]`, per-chamber wafer sequences | Per-wafer trace prediction residual or sequence reconstruction error (SPE) on chamber vs. peers | SPC 5/5, VM 6/6, FDC 2/2 |
| **Virtual metrology (VM)** | `nn.Sequential` `MLP` (and 5-net MLP ensembles), `RidgeCV`, `LassoCV`, `PLSRegression`, `HistGradientBoostingRegressor`, `GaussianProcessRegressor` | `sensor` 5 means + `trace_stats` + `product` + `supplier` (`lot_history`) -> `metrology` `etch_depth` (or `dep` -> `film`) | Signed depth residual `y - y_hat` (or predicted depth shift on unmeasured wafers) on chamber vs. peers | VM 6/6, Intro 1/1, BO 8/11 |
| **Wafer-map yield & defect models** | `nn.Conv2d` CNN (`3×[Conv2d–ReLU–MaxPool2d]–AdaptiveAvgPool2d`), polar features + `RandomForestClassifier`, convolutional autoencoder, masked-map pretraining + fine-tune | `defect` `map_packed` (`32×32`, known 1–3 h after etch) -> `sort` `die_yield` / `pass` | Predicted yield loss or map reconstruction error on inspected, unsorted wafers (`120–168 h` ahead of sort) | Defect 3/4 |
| **Multivariate FDC & outlier screening** | `PCA` (`T²` and SPE with 99th-percentile limits, contribution analysis), nonlinear `MLP` autoencoder SPE, `IsolationForest`, `OneClassSVM`, Mahalanobis, lot DPAT | `sensor`, `trace_stats`, `dep` (8 SECOM features), `sort` (`vt_mv`, `leak_log`) | Wafer `T²` / SPE excursion score or parametric outlier score per machine | FDC 2/2, SPC 5/5, Test 7/7 |
| **Confound & regime checks** | Stratified residual comparison across `(dep_tool, etch_chamber)` pairs; post-wet-clean seasoning curve (`depth_resid`) and gauge comparison across `metrology_tool_id` | `lot_history` joined to `sensor`, `depth`, `film`, `metrology`, `maintenance` | Machine-specific effect after conditioning on upstream routing, wet-clean age, or gauge | SPC 5/5, VM 6/6, POPPER |
| **World-model & cross-block transfer** | `world_model` (`WM2` counterfactual rollouts); `past` + `claim(model=<id>, refit=...)` reusing or refitting earlier blocks' models | 8 core `SOURCES` (`WM2`); `past/` store of prior blocks' claims and states | Expected wafers saved for lead triage; reused or refitted model residual on new lots | Agentic 4/13, RL 9/12, Transfer 11/8 |

## 4. Checker, GPU Model Gate, Provenance, and Monitors

- **Commit-then-reveal checker (`src/ai_semi/methods/checker.py`):**
  - Every claim is registered before any evaluation window is revealed and is tested once
    per new 24 h window against a peer-augmented in-run null (`336 h` lookback + peers in
    each tested window), calibrated into e-values via Vovk's calibrator ($e = \kappa
    p^{\kappa - 1}$) and accepted when $E \ge 1/\alpha$ ($\alpha$ updated daily toward
    `0.5` wrong inspections/week).
  - **504 h `value` window slice:** `value` runs on rows from `since_h - 504 h` onward
    (`336 h` lookback null + `168 h` baseline) so neural sequence passes over 1 Hz traces
    stay well within the `60 s` CPU budget.
  - **Pre-lookback `fit_cutoff_h` split:** when `>= 200` rows exist on the claim's view
    before `since_h - 336 h`, `fit(tables)` receives a snapshot cut at `fit_cutoff_h =
    since_h - 336 h` (`fitted_h` set there), giving newly trained models the full `336 h`
    out-of-sample lookback null immediately at registration.
- **Real-ML GPU gate (`sandbox_server.model_kind`, `src/ai_semi/agents/gpu.py`):**
  - Every model claim's `fit(tables)` runs in the VM jail first. `model_kind` inspects the
    returned state up to two containers deep.
  - **Learned model:** a fitted `scikit-learn` estimator (recorded by public class, e.g.
    `sklearn.ensemble.HistGradientBoostingRegressor`) or a `torch` `nn.Module` / tensor
    state dict. Only learned models (plus VM trials hitting CUDA/nvidia/MemoryError/wall
    kill) run on the on-demand Colab L4 GPU (`900 s` wall limit, VM package version
    pinning, and incremental delta upload of `<arm>/traces/` up to `fit_cutoff_h` checked
    by row count and sha256).
  - **Statistic:** dicts, scalars, arrays, or unfitted estimators remain on the VM CPU,
    never start or call Colab, record `kind="statistic"`, and return an explicit notice to
    the test agent.
- **Deterministic kept provenance (`<arm>/kept/`, `scripts/rerun_agent_code.py`):** every
  `run_python`, `fit`, `gpu_fit`, and `value` execution records its code, input table
  hashes, trace-store cutoff pointer, `/tmp` file blobs, `outputs.model`, stdout/stderr,
  and RNG seed. `rerun_agent_code.py` replays every call in an isolated jail (resolving
  carried blobs across `runs/<id>` and `archive/<id>*`) and verifies numerical agreement.
- **Monitors (`src/ai_semi/agents/learning.py`):** when an engineer verdict confirms a
  repaired lead, its column/script becomes a monitor checked every `4 h` (`z = 4.0`) on
  the repaired machine and its sister chambers, opening a claim and waking the team if the
  signature recurs, while its script is promoted into `library/`.

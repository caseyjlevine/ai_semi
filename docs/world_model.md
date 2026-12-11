# World Model (`WM2`)

CRISP-DM phase 4 (Modeling), evaluated in phase 5.

> "A world model learned from the fab's logs ranks the leads by how many wafers are at
> risk if nothing is done."

The system uses a single learned fab-level world model, **`WM2`** (`src/wm2/`,
`src/ai_semi/wm2_ranker.py`; configured in `src/wm2/configs/wm2_model.toml` and
`configs/run.toml [ranker.wm2]`). All block runs set `ranker = "wm2"`, and the agents
query `WM2` directly via the `world_model` tool. In semiconductor manufacturing terms,
`WM2` acts as a learned fab digital twin: a world model in the ML sense.

## 1. Definition

`WM2` is a learned, action-conditioned latent-state model of how the fab line evolves,
$p(z_{t+1} \mid z_t, a_t)$, rolled forward in imagination under candidate interventions
versus `"do nothing"` (Ha & Schmidhuber 2018; PlaNet; DreamerV3).

| Element | Specification |
|---|---|
| Time step | `1 h` of fab time (`run.toml`) |
| Inputs (`known_at <= t`) | Only the 8 core released `SOURCES` (`lot_history`, `dep`, `sensor`, `litho`, `metrology`, `defect`, `sort`, `maintenance`), with missing and delayed values masked. `WM2` never reads `trace_stats` or `<arm>/traces/`. |
| Candidate actions $a_t$ | `none` ("do nothing"), `inspect` (and repair if faulty), `hold`, `reroute`, `wet_clean`. Product and supplier mix are exogenous context, not actions. |
| Latent state $z_t$ | Per-machine hidden health for deposition tools and etch chambers plus line work-in-progress (WIP). Inferred online from released history, never given ground-truth fault labels. |
| Training signal | Self-supervised open-loop forecasting of delayed lot outcomes (`sort` failures, `etch_depth` deviation, `defect` count) under logged drivers and interventions. |

## 2. `WM2` Architecture

| Part | Specification | Code |
|---|---|---|
| A. Health | One deterministic 16-dimensional GRU state per deposition tool and per etch chamber. Weights are shared by machine type with no machine identity embedding. Each machine's state updates strictly from its own events and drivers (actions, wafers processed); no messages pass between machines. | `src/wm2/wm2_model.py`, `src/wm2/wm2_events.py` |
| B. Flow | An hourly fluid-conservation model of the line (`starts -> deposition tools -> etch chambers`), estimated at decision time $t$ from recent `lot_history`: arrival rate, routing fractions, tool capacities, and WIP. Holding a tool stops it while its queue waits; rerouting diverts its queue and new arrivals onto peer tools; total wafers are conserved. | `src/wm2/wm2_flow.py` |
| C. Lot head | Additive over each lot's route: $z = f_{\text{dep}}(\text{health}, \text{age}) + f_{\text{etch}}(\text{health}, \text{age}) + \text{product} + \text{supplier} + \text{bias}$. Predicts lot sort failures (binomial over 25 wafers), etch depth deviation (Gaussian), and defect count (Poisson), and decomposes stage blame between the lot's deposition tool and etch chamber. | `src/wm2/wm2_model.py` |
| Counterfactual wafers saved | Flow model B's wafers routed through the target machine multiplied by Lot head C's fail probability. A lead's expected wafers saved is $\mathbb{E}[\text{lost} \mid \text{do nothing}] - \mathbb{E}[\text{lost} \mid \text{action}]$ over `inspect`, `hold`, `reroute`, or `wet_clean`. | `src/wm2/wm2_predict.py`, `src/wm2/api.py` |
| Training target | Filter history for `240 h` up to a sampled cutoff, then roll out `144 h` open loop under the logged drivers. Every lot outcome unknown at the cutoff is a supervised target; lots never sorted are masked; half the sampled windows include a logged hold, reroute, or repair. | `src/wm2/wm2_model.py` |
| Ensemble | 5 independently seeded ensemble members. The ensemble mean provides point predictions of expected wafers lost/saved, and member disagreement (spread) guides metrology requests. | `src/wm2/wm2_online.py` |

## 3. Online Learning and Cross-Block Continuity

`WM2` learns online during the run from released observations rather than from pre-run
simulation pools (`learning_start = "carried"` across continued blocks; pool pretraining
exists only as an off-by-default `oracle_pretrained` reference):

- **Strict time gating:** at fab hour $t$, every row `WM2` trains or filters on has
  `known_at_h <= t` (or was learned under the same rule in an earlier block continued via
  `continue_from`).
- **Refit schedule:** first fit at `48 h`, then every `24 h`. Each member runs `200`
  gradient steps on its initial fit and `50` warm-started steps (preserving weights and
  optimizer state) on each subsequent daily refit. Refit $k$ of member $i$ is
  deterministically seeded from the job seed, refit index, and member index.
- **Fixed references and scalers:** each product's and supplier's reference level and each
  feature scaler entry is locked the first time enough released observations exist and
  never shifts retroactively.
- **Refit history:** `state.pkl` retains every refit's weights so any query at hour $t$
  uses the latest refit completed at or before $t$, and resumed runs reproduce identical
  tensors.

## 4. Prediction Regimes (`src/wm2/api.py`)

Because wafer sort is delayed by `120–168 h`, `WM2` transitions across three regimes as
released evidence accumulates:

1. **Before the first fit (`t < 48 h`):** flow heuristic (`throughput × horizon`).
2. **After the first fit, until 50 lots are sorted:** predicted `etch_depth` and `adi_cd`
   mapped through the CD spec (`45 ± 2 nm`) once at least 50 readings exist for that link
   (falling back to the flow heuristic before 50 readings).
3. **Once 50 lots are sorted:** the learned binomial fail head on `C. Lot head`, combined
   with the CD spec link for litho scanners and gauge-bias attribution (`0` wafers at risk
   on wafers themselves, isolating measurement bias) for metrology tools.

## 5. Live Decision Rules and Agent Integration

`WM2` drives two distinct horizons in live operation (`src/ai_semi/wm2_ranker.py`,
`wm2_helpers.py`, `orchestrator.py`):

- **Lead ranking (sort-delay horizon):** orders active leads across deposition tools, etch
  chambers, scanners, and metrology tools by $P(\text{real}) \times
  \text{expected\_wafers\_saved}$ to the sort horizon, since an uninspected fault keeps
  damaging wafers until sort catches it.
- **Hold, reroute, and wet-clean decisions (inspection-window horizon):** because an
  inspected fault is repaired after the `2 h` inspection either way, holding the machine
  during inspection saves only the wafers that would run during the inspection window:
  $$P(\text{real}) \times \text{wafers\_at\_risk} \times \text{wafer\_cost} \ge \text{inspection\_h} \times \text{tool\_hour\_cost}$$
  Once `WM2` is fitted, the ranker directly compares `WM2`'s predicted loss under no
  action, a `hold`, a `reroute`, and a `wet_clean`, and can issue protective reroutes or
  wet cleans for non-status-quo arms.
- **Uncertainty-guided metrology:** selects the etch chamber and recent unmeasured wafers
  with the highest ensemble spread (`request_metrology` with `entity_id="auto"` and the
  human script's metrology budget).
- **Agent `world_model` tool and wake brief:** every wake brief summarizes `WM2`'s top
  at-risk machines, and any role can call `world_model(entity_id, entity_type)` to obtain
  counterfactual wafers saved (`inspect_repair`, `reroute_2h`, `reroute_12h`, `hold_2h`,
  `wet_clean`), ensemble spread (`z_std`, `p_std`), pending-lot sort fail risk, and stage
  blame.

## 6. Blinding and Isolation

- `WM2` reads data exclusively through `ReleasedTables` on the 8 core `SOURCES` and never
  imports fault-plan modules, simulator internals, or `<arm>/sealed/`.
- Adding 1 Hz traces (`[fab.traces] enabled = true`) leaves all 8 core `SOURCES`
  row-for-row identical on the same seed (`sensor` gains no extra `*_mean` columns), so
  `WM2`'s inputs and behavior are invariant to trace generation.

## 7. Evaluation and Baselines

- **Industry W@R baseline (`ranker = "throughput"`):** fabs conventionally estimate wafers
  at risk (W@R) from throughput since the last good measurement. Comparing `ranker = "wm2"`
  against `ranker = "throughput"` on identical seeds isolates `WM2`'s value in wafers
  saved, false-hold tool hours, and net dollars saved.
- **True counterfactual accuracy:** because simulator state is serializable, the scorer
  can restore any decision point, execute each candidate action (`none`, `hold`, `reroute`,
  `wet_clean`, `inspect`), and compare true versus `WM2`-predicted wafers lost.
- **Adaptation across customer-mix switches:** evaluates prediction error and ranking
  quality before and after the mid-block product/supplier mix switch under daily online
  warm-started refits.

## 8. Course Alignment and References

- **Course alignment:** combines digital twins and virtual metrology (site Module 6),
  cost-sensitive escape-vs-overkill decision rules (Module 7), model-based planning fitted
  to logged transitions (Module 9 RL, Lecture 1, PDF p. 77–78), sequential latent-variable
  modeling (Module 12), and process-physics structure (Module 13; Vasudevan guest lecture
  at 00:47).
- **References:**
  - Ha & Schmidhuber (2018), [World Models](https://arxiv.org/abs/1803.10122)
  - Hafner et al. (2019), [PlaNet: Learning Latent Dynamics for Planning from Pixels](https://arxiv.org/abs/1811.04551)
  - Hafner et al. (2023), [Mastering Diverse Domains through World Models (DreamerV3)](https://arxiv.org/abs/2301.04104)

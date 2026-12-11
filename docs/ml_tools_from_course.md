# ML tools from the course

Reference mapping of every machine-learning and statistical method in the AI for
Semiconductors course against the Block 5 system data and agent sandbox. Every row cites
its primary course source.

**Sources, in priority order**
1. **Course website:** https://aikhan123.github.io/khan-lab-website/ai-semiconductors-course.html
   and `gitclone/khan-lab-website/AI4Semi/` (Modules 1–9 posted; Modules 10–14 syllabus and
   site summaries only).
2. **Course clone `gitclone/khan-lab-website/AI4Semi/`:**
   - 9 notebooks, read as JSON;
   - 19 slide PDFs and the HW1 PDF.
3. **Read-only course folder:** `ece8803_ai4/hw/hw2/HW2+-+Wafer+Map+Classification.pdf` and
   `ece8803_ai4/lectures/Interactive+Design+Workshop+of+a+Cooling+Channel+short+version.pdf`.
4. **Syllabus and transcripts:** `docs/reference_text/syllabus.txt` and the 23 files in
   `transcripts/`.
5. **Cross-check:** `docs/agent_tools.md`.

The course's files are not in this repository. The paths here are where they were read:
a clone of the course website (`gitclone/khan-lab-website/`), the course folder
(`ece8803_ai4/`), and text copies of the syllabus and the lecture transcripts
(`docs/reference_text/`, `transcripts/`) in the author's working folder.

**Numbering.** "M" is the site's module number. Other sources number differently:
- notebook folder `Module 6 SPC` is M5, and `Module 7 Virtual Metrology` is M6;
- the BO decks say "Module 9" and are M8;
- the syllabus calls BO Module 11 and RL Module 12.

"p" is the PDF page; printed slide numbers run about one lower.

## Source keys

| Key | File |
|---|---|
| N2-1 / N2-2 / N2-S | `notebooks/Module 2 FDC/ECE8803-AI4_Lecture-1_FDC.ipynb` / `ECE8803-AI4_Lecture-2_MSPC.ipynb` / `ECE8803-AI4_Lecture-2S_Eigenfaces.ipynb` |
| N2-HW | `notebooks/Module 2 FDC/hw1/ECE8803-AI4_HW1_starter.ipynb` |
| N3-1 / N3-2 | `notebooks/Module 3 Defect Classification/module 3 lecture 1.ipynb` / `module 3 lecture 2.ipynb` |
| N4 | `notebooks/Module 4 Agentic AI as a Process Engineer/agentic_etch_lab_ECE8803_AI4_2.ipynb` |
| N5 | `notebooks/Module 6 SPC/statistical-process-control.ipynb` (M5) |
| N6 | `notebooks/Module 7 Virtual Metrology/virtual-metrology.ipynb` (M6) |
| S1 | `slides/AI4Semi - Module Intro - Lecture 1.pdf` |
| S2-1 / S2-2 / S2-3 | `slides/AI4Semi - Module 2 - FDC : Lecture 1.pdf` / `Lecture 2.pdf` / `Lecture 3_supplement_PCA.pdf` |
| S3-1 / S3-2 | `slides/AI4Semi - Module 3 - Defect Classification : Lecture 1.pdf` / `Lecture 2.pdf` |
| S4 | `slides/AI4Semi - Module 4 Agentic AI - Lecture 1.pdf` |
| S5-1 / S5-2 / S5-3 | `slides/AI4Semi - Module SPC - Lecture 1.pdf` / `2.pdf` / `3.pdf` |
| S6-1 / S6-2 | `slides/AI4Semi - Module Virtual Metrology - Lecture 1.pdf` / `2.pdf` |
| S7-1 / S7-2 | `slides/AI4Semi - Module Test & Qualification - Lecture 1.pdf` / `2.pdf` |
| S8-1 / S8-2 | `slides/AI4Semi - Module 8 - Bayesian Optimization : Lecture 1_recording.pdf` / `Lecture 2_recording.pdf` |
| S9-1 / S9-2 | `slides/AI4Semi - Module 9 - Reinforcement Learning : Lecture 1.pdf` / `Lecture 2.pdf` |
| HW2 | `ece8803_ai4/hw/hw2/HW2+-+Wafer+Map+Classification.pdf` |
| Syl | `docs/reference_text/syllabus.txt` |
| T0901, T1001, T1015, T1022 | `transcripts/ECE_8803_AIQ_<MM-DD>-2026__HD_1080_-_WEB__H264_4000.txt` (09-01 M2; 10-01 guest, VM; 10-15 M7 L2; 10-22 guest, TEL) |
| T0903, T0915, T1013 | `transcripts/ECE_8803_AIQ_<MM-DD>-2026__Source.txt` (09-03 M2/M3; 09-15 M3 L1; 10-13 M7 L1) |
| TOH | `transcripts/off-cycle_class_office_hour_tomorrow__Oct_2__2026_during_10.30am-12p_eastern__HD_1080_-_WEB__H264_4000.txt` |
| TRL1 / TRL2 | `transcripts/AI4Semi_Module_9_Reinforcement_Learning_Lecture_1_wOGombCNyHc.txt` / `..._Lecture_2_sMMWReaTTvY.txt` |
| TAIQ | `transcripts/Special_Topics_-_ECE-8803-AIQ__HD_1080_-_WEB__H264_4000.txt` (M4) |
| TGiri / TJG | `transcripts/Giri_Agentic_AI_Semiconductor_2026_07_17__HD_1080_-_WEB__H264_4000.txt` / `Guest_lecture_by__Dr._Janhavi_Giri__NetApp__HD_1080_-_WEB__H264_4000.txt` |
| TRV / TLM | `transcripts/Guest_lecture_by_Dr._Rama_Vasudevan__ORNL___Source.txt` / `Guest_Lecture_by_Dr._Larry_Melvin__Synopsys___HD_1080_-_WEB__H264_4000_2.txt` |

## What the agents receive

Code and config references (`gitclone/ai_semi/` and `docs/datasets.md`):
- `src/ai_semi/fab/wafers.py`, `fab/flow.py`, `fab/upkeep.py` and `types.py` (`SOURCES`);
- `src/ai_semi/agents/tools.py`, `agents/sandbox_server.py` and `agents/gpu.py`;
- `configs/agents.toml`, `configs/fab.toml` and `configs/jobs/ctx_gemini_036_5.toml`.

| View | Columns |
|---|---|
| sensor | `wafer_uid, lot_id, product, slot, tool_id, chamber_id, end_h`, plus 5 main-etch sensor means: `rf_power_w_mean, chamber_pressure_mtorr_mean, gas_flow_sccm_mean, oes_endpoint_au_mean, wall_temp_c_mean` |
| trace | `wafer_uid, lot_id, product, tool_id, chamber_id, known_at_h` (when `[fab.traces] enabled = true`), paired with `load_traces(uids)` -> `(N, 100, 5)` `float32` 1 Hz etch traces (stabilize 20 s, main etch 55 s, over-etch 25 s) |
| trace_stats | `wafer_uid, lot_id, product, tool_id, chamber_id, known_at_h`, plus the 40 Module 7 step features: 5 sensors × (`main`, `over`) × (`mean`, `sd`, `slope`, `range`) (when `[fab.traces] enabled = true`) |
| metrology | `wafer_uid, lot_id, kind` (`etch_depth`, `film`, `adi_cd`), `metrology_tool_id, requested, measured_h, mean_um` |
| defect | slots 2, 7, 12, 17 and 22: `wafer_uid, lot_id, chamber_id, defect_count, edge_count, map_packed` (32×32 failed-die map) |
| sort | `wafer_uid, lot_id, product, die_yield, pass, map_packed` (failed dies, spec fails included), `vt_mv, leak_log` |
| dep | `wafer_uid, lot_id, tool_id`, plus 8 SECOM-derived values |
| litho | `wafer_uid, lot_id, scanner_id, product` |
| lot_history | `lot_id, step, tool_id, chamber_id, product, supplier, track_in_h, move_out_h`, … |
| maintenance | `tool_id, chamber_id, kind, start_h, end_h`, … |

Facts that govern the "applies" column:
- **1 Hz traces and step summaries (`[fab.traces] enabled = true` in Block 5):** every
  etched wafer has a `(100, 5)` `float32` trace in `<arm>/traces/` read via
  `load_traces(uids)` and 40 step features in `trace_stats`.
- **No map class labels:** wafer maps carry no WM-811K class label.
- **No spec limits:** no view and no role prompt (`configs/roles/*.md`) exposes spec limits.
- **The jail (`run_python`):**
  - `tables`, `load_traces(uids)`, `compare`, `np`, `pd`, `saved_state()`, and
    `decode_wafer_map(hex)` → 32×32 array;
  - 60 s CPU, 4,096 MB, no GPU.
- **Preload:** with `model_claims` on, `torch`, `sklearn.linear_model` and
  `sklearn.ensemble` are preloaded.
- **Installed in `.venv`:** `numpy` 2.5.4, `pandas` 3.1.1, `scipy` 1.18.1,
  `scikit-learn` 1.9.1, `torch` 2.15.0.
- **Not installed:** `shap`, `statsmodels`, `botorch`, `gpytorch`, `xgboost`, `pymc`,
  `gudhi`, `ripser`.
- **Model claims (`claim` tool):** `fit(tables)` runs in the VM jail first
  (`sandbox_server.model_kind`); only fitted `scikit-learn` estimators and `torch`
  modules/state dicts (`learned`) go to the Colab L4 GPU (900 s wall limit, with delta
  `<arm>/traces/` upload up to `fit_cutoff_h`), while non-ML states run on the VM CPU as
  `statistic`. When `>= 200` rows precede `since_h - 336 h`, `fit` receives a snapshot cut
  at `fit_cutoff_h = since_h - 336 h` to preserve the 336 h out-of-sample lookback null.
  `value(frame, state)` runs on the VM CPU (60 s) on the `since_h - 504 h` slice.
- **Scale:** 4 etch tools × 2 chambers, 25 wafers per lot, 21-day blocks (`fab.toml`).

## By module (site numbering; **bold** = neural network)

| M | Module | Labs, notebooks | Techniques |
|---|---|---|---|
| 1 | Introductions | none | **feed-forward NN process models (1991, 1993)**, **CNN**, **transformer**, **GAN**, SVM, decision trees, k-means, DBSCAN, focal/triplet loss, transfer learning (S1 p18, p34, p36, p44–45) |
| 2 | Fault Detection and Classification | N2-1, N2-2, N2-S, HW1 (N2-HW) | PCA/eigentraces, T², SPE, contribution plots, ROC limits, trace alignment (landmark, cross-correlation, DTW), **linear autoencoder**; slides add **autoencoders, sequence models, self-supervised**, kernel PCA, EWMA, CUSUM |
| 3 | Defect Classification | N3-1, N3-2, HW2 | logistic regression, **MLP (DNN)**, **CNN**, polar features + random forest; slides add **focal loss, augmentation, map anomaly detection, self-supervised pretraining, vision foundation models** |
| 4 | Agentic AI as a Process Engineer | N4 (ViennaPS etch lab) | **LLM agent with tool calling**, random-search baseline; follow-on BO (GP classifier, multi-fidelity; S4 p28) |
| 5 | Statistical Process Control | N5 (HW1–HW3) | Shewhart, I–MR, run rules, ARL, EWMA, CUSUM, Cp/Cpk, gauge R&R, residual charts, AR(1), p chart, T²/SPE, R2R EWMA controller; slides add kernel/dynamic PCA, one-class SVM, isolation forest, **autoencoder, 1-D CNN, LSTM/GRU, transformer** |
| 6 | Virtual Metrology | N6 (HW1–HW2) | ridge, lasso, PLS, gradient boosting, previous-measurement baseline, lot/chamber/time splits, noise floor, residual chart; slides add GP regression, **1-D CNN on traces**, per-chamber offset, conformal (reference) |
| 7 | Test & Qualification | none | PAT, DPAT, robust z, spatial residual, Mahalanobis/MCD, isolation forest, one-class SVM, **autoencoder**, Gaussian mixture, escape–overkill cost, **GNN** (netlists), RL (test points), Weibull/lognormal, Bayesian priors, hierarchical models, active learning, **physics-informed surrogates** |
| 8 | Bayesian Optimization | none (S8-2 p27 references an unposted notebook) | GP regression, kernels, EI, noisy log-EI, Sobol starts, one GP per metric, BoTorch, agent comparison |
| 9 | RL for Semiconductor Manufacturing | none | MDP, Monte Carlo, TD, Q-learning, **policy/value network, DQN**, tree search, policy gradient, actor-critic, model-based RL; tabular Q-learning on Bosch etch |
| 10–14 | Toolchain; Transfer; Generative; PIML; EDA | not posted | page text only: SHAP, drift, retraining; fine-tuning, domain adaptation, hierarchical models; **autoencoders, VAEs, diffusion**; **PINNs**, operator surrogates; compact models, lithography |
| guests | (transcripts) | Cooling-channel workshop PDF | GP health monitoring (T1022), **NN ensembles**, Kalman, SVM (T1001), GP-based BO, Kalman (TRV), clustering agent (TGiri), topological data analysis (TJG), **CNN vs compact models** (TLM 00:32:47), **PINO, MLP surrogates** (TOH, T1013) |

## Table 1: every technique found

### Neural networks

| Technique | NN? | Course source | Semiconductor task in the course | Library / class in the course | Applies to the released data? |
|---|---|---|---|---|---|
| MLP (deep net) classifier on flattened pixels | yes | M3: N3-1 §4, hidden `(256,128)` and `(256,128,64,32)`, ReLU, Adam, early stop; S3-1 p48–53; T0903 00:51:18 | WM-811K 9-class maps; no better than logistic regression (N3-1 §4) | `sklearn.neural_network.MLPClassifier` | yes: defect or sort `map_packed` (1,024 pixels); target from sort (`die_yield`, `pass`) |
| Feed-forward NN process model (regression) | yes | M1: S1 p34 (Nadi 1991, 4-5-1 nets), p36 (Himmel & May 1993, plasma etch); TOH 00:12:18 (3×64 SiLU, 6 knobs → 8 PCA coefficients); T1013 00:23:53 (small MLP surrogate of KMC) | Etch and deposition response from recipe knobs; simulator surrogates | not in course code | partly: same shape as sensor means / `trace_stats` → metrology `etch_depth`; no recipe knobs released |
| Ensemble of neural nets | yes | Guest: T1001 00:26:29 | CD inference (VM) | not in course code | yes: sensor / `trace_stats` → `etch_depth`; spread as uncertainty |
| CNN: 3 × [Conv2d 3×3 → ReLU → MaxPool2d], 32/64/128 ch → AdaptiveAvgPool2d → Linear(128, 9); class-weighted CrossEntropyLoss; Adam 1e-3; 15 epochs | yes | M3: N3-1 §5 (lecture's macro-F1 0.777); S3-1 p37–72; S3-2 p2–19; T0915 00:29:51; HW2 (accuracy > 90 %, macro-F1 > 50 %); S1 p44 | WM-811K, 64×64, 3 one-hot channels | `torch.nn` (the only torch code in the course) | yes: defect or sort `map_packed` (32×32 binary); target from sort, not classes |
| Imbalance handling: class weights, focal loss, rotate/reflect augmentation | yes (training) | M3: N3-1 §5; N3-2 §5; S3-2 p26; S1 p18 (focal/triplet loss, GAN-made defects) | Rare WM-811K classes | `nn.CrossEntropyLoss(weight=…)` | yes: with a map CNN; sort `pass` is imbalanced |
| Linear autoencoder (= PCA) | yes (linear) | M2: N2-2 §10, trained by alternating least squares, same subspace as PCA; S2-2 p28 | FDC: SPE is the reconstruction error | numpy | yes: sensor (5 means), `trace_stats` (40), `load_traces` `(N, 100, 5)`, dep (8 values) |
| Nonlinear autoencoder, reconstruction error as SPE | yes | M5: S5-3 p72–73, p78; M2: S2-2 p27–29; M7: S7-1 p23; M3: S3-2 p26 (train on "none" only); T0903 00:32:56 | FDC on traces; die outlier screening; map anomaly detection | not in course code | yes: sensor, `trace_stats`, `load_traces` `(N, 100, 5)`, dep vectors; conv AE on defect or sort maps |
| 1-D CNN on raw traces | yes | M5: S5-3 p74; M6: S6-1 p36 | FDC, VM on time-series traces | not in course code | yes: `load_traces(uids)` → `(N, 100, 5)` 1 Hz etch traces (`[fab.traces] enabled = true`) |
| LSTM / GRU | yes | M5: S5-3 p74 | FDC and VM on run traces and sequences | not in course code | yes: `load_traces(uids)` → `(N, 100, 5)` 1 Hz etch traces and per-chamber wafer sequences |
| Transformer / attention | yes | M5: S5-3 p74; M3: S3-1 p7; M1: S1 p18; T0903 00:32:56; T1013 00:19:53 | Trace pretraining; defect inspection | not in course code | yes: small 1-D step/patch attention on `(N, 100, 5)` 1 Hz traces |
| Self-supervised pretraining (masked reconstruction, contrastive), then fine-tune | yes | M3: S3-2 p27 (638,507 unlabelled WM-811K maps), S3-1 p5–8; M5: S5-3 p74, p80; M2: S2-2 p27; Syl §4.3 | Wafer maps with few labels; traces | not in course code | yes: pretrain on unlabelled maps or traces; fine-tune on `etch_depth` or sort `die_yield` |
| Transfer learning / fine-tuning | yes | M3: S3-1 p12 (ImageNet buys little on wafer maps); TAIQ 00:50:46; M1: S1 p45; site M11 (not posted) | Reusing pretrained CNN features | not in course code | partly: a claim can reuse or refit a past block's model (`model=`, `refit`), or train a new multi-task/fine-tuned model inside `fit` (Table 2, row 8) |
| Vision foundation models (NV-DINOv2, VLM zero-shot) | yes | M3: S3-2 p28, S3-1 p12 | Few-shot SEM and optical defect images | NIM APIs (named only) | no: no network in the jail; course notes they "add little on categorical 0/1/2 grids" |
| GAN, VAE, diffusion models | yes | M1: S1 p18; Syl §3 Module 9; site M12 (not posted); T1022 00:32:06 (mention) | Rare-class augmentation, inverse design | none posted | no: no labelled rare classes to augment; module not posted |
| Graph neural network | yes | M7: S7-1 p31; T1015 00:08:36; T1013 00:19:53 | Netlist testability prediction | not in course code | no: course use is netlists; no graph view released |
| PINN / physics-informed surrogate | yes | M7: S7-2 p14, p18; T1015 00:41:11; Syl §3 Module 10; site M13 (not posted) | BTI and TDDB degradation | not in course code | no: no governing PDE for these views (the course's form here is a residual on a seasoning curve, S5-3 p33) |
| Neural operator (PINO, FNO) | yes | TOH 00:33:47 (student PINO, FeFET retention); T1013 00:19:53 (FNO) | Device-state surrogates | not in course code | no: no PDE or operator to learn |
| Policy/value network, DQN | yes | M9: S9-1 p45–46 (126-64-7/1 net, 8,648 weights), p62–63, p75, p81; TRL1 00:31:23, 00:34:27 | Connect Four, AlphaGo; Q-learning with a network | not in course code | no: the jail holds tables and traces, not an interactive RL environment |
| LLM agent with tool calling, budget, random-search baseline | yes (LLM) | M4: N4, S4, TAIQ; M8: S8-2 p16–19 | SF₆/O₂ and Bosch etch recipes on ViennaPS | `anthropic` Messages API; OpenAI-format tools for open models (N4 §6) | n/a: the project's own agent architecture |

### Other ML

| Technique | NN? | Course source | Semiconductor task in the course | Library / class in the course | Applies to the released data? |
|---|---|---|---|---|---|
| PCA / eigentraces (SVD), reconstruction | no | M2: N2-1 §6–9; N2-S (eigenfaces); S2-1; S2-3; T0901 00:07:50 | FDC on 2,000-tick traces | `np.linalg.svd` | yes: `load_traces` `(N, 100, 5)` eigentraces, `trace_stats` (40), sensor (5), dep (8) |
| Kernel PCA; dynamic PCA (time-lagged copies) | no | M5: S5-3 p72; M2: S2-2 p27 | Curved or autocorrelated normal regions | not in course code | yes: sensor, `trace_stats`, and dynamic PCA on each chamber's wafer sequence |
| Logistic regression (by hand and sklearn) | no | M3: N3-1 §2–3 (`class_weight="balanced"`); S3-1 p23–31; T0915 00:03:03 | WM-811K baseline | `sklearn.linear_model.LogisticRegression` | yes: sort `pass` from map, trace, or sensor features |
| Polar features (10 radial + 12 angular bins + stats = 28) + random forest (300 trees) | no | M3: N3-2 §1–3; S3-2 p3–9 | WM-811K; fails on Scratch (no radial signature) | `sklearn.ensemble.RandomForestClassifier` | yes: defect or sort maps; target from sort |
| Directional map features (PCA elongation, Hough-style line score) | no | M3: S3-2 p24 | Recovering Scratch | not in course code | yes: defect or sort maps |
| Ridge, lasso, PLS (8 components) against a previous-measurement baseline | no | M6: N6 HW1 P2–P4; S6-1 p28–31; T1001 00:38:12 | VM: CD from 120 trace features, 465 labels | `RidgeCV`, `LassoCV`, `PLSRegression`, `StandardScaler` | yes: sensor means + `trace_stats` → metrology `etch_depth` |
| Gradient-boosted trees | no | M6: N6 HW1 P2 (`max_depth=3`); S6-1 p36–37 (cannot extrapolate) | VM | `HistGradientBoostingRegressor` | yes: sensor means + `trace_stats` → `etch_depth` |
| Shared model + per-chamber offset (against one model per chamber) | no | M6: S6-2 p37 | VM across chambers | not in course code | yes: sensor / `trace_stats` → depth by `chamber_id` |
| Gaussian process regression (interval, abstain; confidence-band health score) | no | M6: S6-1 p35; M8: S8-1 p13–20; guest T1022 00:00:27, 00:05:40 | VM with intervals; sensor health; BO surrogate | BoTorch (S8-2 p12) | yes: a chamber's sensor mean or depth over time (`sklearn.gaussian_process` installed) |
| Bayesian optimization (EI, noisy log-EI, Sobol starts, one GP per metric, constrained, multi-fidelity) | no | M8: S8-1 p21–53, S8-2 p11–26; M4: S4 p25, p28; T1015 00:36:51; TRV 00:20:51 | Anneal temperature; Bosch etch recipe | BoTorch | no: no recipe knobs; agents can't run process experiments |
| Active learning / Bayesian experiment design (uncertainty sampling) | no | M7: S7-2 p17; M6: S6-2 p46; T1015 00:39:12 | Stress conditions; which wafers to measure | not in course code | partly: `request_metrology` picks which chamber's wafers to measure via `WM2` spread |
| Conformal prediction | no | M6: S6-2 p46 (reference only) | VM intervals | none | yes: intervals on VM depth (and adaptive conformal alarm calibration in the checker) |
| One-class SVM, isolation forest, Mahalanobis / robust MCD, Gaussian mixture | no | M5: S5-3 p72; M7: S7-1 p22–23 | FDC; unsupervised die screening | not in course code | yes: sensor, `trace_stats`, dep, sort `vt_mv` / `leak_log` |
| SVM, decision trees, k-means, DBSCAN | no | M1: S1 p18; M3: S3-1 p6; T1001 01:17:40; TGiri 00:41:01 (an agent that clusters wafer data) | Classical defect classification; clustering | not in course code | yes: maps, sensor, `trace_stats` |
| Topological data analysis + clustering | no | Guest: TJG 00:04:06, 00:48:54 | IC manufacturing data | not named | no: no TDA library installed |
| Kalman filter | no | Guests: T1001 00:43:06 (wafer-to-wafer linear model); TRV 00:44:48 | VM state tracking; sensor fusion | not in course code | yes: chamber drift state on sensor or depth series |
| Bayesian priors; hierarchical models | no | M7: S7-2 p16, p23; Syl §3 Module 8 (site M11, not posted) | Qualification; lot-to-lot; chamber matching | not in course code | yes: chamber effects on depth or sensors (analytic / numpy) |
| SHAP attribution | no | Syl §3 Module 3; site M10 (not posted); S5-3 p71 (same smearing caveat as contribution plots) | Interpretability | none | no: `shap` not installed |
| RL: tabular Q-learning (ε-greedy), Monte Carlo, TD, policy gradient, actor-critic, tree search, model-based (MuZero) | no | M9: S9-1 p71–80; S9-2 p18–27 (90 states × 9 actions, 4,000 simulated wafers); TRL1 00:52:59; TRL2 00:02:04 | Connect Four; cycle-by-cycle Bosch etch control | not in course code | no: no interactive environment in the jail (`WM2` handles line-level model-based planning) |
| Bandits | no | Syl §3 Module 12; S8-1 p55 (GP-UCB reference) | none shown | none | no: not taught beyond a reference |
| Metamodel design exploration | no | Guest: cooling-channel workshop PDF (`ece8803_ai4/lectures/`) | Cooling-channel design | Ansys optiSLang | no: design simulation |

### Statistics and SPC

| Technique | NN? | Course source | Semiconductor task in the course | Library / class in the course | Applies to the released data? |
|---|---|---|---|---|---|
| Hotelling T², SPE, percentile limits, contribution plots | no | M2: N2-2 §3–8, N2-HW, S2-2 p6–19; M5: N5 HW3 P4, S5-3 p64–71 | FDC on traces; 12-sensor multivariate SPC | numpy | yes: `load_traces` `(N, 100, 5)`, `trace_stats`, sensor, dep |
| Trace alignment (landmark, cross-correlation, DTW, resampling) | no | M2: N2-1 §11; S2-1 p29–30 | FDC on traces | numpy | yes: `load_traces(uids)` → `(N, 100, 5)` 1 Hz etch traces |
| ROC thresholds; alarm-rate and base-rate arithmetic | no | M2: N2-2 §9; S2-2 p18–19 | FDC deployment | numpy | yes: any alarm |
| Shewhart X̄–R and I–MR charts, Western Electric rules 1–5, ARL | no | M5: N5 HW2 P1–P4 (`run_rules`, `arl0`); S5-1; S5-2 | CD control | numpy, `scipy.stats` | yes: sensor, `trace_stats`, metrology, sort `die_yield` |
| EWMA and CUSUM charts | no | M5: S5-2 p29, S5-3 p78, N5 HW2 P3; M2: S2-2 p27 | Small sustained shifts | not in course code | yes: as above |
| Autocorrelation (AR(1)); residual chart against a model (seasoning curve, VM residual) | no | M5: N5 HW2 P3, HW3 P3, S5-3 p33; M6: N6 HW2 P3 | Etch seasoning after PM; wet-clean break | numpy | yes: depth and `trace_stats` against wafers since clean (from `maintenance`) |
| p chart | no | M5: N5 appendix | Probe yield fractions | numpy | yes: sort `pass` per lot |
| Variance decomposition (within-wafer, wafer, lot); z-scores; Cp, Cpk, Pp, Ppk | no | M5: N5 HW1 P1–P2, HW2; S5-1; S5-2 | CD capability | numpy, `scipy.stats` | partly: wafer, lot and chamber variance yes; Cpk no, because no spec limits are released |
| Gauge R&R (two-way ANOVA); metrology noise floor (RMSE ≥ σ_gauge) | no | M5: N5 HW3 P1–P2 (`anova_grr`), S5-3 p22–25; M6: N6 HW1 P5 | Measurement system analysis | numpy | partly: `metrology_tool_id` is released; R&R needs repeat readings of one wafer |
| Run-to-run EWMA controller, feedforward, tampering | no | M5: N5 HW1 P4, HW3 P5, S5-3 p44–47; M6: S6-2 p26–27 | Recipe feedback | numpy | no: agents set no recipes; no corrections released |
| PAT, DPAT, robust z (median, MAD), spatial nearest-neighbour residual, escape–overkill cost curve | no | M7: S7-1 p17–25 | Wafer-sort die screening | not in course code | partly: DPAT per lot on `vt_mv` / `leak_log`; no spatial residual, because parametrics are per wafer |
| Weibull and lognormal lifetimes, Arrhenius and Black acceleration, censoring | no | M7: S7-2 p8–12 | Reliability qualification | not in course code | no: no lifetime data |
| Leakage-safe splits: lot-grouped, leave-one-chamber-out, time-ordered; fit inside the fold | no | M3: N3-1 §3 (`GroupShuffleSplit` by lot); M6: N6 HW2 P1 (`GroupKFold`), S6-2 p8, p16 | Honest evaluation | `sklearn.model_selection` | yes: required for every model here |
| Data checks: rolling-SD dead sensors, aborted runs | no | M6: N6 HW1 P6 | VM data quality | pandas | yes: sensor, `trace_stats` |
| DoE with quadratic fit; grid, random and local search | no | M8: S8-1 p50; M4: N4 §4 | Anneal temperature; recipe baseline | numpy | no: no knobs |

Counts: 19 neural-network rows, 21 other ML, 15 statistics. 55 rows.

## Table 2: neural-network techniques that apply here

Every row uses `model_claims` and `gpu_fit`. A claim's `fit(tables)` trains a real
`torch` (or `scikit-learn`) model—classified as `learned` by `sandbox_server.model_kind`
and fitted on the Colab L4 GPU—and `value(frame, state)` returns the per-wafer number the
checker tests on the `since_h - 504 h` slice (VM CPU, 60 s). Splits group by `lot_id`
(N3-1 §3, S6-2 p16), and when `>= 200` rows precede `since_h - 336 h`, `fit` receives a
snapshot cut at `fit_cutoff_h = since_h - 336 h`.

| # | Technique | Input (view, columns) | Output | What a claim tests | Layers (sketch below) |
|---|---|---|---|---|---|
| 1 | MLP virtual metrology | sensor 5 `*_mean` (or `trace_stats`) + product/supplier, joined on `wafer_uid` to metrology `kind == "etch_depth"` `mean_um` | depth, µm, for every etched wafer | chamber X's depth residual (or predicted depth on unmeasured wafers) moved since `since_h`, against peers | Linear(d, 32)–ReLU–Linear(32, 16)–ReLU–Linear(16, 1); MSE; Adam |
| 2 | Ensemble of MLPs (T1001) | as row 1 | mean and spread of 5 nets, µm | chamber X's share of wafers with residual > 3 × spread rose since `since_h`, against peers | 5 × row 1, different seeds |
| 3 | MLP on a flattened map (course baseline) | defect `map_packed` → `decode_wafer_map` → 1,024 values; target sort `die_yield`, same `wafer_uid` | die yield, fraction | as row 4 | Linear(1024, 256)–ReLU–Linear(256, 128)–ReLU–Linear(128, 1) |
| 4 | CNN, map → yield | defect `map_packed` (32×32, known at inspection, before sort); target sort `die_yield` (or `pass`, class-weighted) | predicted die yield of inspected, unsorted wafers | the CNN's predicted yield on chamber X's wafers since `since_h` is below its peers' | 3 × [Conv2d 3×3–ReLU–MaxPool2d] 16/32/64–AdaptiveAvgPool2d–Linear(64, 1) |
| 5 | Autoencoder SPE (tabular) | sensor 5 means or `trace_stats` (z-scored on peer/healthy lots), optionally dep 8 values joined on `wafer_uid` | reconstruction error per wafer; limit = 99th percentile of training errors (N2-2 §3, §5) | chamber X's SPE (or share above the limit) since `since_h` exceeds its peers' | Linear(d, 16)–Tanh–Linear(16, 3)–Linear(3, 16)–Tanh–Linear(16, d) |
| 6 | Convolutional autoencoder (map anomaly, S3-2 p26) | defect or sort `map_packed` of healthy/peer wafers | map reconstruction error per wafer | chamber X's map error rose since `since_h`, against peers | Conv2d(1,16)–ReLU–Pool–Conv2d(16,32)–ReLU–Pool; ConvTranspose2d × 2; BCE-with-logits |
| 7 | Self-supervised pretraining + fine-tune (S3-2 p27) | all released defect and sort maps (pretrain); sorted wafers' `die_yield` (fine-tune) | as row 4 | as row 4 | row 6 encoder on masked maps; Flatten–Linear(32·8·8, 1) head |
| 8 | Reuse or refit a past block's model | `claim` with `model=<claim id>` reuses the fitted state as is; with `refit=true` it reruns the stored fit code on current rows | as the reused model | as the reused model, judged only on windows after its training cutoff | the past model's own |
| 9 | LSTM / GRU sequence model on 1 Hz traces (S5-3 p74) | `trace` + `load_traces(uids)` → `(N, 100, 5)` z-scored per sensor on healthy peer lots; target next-step/autoencoding or `etch_depth` | trace sequence SPE or VM depth residual per wafer | chamber X's sequence error or trace VM residual rose since `since_h`, against peers | `nn.LSTM(5, 32, batch_first=True)` or `nn.GRU(5, 32, batch_first=True)` → Linear head / decoder |
| 10 | 1-D CNN (`Conv1d`) on 1 Hz traces (S5-3 p74, S6-1 p36) | `trace` + `load_traces(uids)` transposed to `(N, 5, 100)`; target `etch_depth` or trace reconstruction | per-wafer trace prediction residual or reconstruction MSE | chamber X's `Conv1d` error rose since `since_h`, against peers | `Conv1d(5, 16, 5)–ReLU–MaxPool1d(2)–Conv1d(16, 32, 5)–ReLU–AdaptiveAvgPool1d(1)–Linear(32, 1)` |

### Sketches

Torch names only; `x`, `y`, `maps` and `tr` (`load_traces(uids)`, `(N, 100, 5)`) are
tensors built from the views above.

1. MLP virtual metrology
```python
net = nn.Sequential(
    nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)
)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for _ in range(300):
    opt.zero_grad()
    nn.functional.mse_loss(net(x), y).backward()
    opt.step()
residual = y_new - net(x_new)  # then tested by chamber_id against peers
```
2. Ensemble
```python
nets = [make_mlp(seed=k) for k in range(5)]  # row 1's net
for net in nets:
    train(net, x, y)  # row 1's loop
preds = torch.stack([net(x_new) for net in nets])  # (5, n, 1)
mean, spread = preds.mean(0), preds.std(0)
flag = (y_new - mean).abs() > 3 * spread  # share by chamber_id
```
3. MLP on a flattened map
```python
x = maps.reshape(len(maps), -1)  # (n, 1024)
net = nn.Sequential(
    nn.Linear(1024, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1)
)
loss = nn.functional.mse_loss(net(x), die_yield)
```
4. CNN, map → yield (N3-1 §5's layout, one channel)
```python
def blk(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))


net = nn.Sequential(
    blk(1, 16),
    blk(16, 32),
    blk(32, 64),  # 32 -> 16 -> 8 -> 4
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Linear(64, 1),
)
loss = nn.functional.mse_loss(net(maps[:, None]), die_yield)
# for pass: BCEWithLogitsLoss(pos_weight=...); augment with rot90/flip (N3-2 §5)
```
5. Autoencoder SPE
```python
ae = nn.Sequential(
    nn.Linear(5, 8),
    nn.Tanh(),
    nn.Linear(8, 2),
    nn.Linear(2, 8),
    nn.Tanh(),
    nn.Linear(8, 5),
)
loss = ((ae(z) - z) ** 2).mean()  # z: healthy peer wafers only
spe = ((ae(z_new) - z_new) ** 2).sum(1)  # per wafer
limit = torch.quantile(spe_train, 0.99)
# without the Tanh layers this is PCA's SPE (N2-2 §10)
```
6. Convolutional autoencoder
```python
enc = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
)
dec = nn.Sequential(
    nn.ConvTranspose2d(32, 16, 2, stride=2),
    nn.ReLU(),
    nn.ConvTranspose2d(16, 1, 2, stride=2),
)
bce = nn.functional.binary_cross_entropy_with_logits
loss = bce(dec(enc(x)), x)  # x: (n, 1, 32, 32), peer wafers
err = bce(dec(enc(x_new)), x_new, reduction="none").mean((1, 2, 3))
```
7. Self-supervised pretraining + fine-tune
```python
keep = (torch.rand_like(x) > 0.25).float()  # hide 25 % of dies
loss = bce(dec(enc(x * keep)), x)  # row 6's enc and dec, all maps
head = nn.Sequential(nn.Flatten(), nn.Linear(32 * 8 * 8, 1))
opt = torch.optim.Adam(head.parameters(), lr=1e-3)
loss_ft = nn.functional.mse_loss(head(enc(x_sorted)), die_yield)
```
8. Reuse or refit a past model. `refit=true` reruns the stored `fit` code on current rows,
   whereas `refit=false` reuses the stored fitted state unchanged (`agents/past.py`,
   `agents/tools.py`). Fine-tuning weights across tasks instead uses a new claim whose
   `fit` trains the encoder and task head together (row 7).
9. LSTM / GRU sequence model on 1 Hz traces
```python
class TraceSeqAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.GRU(5, 32, batch_first=True)
        self.dec = nn.GRU(32, 32, batch_first=True)
        self.out = nn.Linear(32, 5)

    def forward(self, tr):  # tr: (n, 100, 5), main-etch slice [:, 20:75]
        _, h = self.enc(tr)
        rep = h[-1].unsqueeze(1).expand(-1, tr.size(1), -1)
        y, _ = self.dec(rep)
        return self.out(y)


# per-wafer trace SPE on view "trace"
spe = ((model(tr_new) - tr_new) ** 2).mean((1, 2))
```
10. 1-D CNN (`Conv1d`) on 1 Hz traces
```python
net = nn.Sequential(
    nn.Conv1d(5, 16, kernel_size=5, padding=2),
    nn.ReLU(),
    nn.MaxPool1d(2),
    nn.Conv1d(16, 32, kernel_size=5, padding=2),
    nn.ReLU(),
    nn.AdaptiveAvgPool1d(1),
    nn.Flatten(),
    nn.Linear(32, 1),
)
pred = net(tr.transpose(1, 2))  # (n, 5, 100) -> depth prediction (n, 1)
```

## Not found in the course

- **Unposted modules (10–14):** site Modules 10–14 have syllabus and webpage summaries
  only (SHAP in practice, domain adaptation, VAEs/diffusion, PINNs, EDA).
- **Slide-only neural/BO methods (no course notebook code):** the course's only PyTorch
  notebook code is N3-1's WM-811K `Conv2d` CNN; `LSTM`/`GRU`, `Conv1d`, nonlinear
  autoencoders, neural ensembles, and GP/BO appear in lecture slides and transcripts, and
  are implemented directly in `torch` or `scikit-learn` in the agent sandbox.
- **Sequence models on traces and wafer series:** the course teaches `LSTM`/`GRU` and
  `Conv1d` on within-run time-step traces (S5-3 p74, S6-1 p36), which applies directly to
  `load_traces(uids)` `(N, 100, 5)` in Block 5; agents can also apply sequence models to
  per-chamber wafer-to-wafer series.
- **Outside the course (from POPPER):** sequential e-values, Vovk calibration, FDR
  control, permutation nulls, and stratified confound tests come from POPPER (Huang et
  al.) and provide the system's formal false-lead control.

## Cross-check with `docs/agent_tools.md`

- `docs/agent_tools.md` aligns with the installed `.venv` stack (`numpy`, `pandas`,
  `scipy`, `scikit-learn`, `torch`), the `trace` / `trace_stats` / `load_traces` data
  interface, the `learned` vs `statistic` GPU gate, and POPPER sequential error control.

## Sources not read

None. All posted course webpages, clone notebooks, lecture slide PDFs, HW1/HW2 PDFs, the
workshop PDF, the syllabus, and all 23 lecture transcripts are covered above.

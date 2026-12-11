# Datasets: what the simulator uses

Five datasets feed the simulator. Three are real: BOSCH, SECOM and WM-811K. Two are
synthetic: the course's virtual-metrology set and the wafer-sort generator. Only WM-811K's
class labels are used.

## Summary

| Dataset | Feeds in the simulator | Source size | Labels in the source | Used | Not used |
|---|---|---|---|---|---|
| Course VM, course Module 7 (synthetic, made by the course) | Etch chambers A and B (sensor means, 40 step summaries, and 1 Hz traces); litho CDs; gauge spread | 1,200 wafers × 120 features; CD-SEM on 465 wafers; gauge study, 90 rows; 1 Hz traces for 60 wafers (`vm_traces_subset.csv`); log of 5 cleans | None. The target is CD in nm, measured on 465 wafers: used | Chamber, run order, wafers since clean; 5 main-etch sensor means; when `[traces] enabled = true`, `vm_traces_subset.csv` (shared 100-step 1 Hz profile and time-step noise SDs across 5 sensors) and the 40 main-etch/over-etch sensor summary definitions (`mean`, `SD`, `slope`, `range` -> `trace_stats`); CD (465 measured, 735 predicted from sensors); gauge study | 80 other tabular features (20 lot, 60 nuisance) and the static table's precomputed SD/slope/range/over-etch numbers (recomputed from each simulated wafer's trace instead); the clean log; lot, slot, product, time, metrology tool |
| BOSCH plasma etch, Zenodo 10.5281/zenodo.17122442 (real) | Etch depth for the first 10 wafers after a clean | 75 wafers × 9 sites; process and OES files (.nc); 89-site metrology; lot status | None | Each wafer's mean Si etch depth as a fraction off its own lot's wafers 8–10: one post-clean curve per lot (7 lots, 70 wafers), added to the first 10 wafers after a clean. One incomplete 5-wafer lot and one wafer with no lot ID are excluded | Per-site values; oxide thickness, step height, oxide etch; the process and OES files; the 89-site file; lot status |
| SECOM, UCI (real) | Deposition tool sensors | 1,567 runs × 590 features; 4.5% of values missing; 116 features constant | Pass/fail, 1,463 / 104: not used | 8 of the 52 features with no missing values, z-scored, in time order | The other 582 features |
| WM-811K, course Module 3 subset (real) | Defect maps: a defect fault's in-line maps, and the failing maps at sort | 25,956 maps at 64 × 64, from 1,618 lots | 9 classes: 7 patterns (3,770 maps), "none" (22,165), "Near-full" (21). The 7 pattern labels are used | The 3,770 pattern maps, reduced to 32 × 32 failed-die masks, with their class | 22,165 "none" and 21 "Near-full" maps; lot ids; the full ~811k set (not downloaded) |
| Wafer sort (synthetic, seeded generator) | Sort measurements | 2,000 generated rows | None | Vt offset in mV, normal(0, 6); log leakage, normal(−9, 0.08) | Nothing: the course has no wafer-sort parametric dataset (its Module 6 SPC file `hw2_probe_yield.csv` is 30 lots of synthetic die fail counts) |

WM-811K pattern classes used: Edge-Ring 1,490 · Edge-Loc 778 · Center 571 · Loc 529 ·
Scratch 182 · Random 127 · Donut 93.

## Time-step data

With `[traces] enabled = false` (averages-only runs), the simulator reports only the 5
main-etch sensor averages per wafer. With `[traces] enabled = true` (Block 5 and trace
runs), every etched wafer also gets a `100 × 5` 1 Hz trace (`<arm>/traces/`) and the 40
main-etch / over-etch step statistics (`trace_stats`), built from the course's Module 7
traces and Module 2 fault-shape forms:

| Dataset | Real? | Runs | Per run | Status in simulator | Where |
|---|---|---|---|---|---|
| Course VM traces, Module 7 | Synthetic, made by the course | 60 wafers | 100 time steps at 1 Hz (stabilize 20, main etch 55, over-etch 25) × the 5 etch sensors | **Used when `[traces] enabled = true`:** supplies the shared 100-step profile and per-sensor time-step noise SDs (fresh noise drawn per wafer; never reused whole), while the course's 40 main-etch/over-etch feature definitions (`mean`, `SD`, `slope`, `range` in `vm_feature_dictionary.csv`) feed `trace_stats` | the course repo, `vm_traces_subset.csv` |
| Course homework 1, Module 2 FDC | Synthetic, made by the course | 100 baseline + 100 scored with six labelled fault shapes + 10 blind | 2,000 time steps × 1 signal | **Shape forms used when `[traces] enabled = true`:** five of its six forms (noise burst, overshoot, spike, plateau droop, slow ramp; setpoint offset excluded as a level move) define the assumed main-etch trace shapes, scaled by `shape_k` | the course repo, `hw1_data.npz` |
| BOSCH plasma etch | Real, CC BY 4.0 | 96 wafers | About 3,250 time steps (5 per second, about 11 minutes) × 44 tool signals; OES at 3,648 wavelengths in `Day_*.nc` | **Not used** (different process and 44 signals) | `data/raw/bosch/Process_data.nc`, `Day_*.nc` |
| Lam 9600 metal etch (Wise et al. 1999) | Real, no licence stated | 108 normal + 21 with induced faults | Up to 112 time steps × 19 tool readings | **Not used** (set aside in `.trash/`) | `.trash/lam9600_etch_t050/MACHINE_Data.mat` |

## Sample rows

One row each, as the simulator receives it. `y` is a fraction off the dataset mean,
SECOM values are in SDs, and label −1 is pass.

**Course VM:** wafer W0001, the first in run order.

```csv
wafer_id,chamber,wafers_since_clean,rf_power_w_mean,chamber_pressure_mtorr_mean,gas_flow_sccm_mean,oes_endpoint_au_mean,wall_temp_c_mean,cd_nm,y
W0001,A,0,758.10955,10.16536,108.80002,1.02737,63.79522,45.485,0.00557
```

**BOSCH:** lot 1's first wafer after a clean. `offset` is its etch depth as a fraction
off the lot's wafers 8–10.

```csv
group,order,offset
1,0,0.02159
```

**SECOM:** the first run in time.

```csv
secom_f020_mean,secom_f388_mean,secom_f389_mean,secom_f390_mean,secom_f392_mean,secom_f393_mean,secom_f429_mean,secom_f493_mean,label
-0.147,1.535,-0.088,-0.021,-0.958,0.253,-0.088,0.438,-1
```

**WM-811K:** the first map, Edge-Loc, 290 of 732 dies failed. `#` is a failed die, `.` a
good die.

```
             .##....###
           #...#.....##..
         .............#....
        #....##.#.####.....#
       ##..#............##.#.
      .#..##............##.###
     ..#.##......#.......##.#..
     ..####......#.......##....
    #...##..........##.....###..
    ...####...........#.....##..
   ...##..##....#.....#.....##..#
   ..##....#....##...#......##..#
   ###...........#..##......##...
   ##....##.####.................
   ...............##.............
   #....##.............##.....##.
   #........##...#.....##.....###
   #...#...###...#......##..#####
   #...##..###..........##..#####
   .######....##.......###.###..#
    ..###.....##.####...###...##
    ..###..#..##.###.....##...##
     #.#####...#..##......#####
     #..###.......###......####
      ..##..###...####..###.##
       .####..##.##########.#
        #####.##############
         ##########...#####
           #######....###
             #####.###.
```

**Wafer sort:** the first generated row.

```csv
vt_mv,leak_log
3.676,-8.957
```

Source: the dataset files and adapters (`gitclone/ai_semi/src/ai_semi/adapters/`,
`configs/adapters.toml`, roles in `configs/fab.toml`). The course VM README states its
data is synthetic.

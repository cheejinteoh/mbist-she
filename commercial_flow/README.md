# Commercial flow: scripts and aggregated results (Sections 4-5 of the article)

The datasets are not released (see `DATA_SCHEMA.md`). Put `mbist_area_dataset.csv`, `mbist_testtime_dataset.csv`
and, for the port classifier, `verilog_signals.json` and `macro_ports.json` in `data/`, or set `MBIST_DATA_DIR`.
Every number reported for this flow is already in `results/*.json`.

| Step | Command | Output (in `results/`) | Run time (Apple M4) |
|---|---|---|---|
| 1 | `python run_area_main.py results` | `area_main.json` (Table 7) | ~70 min |
| 2 | `python run_tt.py results` | `tt_main.json` (Table 8, closed form) | ~60 min |
| 3 | `python run_area_robust.py results cv` (also `family`, `clk`) | `area_robust_*.json` (Table 9) | ~30 min each |
| 4 | `python nonlin.py results` | `nonlin.json` (Table 6, Figs. 4-5) | ~3 min |
| 5 | `python ports.py results` | `ports.json` (Table S7) | seconds |
| 6 | `python run_she.py results main` (also `robust`, `lc`, `rcv`) | `she_*.json`, `she_test_predictions.csv` (Tables 9-11) | 5 min to ~4 h (`rcv`) |
| 7 | `python run_al.py results {random,uncertainty,domain,coverage}` | `al_*.json` (active learning, Table S5) | ~40 min each |
| 8 | `python run_uncsens.py results {unc,sens}` | `unc_baselines.json`, `she_sensitivity.json` (Tables S6, S11) | ~20 min |
| 9 | `python run_discover.py results {terms,e1e2,e3,e4e5}` | `she_disc_*.json` (SHE-D, Table 12) | ~20 min |
| 10 | `python decisions_cf.py results/she_test_predictions.csv` | `decisions_cf.json` (keep-out and estimate-or-synthesize, Section 5.5) | seconds |
| 11 | `python make_figs.py results figs` and `python make_figs_she.py results figs` | `fig_*.pdf` (needs the datasets and the per-sample predictions written by steps 1, 2 and 6) | ~1 min |

## Files
- `common.py`: data loading, features, the +/-10% accuracy metric, train-only preprocessing, out-of-fold folds.
- `hybrid.py`: SHE (structural model with per-regime refinement, structure-aware stack, applicability-domain gate,
  Mondrian conformal intervals); `StructuralArea(terms="discover")` gives SHE-D.
- `models_area.py`, `models_tt.py`: baselines, the original stacked ensembles, and the closed form for test cycles.
- `paperstyle.py`: shared figure style (Arial 8 pt, color-blind-checked palette, vector gradient fills); the same file is in the open-flow folder.

## Protocol (identical for every model)
- Area: the 19 samples below 10 um^2 are removed, leaving 4,451. Main split 80/20, seed 42.
- Preprocessing is fitted on the training partition only; stacking uses 5-fold out-of-fold meta-features.
- Baselines are tuned with Optuna TPE (40 trials for area, 100 for test time, 3-fold CV on the training partition).
- Conformal intervals use the out-of-fold log residuals of the training partition, calibrated per memory type.

XGBoost and LightGBM on macOS need `libomp` (`brew install libomp`). The NN baseline uses TensorFlow, so its results
can vary slightly across versions and hardware.

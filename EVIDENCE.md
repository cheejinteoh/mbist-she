# Where every number comes from

This file maps each table and figure of the article and the supplement to the script that produces it and the file that
holds its numbers. Paths are relative to the archive root. `v3/` stands for
`open_flow/v3_extended_yosys071/`, `vals` for `v3/paper_values.json`, and `cf/` for `commercial_flow/`.

How to check a number:
- **Open-flow numbers.** Every input is in this archive, so you can recompute them (see `README.md`, Quick start).
- **Commercial-flow numbers.** These are read from `cf/results/*.json`. The datasets behind them are not released (see `cf/DATA_SCHEMA.md`).
- **File integrity.** `MANIFEST.sha256` lists a checksum for every file. Run `shasum -a 256 -c MANIFEST.sha256` on macOS or `sha256sum -c MANIFEST.sha256` on Linux.

## Article

| Item | Content | Script | Numbers in |
|---|---|---|---|
| Fig. 1 | MBIST architecture (diagram) | — | — |
| Table 1 | Positioning against prior estimators | — (literature) | — |
| Fig. 2 | Framework overview (diagram) | — | — |
| Tables 2–4 | Dataset composition, raw and engineered features | `cf/common.py` (`load_area`, `load_tt`) | `cf/results/area_main.json` (`n_all`, `n_used`, `n_train`, `n_test`) |
| Fig. 3 | SHE (diagram) | `cf/hybrid.py` | — |
| Table 5 | Evaluation protocols | `cf/run_she.py`, `cf/run_area_robust.py` | — |
| Table 6, Figs. 4–5 | Regimes and nonlinearity | `cf/nonlin.py`, `cf/make_figs.py` | `cf/results/nonlin.json`; scatter points from the datasets (not released) |
| Table 7 | Area, 80/20 split | `cf/run_area_main.py`, `cf/run_she.py main` | `cf/results/area_main.json`, `she_main.json` |
| Table 8 | Test cycles, 80/20 split | `cf/run_tt.py` | `cf/results/tt_main.json` |
| Fig. 6 | Predicted against measured | `cf/make_figs.py` | per-sample predictions (not released) |
| Table 9 | Area generalization (E1–E5) | `cf/run_area_robust.py`, `cf/run_she.py robust` | `cf/results/area_robust_*.json`, `she_robust.json` |
| Table 10 | Repeated grouped CV and significance tests | `cf/run_she.py rcv` | `cf/results/she_rcv.json` |
| Fig. 7 | Test cycles: closed form, generalization | `cf/make_figs.py` | (a) measured cycles from the dataset (not released); (b) `cf/results/tt_main.json` |
| Table 11 | Conformal intervals | `cf/run_she.py main` | `cf/results/she_main.json` (`conformal`) |
| Table 12 | Handcrafted against discovered structure (SHE-D) | `cf/run_discover.py` | `cf/results/she_disc_*.json` |
| Sec. 5.5 | Keep-out and estimate-or-synthesize decisions | `cf/decisions_cf.py` | `cf/results/decisions_cf.json` |
| Fig. 8 | Open-flow MBIST architecture (diagram) | `open_flow/v3_extended_yosys071/mbist_generator.py` | — |
| Table 13 | Fault coverage, 7 algorithms × 12 fault classes | `v3/fault_simulator.py` | `v3/fault_coverage.json` |
| Fig. 9 | Open-flow learning curves, D-optimal design | `v3/run_experiments.py` (E6), `v3/make_figures.py` | `vals` → `E6` |
| Table 14 | Beyond the training range; CVA6 caches | `v3/run_experiments.py` (E1, E4) | `vals` → `E1`, `E4` |
| Fig. 10 | Ratio predicted/measured beyond range | `v3/make_figures.py` | `v3/results/predictions_beyond_range.csv` |
| Sec. 6.4 | Fuse chain + BISR | `v3/run_experiments.py` (E2) | `vals` → `E2` |
| Table 15 | Effect of each hardware option on five metrics | `v3/run_effects.py` | `vals` → `E12` |
| Sec. 6.5 | Five technologies, zero- and few-shot transfer | `v3/run_experiments.py` (E3) | `vals` → `E3` |
| Sec. 6.6 | Liberty-based port roles | `v3/port_liberty.py` | `v3/port_liberty.json` |
| Sec. 6.7 | Pareto selection | `v3/make_figures.py` (E7) | `vals` → `E7` |
| Table 16 | MBIST planning, certify-or-synthesize | `v3/run_planning.py` | `vals` → `E8`; `v3/results/plan_decisions.csv` |
| Table 17 | Block-cost audit, adversarial designs, leakage and delay | `v3/run_audit.py`, `v3/run_ppa.py` | `vals` → `E9`, `E10`, `E11`; `v3/results/attr_marginals.csv`, `falsify_predictions.csv` |
| Sec. 6.9 | Process corners (MCMM) | `v3/run_mcmm.py` | `vals` → `E13` |

`v3/` stands for `open_flow/v3_extended_yosys071/`.

## Supplement

| Item | Content | Script | Numbers in |
|---|---|---|---|
| Fig. S1 | Stacked ensembles (diagram) | `cf/models_area.py`, `cf/models_tt.py` | — |
| Tables S1–S3 | Hyperparameters and search spaces | `cf/run_area_main.py`, `cf/run_tt.py` | `cf/results/area_main.json`, `tt_main.json` (`params`) |
| Fig. S2 | Spearman correlations | `cf/make_figs.py` | computed from the datasets (not released) |
| Table S4 | Representative test samples | `cf/run_she.py main` | per-sample predictions (not released) |
| Table S5, Fig. S7 | Active learning | `cf/run_al.py`, `cf/make_figs_she.py` | `cf/results/al_*.json` |
| Table S6 | Sensitivity of SHE | `cf/run_uncsens.py sens` | `cf/results/she_sensitivity.json` |
| Fig. S3 | Ablation | `cf/make_figs.py` | `cf/results/area_main.json`, `tt_main.json` (`ablation`) |
| Fig. S4, Table S7 | Port classifier | `cf/ports.py` | `cf/results/ports.json` |
| Tables S8–S9 | Model cost (time, size) | `cf/run_area_main.py`, `cf/run_tt.py` | `cf/results/area_main.json`, `tt_main.json` (`efficiency`) |
| Table S10 | Test-cycle generalization | `cf/run_tt.py` | `cf/results/tt_main.json` (`robust`) |
| Table S11 | Uncertainty baselines | `cf/run_uncsens.py unc` | `cf/results/unc_baselines.json` |
| Fig. S5 | Conformal intervals per sample | `cf/make_figs_she.py` | per-sample predictions (not released) |
| Fig. S6 | Data efficiency, accuracy by protocol | `cf/run_she.py lc`, `cf/make_figs_she.py` | `cf/results/she_lc.json`, `she_robust.json` |
| Table S12 | Open-flow structural coefficients | `v3/run_experiments.py` (E5) | `vals` → `E5` |
| Table S13 | Open flow, all models (Yosys 0.33) | `open_flow/v2_base_yosys033/run_generalization.py`, `run_baselines_transfer.py`, `run_effects_pareto.py` | `open_flow/v2_base_yosys033/paper_values.json` |
| Fig. S8 | Pareto selection | `v3/make_figures.py` | `vals` → `E7` |
| Table S14 | Design constants of the structural model | `cf/run_she.py main` | `cf/results/she_main.json` (`struct_constants`) |
| Table S15 | CVA6 cache organizations | `v3/real_orgs.py` | `v3/real/real_designs.json` |
| Table S16 | Port roles of the IHP macros | `v3/port_liberty.py` | `v3/port_liberty.json` |
| Table S17 | Planning by budget type and range | `v3/run_planning.py` | `vals` → `E8` |
| Table S18 | Five technologies | `v3/run_experiments.py` (E3) | `vals` → `E3` |
| Table S19 | Process corners | `v3/run_mcmm.py` | `vals` → `E13` |
| Cycle model check | 31/31 configurations exact; four CVA6 designs exact | `v3/validate_rtl.py`, `v3/rtl_sim.py` | `v3/cycle_validation.csv`, `v3/real/real_sim_validation.json` |

## Figures

All plots share one style module, `paperstyle.py`, with a copy in `cf/` and another in `v3/`. It sets the fonts, the
color-blind-checked palette and the gradient fills. The diagrams (Figs. 1–3, 8, S1 and S4) are TikZ sources in the
Overleaf project.

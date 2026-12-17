# Data index

Every dataset and result file in this archive. Rows exclude the header. The checksums match `MANIFEST.sha256`.

## Open flow v3 (Yosys 0.71): synthesized datasets

| File | Rows | Columns | SHA-256 (first 12) |
|---|---:|---:|---|
| `open_flow/v3_extended_yosys071/data/algo_nangate45.csv` | 45 | 19 | `e67be09291b7` |
| `open_flow/v3_extended_yosys071/data/attr_nangate45.csv` | 280 | 19 | `71dda93234a1` |
| `open_flow/v3_extended_yosys071/data/combo_nangate45.csv` | 12 | 19 | `1e235819d5cf` |
| `open_flow/v3_extended_yosys071/data/core_asap7.csv` | 362 | 19 | `a35eb44c7d44` |
| `open_flow/v3_extended_yosys071/data/core_gf180.csv` | 362 | 19 | `26b39c41fed6` |
| `open_flow/v3_extended_yosys071/data/core_ihp130.csv` | 362 | 19 | `94eb2436e5db` |
| `open_flow/v3_extended_yosys071/data/core_nangate45.csv` | 362 | 19 | `e5f4d710ed8e` |
| `open_flow/v3_extended_yosys071/data/core_sky130hd.csv` | 362 | 19 | `fbd8ac558f30` |
| `open_flow/v3_extended_yosys071/data/falsify_nangate45.csv` | 50 | 19 | `e2b0b32ae22e` |
| `open_flow/v3_extended_yosys071/data/fuse_nangate45.csv` | 80 | 19 | `fb01ab589185` |
| `open_flow/v3_extended_yosys071/data/mcmm_gf180.csv` | 362 | 11 | `f22b0d2f8a21` |
| `open_flow/v3_extended_yosys071/data/mcmm_ihp130.csv` | 479 | 11 | `03997527a378` |
| `open_flow/v3_extended_yosys071/data/plan_nangate45.csv` | 665 | 19 | `2fd67b309bb9` |
| `open_flow/v3_extended_yosys071/data/ports3_nangate45.csv` | 30 | 19 | `a5e2ed3f5b2f` |
| `open_flow/v3_extended_yosys071/data/ppa_algo_nangate45.csv` | 45 | 7 | `374d889aa725` |
| `open_flow/v3_extended_yosys071/data/ppa_combo_nangate45.csv` | 12 | 7 | `8537930e8f3b` |
| `open_flow/v3_extended_yosys071/data/ppa_core_nangate45.csv` | 362 | 7 | `4685155df6e4` |
| `open_flow/v3_extended_yosys071/data/ppa_fuse_nangate45.csv` | 80 | 7 | `fbd83dc5e8d1` |
| `open_flow/v3_extended_yosys071/data/ppa_plan_nangate45.csv` | 665 | 7 | `9aaf09e590e1` |
| `open_flow/v3_extended_yosys071/data/ppa_ports3_nangate45.csv` | 30 | 7 | `9a5039fe082f` |
| `open_flow/v3_extended_yosys071/data/ppa_scale_nangate45.csv` | 30 | 7 | `538078b0cbec` |
| `open_flow/v3_extended_yosys071/data/real_ihp130.csv` | 20 | 10 | `d4a50b57210b` |
| `open_flow/v3_extended_yosys071/data/real_nangate45.csv` | 20 | 10 | `877f951f6f6f` |
| `open_flow/v3_extended_yosys071/data/scale_nangate45.csv` | 30 | 19 | `c485815588df` |

## Open flow v3: per-design results

| File | Rows | Columns | SHA-256 (first 12) |
|---|---:|---:|---|
| `open_flow/v3_extended_yosys071/results/attr_marginals.csv` | 240 | 8 | `357a46187ca7` |
| `open_flow/v3_extended_yosys071/results/falsify_predictions.csv` | 50 | 22 | `9e79ec857033` |
| `open_flow/v3_extended_yosys071/results/plan_decisions.csv` | 12,570 | 12 | `cdf0dd43dfe7` |
| `open_flow/v3_extended_yosys071/results/predictions_beyond_range.csv` | 200 | 7 | `366521a20fee` |

## Open flow v3: validation and design lists

| File | Rows | Columns | SHA-256 (first 12) |
|---|---:|---:|---|
| `open_flow/v3_extended_yosys071/cycle_validation.csv` | 31 | 18 | `4656f7f81bc8` |
| `open_flow/v3_extended_yosys071/designs_nangate45.csv` | 362 | 18 | `a1d22ec859f1` |

## Open flow v3: aggregated results

| File | Top-level keys | SHA-256 (first 12) |
|---|---|---|
| `open_flow/v3_extended_yosys071/cycle_constants.json` | c_mem, c_end, r_mem, r_end | `539496b1ca75` |
| `open_flow/v3_extended_yosys071/fault_coverage.json` | MATS+, March C-, March C+, March B, March SS, March RAW, Hammer-8 | `b69dd24eeb69` |
| `open_flow/v3_extended_yosys071/paper_values.json` | E2, E1, E5, E3, E4, E6, E7, E8, E9, E10, E11, E12, ... | `ffc29d9272fc` |
| `open_flow/v3_extended_yosys071/port_liberty.json` | macros, n_pins, liberty_roles, classifier_accuracy, rows | `d6aba5e1bbf0` |

## Open flow v3: CVA6 designs

| File | Top-level keys | SHA-256 (first 12) |
|---|---|---|
| `open_flow/v3_extended_yosys071/real/real_designs.json` | note, cfg, designs | `9509b1c939af` |
| `open_flow/v3_extended_yosys071/real/real_sim_validation.json` | list of 4 | `56445d16c4ba` |

## Open flow v2 (Yosys 0.33)

| File | Rows | Columns | SHA-256 (first 12) |
|---|---:|---:|---|
| `open_flow/v2_base_yosys033/cycle_validation.csv` | 22 | 17 | `3f5582b88030` |
| `open_flow/v2_base_yosys033/cycle_validation_mixed.csv` | 24 | 11 | `5b1208b347b3` |
| `open_flow/v2_base_yosys033/designs_hetero.csv` | 130 | 4 | `d0b9443cd557` |
| `open_flow/v2_base_yosys033/designs_nangate45.csv` | 362 | 18 | `a1d22ec859f1` |
| `open_flow/v2_base_yosys033/designs_nangate45_fast.csv` | 182 | 2 | `20c648719d70` |
| `open_flow/v2_base_yosys033/designs_sky130hd.csv` | 362 | 18 | `51b3b458ed65` |
| `open_flow/v2_base_yosys033/results/independent_design_predictions.csv` | 1,080 | 5 | `635d67bd3dae` |

## Open flow v2: aggregated results

| File | Top-level keys | SHA-256 (first 12) |
|---|---|---|
| `open_flow/v2_base_yosys033/cycle_constants.json` | c_mem, c_end, r_mem, r_end | `539496b1ca75` |
| `open_flow/v2_base_yosys033/fault_coverage.json` | MATS+, March C-, March C+, March B | `f1fa59e99d49` |
| `open_flow/v2_base_yosys033/paper_values.json` | vARndStack, vARndGbr, vARndXgb, vARndLgb, vARndNn, vARndPoly, vARndLr, vARndHyb, vARndStr, vAGrpStack, vAGrpGbr, vAGrpXgb, ... | `9757c010ea09` |
| `open_flow/v2_base_yosys033/paper_values_extension.json` | rcRatio, rcSd, rcMin, rcMax, rcN, rcZeroHyb, rcZeroGbr, rcShot2Hyb, rcShot2Gbr, rcShot4Hyb, rcShot4Gbr, rcShot8Hyb, ... | `a1b7101c0611` |

## Open flow v1 (746 designs)

| File | Rows | Columns | SHA-256 (first 12) |
|---|---:|---:|---|
| `open_flow/v1_early_746_designs/evidence/cycle_validation.csv` | 50 | 14 | `0d408ff32df2` |
| `open_flow/v1_early_746_designs/evidence/per_design_predictions.csv` | 11,516 | 6 | `64db0fe120cc` |
| `open_flow/v1_early_746_designs/openflow_designs.csv` | 906 | 14 | `2852fdd277e9` |
| `open_flow/v1_early_746_designs/results/area_GroupedCV_folds.csv` | 100 | 8 | `39ede12d5839` |
| `open_flow/v1_early_746_designs/results/area_RandomCV_folds.csv` | 50 | 8 | `d4d8ccf8587e` |
| `open_flow/v1_early_746_designs/results/area_ablation.csv` | 8 | 7 | `0b46c7971783` |
| `open_flow/v1_early_746_designs/results/area_indep_results.csv` | 22 | 7 | `7a63aee309e6` |
| `open_flow/v1_early_746_designs/results/error_by_size_area_grouped.csv` | 5 | 6 | `059d3daeae71` |
| `open_flow/v1_early_746_designs/results/error_by_size_area_indep.csv` | 5 | 6 | `7f4555260950` |
| `open_flow/v1_early_746_designs/results/error_by_size_time_grouped.csv` | 5 | 6 | `c185bd680deb` |
| `open_flow/v1_early_746_designs/results/error_by_size_time_indep.csv` | 5 | 6 | `b11255ddfa23` |
| `open_flow/v1_early_746_designs/results/time_GroupedCV_folds.csv` | 100 | 8 | `05d4d54ca0c2` |
| `open_flow/v1_early_746_designs/results/time_RandomCV_folds.csv` | 50 | 8 | `53863aa43b00` |
| `open_flow/v1_early_746_designs/results/time_ablation.csv` | 6 | 7 | `791385e8b53f` |
| `open_flow/v1_early_746_designs/results/time_indep_results.csv` | 22 | 7 | `413134e0c04f` |
| `open_flow/v1_early_746_designs/results/tradeoff_G_sweeps.csv` | 26 | 7 | `6e544b21de99` |

## Deployable package: pretrained model data

| File | Rows | Columns | SHA-256 (first 12) |
|---|---:|---:|---|
| `framework/mbist-she/src/mbist_she/data/open_nangate45.csv` | 1,554 | 19 | `33f0783e3325` |

## Commercial flow: aggregated results (datasets not released, see DATA_SCHEMA.md)

| File | Top-level keys | SHA-256 (first 12) |
|---|---|---|
| `commercial_flow/results/al_coverage.json` | 0, 1, 2 | `31a86c7cb12f` |
| `commercial_flow/results/al_domain.json` | 0, 1, 2 | `42c99f5d99d3` |
| `commercial_flow/results/al_random.json` | 0, 1, 2 | `921a59204846` |
| `commercial_flow/results/al_uncertainty.json` | 0, 1, 2 | `7ce8713134c7` |
| `commercial_flow/results/area_main.json` | n_all, n_used, n_train, n_test, original_protocol, baselines, params, proposed, ablation, efficiency | `aa84165de87f` |
| `commercial_flow/results/area_robust_clk.json` | family_counts, extrap_counts, lofo_clk, extrap_inc40 | `8d1e8fcb1af3` |
| `commercial_flow/results/area_robust_cv.json` | family_counts, extrap_counts, random5, grouped5 | `b0dd9e79294c` |
| `commercial_flow/results/area_robust_family.json` | family_counts, extrap_counts, lofo_family | `ece47a737543` |
| `commercial_flow/results/decisions_cf.json` | n, reserve, select | `ce56fd555886` |
| `commercial_flow/results/nonlin.json` | within_regime, regime_mean_only, regime_counts, regime_stats, share_total_area_SRAM, model_family_cv, association, H2_pairwise, H2_total | `51b841dcd9e3` |
| `commercial_flow/results/ports.json` | n, support, classifier_loocv, name_heuristics | `3bdb354584ee` |
| `commercial_flow/results/she_disc_e1e2.json` | main, grouped5 | `db6a3d01eeab` |
| `commercial_flow/results/she_disc_e3.json` | lofo_SRAM-128x16, lofo_SRAM-128x32, lofo_SRAM-128x8, lofo_SRAM-512x8, lofo_SRAM-64x16, lofo_SRAM-64x8 | `2c52e541fe51` |
| `commercial_flow/results/she_disc_e4e5.json` | lofo_clk1, lofo_clk2, lofo_clk3, extrap_inc40 | `91ee534f7210` |
| `commercial_flow/results/she_disc_terms.json` | library_size, handcrafted, full, bootstrap, fit_all | `9611d4703e4f` |
| `commercial_flow/results/she_lc.json` | sizes, lc | `5cd7dbe6e9a2` |
| `commercial_flow/results/she_main.json` | SHE, learned_only, struct_only, conformal, struct_constants | `63aa6c9a3ada` |
| `commercial_flow/results/she_rcv.json` | acc, summary, tests | `b18e03ab71e4` |
| `commercial_flow/results/she_robust.json` | random5, grouped5, extrap_inc40, lofo_RF-128x16, lofo_SRAM-128x16, lofo_SRAM-128x32, lofo_SRAM-128x8, lofo_SRAM-512x8, lofo_SRAM-64x16, lofo_SRAM-64x8, lofo_clk1, lofo_clk2, ... | `5753cc64122f` |
| `commercial_flow/results/she_sensitivity.json` | default (lambda=1), lambda=0.1, lambda=10, regime offsets only (lambda to infinity), unweighted structural fit, regime check only, range check only | `3a53f809f5f2` |
| `commercial_flow/results/tt_main.json` | closed_form_full_data, original_protocol, n_train, n_test, test_duplicates_of_train, baselines, params, proposed, ablation, efficiency, robust | `d18993cb8a19` |
| `commercial_flow/results/unc_baselines.json` | GP, QGBR | `2537e970fad6` |

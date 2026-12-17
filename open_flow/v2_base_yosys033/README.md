# Open-flow v2 supplementary material
Open, reproducible hardware flow used in Section 6 of the revised manuscript (RTL-generated MBIST, Yosys, two technologies).
Files: mbist_generator.py (generator), fault_simulator.py (fault simulator), rtl_sim.py/calibrate_cycles.py (RTL-simulation validation of the cycle formula),
synthesize.py/gen_dataset.py (synthesis and dataset), analysis_lib.py/hybrid.py/run_*.py/make_tables.py (analyses), designs_*.csv (362 designs per technology),
fault_coverage.json, cycle_validation.csv, results/independent_design_predictions.csv.
Tools: yosys 0.33, Icarus Verilog 12, Python 3.12 with scikit-learn, xgboost, lightgbm, scipy, optuna, matplotlib.
Libraries (not bundled): NanGate 45nm Open Cell Library (OpenROAD-flow-scripts platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib, sha256 8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1) and
sky130_fd_sc_hd tt_025C_1v80 (OpenROAD-flow-scripts platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib, sha256 ec0e1067a35c8bf20b11e58d1e8ac53326067e4dac84a125cc1b917a3518d0d9). Place them in lib/ as nangate45.lib and sky130hd.lib.
Run: python gen_dataset.py nangate45; python gen_dataset.py sky130hd (set MAX_BASE=9); python run_protocols.py; python run_generalization.py; python run_baselines_transfer.py; python run_effects_pareto.py; python make_tables.py.
Note: ASAP7 (7nm) was attempted and abandoned because ABC could not map it in this setup.

## Added in the second extension (Sections 6.4 to 6.7)
- mbist_generator_mixed.py, calibrate_cycles_mixed.py, cycle_validation_mixed.csv: heterogeneous generator (own depth/width per memory) and its RTL-simulation validation (24 configurations, 16 mixed-size, exact match, 21/21 faults detected, no false alarms).
- gen_hetero.py, designs_hetero.csv, run_hetero.py: 130 mixed-size designs synthesized at 45 nm and the uniform-to-mixed generalization test.
- gen_recipe.py, designs_nangate45_fast.csv, run_robustness_discovery.py: alternative ABC recipe (`abc -fast`), label-noise robustness, automatic cost-driver discovery (non-negative Lasso + NNLS over 470 candidate terms), D-optimal selection. paper_values_extension.json holds the values used in the paper.
Run: python gen_hetero.py; python gen_recipe.py; python run_hetero.py; python run_robustness_discovery.py (each resumable; GEN_BUDGET / OF_BUDGET seconds).

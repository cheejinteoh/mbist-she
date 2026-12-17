# Open flow v3 (Section 6 of the article)

Everything here uses open-source EDA tools and open data only.

| Tool / data | Version / source |
|---|---|
| Yosys + ABC (synthesis, CXXRTL simulation) | 0.71, YoWASP build (`pip install yowasp-yosys`) |
| C++ compiler for CXXRTL | Apple clang 17 (any C++14 compiler) |
| Python | 3.11, scikit-learn 1.6.1, XGBoost 2.1.4, LightGBM 4.6.0, SciPy, pandas |
| Standard cells | OpenROAD-flow-scripts platform files: ASAP7 (RVT, TT), NanGate45 (typical), SKY130 HD (tt_025C_1v80), IHP SG13G2 (typ 1.20 V), GF180MCU 9-track (tt_025C_5v00). Checksums in `lib/SHA256SUMS` (NanGate45 and SKY130 match the v2 files). |
| SRAM macros | IHP SG13G2 `RM_IHPSG13_1P_*_bm_bist` Liberty views (ORFS `platforms/ihp-sg13g2/lib`) |
| Memory organizations | CVA6 `core/include/*_config_pkg.sv` (openhwgroup/cva6, master) |

The cell libraries are not redistributed. `cd lib && sh fetch_libs.sh` downloads them from OpenROAD-flow-scripts `flow/platforms/<platform>/lib/` and checks them against `lib/SHA256SUMS`. They are needed only to re-synthesize; all synthesized datasets are in `data/`.

## Files
- `mbist_generator.py`: MBIST generator v3. Adds March SS (22N), March RAW (26N), Hammer-8 (21N), up to 3 write/read ports, and `fz=1` (a fuse-register chain loaded from the repair registers, shifted serially and restored at power-up, with BISR column steering) to v2.
- `mbist_generator_mixed.py`: the mixed-size generator, using the v3 algorithm set.
- `synthesize.py`: Yosys synthesis in five technologies; gate equivalents use each library's smallest NAND2.
- `rtl_sim.py`, `validate_rtl.py`: cycle-accurate RTL simulation through Yosys CXXRTL + clang. Results: `cycle_validation.csv` (31 configurations: 31/31 exact, 31/31 faults detected, 0 false alarms) and `real/real_sim_validation.json` (four CVA6 designs, 12–144 macros, all exact). One extra check of the >64-memory flat-OR path is reported in the paper (5,956 cycles, exact).
- `fault_simulator.py` → `fault_coverage.json`: 7 algorithms × 12 fault classes (adds WDF, dRDF, linked CFid, hammer faults to v2).
- `gen_dataset.py` → `data/`. `core_<tech>.csv` holds the 362 base designs (`designs_nangate45.csv`, from v2) in five technologies. The stress sets (45 nm) are `scale` (24–491 memories), `ports3`, `algo` (new algorithms), `fuse` (paired, with and without fuse chain + BISR) and `combo`.
- `real_orgs.py` → `real/real_designs.json`: CVA6 cache organizations tiled onto IHP macros. `gen_real.py` → `data/real_<tech>.csv`.
- `port_liberty.py` → `port_liberty.json`: port roles read from the macros' Liberty views, compared with the n-gram classifier.
- `analysis_lib.py`, `run_experiments.py` → `paper_values.json`: E1 stress sets, E2 fuse chain + BISR, E3 five technologies, E4 CVA6 caches, E5 structural coefficients, E6 learning curves and D-optimal design.
- `make_figures.py` → Figs. 9, 10, S8 and E7 (Pareto selection); `results/predictions_beyond_range.csv` holds the per-design predictions behind Fig. 10. `paperstyle.py` is the shared figure style (fonts, color-blind-checked palette, gradient fills).
- `gen_plan.py` → `data/plan_nangate45.csv`: the MBIST planning benchmark (24 memory organizations x every controller count G in {1, 2, 4, 8} and all 7 algorithms, 665 designs, synthesized).
- `gen_audit.py` → `data/attr_nangate45.csv` (40 designs x 7 counterfactual variants that each remove one block) and `data/falsify_nangate45.csv` (50 designs chosen from 20,000 to be hardest for SHE); `run_audit.py` → E9, E10, `results/attr_marginals.csv`, `results/falsify_predictions.csv`.
- `ppa_labels.py` (leakage from Liberty cell leakage; critical-path delay by static timing analysis on the NLDM tables with ideal fan-out-of-four buffering), `gen_ppa.py` → `data/ppa_<set>_nangate45.csv`; `run_ppa.py` → E11 (uses the `mbist-she` package in `../../framework/mbist-she/src`).
- `run_effects.py` → E12: effect of every hardware option (including the algorithm and up to eight controllers) on area, cycles, coverage, leakage, and delay (Table 15).
- `gen_mcmm.py` → `data/mcmm_<tech>.csv`: each base netlist (and the IHP stress sets), synthesized once at the typical corner and analyzed at the slow, typical, and fast corners of IHP SG13G2 and GF180MCU; `run_mcmm.py` → E13 (corner ratios, corner transfer from Liberty files weighted by the training cell mix, at-speed test time at the slow corner; Table S19).
- `export_pretrained.py` → the training set of the pretrained model shipped with `mbist-she`.
- `run_planning.py` → E8 in `paper_values.json` and `results/plan_decisions.csv`: estimator-in-the-loop planning (minimum area under a test-cycle budget, minimum cycles under an area budget, each with a fault-coverage floor), with point estimates and with one-sided 95% conformal upper bounds.

## Reproduce
```
pip install -r ../../requirements_open_flow.txt
python fault_simulator.py
python validate_rtl.py 4
NPROC=5 python gen_dataset.py      # resumable; about 1.5 h on 5 cores
python real_orgs.py && python gen_real.py
python port_liberty.py
python run_experiments.py                    # E1-E6 -> paper_values.json
NPROC=5 python gen_plan.py          # planning benchmark, about 40 min on 5 cores
python run_planning.py                   # E8
python make_figures.py figs              # figures and E7
NPROC=5 python gen_audit.py && python run_audit.py   # E9, E10
NPROC=5 python gen_ppa.py && python run_ppa.py       # E11 (about 1 h on 5 cores)
python run_effects.py                               # E12
NPROC=5 python gen_mcmm.py && python run_mcmm.py     # E13 (about 1 h on 5 cores)
```
Notes:
- The YoWASP Yosys build does not include the `sim` command, so simulation uses CXXRTL.
- Very large designs use a flat reduction-OR for the fail flags, because the WebAssembly parser stack limits expression depth. The logic is unchanged.

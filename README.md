# Supplementary code and data: TODAES-2026-P-3959

Code, open data, and aggregated results for *Knowing When to Trust the Estimate: Structure-Aware Hybrid Learning with
Calibrated Uncertainty for Synthesis-Free MBIST Area and Test-Time Estimation*. The material is anonymized for
double-anonymous review.

## Contents

| Folder | What it holds | Paper sections |
|---|---|---|
| `commercial_flow/` | Every script behind the commercial-flow results (baselines, stacked ensembles, SHE, SHE-D, conformal intervals, generalization protocols E1-E5, significance tests, learning curves, active learning, port classifier, keep-out and estimate-or-synthesize decisions) and all aggregated results (`results/*.json`). The datasets are not released (`DATA_SCHEMA.md`). | 4-5; Tables 2-12; Figs. 4-7; Tables S1-S11, S14; Figs. S1-S7 |
| `open_flow/v1_early_746_designs/` | Earlier 746-design open-flow study (one algorithm, 45 nm). | Supplement, "An Earlier 746-Design Study" |
| `open_flow/v2_base_yosys033/` | Base open flow: MBIST RTL generator, fault simulator, Yosys 0.33 synthesis (NanGate45, SKY130), Icarus RTL-simulation check of the cycle model, 362-design base dataset, mixed-size designs, synthesis-recipe and label-noise tests, cost-driver discovery, protocols. | 6.1-6.2; Table S13 |
| `open_flow/v3_extended_yosys071/` | Extended open flow: Yosys 0.71, five technologies (ASAP7, NanGate45, SKY130, IHP SG13G2, GF180MCU), CXXRTL simulation, 7 algorithms x 12 fault classes, 3-port memories, fuse chain + BISR, 24-491 memories, CVA6 caches on IHP SRAM macros, Liberty-based port roles, D-optimal design, and the MBIST planning benchmark. | 6.1-6.9; Tables 13-17; Figs. 9-10; Tables S12, S15-S19; Fig. S8 |
| `framework/mbist-she/` | Installable implementation (`pip install .`): SHE for area, cycles, leakage, and delay with conformal bounds, applicability-domain flag, and per-block bill of materials; certify-or-synthesize planning; D-optimal selection; few-shot calibration; Liberty port roles; command-line interface; tests; pretrained open-flow model. | all; Section 6.9 uses it |
| `requirements_open_flow.txt` | Pinned Python packages for the open flow. `commercial_flow/requirements.txt` pins the commercial-flow environment. |  |
| `EVIDENCE.md` | Map from every table and figure of the article and the supplement to the script and the file that hold its numbers. |  |
| `DATA_INDEX.md` | Every released dataset and result file, with its row count, columns and checksum. |  |
| `MANIFEST.sha256` | SHA-256 of every file in this archive (`shasum -a 256 -c MANIFEST.sha256`). |  |

Each folder has its own README with the commands, outputs, and run times.

## Quick start (open flow, about 10 minutes for the analyses)

```
python3.11 -m venv venv && . venv/bin/activate
pip install -r requirements_open_flow.txt
cd open_flow/v3_extended_yosys071
python run_experiments.py            # E1-E6 from the released datasets -> paper_values.json
python run_planning.py           # E8 MBIST planning decisions -> paper_values.json, results/plan_decisions.csv
mkdir -p figs && python make_figures.py figs   # Figs. 9, 10 and S8, and E7
python run_audit.py          # E9 counterfactual block costs, E10 adversarial designs
python run_ppa.py            # E11 leakage and delay
python run_effects.py        # E12 option effects on all metrics
python run_mcmm.py           # E13 process corners (needs lib/ for the cell-mix step)
```

All synthesized datasets are included (`data/*.csv`), and the NAND2 areas used for gate equivalents are in `lib/nand2_area.json`, so the analyses run without Yosys and without the cell libraries. To regenerate the data from
RTL, download the open cell libraries with `lib/fetch_libs.sh` (they are not redistributed) and follow the README in
that folder; the full v3 synthesis takes about 2 h on five cores.

## What is not included, and why

- **Commercial-flow datasets and per-sample predictions.** They derive from industrial memory IP and licensed tools
  (Tessent MemoryBIST, Design Compiler, SAED32). `commercial_flow/DATA_SCHEMA.md` documents both files; the scripts
  run unchanged on any dataset with these columns, and every aggregated number in the article is in `results/`.
- **Cell libraries and SRAM Liberty views.** They are distributed by their owners under their own licenses through
  OpenROAD-flow-scripts; `lib/fetch_libs.sh` downloads them and checks them against `lib/SHA256SUMS`.
- **Commercial tool scripts.** The MBIST insertion and Design Compiler scripts belong to the licensed flows; Section 4.2
  of the article gives their settings.

## Third-party material

`open_flow/v3_extended_yosys071/real/*_config_pkg.sv` are unmodified configuration packages of the CVA6 RISC-V core
(openhwgroup/cva6, Solderpad Hardware License v2.1); only their cache parameters are read.

## License

The code and the open-flow data will be released under an open license (MIT for code, CC BY 4.0 for data) with the
published article. They are shared here for peer review.

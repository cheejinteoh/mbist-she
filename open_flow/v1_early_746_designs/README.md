# Open flow v1: earlier 746-design study (supplement, "An Earlier 746-Design Study")

The first open-flow study: 746 sweep designs around 26 base configurations plus 160 random designs, SRAM and RF only,
one March algorithm, NanGate 45 nm, Yosys 0.33, Icarus Verilog 12 (`evidence/tool_versions.txt`). It is superseded by
v2 and v3 but kept because the supplement reports it.

- `mbist_generator.py`, `synthesize.py`, `gen_dataset.py` -> `openflow_designs.csv`
- `sim_cycles.py`, `evidence/cycle_validation.csv`, `evidence/sample_*.v`: RTL-simulation check of the cycle model
- `openflow_analyses.py` -> `results/` (`RESULTS.md` summarizes all tables), `evidence/per_design_predictions.csv`
- `NANGATE45_LICENSE.txt`: license of the NanGate library used (the library itself is not included)

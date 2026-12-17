# Changelog

## 1.1.0
- Process corners: `liberty.corner_ratios` and `mbist-she corner` rescale a model to another corner from Liberty files; `SHE.scale`.
- Delay model: buffer-tree depth of the test-mode nets; the delay correction also sees the depth drivers.

## 1.0.0
- SHE estimator for area, test cycles, leakage, and delay with split-conformal bounds and an applicability-domain flag.
- Per-block bill of materials; March-notation algorithms; mixed memory geometries and port counts.
- Certify-or-synthesize planning of controller count and algorithm under area, cycle, coverage, power, and frequency budgets.
- Fitting, few-shot calibration, D-optimal selection of designs to label, Liberty port roles, command-line interface.
- Pretrained open-flow model (Yosys 0.71, NanGate45).

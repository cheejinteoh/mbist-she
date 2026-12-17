# mbist-she

Synthesis-free estimation of memory built-in self-test (MBIST) cost before insertion: **area, test cycles and
test time, leakage power, and critical-path delay**, each with a calibrated interval, an out-of-domain flag, and a
per-block bill of materials, plus **certified architecture planning** (controller count and test algorithm under
area, test-time, coverage, test-power, and frequency budgets).

It implements SHE, the structure-aware hybrid estimator: a non-negative model of MBIST hardware cost drivers
(controllers, collars, comparators, repair registers, fuse chain, ROM signature logic) multiplied by a learned
correction, split-conformal bounds from grouped out-of-fold residuals, and a nearest-neighbor applicability-domain
test. Because the structure is explicit, estimates extrapolate to larger designs, more ports, and new algorithms,
and every estimate decomposes into block costs.

## Install

```
pip install .            # Python >= 3.9; depends on numpy, scipy, scikit-learn
pip install ".[yaml]"    # optional YAML design files
```

## Estimate

```
mbist-she estimate examples/cluster.json --clock-mhz 200
mbist-she estimate examples/cluster.json --nand2-area 0.798 --json   # area in um^2 for a library whose NAND2 is 0.798 um^2
```

A design lists the memories (SRAM, RF, ROM; depth, width, count, ports) and the MBIST choices (controllers,
algorithm by name or in March notation, spare rows/columns, fuse chain); see `examples/`. Output fields:
`area` with `area_lo`/`area_hi` (90% interval) and `area_ub` (one-sided 95% bound), `cycles`, `test_time_s`,
`leakage`, `delay` and `fmax_mhz`, `in_domain`, and `breakdown` (area per block).

```python
from mbist_she import Design, Memory, pretrained
m = pretrained()                                        # open-flow model, gate equivalents
d = Design([Memory("SRAM", 1024, 64, count=16)], controllers=4, algorithm="March SS", spare_rows=1, fuse=True)
e = m.predict(d, clock_mhz=250)
print(e.area, e.area_hi, e.cycles, e.test_time_s, e.in_domain, e.breakdown)
```

## Plan

```
mbist-she plan examples/organization.json --objective area --max-cycles 40000 --min-coverage 80
```

Returns the best choice from point estimates, and certify-or-synthesize: either a choice certified by the
conformal bounds, or the short list of candidates whose synthesis settles the decision. Coverage per algorithm
comes from fault simulation over 12 functional fault classes (`data/coverage.json`). A peak test-power limit
(`--max-test-power-mw`) uses per-access energies given on the memories (`access_energy_pj`, from your memory
compiler) and the test clock; a frequency floor (`--min-fmax-mhz`) uses the delay estimate.

## Use it on your own flow

1. `mbist-she select candidates.csv -k 16` picks the designs to label first (D-optimal on the structural drivers).
2. Run your MBIST insertion and synthesis on them and write a CSV with the design columns
   (`n_sram,n_rf,n_rom,n_excl,G,D,W,wp,rp,algo,sr,sc,fz`) and the labels (`area`, optionally `cycles`, `leakage`,
   `delay`, and `group` for near-duplicate designs).
3. `mbist-she fit labels.csv -o my_flow.json --unit um2`, then `mbist-she estimate design.json --model my_flow.json`.
4. Moving to a new technology with the same flow: `mbist-she calibrate four_designs.csv -o new_node.json`
   (one scale factor per target; gate-equivalent area transfers across technologies).
5. `mbist-she validate holdout.csv --model my_flow.json` reports accuracy within +/-10% and MAPE.

`mbist-she ports macro.lib` reads port roles (clock, address, data in/out) from a macro's Liberty view.

## Process corners (MCMM)

Area does not change across corners for a fixed netlist, but delay and leakage do, by factors that are nearly
constant across MBIST designs. `mbist-she corner --typ typ.lib --corner slow.lib -o slow_model.json` computes the
factors from the two Liberty files alone (per-cell ratios averaged within each cell function and weighted by the
MBIST cell mix in `data/cellmix.json`) and writes a rescaled model; no labeled designs at the new corner are needed.
With a few labeled designs at that corner, `mbist-she calibrate` refines the factors. The at-speed test time at a
corner is `cycles x delay` of that corner's model (`fmax_mhz` and `test_time_s` in the estimate).

## Pretrained model and data

`data/open_nangate45.csv` holds 1,554 designs synthesized with Yosys 0.71 on the NanGate 45 nm library (area in
gate equivalents, cycles validated by RTL simulation; leakage and delay for a labeled subset). The pretrained
model is fitted on these designs when loaded (about 2 s), so no pickled model is shipped. It describes the open
MBIST architecture; for a commercial flow, refit or calibrate on your own labels (step 3 or 4).

## Limits

Estimates are for MBIST logic only (memories are black boxes). Delay is a logic-level estimate on Liberty tables
with ideal buffering of high-fanout nets, not signoff timing. Intervals are calibrated inside the applicability
domain; outside it (`in_domain: false`) read estimates as extrapolations.

## Tests

```
pip install ".[test]" && pytest
```

## License

MIT (see `LICENSE`).

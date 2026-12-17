"""Command-line interface: mbist-she {estimate, plan, fit, calibrate, select, ports, validate, info}."""
from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np

from . import __version__
from .design import Design, load
from .doe import d_optimal
from .liberty import port_roles
from .model import SHE, pretrained
from .plan import plan


def _model(path):
    return pretrained() if path in (None, "open-nangate45") else SHE.from_json(path)


def _designs(path):
    d = load(path)
    return d if isinstance(d, list) else [d]


def _labels(path):
    rows = list(csv.DictReader(open(path)))
    designs = [Design.from_flat(r) for r in rows]
    tg = {}
    for col, key in (("area", "area"), ("area_ge", "area"), ("cycles", "cycles"), ("leakage", "leakage"), ("leakage_nw", "leakage"), ("delay", "delay"), ("delay_ps", "delay")):
        if rows and col in rows[0]:
            tg[key] = [float(r[col]) if r[col] not in ("", "nan") else np.nan for r in rows]
    groups = [r.get("group", r.get("base_id", i)) for i, r in enumerate(rows)]
    return designs, tg, groups


def _print(obj, as_json):
    if as_json:
        print(json.dumps(obj, indent=1, default=float)); return
    if isinstance(obj, list):
        keys = [k for k in ("name", "area", "area_lo", "area_hi", "cycles", "leakage", "delay", "in_domain") if any(k in o for o in obj)]
        print("  ".join(f"{k:>12}" for k in keys))
        for o in obj:
            print("  ".join(f"{o.get(k, ''):>12.6g}" if isinstance(o.get(k), float) else f"{str(o.get(k, '')):>12}" for k in keys))
    else:
        print(json.dumps(obj, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mbist-she", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate", help="estimate area, cycles, leakage and delay of one or more designs")
    e.add_argument("designs"); e.add_argument("--model"); e.add_argument("--clock-mhz", type=float); e.add_argument("--nand2-area", type=float,
                   help="NAND2 area of the target library (um^2) to report area in um^2"); e.add_argument("--json", action="store_true")
    p = sub.add_parser("plan", help="choose controller count and algorithm under budgets (certify-or-synthesize)")
    p.add_argument("organization"); p.add_argument("--model"); p.add_argument("--objective", choices=["area", "cycles"], default="area")
    p.add_argument("--max-cycles", type=float); p.add_argument("--max-area", type=float); p.add_argument("--min-coverage", type=float, default=0.0)
    p.add_argument("--max-test-power-mw", type=float); p.add_argument("--min-fmax-mhz", type=float); p.add_argument("--clock-mhz", type=float)
    p.add_argument("--controllers", default="1,2,4,8"); p.add_argument("--json", action="store_true")
    f = sub.add_parser("fit", help="fit SHE to your own labeled designs (CSV) and save it as JSON")
    f.add_argument("labels"); f.add_argument("-o", "--out", required=True); f.add_argument("--unit", default="um2"); f.add_argument("--no-residual", action="store_true")
    c = sub.add_parser("calibrate", help="few-shot transfer of a model to a new technology or flow (one scale factor per target)")
    c.add_argument("labels"); c.add_argument("-o", "--out", required=True); c.add_argument("--model")
    s = sub.add_parser("select", help="choose k designs to synthesize first (D-optimal)")
    s.add_argument("candidates"); s.add_argument("-k", type=int, default=16)
    o = sub.add_parser("ports", help="port roles of a memory macro from its Liberty view"); o.add_argument("liberty")
    k = sub.add_parser("corner", help="rescale a model to another process corner from the two Liberty files (no corner labels)")
    k.add_argument("--typ", required=True, help="Liberty file of the corner the model was trained at"); k.add_argument("--corner", required=True)
    k.add_argument("--model"); k.add_argument("-o", "--out")
    v = sub.add_parser("validate", help="accuracy of a model on labeled designs (CSV)"); v.add_argument("labels"); v.add_argument("--model")
    i = sub.add_parser("info", help="describe a model"); i.add_argument("--model")
    a = ap.parse_args(argv)

    if a.cmd == "estimate":
        m = _model(a.model); est = m.predict(_designs(a.designs), clock_mhz=a.clock_mhz, nand2_area=a.nand2_area)
        _print([x.to_dict() for x in est], a.json)
        if not all(x.in_domain for x in est):
            print("note: designs with in_domain=false lie outside the training data; read their estimates as extrapolations", file=sys.stderr)
    elif a.cmd == "plan":
        m = _model(a.model); org = _designs(a.organization)[0]
        r = plan(m, org, a.objective, a.max_cycles, a.max_area, a.min_coverage, a.max_test_power_mw, a.min_fmax_mhz, a.clock_mhz,
                 tuple(int(x) for x in a.controllers.split(",")))
        _print(r.to_dict(), True)
    elif a.cmd == "fit":
        D, tg, g = _labels(a.labels); m = SHE(residual=not a.no_residual, unit=a.unit).fit(D, tg, groups=g); m.to_json(a.out, {"source": a.labels})
        print(json.dumps({k: {"n": v["n"], "oof_acc10": round(100 * v["oof_acc10"], 1)} for k, v in m.t.items()}, indent=1))
    elif a.cmd == "calibrate":
        m = _model(a.model); D, tg, _ = _labels(a.labels); m.calibrate_scale(D, {k: v for k, v in tg.items() if k in m.t}); m.to_json(a.out, {"calibrated_on": a.labels})
        print(json.dumps({k: round(v.get("scale", 1.0), 4) for k, v in m.t.items()}))
    elif a.cmd == "select":
        D = _designs(a.candidates); idx = d_optimal(D, a.k); print(json.dumps([D[i].name or i for i in idx]))
    elif a.cmd == "corner":
        from .liberty import corner_ratios
        r = corner_ratios(a.typ, a.corner); print(json.dumps({k: round(v, 4) for k, v in r.items()}))
        if a.out:
            m = _model(a.model); m.scale(r); m.to_json(a.out, {"corner_of": a.typ, "corner": a.corner, "factors": r})
    elif a.cmd == "ports":
        print(json.dumps(port_roles(a.liberty), indent=1))
    elif a.cmd == "validate":
        m = _model(a.model); D, tg, _ = _labels(a.labels); est = m.predict(D); out = {}
        for k, y in tg.items():
            y = np.asarray(y, float); p = np.array([getattr(e, k) for e in est]); ok = np.isfinite(y)
            ape = np.abs(p[ok] / y[ok] - 1); out[k] = {"n": int(ok.sum()), "acc10": round(100 * float(np.mean(ape <= 0.1)), 1), "mape": round(100 * float(ape.mean()), 2)}
        out["in_domain_pct"] = round(100 * float(np.mean([e.in_domain for e in est])), 1); print(json.dumps(out, indent=1))
    elif a.cmd == "info":
        m = _model(a.model)
        print(json.dumps({"meta": getattr(m, "meta", {}), "unit": m.unit, "targets": {k: {"n": v["n"], "oof_acc10_pct": round(100 * v["oof_acc10"], 1),
              "interval90": [round(np.exp(v["q_lo"]) - 1, 4), round(np.exp(v["q_hi"]) - 1, 4)]} for k, v in m.t.items()}, "ad_threshold": m.ad_thr_}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

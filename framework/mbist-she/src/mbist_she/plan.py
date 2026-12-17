"""MBIST architecture planning with certified budgets.

For a memory organization, enumerate the architecture choices (number of RAM controllers and test algorithm),
then either pick the best candidate from point estimates, or run certify-or-synthesize: discard candidates whose
conformal bounds prove them infeasible or worse than a candidate certified feasible, and return the remaining
candidates for synthesis. After those few syntheses, the best measured candidate is the decision; it never
exceeds a budget, and it is the optimum unless a conformal bound failed."""
from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import dataclass, field

from . import algorithms
from .design import Design

_COV = json.load(open(os.path.join(os.path.dirname(__file__), "data", "coverage.json")))


def coverage(algo) -> float | None:
    """Mean fault coverage (%) over 12 functional fault classes (fault simulation of the open flow), if known."""
    a = algorithms.get(algo)
    return _COV.get(a.name, {}).get("mean_all")  # None for algorithms without fault-simulation data


def candidates(org: Design, controllers=(1, 2, 4, 8), algos=tuple(algorithms.INDEX)):
    out, seen = [], set()
    for G in controllers:
        g = max(1, min(G, org.n_ram)) if org.n_ram else 0
        for a in algos:
            if (g, a) in seen:
                continue
            seen.add((g, a)); d = copy.deepcopy(org); d.controllers = g; d.algorithm = a; d.name = f"{org.name or 'org'}_G{g}_{a.replace(' ', '')}"
            out.append(d)
    return out


@dataclass
class PlanResult:
    objective: str
    point_choice: str | None
    certified_choice: str | None
    to_synthesize: list = field(default_factory=list)
    table: list = field(default_factory=list)
    note: str = ""

    def to_dict(self):
        return self.__dict__


def plan(model, org: Design, objective: str = "area", max_cycles: float | None = None, max_area: float | None = None,
         min_coverage: float = 0.0, max_test_power_mw: float | None = None, min_fmax_mhz: float | None = None,
         clock_mhz: float | None = None, controllers=(1, 2, 4, 8), algos=tuple(algorithms.INDEX)) -> PlanResult:
    """objective: 'area' (minimize MBIST area) or 'cycles' (minimize test cycles)."""
    C = candidates(org, controllers, algos); E = model.predict(C, clock_mhz=clock_mhz)
    rows = []
    for d, e in zip(C, E):
        cov = coverage(d.algorithm); lo = lambda v, q: v * math.exp(q)
        qa, qc = model.t["area"], model.t["cycles"]
        r = dict(name=d.name, controllers=d.groups, algorithm=d.algo.name, coverage=cov, area=e.area, area_lo=lo(e.area, qa["q_lo"]), area_ub=e.area_ub,
                 cycles=e.cycles, cycles_lo=lo(e.cycles, min(qc["q_lo"], 0.0)), cycles_ub=max(e.cycles_ub, e.cycles), in_domain=e.in_domain,
                 test_power_mw=e.peak_test_power_mw, fmax_mhz=e.fmax_mhz)
        ok_other = (cov is None or cov >= min_coverage) and (max_test_power_mw is None or r["test_power_mw"] is None or r["test_power_mw"] <= max_test_power_mw) \
            and (min_fmax_mhz is None or r["fmax_mhz"] is None or r["fmax_mhz"] >= min_fmax_mhz)
        r["eligible"] = bool(ok_other)
        rows.append(r)
    obj, objlo, objub = ("area", "area_lo", "area_ub") if objective == "area" else ("cycles", "cycles_lo", "cycles_ub")
    def feas(r, which):   # which: 'point', 'sure', 'maybe'
        a = {"point": r["area"], "sure": r["area_ub"], "maybe": r["area_lo"]}[which]
        c = {"point": r["cycles"], "sure": r["cycles_ub"], "maybe": r["cycles_lo"]}[which]
        return r["eligible"] and (max_area is None or a <= max_area) and (max_cycles is None or c <= max_cycles)
    pt = [r for r in rows if feas(r, "point")]
    point = min(pt, key=lambda r: r[obj])["name"] if pt else None
    sure = [r for r in rows if feas(r, "sure")]; maybe = [r for r in rows if feas(r, "maybe")]
    bound = min((r[objub] for r in sure), default=math.inf)
    reveal = [r for r in maybe if r[objlo] <= bound]
    certified = None; note = ""
    if len(reveal) == 1 and reveal[0] in sure:
        certified = reveal[0]["name"]; note = "certified without synthesis"
    elif not reveal:
        note = "no candidate can meet the budgets according to the bounds"
    else:
        note = f"synthesize {len(reveal)} of {len(rows)} candidates and keep the best measured one"
    return PlanResult(objective, point, certified, [r["name"] for r in reveal] if certified is None else [], rows, note)

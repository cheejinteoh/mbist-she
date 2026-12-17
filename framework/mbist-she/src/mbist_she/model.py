"""SHE: structure-aware hybrid estimator (deployable implementation).

For every target, a structural model with non-negative coefficients (non-negative least squares with relative-error
weights) is multiplied by a learned correction of the log residual (gradient boosting on configuration features).
Grouped out-of-fold residuals calibrate split-conformal bounds, and a nearest-neighbor distance against the
training designs flags inputs outside the applicability domain. Targets:

  area     additive hardware drivers (unit of the labels, e.g. gate equivalents or um^2)
  leakage  additive hardware drivers (e.g. nW)
  cycles   controller schedule: max(busiest RAM controller, ROM controller)
  delay    logic-depth drivers of the critical path (e.g. ps)

Models are saved as JSON with their training rows; the learned correction is refitted deterministically on load,
so no pickled objects are exchanged."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.optimize import nnls

from . import drivers as DR
from .design import Design

ADDITIVE = ("area", "leakage")
VERSION = 1


def _rel_nnls(X, y):
    w = 1.0 / np.maximum(y, 1e-12)
    coef, _ = nnls(X * w[:, None], np.ones(len(y)))
    return coef


@dataclass
class Estimate:
    name: str
    area: float | None = None
    area_lo: float | None = None
    area_hi: float | None = None
    area_ub: float | None = None
    cycles: float | None = None
    cycles_ub: float | None = None
    leakage: float | None = None
    leakage_ub: float | None = None
    delay: float | None = None
    delay_ub: float | None = None
    in_domain: bool = True
    distance: float = 0.0
    breakdown: dict = field(default_factory=dict)
    test_time_s: float | None = None
    fmax_mhz: float | None = None
    peak_test_power_mw: float | None = None

    def to_dict(self):
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in asdict(self).items() if v is not None}


class SHE:
    def __init__(self, residual: bool = True, alpha: float = 0.05, folds: int = 5, seed: int = 42, unit: str = "GE"):
        self.residual, self.alpha, self.folds, self.seed, self.unit = residual, alpha, folds, seed, unit
        self.t = {}

    # ------------------------------------------------------------------ structural parts
    @staticmethod
    def _X(designs, target):
        return DR.matrix(designs, "area" if target in ADDITIVE else ("time" if target == "cycles" else "delay"))

    def _fit_struct(self, X, y, target):
        if target != "cycles":
            return {"coef": _rel_nnls(X, y).tolist()}
        ri = (X[:, 2] > 0) & (X[:, 5] == 0); oi = (X[:, 5] > 0) & (X[:, 2] == 0)
        cr = _rel_nnls(X[ri][:, :3], y[ri]) if ri.sum() >= 3 else np.array([1.0, 0.0, 4.0])
        co = _rel_nnls(X[oi][:, 3:], y[oi]) if oi.sum() >= 3 else np.array([1.0, 0.0, 4.0])
        return {"cr": cr.tolist(), "co": co.tolist()}

    @staticmethod
    def _base(p, X, target):
        if target != "cycles":
            return np.maximum(X @ np.array(p["coef"]), 1e-9)
        r = X[:, :3] @ np.array(p["cr"]) * (X[:, 2] > 0); o = X[:, 3:] @ np.array(p["co"]) * (X[:, 5] > 0)
        return np.maximum(np.maximum(r, o), 1.0)

    def _resid_model(self, F, lr):
        from sklearn.ensemble import GradientBoostingRegressor
        return GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=self.seed).fit(F, lr)

    # ------------------------------------------------------------------ fit
    def fit(self, designs, targets: dict, groups=None):
        designs = list(designs); n = len(designs)
        F = DR.matrix(designs, "generic"); groups = np.arange(n) if groups is None else np.asarray(groups)
        self.train_ = designs; self.train_targets_ = {k: [float(x) if np.isfinite(x) else None for x in np.asarray(v, float)] for k, v in targets.items()}
        self.groups_ = [str(g) for g in groups.tolist()]; groups = np.asarray(self.groups_)
        from sklearn.model_selection import GroupKFold
        for tg, yall in targets.items():
            yall = np.asarray(yall, float); keep = np.isfinite(yall) & (yall > 0)   # a target may be labeled on a subset
            y, Xa = yall[keep], self._X(designs, tg); X, gk = Xa[keep], groups[keep]
            Fk = np.hstack([F, Xa])[keep] if tg == "delay" else F[keep]   # the delay correction also sees the depth drivers
            p = self._fit_struct(X, y, tg); oof = np.zeros(len(y)); kf = min(self.folds, len(set(gk.tolist())))
            for tr, te in GroupKFold(kf).split(X, y, gk):
                pp = self._fit_struct(X[tr], y[tr], tg); b = self._base(pp, X, tg)
                if self.residual:
                    m = self._resid_model(Fk[tr], np.log(y[tr] / b[tr])); oof[te] = b[te] * np.exp(m.predict(Fk[te]))
                else:
                    oof[te] = b[te]
            r = np.sort(np.log(y / oof)); m_ = len(r)
            q = lambda lev: float(r[min(m_ - 1, max(0, int(math.ceil((m_ + 1) * lev)) - 1))])
            p.update(q_lo=q(self.alpha), q_hi=q(1 - self.alpha), q_ub=q(1 - self.alpha), oof_acc10=float(np.mean(np.abs(oof / y - 1) <= 0.10)))
            p["q_lo"] = float(r[max(0, int(math.floor((m_ + 1) * self.alpha)) - 1)])
            self.t[tg] = p
            p["n"] = int(len(y))
            self.t[tg]["_rm"] = self._resid_model(Fk, np.log(y / self._base(p, X, tg))) if self.residual else None
        # applicability domain: mean distance to the 5 nearest training designs of other groups
        self.mu_ = F.mean(0); self.sd_ = np.where(F.std(0) > 0, F.std(0), 1.0); Z = (F - self.mu_) / self.sd_
        from sklearn.neighbors import NearestNeighbors
        kk = min(n, 40); self.nn_ = NearestNeighbors(n_neighbors=min(5, n)).fit(Z)
        dd, ii = NearestNeighbors(n_neighbors=kk).fit(Z).kneighbors(Z)
        own = [np.mean(([dd[a][j] for j in range(1, kk) if groups[ii[a][j]] != groups[a]][:5]) or [0.0]) for a in range(n)]
        self.ad_thr_ = float(np.percentile(own, 95))
        return self

    # ------------------------------------------------------------------ predict
    def predict(self, designs, clock_mhz: float | None = None, nand2_area: float | None = None):
        single = isinstance(designs, Design)
        designs = [designs] if single else list(designs)
        F = DR.matrix(designs, "generic"); dist = self.nn_.kneighbors((F - self.mu_) / self.sd_)[0].mean(1)
        out = [Estimate(name=d.name or f"design{i}", distance=float(dist[i]), in_domain=bool(dist[i] <= self.ad_thr_)) for i, d in enumerate(designs)]
        for tg, p in self.t.items():
            X = self._X(designs, tg); b = self._base(p, X, tg)
            Fr = np.hstack([F, X]) if tg == "delay" else F
            fac = np.exp(p["_rm"].predict(Fr)) if p.get("_rm") is not None else np.ones(len(designs))
            v = b * fac
            for i, e in enumerate(out):
                setattr(e, tg, float(v[i]))
                setattr(e, tg + "_ub", float(v[i] * math.exp(p["q_ub"])))
                if tg == "area":
                    e.area_lo, e.area_hi = float(v[i] * math.exp(p["q_lo"])), float(v[i] * math.exp(p["q_hi"]))
                    contrib = X[i] * np.array(p["coef"]); bom = {}
                    for name, c in zip(DR.AREA_DRIVERS, contrib):
                        bom[DR.BLOCK[name]] = bom.get(DR.BLOCK[name], 0.0) + float(c) * float(fac[i])
                    e.breakdown = {k: round(x, 3) for k, x in sorted(bom.items(), key=lambda kv: -kv[1]) if x > 0}
        for e, d in zip(out, designs):
            if clock_mhz and e.cycles:
                e.test_time_s = e.cycles / (clock_mhz * 1e6)
            if e.delay:
                e.fmax_mhz = 1e6 / e.delay if self.unit_delay == "ps" else None
            e.peak_test_power_mw = peak_test_power_mw(d, clock_mhz)
            if nand2_area and e.area is not None and self.unit == "GE":
                for a in ("area", "area_lo", "area_hi", "area_ub"):
                    setattr(e, a, getattr(e, a) * nand2_area)
                e.breakdown = {k: round(v * nand2_area, 3) for k, v in e.breakdown.items()}
        return out[0] if single else out

    unit_delay = "ps"

    # ------------------------------------------------------------------ calibration and persistence
    def calibrate_scale(self, designs, targets: dict):
        """Few-shot transfer to a new technology or flow: one multiplicative factor per target (median ratio)."""
        for tg, y in targets.items():
            pred = np.array([getattr(e, tg) for e in self.predict(list(designs))])
            s = float(np.median(np.asarray(y, float) / pred))
            p = self.t[tg]
            if "coef" in p: p["coef"] = (np.array(p["coef"]) * s).tolist()
            else: p["cr"] = (np.array(p["cr"]) * s).tolist(); p["co"] = (np.array(p["co"]) * s).tolist()
            p["scale"] = p.get("scale", 1.0) * s
        return self

    def scale(self, factors: dict):
        """Rescale targets by known factors, e.g. to another process corner (see liberty.corner_ratios)."""
        for tg, f in factors.items():
            if tg not in self.t or f == 1.0: continue
            p = self.t[tg]
            if "coef" in p: p["coef"] = (np.array(p["coef"]) * f).tolist()
            else: p["cr"] = (np.array(p["cr"]) * f).tolist(); p["co"] = (np.array(p["co"]) * f).tolist()
            p["scale"] = p.get("scale", 1.0) * f
        return self

    def to_json(self, path: str, meta: dict | None = None):
        obj = dict(version=VERSION, unit=self.unit, residual=self.residual, alpha=self.alpha, folds=self.folds, seed=self.seed, meta=meta or {},
                   targets={k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in self.t.items()},
                   train=[d.to_dict() | {"extra": d.extra} for d in self.train_], train_targets=self.train_targets_, groups=self.groups_)
        json.dump(obj, open(path, "w"), indent=1)

    @classmethod
    def from_json(cls, path: str):
        o = json.load(open(path)); m = cls(residual=o["residual"], alpha=o["alpha"], folds=o["folds"], seed=o["seed"], unit=o["unit"])
        designs = []
        for d in o["train"]:
            ex = d.pop("extra", {}); dd = Design.from_dict(d); dd.extra = ex; designs.append(dd)
        m.fit(designs, {k: [np.nan if x is None else x for x in v] for k, v in o["train_targets"].items()}, groups=o["groups"])
        for k, v in o["targets"].items():   # keep stored coefficients (e.g. after calibrate_scale)
            if "scale" in v:
                m.t[k].update({kk: vv for kk, vv in v.items() if kk in ("coef", "cr", "co", "scale")})
        m.meta = o.get("meta", {})
        return m


def peak_test_power_mw(design, clock_mhz):
    """Memory-array power at peak test concurrency: every RAM controller and the ROM controller access one memory
    per cycle, so the peak is the sum, over controllers, of the largest per-access energy in each group, times the
    test clock. Needs access_energy_pj on the memories (from the macro Liberty or datasheet) and a clock."""
    if not clock_mhz:
        return None
    mems = [m for m in design.memories for _ in range(m.count)]
    if not mems or any(m.access_energy_pj is None for m in mems):
        return None
    rams = [m for m in mems if m.kind != "ROM"]; roms = [m for m in mems if m.kind == "ROM"]
    G = design.groups; grp = [[] for _ in range(G)]
    for k, m in enumerate(rams):
        grp[k % G].append(m)
    e = sum(max(x.access_energy_pj for x in g) for g in grp if g) + (max(x.access_energy_pj for x in roms) if roms else 0.0)
    return e * clock_mhz * 1e-3   # pJ * MHz = uW -> mW


def pretrained(name: str = "open-nangate45", residual: bool = True) -> SHE:
    """SHE fitted on the released open-flow data (Yosys 0.71, NanGate45): area in gate equivalents, test cycles,
    and, where labeled, MBIST leakage power (nW) and critical-path delay (ps). Other technologies: pass
    nand2_area to predict() for um^2, or calibrate_scale() with a few of your own designs."""
    import csv, os
    path = os.path.join(os.path.dirname(__file__), "data", name.replace("-", "_") + ".csv")
    rows = list(csv.DictReader(open(path)))
    designs = [Design.from_flat(r) for r in rows]
    tg = {}
    for col, key in (("area_ge", "area"), ("cycles", "cycles"), ("leakage_nw", "leakage"), ("delay_ps", "delay")):
        if col in rows[0]:
            tg[key] = [float(r[col]) if r[col] not in ("", "nan") else np.nan for r in rows]
    m = SHE(residual=residual, unit="GE").fit(designs, tg, groups=[r["group"] for r in rows])
    m.meta = {"name": name, "rows": len(rows), "flow": "open flow, Yosys 0.71, NanGate45 (gate equivalents)"}
    return m

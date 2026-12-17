"""Structural cost drivers of MBIST logic.

Area-like quantities (area, leakage) are non-negative sums of per-block costs, so their drivers are counts of
hardware units: controllers and their address/algorithm state, collar multiplexers and comparators per bit and
port, fail flags, repair registers/comparators/allocation, fuse-chain bits and self-repair steering, and ROM
signature logic. Each driver belongs to one block, which gives the bill of materials of an estimate."""
from __future__ import annotations

import math

import numpy as np

AREA_DRIVERS = ["const", "ctrl", "ctrl_AW", "ctrl_algo", "addr_mux", "data_mux", "mask", "cmp", "flags", "rr_regs", "rr_cmp", "rr_alloc",
                "rc_regs", "rc_dec", "rc_pri", "rom_misr", "rom_mux", "rom_ctrl", "rom_n", "fz_bits", "fz_steer", "fz_ctrl"]
BLOCK = {"const": "shared", "ctrl": "controllers", "ctrl_AW": "controllers", "ctrl_algo": "controllers",
         "addr_mux": "collars", "data_mux": "collars", "mask": "collars", "cmp": "compare", "flags": "compare",
         "rr_regs": "row repair", "rr_cmp": "row repair", "rr_alloc": "row repair", "rc_regs": "column repair", "rc_dec": "column repair",
         "rc_pri": "column repair", "rom_misr": "ROM test", "rom_mux": "ROM test", "rom_ctrl": "ROM test", "rom_n": "ROM test",
         "fz_bits": "fuse + BISR", "fz_steer": "fuse + BISR", "fz_ctrl": "fuse + BISR"}
TIME_DRIVERS = ["rw", "rn", "rc", "ow", "on", "oc"]


def clog(x) -> float:
    return float(max(1, math.ceil(math.log2(max(x, 1)))))


def _groups(design):
    R, G = design.rams(), design.groups
    g = [[] for _ in range(G)]
    for k, r in enumerate(R):
        g[k % G].append(r)   # round-robin assignment, as the generator and typical insertion tools do
    return g


def area_drivers(d) -> dict:
    R, O = d.rams(), d.roms(); sr, sc, fz = d.spare_rows, d.spare_cols, d.fuse and d.repair_on
    al = d.algo; f = dict.fromkeys(AREA_DRIVERS, 0.0); f["const"] = 1.0
    wpmax = max([r[3] for r in R], default=d.extra.get("wp", 1)); pw = al.ops_per_word(wpmax)
    grps = _groups(d) if R else []
    f["ctrl"] = float(len(grps)); f["ctrl_AW"] = sum(max(clog(r[1]) for r in g) for g in grps if g); f["ctrl_algo"] = len(grps) * pw
    fb = 0.0
    for t, D, W, wp, rp in R:
        AW, CW = clog(D), clog(W)
        f["addr_mux"] += AW * (wp + rp); f["data_mux"] += W * wp; f["mask"] += W * wp if t == "R" else 0.0; f["cmp"] += W * rp; f["flags"] += 1
        f["rr_regs"] += sr * (AW + 1); f["rr_cmp"] += sr * AW * (wp + rp); f["rr_alloc"] += sr
        f["rc_regs"] += sc * (CW + 1); f["rc_dec"] += sc * W; f["rc_pri"] += W * (sc > 0)
        fb += sr * (AW + 1) + sc * (CW + 1)
        if fz: f["fz_steer"] += sc * W * rp
    if fz:
        f["fz_bits"] = fb; f["fz_ctrl"] = clog(fb + 1)
    for D, W in O:
        f["rom_misr"] += W; f["rom_mux"] += clog(D); f["rom_n"] += 1
    if O:
        f["rom_ctrl"] = max(clog(D) for D, W in O) + 1
    return f


def time_drivers(d) -> dict:
    """Schedule terms: the busiest RAM controller (work in cycles, memories, presence) and the ROM controller."""
    R, O = d.rams(), d.roms(); al = d.algo
    if R:
        grps = _groups(d)
        work = max(sum(r[1] * al.ops_per_word(r[3]) for r in g) for g in grps); nmax = max(len(g) for g in grps)
    else:
        work = nmax = 0
    return dict(rw=float(work), rn=float(nmax), rc=1.0 if R else 0.0, ow=float(sum(D for D, W in O)), on=float(len(O)), oc=1.0 if O else 0.0)


def generic_features(d) -> dict:
    """Configuration-level features for the learned residual and the applicability-domain distance."""
    R, O = d.rams(), d.roms(); al = d.algo
    allm = [(r[1], r[2]) for r in R] + list(O)
    Dm = float(np.mean([m[0] for m in allm])); Wm = float(np.mean([m[1] for m in allm])); n_ram = len(R)
    wp = max([r[3] for r in R], default=d.extra.get("wp", 1)); rp = max([r[4] for r in R], default=d.extra.get("rp", 1))
    x = dict(n_sram=sum(r[0] == "S" for r in R), n_rf=sum(r[0] == "R" for r in R), n_rom=len(O), n_excl=d.excluded, G=d.groups, D=Dm, W=Wm,
             Dmax=max(m[0] for m in allm), wp=wp, rp=rp, nW=al.writes, nR=al.reads, per_word=al.ops_per_word(wp), sr=d.spare_rows, sc=d.spare_cols,
             fz=int(d.fuse and d.repair_on), n_ram=n_ram)
    x["AW"] = clog(Dm); x["CW"] = clog(Wm); x["n_max"] = math.ceil(n_ram / max(d.groups, 1)) if n_ram else 0
    x["work"] = x["n_max"] * Dm * x["per_word"]; x["rom_work"] = len(O) * Dm
    x["collar"] = sum((clog(r[1]) + r[2]) * (r[3] + r[4]) for r in R); x["cmpb"] = sum(r[2] * r[4] for r in R)
    x["repair_bits"] = sum(d.spare_rows * (clog(r[1]) + 1) + d.spare_cols * (clog(r[2]) + 1) for r in R)
    x["total_bits"] = float(sum(m[0] * m[1] for m in allm))
    return x


_FEATS = ["n_sram", "n_rf", "n_rom", "n_excl", "G", "D", "W", "Dmax", "wp", "rp", "nW", "nR", "per_word", "sr", "sc", "fz", "n_ram",
          "AW", "CW", "n_max", "work", "rom_work", "collar", "cmpb", "repair_bits", "total_bits"]


def matrix(designs, kind="area") -> np.ndarray:
    if kind == "delay":
        return np.array([[delay_drivers(d)[k] for k in DELAY_DRIVERS] for d in designs], float)
    if kind == "area":
        return np.array([[area_drivers(d)[k] for k in AREA_DRIVERS] for d in designs], float)
    if kind == "time":
        return np.array([[time_drivers(d)[k] for k in TIME_DRIVERS] for d in designs], float)
    return np.array([[generic_features(d)[k] for k in _FEATS] for d in designs], float)


DELAY_DRIVERS = ["const", "lg_fail", "lg_cmp", "lg_aw", "lg_sel", "lg_ctrl", "lg_ops", "rep_row", "rep_col", "fuse", "rom",
                 "lin_cmp", "lin_colrep", "lin_w", "colrep_enc", "wports", "rports", "lg_n", "ctrl_lin", "lg4_coll"]


def delay_drivers(d) -> dict:
    """Logic-depth terms of the MBIST critical path: the fail-flag reduction over all compare bits, the compare
    width, the address counter, the memory-select fan-out of the busiest controller, the controller count, the
    algorithm decoder, and the repair, fuse, and ROM paths. Each term is a log2 depth or an indicator."""
    R, O = d.rams(), d.roms(); al = d.algo
    lg = lambda x: math.log2(1 + max(x, 0))
    cmpbits = sum(r[2] * r[4] for r in R); wmax = max([r[2] * r[4] for r in R], default=0)
    aw = max([clog(r[1]) for r in R] + [clog(D) for D, W in O] + [1.0])
    nmax = max((len(g) for g in _groups(d)), default=0) if R else 0
    wpmax = max([r[3] for r in R], default=d.extra.get("wp", 1))
    W = max([r[2] for r in R], default=0); rp = max([r[4] for r in R], default=d.extra.get("rp", 1))
    return dict(const=1.0, lg_fail=lg(cmpbits), lg_cmp=lg(wmax), lg_aw=lg(aw), lg_sel=lg(nmax * W),
                lg_ctrl=lg(d.groups), lg_ops=lg(al.ops_per_word(wpmax)), rep_row=lg(d.spare_rows * aw) if R else 0.0,
                rep_col=lg(d.spare_cols * W) if R else 0.0, fuse=float(d.fuse and d.repair_on), rom=float(bool(O)),
                # linear terms: wide comparators and the column-repair priority logic map to chains, not trees
                lin_cmp=W * rp / 32.0, lin_colrep=d.spare_cols * W / 32.0, lin_w=W / 32.0, colrep_enc=lg(W) * (d.spare_cols > 0),
                wports=float(wpmax), rports=float(rp), lg_n=lg(len(R)), ctrl_lin=d.groups / 8.0,
                # depth of the buffer tree on the test-mode nets that fan out to every collar bit
                lg4_coll=math.log(1 + sum((clog(r[1]) + r[2]) * (r[3] + r[4]) for r in R), 4))

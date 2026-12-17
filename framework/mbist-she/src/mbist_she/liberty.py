"""Port roles of a memory macro from its Liberty view (clock, address, data_in, data_out, other), so port roles
need no learned classifier whenever a library view exists. Power pins (pg_pin) are excluded."""
from __future__ import annotations

import re


def port_roles(path: str) -> dict:
    t = open(path).read(); roles = {}
    names = set(re.findall(r'(?<!pg_)(?:pin|bus)\s*\(\s*([A-Za-z_]\w*)\s*[\)\[]', t))
    addr = set(re.findall(r'address\s*:\s*"?([A-Za-z_]\w*)', t))
    for m in re.finditer(r'bus\s*\(\s*(\w+)\s*\)\s*\{', t):
        body = t[m.end():m.end() + 3000].split('bus(')[0]
        if 'memory_write' in body: roles[m.group(1)] = 'data_in'
        if 'memory_read' in body: roles[m.group(1)] = 'data_out'
    clk = set(re.findall(r'clocked_on\s*:\s*"?(\w+)', t)) | set(re.findall(r'timing_type\s*:\s*(?:setup|hold)_rising\s*;\s*related_pin\s*:\s*"(\w+)"', t))
    for m in re.finditer(r'pin\s*\(\s*(\w+)\s*\)\s*\{([^{}]*)', t):
        if re.search(r'clock\s*:\s*"?true', m.group(2)): clk.add(m.group(1))
    for n in names:
        roles.setdefault(n, 'address' if n in addr else 'clock' if n in clk else 'other')
    return dict(sorted(roles.items()))


# ---------------------------------------------------------------------- process corners
import json as _json
import math as _math
import os as _os
from functools import lru_cache as _lru


def _blocks(text, kind):
    for m in re.finditer(r'\b%s\s*\(\s*"?([^")]*)"?\s*\)\s*\{' % kind, text):
        i, depth = m.end(), 1
        while depth:
            depth += (text[i] == "{") - (text[i] == "}"); i += 1
        yield m.group(1), text[m.end():i - 1]


def _table(body, name):
    m = re.search(r'\b%s\s*\([^)]*\)\s*\{(.*?)\}' % name, body, re.S)
    if not m:
        return None
    b = m.group(1)
    num = lambda key: [float(x) for x in re.search(key + r'\s*\(\s*"([^"]*)"', b).group(1).split(",")] if re.search(key + r'\s*\(\s*"', b) else None
    vals = [[float(x) for x in r.split(",")] for r in re.findall(r'"([^"]*)"', re.search(r"values\s*\((.*?)\)\s*;", b, re.S).group(1))]
    return num("index_1"), num("index_2"), vals


def _interp(tab, x, y):
    i1, i2, v = tab
    if i1 is None:
        return v[0][0]
    if len(v) == 1 and len(v[0]) == len(i1) and (i2 is None or len(i1) > 1):   # one-dimensional table on index_1
        v = [[q] for q in v[0]]; i2 = [0.0]
    elif i2 is None:
        i2 = [0.0]; v = [[r[0]] for r in v]
    v = [r if len(r) else [0.0] for r in v]
    def seg(ax, q):
        if len(ax) == 1: return 0, 0, 0.0
        k = max(0, min(len(ax) - 2, sum(1 for a in ax if a <= q) - 1)); return k, k + 1, (q - ax[k]) / (ax[k + 1] - ax[k])
    a0, a1, ta = seg(i1, x); b0, b1, tb = seg(i2, y)
    g = lambda a, b: v[min(a, len(v) - 1)][min(b, len(v[min(a, len(v) - 1)]) - 1)]
    return (1 - ta) * ((1 - tb) * g(a0, b0) + tb * g(a0, b1)) + ta * ((1 - tb) * g(a1, b0) + tb * g(a1, b1))


@_lru(maxsize=8)
def parse(path: str) -> dict:
    """Cells of a Liberty file: leakage (converted to nW) and a representative delay (max rise/fall of all
    combinational arcs at 50 ps input slew and a load of four times the cell's mean input capacitance)."""
    t = re.sub(r"/\*.*?\*/", "", open(path).read(), flags=re.S).replace("\\\n", "")
    tu = re.search(r'time_unit\s*:\s*"?1(ns|ps)"?', t); slew = 0.05 if not tu or tu.group(1) == "ns" else 50.0
    lu = re.search(r'leakage_power_unit\s*:\s*"?1(pW|nW|uW|mW)"?', t); lf = {"pW": 1e-3, "nW": 1.0, "uW": 1e3, "mW": 1e6}[lu.group(1)] if lu else 1.0
    cells = {}
    for name, body in _blocks(t, "cell"):
        lk = re.search(r'cell_leakage_power\s*:\s*"?([0-9.eE+-]+)', body)
        if lk: leak = float(lk.group(1))
        else:
            vals = [float(v) for v in re.findall(r'leakage_power\s*\(\s*\)\s*\{[^{}]*?value\s*:\s*"?([0-9.eE+-]+)', body)]
            leak = sum(vals) / len(vals) if vals else 0.0
        caps, delays = [], []
        for pn, pb in _blocks(body, "pin"):
            dm = re.search(r'direction\s*:\s*"?(\w+)', pb)
            if not dm: continue
            if dm.group(1) == "input":
                c = re.search(r'\bcapacitance\s*:\s*"?([0-9.eE+-]+)', pb); caps.append(float(c.group(1)) if c else 0.0)
        for pn, pb in _blocks(body, "pin"):
            for _, tb in _blocks(pb, "timing"):
                if re.search(r'timing_type\s*:\s*"?(setup|hold|recovery|removal|min_pulse)', tb): continue
                r, f = _table(tb, "cell_rise"), _table(tb, "cell_fall")
                if r and f and caps:
                    cl = 4 * sum(caps) / len(caps); delays.append(max(_interp(r, slew, cl), _interp(f, slew, cl)))
        cells[name] = dict(leak=leak * lf, delay=max(delays) if delays else None)
    return cells


def cell_class(name: str) -> str:
    n = name.lower().split("__")[-1]
    n = re.sub(r"^(sg13g2_|sky130_fd_sc_\w+?_)", "", n)
    for pat, c in [(r"^(dfr|dff|sdf|dlh|dll|df|lat|dl)", "flop"), (r"^(inv|clkinv)", "inv"), (r"^(buf|clkbuf|dlygate)", "buf"), (r"^nand", "nand"),
                   (r"^nor", "nor"), (r"^xnor", "xnor"), (r"^xor", "xor"), (r"^mux", "mux"), (r"^a\d*oi", "aoi"), (r"^o\d*ai", "oai"), (r"^and", "and"),
                   (r"^or", "or"), (r"^(a\d+o|o\d+a)", "ao")]:
        if re.match(pat, n): return c
    return "other"


def corner_ratios(typ_lib: str, corner_lib: str, mix: dict | None = None) -> dict:
    """Scale factors from a characterized corner to another corner, from the two Liberty files alone: per-cell
    leakage and delay ratios, averaged within each cell function and weighted by the MBIST cell mix."""
    T, C = parse(typ_lib), parse(corner_lib)
    if mix is None:
        mix = _json.load(open(_os.path.join(_os.path.dirname(__file__), "data", "cellmix.json")))["mix"]
    lr, dr = {}, {}
    for n, a in T.items():
        b = C.get(n)
        if not b: continue
        k = cell_class(n)
        if a["leak"] > 0 and b["leak"] > 0: lr.setdefault(k, []).append((a["leak"], b["leak"]))
        if a["delay"] and b["delay"]: dr.setdefault(k, []).append(_math.log(b["delay"] / a["delay"]))
    w = {k: v for k, v in mix.items() if k in lr and k in dr}
    s = sum(w.values())
    leak = sum(w[k] * (sum(y for _, y in lr[k]) / sum(x for x, _ in lr[k])) for k in w) / s
    delay = _math.exp(sum(w[k] * (sum(dr[k]) / len(dr[k])) for k in w) / s)
    return {"delay": delay, "leakage": leak, "cycles": 1.0, "area": 1.0}

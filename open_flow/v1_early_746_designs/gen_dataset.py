"""
gen_dataset.py -- builds the open-flow dataset (yosys + Nangate45 area, simulated-schedule cycles).

  sweep designs : N_BASES random base designs, each swept one parameter at a time over the grids
                  below (mimics the industrial parameter sweeps -> near-duplicate neighbours).
  random designs: independent uniform samples of the same grid (never neighbours of a base).

Resumable: rows are appended to openflow_designs.csv; existing ids are skipped.
"""
import csv, os, random, sys, time, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synthesize import synth_area

OUT = "openflow_designs.csv"
N_BASES, N_RANDOM = 40, 160
GRID = dict(n_sram=[0, 1, 2, 4, 8, 16, 32], n_rf=[0, 1, 2, 4, 8, 16, 32], n_excl=[0, 1, 2, 4, 8],
            G=[1, 2, 3, 4], D=[64, 128, 256, 512], W=[8, 16, 32, 64], wp=[1, 2], rp=[1, 2])
KEYS = list(GRID)
C = json.load(open("cycle_consts.json"))

def valid(c):
    return (c["n_sram"] + c["n_rf"] >= 1) and c["G"] <= c["n_sram"] + c["n_rf"]

def cycles(c):
    inc = c["n_sram"] + c["n_rf"]
    return math.ceil(inc / c["G"]) * (c["D"] * (5 * c["wp"] + 5) + C["c_mem"]) + C["c_end"]

def build():
    rnd = random.Random(2026)
    designs, seen = [], set()
    def add(c, kind, base):
        t = tuple(c[k] for k in KEYS)
        if not valid(c) or (kind == "sweep" and t in seen):
            return
        seen.add(t)
        designs.append(dict(c, kind=kind, base_id=base))
    for b in range(N_BASES):
        while True:
            base = dict(n_sram=rnd.randint(0, 16), n_rf=rnd.randint(0, 16), n_excl=rnd.choice(GRID["n_excl"]),
                        G=rnd.choice(GRID["G"]), D=rnd.choice(GRID["D"]), W=rnd.choice(GRID["W"]),
                        wp=rnd.choice(GRID["wp"]), rp=rnd.choice(GRID["rp"]))
            if valid(base): break
        add(base, "sweep", b)
        for k in KEYS:
            for v in GRID[k]:
                if v != base[k]:
                    add(dict(base, **{k: v}), "sweep", b)
    for r in range(N_RANDOM):
        while True:
            c = {k: rnd.choice(GRID[k]) for k in KEYS}
            if valid(c): break
        add(c, "random", 1000 + r)
    for i, d in enumerate(designs):
        d["id"] = i
    return designs

if __name__ == "__main__":
    designs = build()
    # random set first (independent test material), then sweeps base by base
    designs.sort(key=lambda d: (d["kind"] != "random", d["base_id"], d["id"]))
    done = set()
    if os.path.exists(OUT):
        done = {int(r["id"]) for r in csv.DictReader(open(OUT))}
    print(f"{len(designs)} designs total, {len(done)} already done", flush=True)
    new = not os.path.exists(OUT)
    f = open(OUT, "a", newline="")
    w = csv.DictWriter(f, fieldnames=["id", "kind", "base_id"] + KEYS + ["area_um2", "cycles", "synth_s"])
    if new: w.writeheader()
    t0 = time.time()
    BUDGET = float(os.environ.get("GEN_BUDGET", "1e9"))
    for n, d in enumerate(designs):
        if d["id"] in done: continue
        if d["kind"] == "sweep" and d["base_id"] >= int(os.environ.get("MAX_BASE", "999")): continue
        if time.time() - t0 > BUDGET:
            print("budget reached; rerun to continue", flush=True); break
        t = time.time()
        cfg = tuple(d[k] for k in KEYS)
        try:
            area, _ = synth_area(cfg)
        except Exception as e:
            print("FAILED", d["id"], cfg, str(e)[:200], flush=True); continue
        w.writerow(dict(id=d["id"], kind=d["kind"], base_id=d["base_id"], **{k: d[k] for k in KEYS},
                        area_um2=round(area, 3), cycles=cycles(d), synth_s=round(time.time() - t, 2)))
        f.flush()
        if n % 25 == 0:
            print(f"{n}/{len(designs)}  elapsed {time.time()-t0:.0f}s", flush=True)
    print("DONE", flush=True)

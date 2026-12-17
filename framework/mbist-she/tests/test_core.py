import csv
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from mbist_she import Design, Memory, SHE, algorithms, candidates, d_optimal, plan, pretrained
from mbist_she import drivers as DR

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "src", "mbist_she", "data", "open_nangate45.csv")
EX = os.path.join(HERE, "..", "examples")


@pytest.fixture(scope="module")
def model():
    return pretrained()


def rows(set_name=None):
    r = list(csv.DictReader(open(DATA)))
    return [x for x in r if set_name is None or x["set"] == set_name]


def test_algorithm_counts():
    assert (algorithms.get("March C-").writes, algorithms.get("March C-").reads) == (5, 5)
    assert algorithms.get("march c-").complexity == 10
    assert algorithms.get(6).name == "Hammer-8" and algorithms.get(6).complexity == 21
    assert algorithms.get("{b(w0); u(r0,w1); d(r1,w0)}").ops_per_word(2) == 3 * 2 + 2
    with pytest.raises(ValueError):
        algorithms.parse("{b(x0)}")


def test_design_validation():
    with pytest.raises(ValueError):
        Memory("DRAM", 64, 8)
    d = Design.from_dict(json.load(open(os.path.join(EX, "cluster.json"))))
    assert d.n_ram == 12 and len(d.roms()) == 1 and d.groups == 2


def test_drivers_nonnegative_and_additive():
    d = Design([Memory("SRAM", 256, 16, 4)], controllers=2, spare_rows=1)
    f = DR.area_drivers(d)
    assert all(v >= 0 for v in f.values())
    d2 = Design([Memory("SRAM", 256, 16, 5)], controllers=2, spare_rows=1)
    g = DR.area_drivers(d2)
    assert g["flags"] - f["flags"] == 1 and g["cmp"] > f["cmp"]


def test_pretrained_accuracy_independent(model):
    r = rows("core"); te = [x for x in r if x["set"] == "core" and x["group"].startswith("core:") and int(x["G"]) >= 0]
    D = [Design.from_flat(x) for x in te]; y = np.array([float(x["area_ge"]) for x in te])
    p = np.array([e.area for e in model.predict(D)])
    assert np.mean(np.abs(p / y - 1) <= 0.10) > 0.98


def test_cycles_exact(model):
    r = rows("plan")[:60]; D = [Design.from_flat(x) for x in r]
    p = np.array([e.cycles for e in model.predict(D)]); y = np.array([float(x["cycles"]) for x in r])
    assert np.allclose(p, y, rtol=1e-6)


def test_conformal_coverage_out_of_fold():
    r = rows("core"); D = [Design.from_flat(x) for x in r]; y = np.array([float(x["area_ge"]) for x in r]); g = [x["group"] for x in r]
    idx = np.arange(len(r)); test = idx % 4 == 0; tr = ~test
    m = SHE().fit([D[i] for i in idx[tr]], {"area": y[tr]}, groups=[g[i] for i in idx[tr]])
    E = m.predict([D[i] for i in idx[test]])
    cover = np.mean([e.area_lo <= v <= e.area_hi for e, v in zip(E, y[test])])
    assert cover >= 0.80


def test_breakdown_sums_to_estimate(model):
    d = Design.from_dict(json.load(open(os.path.join(EX, "cluster.json"))))
    e = model.predict(d)
    assert math.isclose(sum(e.breakdown.values()), e.area, rel_tol=0.01)
    assert {"controllers", "collars", "fuse + BISR", "ROM test"} <= set(e.breakdown)


def test_out_of_domain_flag(model):
    big = Design([Memory("SRAM", 512, 32, 400)], controllers=8)
    assert model.predict(big).in_domain is False


def test_plan_never_exceeds_budget_when_certified(model):
    org = Design.from_dict(json.load(open(os.path.join(EX, "organization.json"))))
    C = candidates(org); E = model.predict(C); budget = float(np.median([e.cycles for e in E]))
    r = plan(model, org, objective="area", max_cycles=budget, min_coverage=65)
    assert r.point_choice is not None
    names = {row["name"]: row for row in r.table}
    for n in ([r.certified_choice] if r.certified_choice else r.to_synthesize):
        assert names[n]["cycles_lo"] <= budget
    assert len(r.to_synthesize) <= len(C)


def test_d_optimal_distinct(model):
    D = [Design.from_flat(x) for x in rows("core")[:120]]
    idx = d_optimal(D, 12)
    assert len(set(idx)) == 12


def test_json_roundtrip(tmp_path):
    r = rows("core")[:150]; D = [Design.from_flat(x) for x in r]; y = np.array([float(x["area_ge"]) for x in r])
    m = SHE().fit(D, {"area": y}, groups=[x["group"] for x in r]); f = tmp_path / "m.json"; m.to_json(str(f))
    m2 = SHE.from_json(str(f))
    assert np.allclose([e.area for e in m.predict(D[:10])], [e.area for e in m2.predict(D[:10])])


def test_calibrate_scale():
    r = rows("core")[:200]; D = [Design.from_flat(x) for x in r]; y = np.array([float(x["area_ge"]) for x in r])
    m = SHE().fit(D, {"area": y}, groups=[x["group"] for x in r])
    m.calibrate_scale(D[:4], {"area": 2.5 * y[:4]})
    p = np.array([e.area for e in m.predict(D[4:40])])
    assert np.median(p / (2.5 * y[4:40])) == pytest.approx(1.0, rel=0.05)


def test_cli_estimate_and_plan():
    env = dict(os.environ, PYTHONPATH=os.path.join(HERE, "..", "src"))
    out = subprocess.run([sys.executable, "-m", "mbist_she.cli", "estimate", os.path.join(EX, "cluster.json"), "--json"], capture_output=True, text=True, env=env, check=True)
    est = json.loads(out.stdout)[0]
    assert est["area"] > 0 and est["cycles"] > 0 and "breakdown" in est
    out = subprocess.run([sys.executable, "-m", "mbist_she.cli", "plan", os.path.join(EX, "organization.json"), "--max-cycles", "40000", "--min-coverage", "80"],
                         capture_output=True, text=True, env=env, check=True)
    assert "certified_choice" in json.loads(out.stdout)


def test_corner_scaling_from_liberty(tmp_path, model):
    # two tiny synthetic corner libraries: the slow one is 1.5x slower and leaks 4x more
    def lib(scale_d, scale_l):
        cells = []
        for name in ("x_nand2_1", "x_inv_1", "x_dff_1"):
            cells.append(f"""cell ({name}) {{ area : 1.0 ; cell_leakage_power : {1.0 * scale_l} ;
  pin (A) {{ direction : input ; capacitance : 0.002 ; }}
  pin (Y) {{ direction : output ; timing () {{ related_pin : "A" ;
    cell_rise (t) {{ index_1 ("0.01, 0.1") ; index_2 ("0.001, 0.01") ; values ("{0.02*scale_d}, {0.04*scale_d}", "{0.03*scale_d}, {0.05*scale_d}") ; }}
    cell_fall (t) {{ index_1 ("0.01, 0.1") ; index_2 ("0.001, 0.01") ; values ("{0.02*scale_d}, {0.04*scale_d}", "{0.03*scale_d}, {0.05*scale_d}") ; }} }} }} }}""")
        return 'library (t) { time_unit : "1ns" ; leakage_power_unit : "1nW" ; capacitive_load_unit (1,pf) ;\n' + "\n".join(cells) + "\n}\n"
    (tmp_path / "typ.lib").write_text(lib(1.0, 1.0)); (tmp_path / "slow.lib").write_text(lib(1.5, 4.0))
    from mbist_she.liberty import corner_ratios
    r = corner_ratios(str(tmp_path / "typ.lib"), str(tmp_path / "slow.lib"))
    assert r["delay"] == pytest.approx(1.5, rel=1e-6) and r["leakage"] == pytest.approx(4.0, rel=1e-6)
    d = Design([Memory("SRAM", 256, 16, 4)], controllers=2)
    before = model.predict(d)
    import copy
    m2 = copy.deepcopy(model).scale({"delay": 1.5, "leakage": 4.0})
    after = m2.predict(d)
    assert after.leakage == pytest.approx(4.0 * before.leakage, rel=1e-6)
    assert after.area == pytest.approx(before.area, rel=1e-9) and after.cycles == pytest.approx(before.cycles, rel=1e-9)

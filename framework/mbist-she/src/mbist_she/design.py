"""Design description: the memory organization and the MBIST architecture choices.

JSON/YAML form::

    {"name": "cluster0",
     "memories": [{"kind": "SRAM", "depth": 512, "width": 32, "count": 8, "write_ports": 1, "read_ports": 1},
                  {"kind": "RF",   "depth": 64,  "width": 16, "count": 4},
                  {"kind": "ROM",  "depth": 1024, "width": 32}],
     "excluded": 2, "controllers": 2, "algorithm": "March C-",
     "repair": {"spare_rows": 1, "spare_cols": 1, "fuse": true}}

``kind`` is SRAM, RF (register file, tested with write masks) or ROM (signature test). ``algorithm`` is a built-in
name or March notation (see ``mbist_she.algorithms``). Memories may have different geometries and port counts."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict

from . import algorithms


@dataclass
class Memory:
    kind: str
    depth: int
    width: int
    count: int = 1
    write_ports: int = 1
    read_ports: int = 1
    access_energy_pj: float | None = None   # optional, per access, for the test-power estimate

    def __post_init__(self):
        k = self.kind.upper()
        if k not in ("SRAM", "RF", "ROM"):
            raise ValueError(f"memory kind must be SRAM, RF or ROM, not {self.kind!r}")
        self.kind = k
        for a in ("depth", "width", "count", "write_ports", "read_ports"):
            if int(getattr(self, a)) < (0 if a == "count" else 1):
                raise ValueError(f"{a} must be positive")
            setattr(self, a, int(getattr(self, a)))


@dataclass
class Design:
    memories: list
    controllers: int = 1
    algorithm: object = "March C-"
    spare_rows: int = 0
    spare_cols: int = 0
    fuse: bool = False
    excluded: int = 0
    name: str = ""
    extra: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ views used by the models
    def rams(self):
        """Expanded list of (type 'S'|'R', depth, width, write_ports, read_ports), one entry per instance."""
        out = []
        for m in self.memories:
            if m.kind != "ROM":
                out += [("S" if m.kind == "SRAM" else "R", m.depth, m.width, m.write_ports, m.read_ports)] * m.count
        return out

    def roms(self):
        return [(m.depth, m.width) for m in self.memories if m.kind == "ROM" for _ in range(m.count)]

    @property
    def n_ram(self) -> int:
        return len(self.rams())

    @property
    def groups(self) -> int:
        """Number of RAM controllers actually instantiated (at least 1, at most one per RAM)."""
        return 0 if self.n_ram == 0 else max(1, min(int(self.controllers), self.n_ram))

    @property
    def algo(self) -> algorithms.Algorithm:
        return algorithms.get(self.algorithm)

    @property
    def repair_on(self) -> bool:
        return bool(self.spare_rows or self.spare_cols)

    # ------------------------------------------------------------------ I/O
    @classmethod
    def from_dict(cls, d: dict) -> "Design":
        rep = d.get("repair", {}) or {}
        mems = [m if isinstance(m, Memory) else Memory(**m) for m in d["memories"]]
        if not any(m.kind != "ROM" for m in mems) and not any(m.kind == "ROM" for m in mems):
            raise ValueError("a design needs at least one memory")
        return cls(memories=mems, controllers=int(d.get("controllers", 1)), algorithm=d.get("algorithm", "March C-"),
                   spare_rows=int(rep.get("spare_rows", d.get("spare_rows", 0))), spare_cols=int(rep.get("spare_cols", d.get("spare_cols", 0))),
                   fuse=bool(rep.get("fuse", d.get("fuse", False))), excluded=int(d.get("excluded", 0)), name=str(d.get("name", "")))

    @classmethod
    def from_flat(cls, r: dict) -> "Design":
        """Open-flow dataset row: n_sram, n_rf, n_rom, n_excl, G, D, W, wp, rp, algo, sr, sc, fz."""
        g = lambda k, dflt=0: int(float(r.get(k, dflt)))
        mems = []
        if g("n_sram"): mems.append(Memory("SRAM", g("D"), g("W"), g("n_sram"), g("wp", 1), g("rp", 1)))
        if g("n_rf"): mems.append(Memory("RF", g("D"), g("W"), g("n_rf"), g("wp", 1), g("rp", 1)))
        if g("n_rom"): mems.append(Memory("ROM", g("D"), g("W"), g("n_rom")))
        sr, sc = g("sr"), g("sc")
        return cls(mems, controllers=g("G", 1), algorithm=g("algo", 1), spare_rows=sr, spare_cols=sc, fuse=bool(g("fz")) and bool(sr or sc),
                   excluded=g("n_excl"), name=str(r.get("name", r.get("id", ""))), extra=dict(wp=g("wp", 1), rp=g("rp", 1)))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["repair"] = {"spare_rows": d.pop("spare_rows"), "spare_cols": d.pop("spare_cols"), "fuse": d.pop("fuse")}
        d["algorithm"] = self.algorithm if isinstance(self.algorithm, str) else algorithms.INDEX[int(self.algorithm)]
        d.pop("extra")
        for m in d["memories"]:
            if m.get("access_energy_pj") is None: m.pop("access_energy_pj", None)
        return d


def load(path: str):
    """Load one design or a list of designs from .json, .yaml/.yml, or .csv (open-flow columns)."""
    if path.endswith(".csv"):
        import csv
        return [Design.from_flat(r) for r in csv.DictReader(open(path))]
    if path.endswith((".yaml", ".yml")):
        import yaml  # optional dependency
        obj = yaml.safe_load(open(path))
    else:
        obj = json.load(open(path))
    if isinstance(obj, dict) and "designs" in obj:
        obj = obj["designs"]
    return [Design.from_dict(x) for x in obj] if isinstance(obj, list) else Design.from_dict(obj)

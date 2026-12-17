"""March and hammer test algorithms.

An algorithm is a list of March elements; each element has an address order (up, down, either) and a sequence of
read/write operations. Only the operation counts matter for MBIST cost: writes are repeated once per write port,
reads are issued once. Algorithms can be given by name (built-in table) or in March notation, for example
``"{b(w0); u(r0,w1); u(r1,w0); d(r0,w1); d(r1,w0); b(r0)}"`` (``u``/``d``/``b`` or the arrows for the order)."""
from __future__ import annotations

import re
from dataclasses import dataclass

BUILTIN = {
    "MATS+": "{b(w0); u(r0,w1); d(r1,w0)}",
    "March C-": "{b(w0); u(r0,w1); u(r1,w0); d(r0,w1); d(r1,w0); b(r0)}",
    "March C+": "{b(w0); u(r0,w1,r1); u(r1,w0,r0); d(r0,w1,r1); d(r1,w0,r0); b(r0)}",
    "March B": "{b(w0); u(r0,w1,r1,w0,r0,w1); u(r1,w0,w1); d(r1,w0,w1,w0); d(r0,w1,w0)}",
    "March SS": "{b(w0); u(r0,r0,w0,r0,w1); u(r1,r1,w1,r1,w0); d(r0,r0,w0,r0,w1); d(r1,r1,w1,r1,w0); b(r0)}",
    "March RAW": "{b(w0); u(r0,w0,r0,r0,w1,r1); u(r1,w1,r1,r1,w0,r0); d(r0,w0,r0,r0,w1,r1); d(r1,w1,r1,r1,w0,r0); b(r0)}",
    "Hammer-8": "{b(w0); u(r0,w1,w1,w1,w1,w1,w1,w1,w1,r1); d(r1,w0,w0,w0,w0,w0,w0,w0,w0,r0)}",
}
# index order used by the open-flow generator and datasets (column ``algo``)
INDEX = ["MATS+", "March C-", "March C+", "March B", "March SS", "March RAW", "Hammer-8"]
_ARROWS = {"⇑": "u", "⇓": "d", "⇕": "b", "↑": "u", "↓": "d", "↕": "b"}


@dataclass(frozen=True)
class Algorithm:
    name: str
    elements: tuple  # ((order, (ops...)), ...)

    @property
    def writes(self) -> int:
        return sum(op.startswith("w") for _, ops in self.elements for op in ops)

    @property
    def reads(self) -> int:
        return sum(op.startswith("r") for _, ops in self.elements for op in ops)

    @property
    def complexity(self) -> int:
        """Operations per address for a single-port memory (the 'N' factor, e.g. 10 for March C-)."""
        return self.writes + self.reads

    def ops_per_word(self, write_ports: int = 1) -> int:
        """Clock cycles per address: each write is repeated for every write port."""
        return self.writes * write_ports + self.reads


def parse(text: str, name: str | None = None) -> Algorithm:
    """Parse March notation; raise ValueError on malformed input."""
    t = text.strip()
    for a, b in _ARROWS.items():
        t = t.replace(a, b)
    t = t.strip("{}").replace(" ", "")
    if not t:
        raise ValueError("empty algorithm")
    elems = []
    for part in [p for p in re.split(r";", t) if p]:
        m = re.fullmatch(r"([udb]?)\(([rw][01](?:,[rw][01])*)\)", part, flags=re.I)
        if not m:
            raise ValueError(f"cannot parse March element '{part}'")
        elems.append((m.group(1).lower() or "b", tuple(o.lower() for o in m.group(2).split(","))))
    return Algorithm(name or text, tuple(elems))


def get(algo) -> Algorithm:
    """Accept an Algorithm, a built-in name (case-insensitive), an open-flow index, or March notation."""
    if isinstance(algo, Algorithm):
        return algo
    if isinstance(algo, int) or (isinstance(algo, str) and algo.isdigit()):
        return parse(BUILTIN[INDEX[int(algo)]], INDEX[int(algo)])
    for k, v in BUILTIN.items():
        if k.lower() == str(algo).strip().lower():
            return parse(v, k)
    return parse(str(algo))

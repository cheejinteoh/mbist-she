"""mbist-she: synthesis-free estimation of MBIST area, test cycles, leakage and timing with calibrated
uncertainty, an applicability-domain check, a per-block bill of materials, and certified architecture planning."""
from .design import Design, Memory, load
from .model import SHE, Estimate, pretrained
from .plan import plan, candidates, coverage
from .doe import d_optimal
from . import algorithms

__version__ = "1.1.0"
__all__ = ["Design", "Memory", "load", "SHE", "Estimate", "pretrained", "plan", "candidates", "coverage", "d_optimal", "algorithms"]

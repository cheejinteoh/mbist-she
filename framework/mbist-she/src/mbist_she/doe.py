"""Choose which designs to synthesize when characterizing a new flow: greedy D-optimal selection on the structural
driver matrix (maximizes det(X'X)), so the non-negative structural model is identified with few labels."""
from __future__ import annotations

import numpy as np

from . import drivers as DR


def d_optimal(designs, k: int, ridge: float = 1e-6):
    X = DR.matrix(list(designs), "area"); X = X / np.maximum(X.max(0), 1e-12)
    chosen, M = [], ridge * np.eye(X.shape[1])
    for _ in range(min(k, len(X))):
        Minv = np.linalg.inv(M)
        gain = np.einsum("ij,jk,ik->i", X, Minv, X); gain[chosen] = -np.inf
        i = int(np.argmax(gain)); chosen.append(i); M = M + np.outer(X[i], X[i])
    return chosen

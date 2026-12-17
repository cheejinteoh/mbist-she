"""Extrapolation fits used by the test-cycle figure (train on N <= 4096, predict N > 4096)."""
import numpy as np
from models_tt import ClosedForm, StackedTT, BaseTT, Y
def fit_extrapolation(df, xgb_params, gbr_params, cut=4096):
    a, b = df[df.Row_x_Col <= cut].reset_index(drop=True), df[df.Row_x_Col > cut].reset_index(drop=True)
    out = {}
    for nm, m in [("ClosedForm", ClosedForm()), ("GBR", BaseTT("GBR", True, gbr_params)),
                  ("Proposed", StackedTT(fe=True, xgb_params=xgb_params))]:
        p = m.fit(a).predict(b)
        out[nm] = {"N": b.Row_x_Col.values, "ratio": p / b[Y].values}
    return out

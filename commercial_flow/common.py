"""Shared data loading, feature construction, metrics and model factories
for the TODAES revision experiments. One protocol for every model:
  * preprocessing (scaling, polynomial expansion) is fit on the training partition only;
  * accuracy is the share of predictions within +/-10% of the measured value (<= 0.10), for all models;
  * stacked ensembles train the meta-learner on K-fold out-of-fold base predictions.
"""
import os, random, warnings
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
SEED = 42
DATA_DIR = os.path.join(os.environ.get("MBIST_DATA_DIR", "data"), "")  # folder holding the two CSV datasets (not released; see DATA_SCHEMA.md)
def _data(name):
    return DATA_DIR + name

def set_seeds(s=SEED):
    random.seed(s); np.random.seed(s); os.environ["PYTHONHASHSEED"] = str(s)

# ---------------------------------------------------------------- data
RAW_AREA = ["No. of SRAM", "No. of RF", "Total Memories", "Excluded Memories",
            "No. of Clock Domains", "Size of Address", "Data Width"]
ENG_AREA = ["No. of SRAM", "No. of RF", "Total Memories", "No. of Clock Domains",
            "Size of Address", "Data Width", "Frac_Included", "Inc_per_Domain",
            "SRAM_or_RF", "Total_Bits", "Excl_Frac", "Bits_per_Memory"]
RAW_TT = ["Row", "Column", "No. of Write Port", "No. of Read Port"]
ENG_TT = RAW_TT + ["Row_x_Col", "Port_Ratio"]

def load_area(min_area=10.0):
    df = pd.read_csv(_data("mbist_area_dataset.csv"))
    n_all = len(df)
    df = df[df["MBIST Area"] >= min_area].copy().reset_index(drop=True)
    df["Included"] = df["No. of SRAM"] + df["No. of RF"]
    df["Frac_Included"] = df["Included"] / df["Total Memories"].replace(0, 1)
    df["Inc_per_Domain"] = df["Included"] / df["No. of Clock Domains"].replace(0, 1)
    df["SRAM_or_RF"] = np.where(df["No. of SRAM"] > 0, 1, 0)
    df["Total_Bits"] = df["Size of Address"] * df["Data Width"]
    df["Excl_Frac"] = df["Excluded Memories"] / df["Total Memories"].replace(0, 1)
    df["Bits_per_Memory"] = df["Total_Bits"] / df["Total Memories"].replace(0, 1)
    df["Type"] = np.where(df["No. of SRAM"] > 0, "SRAM", "RF")
    df["Family"] = df["Type"] + "-" + df["Size of Address"].astype(str) + "x" + df["Data Width"].astype(str)
    df["Config"] = df[RAW_AREA].astype(str).agg("|".join, axis=1)
    df.attrs["n_all"] = n_all
    return df

def load_tt():
    df = pd.read_csv(_data("mbist_testtime_dataset.csv"))
    df["Row_x_Col"] = df["Row"] * df["Column"]
    df["Port_Ratio"] = df["No. of Write Port"] / (df["No. of Read Port"] + 1)
    df["MultiPort"] = ((df["No. of Write Port"] + df["No. of Read Port"]) > 2).astype(int)
    df["Config"] = df[RAW_TT].astype(str).agg("|".join, axis=1)
    return df

# ---------------------------------------------------------------- metrics
def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    rel = np.abs(p - y) / y
    return {"R2": float(r2_score(y, p)), "MAPE": float(100 * rel.mean()),
            "Acc10": float(100 * (rel <= 0.10).mean()), "n": int(len(y))}

def acc10(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(100 * (np.abs(p - y) / y <= 0.10).mean())

# ---------------------------------------------------------------- transforms
class Prep:
    """Scaler (+ optional degree-2 polynomial expansion) fit on training rows only."""
    def __init__(self, poly=False):
        self.poly = poly
    def fit(self, X):
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        if self.poly:
            self.pf = PolynomialFeatures(degree=2, include_bias=False).fit(Z)
        return self
    def transform(self, X):
        Z = self.sc.transform(X)
        return self.pf.transform(Z) if self.poly else Z

def oof_kfold(n, k=5, seed=SEED):
    return list(KFold(n_splits=k, shuffle=True, random_state=seed).split(np.arange(n)))

import pandas as pd
import numpy as np
import joblib
import os
from scipy.stats import ks_2samp

ART_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
SCHEMA_PATH = os.path.join(ART_DIR, "schema.joblib")

def psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    quantiles = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    def to_bucket(x):
        return np.clip(np.digitize(x, quantiles[1:-1], right=False), 0, buckets - 1)
    e_counts = np.bincount(to_bucket(expected), minlength=buckets) / max(len(expected), 1)
    a_counts = np.bincount(to_bucket(actual), minlength=buckets) / max(len(actual), 1)
    a_counts = np.where(a_counts == 0, 1e-6, a_counts)
    e_counts = np.where(e_counts == 0, 1e-6, e_counts)
    return float(np.sum((e_counts - a_counts) * np.log(e_counts / a_counts)))

def monitor(train_csv: str, prod_csv: str, numeric_cols):
    train = pd.read_csv(train_csv)
    prod = pd.read_csv(prod_csv)
    report = {}
    for col in numeric_cols:
        if col not in train.columns or col not in prod.columns:
            continue
        psi_val = psi(train[col].to_numpy(), prod[col].to_numpy())
        ks = ks_2samp(train[col].dropna(), prod[col].dropna()).statistic
        report[col] = {"psi": psi_val, "ks_stat": float(ks)}
    return report

if __name__ == "__main__":
    schema = joblib.load(SCHEMA_PATH)
    num_cols = schema["feature_cols_num"]
    train_csv = os.path.join(os.path.dirname(__file__), "train_snapshot.csv")
    prod_csv = os.path.join(os.path.dirname(__file__), "prod_snapshot.csv")
    if not os.path.exists(train_csv) or not os.path.exists(prod_csv):
        print("Provide train_snapshot.csv and prod_snapshot.csv in repo root.")
    else:
        print(monitor(train_csv, prod_csv, num_cols))

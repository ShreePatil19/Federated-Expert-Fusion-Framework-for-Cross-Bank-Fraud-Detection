"""
A2 - Centralised pooled baseline.

What this answers: "What's the upper bound? If we ignore privacy and pool all
4 banks' raw data into ONE training set, how much better does a centrally
trained xgb / lgbm / catboost get?"

This gives you the missing ceiling. Three possible outcomes:
  - Centralised >> Local-ML  -> there IS extractable cross-bank signal,
                                 but FedAvg/FedProx/FedNova failed to extract it
  - Centralised ~= Local-ML  -> no extractable cross-bank signal exists;
                                 local IS optimal (privacy-preserving for free)
  - Centralised << Local-ML  -> bank-specific patterns interfere when pooled
                                 (would be a surprising, interesting result)

USAGE
=====
  py -3 a2_centralised_baseline.py --dataset ULB
  py -3 a2_centralised_baseline.py --dataset SAML --max-rows 500000
  py -3 a2_centralised_baseline.py --dataset IBM  --max-rows 500000

Append `--all` to run all three.

The script reuses the SAME temporal 70/15/15 split logic as your notebook
(sort by time column, take the first 70% as train, next 15% as val, last 15% as
test). It does NOT do per-bank Dirichlet partitioning - that's the whole point
of the centralised regime.

CONFIGURE the dataset paths in DATASET_CONFIG below before running.
"""

from __future__ import annotations

import os
import sys
import time
import json
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score,
    matthews_corrcoef, fbeta_score, confusion_matrix,
)

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(HERE, "a2_centralised_results.csv")

# -------------------------------------------------------------------
# CONFIGURE: point each dataset to its raw CSV/parquet file.
# These defaults try to find the same files your notebook used. Edit if needed.
# -------------------------------------------------------------------
DATASET_CONFIG = {
    "ULB": {
        # https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
        "candidates": [
            r"D:\Masters\Sem 1\Neural Network and Fuzzy Logic\PROJECT\creditcard.csv",
            r"D:\Masters\datasets\creditcard.csv",
            r"C:\Users\Admin\datasets\creditcard.csv",
        ],
        "time_col": "Time",
        "label_col": "Class",
        "drop_cols": [],
    },
    "SAML": {
        # SAML-D synthetic AML (Oztas 2023)
        "candidates": [
            r"D:\Masters\Sem 1\Neural Network and Fuzzy Logic\PROJECT\SAML-D.csv",
            r"D:\Masters\datasets\SAML-D.csv",
        ],
        "time_col": "Timestamp",     # adjust to your file
        "label_col": "Is_laundering", # adjust to your file
        "drop_cols": ["Typology"],   # keep label clean; typology only used downstream
    },
    "IBM": {
        # IBM AML HI-Small  (Weber et al. 2023)
        "candidates": [
            r"D:\Masters\Sem 1\Neural Network and Fuzzy Logic\PROJECT\HI-Small_Trans.csv",
            r"D:\Masters\datasets\HI-Small_Trans.csv",
        ],
        "time_col": "Timestamp",
        "label_col": "Is Laundering",
        "drop_cols": [],
    },
}

MODELS = ["xgb", "lgbm", "catboost"]


# -------------------------------------------------------------------
def find_dataset_path(name: str) -> str:
    cfg = DATASET_CONFIG[name]
    for p in cfg["candidates"]:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"Could not find {name} dataset. Edit DATASET_CONFIG['{name}']['candidates'] "
        f"in {os.path.basename(__file__)} to point at your local file."
    )


def basic_preprocess(df: pd.DataFrame, name: str, max_rows: int | None) -> tuple[pd.DataFrame, pd.Series]:
    cfg = DATASET_CONFIG[name]
    if cfg["time_col"] in df.columns:
        df = df.sort_values(cfg["time_col"]).reset_index(drop=True)
    if max_rows:
        df = df.head(max_rows).copy()
    label = df[cfg["label_col"]].astype(int)
    drop = [cfg["label_col"]] + [c for c in cfg["drop_cols"] if c in df.columns]
    X = df.drop(columns=drop)
    # Encode object columns (very lightweight - just hash to int)
    for c in X.select_dtypes(include=["object", "category"]).columns:
        X[c] = X[c].astype("category").cat.codes
    # Drop datetime columns (we already sorted)
    for c in X.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
        X = X.drop(columns=[c])
    X = X.fillna(0)
    return X, label


def temporal_split(X: pd.DataFrame, y: pd.Series):
    n = len(X)
    i_tr = int(0.70 * n)
    i_va = int(0.85 * n)
    return ((X.iloc[:i_tr], y.iloc[:i_tr]),
            (X.iloc[i_tr:i_va], y.iloc[i_tr:i_va]),
            (X.iloc[i_va:], y.iloc[i_va:]))


def tune_threshold_f2(y_true, y_score):
    best_t, best_f2 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        yp = (y_score >= t).astype(int)
        if yp.sum() == 0:
            continue
        f2 = fbeta_score(y_true, yp, beta=2, zero_division=0)
        if f2 > best_f2:
            best_f2, best_t = f2, t
    return float(best_t)


def metrics(y_true, y_score, threshold):
    yp = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, yp, labels=[0, 1]).ravel()
    return {
        "auprc": average_precision_score(y_true, y_score),
        "f1": f1_score(y_true, yp, zero_division=0),
        "f2": fbeta_score(y_true, yp, beta=2, zero_division=0),
        "precision": precision_score(y_true, yp, zero_division=0),
        "recall": recall_score(y_true, yp, zero_division=0),
        "mcc": matthews_corrcoef(y_true, yp) if len(set(yp)) > 1 else 0.0,
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "fpr": fp / (tn + fp) if (tn + fp) else 0.0,
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "n_test_fraud": int((y_true == 1).sum()),
        "threshold": threshold,
    }


def fit_predict(model_name, X_tr, y_tr, X_va, X_te):
    t0 = time.time()
    if model_name == "xgb":
        from xgboost import XGBClassifier
        spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
        m = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.08,
            scale_pos_weight=spw, tree_method="hist", n_jobs=-1,
            eval_metric="aucpr", verbosity=0,
        )
        m.fit(X_tr, y_tr)
        s_va = m.predict_proba(X_va)[:, 1]
        s_te = m.predict_proba(X_te)[:, 1]
    elif model_name == "lgbm":
        from lightgbm import LGBMClassifier
        m = LGBMClassifier(
            n_estimators=500, max_depth=-1, num_leaves=63, learning_rate=0.05,
            class_weight="balanced", n_jobs=-1, verbose=-1,
        )
        m.fit(X_tr, y_tr)
        s_va = m.predict_proba(X_va)[:, 1]
        s_te = m.predict_proba(X_te)[:, 1]
    elif model_name == "catboost":
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(
            iterations=500, depth=6, learning_rate=0.05,
            auto_class_weights="Balanced", verbose=False,
        )
        m.fit(X_tr, y_tr)
        s_va = m.predict_proba(X_va)[:, 1]
        s_te = m.predict_proba(X_te)[:, 1]
    else:
        raise ValueError(model_name)
    return s_va, s_te, time.time() - t0


def run_one_dataset(name: str, max_rows: int | None) -> list[dict]:
    path = find_dataset_path(name)
    print(f"\n[{name}] loading {path}")
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    print(f"  raw shape: {df.shape}")

    X, y = basic_preprocess(df, name, max_rows)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = temporal_split(X, y)
    print(f"  splits: train {X_tr.shape}, val {X_va.shape}, test {X_te.shape}")
    print(f"  fraud rates: train={y_tr.mean():.4f}  val={y_va.mean():.4f}  test={y_te.mean():.4f}")

    rows = []
    for model_name in MODELS:
        try:
            s_va, s_te, secs = fit_predict(model_name, X_tr, y_tr, X_va, X_te)
            t = tune_threshold_f2(y_va.values, s_va)
            m = metrics(y_te.values, s_te, t)
            m.update({
                "strategy": f"{model_name}_central",
                "model_type": "central_pooled",
                "dataset": name,
                "alpha": "centralised",
                "train_secs": round(secs, 1),
            })
            print(f"  {model_name:<10s}  AUPRC={m['auprc']:.4f}  "
                  f"F2={m['f2']:.3f}  recall={m['recall']:.3f}  "
                  f"FP={m['false_positives']:>5d}  ({secs:.1f}s)")
            rows.append(m)
        except ImportError as e:
            print(f"  {model_name}: skipped - {e}")
        except Exception as e:
            print(f"  {model_name}: FAILED - {e}")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(DATASET_CONFIG), default=None)
    p.add_argument("--all", action="store_true")
    p.add_argument("--max-rows", type=int, default=None,
                   help="cap rows for SAML/IBM if RAM is tight")
    args = p.parse_args()

    if not args.dataset and not args.all:
        p.error("specify --dataset NAME or --all")

    targets = list(DATASET_CONFIG) if args.all else [args.dataset]
    all_rows = []
    for ds in targets:
        try:
            all_rows.extend(run_one_dataset(ds, args.max_rows))
        except FileNotFoundError as e:
            print(f"\n[{ds}] {e}")
        except Exception as e:
            print(f"\n[{ds}] FAILED: {e}")

    if not all_rows:
        print("\nNo results. Edit DATASET_CONFIG paths and retry.")
        sys.exit(1)

    df_out = pd.DataFrame(all_rows)
    # Append-mode: if file exists, concatenate
    if os.path.exists(OUT_CSV):
        prev = pd.read_csv(OUT_CSV)
        df_out = pd.concat([prev, df_out], ignore_index=True)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {len(df_out)} rows -> {os.path.basename(OUT_CSV)}")

    # Quick comparison vs local-expert AUPRC
    combined = pd.read_csv(os.path.join(HERE, "all_benchmarks_combined.csv"))
    print("\n" + "=" * 70)
    print("CENTRALISED vs LOCAL-EXPERT AUPRC (best local across alphas)")
    print("=" * 70)
    for ds in df_out["dataset"].unique():
        local_best = (combined[(combined["dataset"] == ds) &
                               (combined["strategy"].isin(["xgb", "lgbm", "catboost"]))]
                      .groupby("strategy")["auprc"].max())
        central = (df_out[df_out["dataset"] == ds]
                   .set_index("strategy")["auprc"])
        print(f"\n  {ds}")
        for m in ["xgb", "lgbm", "catboost"]:
            lo = local_best.get(m, float("nan"))
            ce = central.get(f"{m}_central", float("nan"))
            if not np.isnan(lo) and not np.isnan(ce):
                lift = (ce - lo) / max(lo, 1e-9) * 100
                arrow = "UP " if ce > lo else "DOWN"
                print(f"    {m:<10s}  local={lo:.4f}  central={ce:.4f}  "
                      f"{arrow} {lift:+.1f}%")


if __name__ == "__main__":
    main()

"""
Train fraud-detection models on the FULL Kaggle Credit Card dataset using the
exact same split as the FL pipeline (and the benchmark report).

This is the companion to dashboard_full.py — it produces models whose metrics
match the comparison/results.csv numbers, and saves test transactions sampled
from the actual held-out fold (the rows the models never saw during training).

Pipeline (matches scripts/v2/notebook_base.py::load_data and benchmark.ipynb):
  1. Read full creditcard.csv (284,807 rows, 0.172% fraud)
  2. Drop only 'Class' (keeps Time + V1..V28 + Amount = 30 features)
  3. StandardScaler.fit_transform on the full feature matrix
  4. train_test_split(test_size=0.2, stratify=y, random_state=42)
  5. Train 6 ML experts on X_train (227,845 rows)
  6. Evaluate on X_test (56,962 rows, ~98 fraud) — same fold as the report

Outputs go to:
  models_full/{xgb,lgbm,catboost,xgb_aryan,xgb_luis,vote_mserra}.joblib
  models_full/full_metrics.json          (matches comparison/results.csv)
  models_full/sample_transactions.csv    (50 real test rows, model scores attached)
  models_full/feature_stats.json

Run once:  py train_inference_full.py
"""

import os, json, time, warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models_full")
os.makedirs(MODEL_DIR, exist_ok=True)

print("-" * 72)
print(" Full-Dataset Fraud Detection Training (matches the comparison report)")
print("-" * 72)

# ── 1. Dataset ───────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(BASE, "creditcard.csv")
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"creditcard.csv not found at {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
print(f"[1/5] Loaded {len(df):,} rows, {df['Class'].sum()} frauds "
      f"({df['Class'].mean()*100:.3f}%)")

# ── 2. Match the FL pipeline preprocessing exactly ───────────────────────────
# Drop ONLY Class (keep Time) → 30 features. StandardScaler.fit_transform on full data.
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

feat_cols = [c for c in df.columns if c != "Class"]
X = df[feat_cols].values.astype(np.float32)
y = df["Class"].values.astype(np.int64)

scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
print(f"[2/5] Split: train={len(X_train):,}  test={len(X_test):,}  "
      f"train-fraud={int(y_train.sum())}  test-fraud={int(y_test.sum())}")

scale_pw = float((y_train == 0).sum()) / float((y_train == 1).sum())

# ── 3. Train 3 standard ML experts on the FULL train fold ────────────────────
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
                             precision_score, recall_score, roc_curve)

models = {}
t0 = time.time()

print("[3/5] Standard ML experts (XGBoost / LightGBM / CatBoost)…")
import xgboost as xgb
m_xgb = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                          scale_pos_weight=scale_pw, tree_method="hist",
                          n_jobs=-1, eval_metric="aucpr",
                          random_state=42, verbosity=0)
m_xgb.fit(X_train, y_train)
models["xgb"] = m_xgb

import lightgbm as lgb
m_lgb = lgb.LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                           class_weight="balanced", n_jobs=-1, random_state=42,
                           verbosity=-1)
m_lgb.fit(X_train, y_train)
models["lgbm"] = m_lgb

import catboost as cb
m_cb = cb.CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1,
                             auto_class_weights="Balanced",
                             random_seed=42, verbose=False)
m_cb.fit(X_train, y_train)
models["catboost"] = m_cb

# ── 4. Train 3 tuned variants — exactly mirroring the comparison report ──────
print("[4/5] Tuned ML variants (CostSensitive / Bayesian / Voting)…")

# itsaryanchauhan-style — XGBoost + scale_pos_weight, seed 2018
m_aryan = xgb.XGBClassifier(scale_pos_weight=scale_pw, n_estimators=300, max_depth=6,
                            learning_rate=0.1, random_state=2018,
                            eval_metric="aucpr", n_jobs=-1, verbosity=0)
m_aryan.fit(X_train, y_train)
models["xgb_aryan"] = m_aryan

# Luissalazarsalinas-style — Bayesian-tuned XGBoost
m_luis = xgb.XGBClassifier(scale_pos_weight=scale_pw, n_estimators=500, max_depth=8,
                           learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                           gamma=0.1, min_child_weight=5, reg_alpha=0.1, reg_lambda=1.0,
                           random_state=42, eval_metric="aucpr", n_jobs=-1, verbosity=0)
m_luis.fit(X_train, y_train)
models["xgb_luis"] = m_luis

# mserra0-style — Voting (cost-sensitive LR + RF + XGB) with SMOTE on TRAIN only
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from imblearn.over_sampling import SMOTE
n_pos = int(y_train.sum())
sm = SMOTE(random_state=42, k_neighbors=min(5, n_pos-1))
X_tr_smote, y_tr_smote = sm.fit_resample(X_train, y_train)
lr_m = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42, n_jobs=-1)
rf_m = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
xgb_m = xgb.XGBClassifier(scale_pos_weight=scale_pw, n_estimators=200, max_depth=6,
                          learning_rate=0.1, random_state=42, eval_metric="aucpr",
                          n_jobs=-1, verbosity=0)
m_vote = VotingClassifier(estimators=[("lr", lr_m), ("rf", rf_m), ("xgb", xgb_m)],
                          voting="soft", n_jobs=1)
m_vote.fit(X_tr_smote, y_tr_smote)
models["vote_mserra"] = m_vote

print(f"      Trained 6 models in {time.time()-t0:.1f}s")

# ── 5. Evaluate, save, sample test transactions ──────────────────────────────
print()
print(f"{'Model':<25} {'PR-AUC':>8} {'ROC-AUC':>8} {'F1@0.5':>8} {'Recall':>8}")
print("-" * 65)

display_name = {
    "xgb":         "XGBoost",
    "lgbm":        "LightGBM",
    "catboost":    "CatBoost",
    "xgb_aryan":   "XGBoost-CostSensitive",
    "xgb_luis":    "XGBoost-Bayesian",
    "vote_mserra": "Voting",
}

metrics_rec = {}
test_probs = {}
for name, m in models.items():
    p = m.predict_proba(X_test)[:, 1]
    pred = (p >= 0.5).astype(int)
    pra = float(average_precision_score(y_test, p))
    auc = float(roc_auc_score(y_test, p))
    f1  = float(f1_score(y_test, pred, zero_division=0))
    prec = float(precision_score(y_test, pred, zero_division=0))
    rec  = float(recall_score(y_test, pred, zero_division=0))
    fpr, tpr, _ = roc_curve(y_test, p)
    idx = np.where(fpr <= 0.01)[0]
    r1fpr = float(tpr[idx[-1]]) if len(idx) else 0.0
    metrics_rec[name] = {
        "display": display_name[name],
        "pr_auc": pra, "roc_auc": auc, "f1": f1,
        "precision": prec, "recall": rec, "recall_1fpr": r1fpr,
    }
    test_probs[name] = p
    print(f"{display_name[name]:<25} {pra:>8.4f} {auc:>8.4f} {f1:>8.4f} {rec:>8.4f}")

print()
print("[5/5] Saving artifacts…")
for name, m in models.items():
    path = os.path.join(MODEL_DIR, f"{name}.joblib")
    joblib.dump(m, path, compress=3)
    print(f"      [OK] {os.path.relpath(path, BASE)}")

# Persist metrics
with open(os.path.join(MODEL_DIR, "full_metrics.json"), "w") as f:
    json.dump(metrics_rec, f, indent=2)
print(f"      [OK] {os.path.relpath(os.path.join(MODEL_DIR, 'full_metrics.json'), BASE)}")

# Sample 50 transactions from the ACTUAL test fold (mix fraud + normal,
# sorted by mean model score so the demo can highlight interesting cases).
fraud_idx  = np.where(y_test == 1)[0]
normal_idx = np.where(y_test == 0)[0]
# 25 frauds, 25 normals (mix easy + hard for each)
mean_score = np.mean([test_probs[k] for k in test_probs], axis=0)
# 15 fraud with highest mean score (easy catches), 10 with lowest (hard cases)
fraud_sorted = fraud_idx[np.argsort(mean_score[fraud_idx])[::-1]]
sel_fraud = np.concatenate([fraud_sorted[:15], fraud_sorted[-10:]])
# 25 random normals
rng = np.random.default_rng(42)
sel_normal = rng.choice(normal_idx, 25, replace=False)
sel = np.concatenate([sel_fraud, sel_normal])

sample_df = pd.DataFrame(X_test[sel], columns=feat_cols)
sample_df["true_class"] = y_test[sel]
# Original-scale Amount (un-z-scored) — recover from index
df_test = df.iloc[X_train.shape[0]:].reset_index(drop=True) if False else None  # not used; we keep z-scored
# Actually: recover original values via index — since train_test_split shuffled, we need to track raw X
# Store the z-scored Amount but also recover the original via stats
amount_mean = float(df["Amount"].mean())
amount_std  = float(df["Amount"].std())
sample_df["Amount_orig"] = sample_df["Amount"] * amount_std + amount_mean
for name in models:
    sample_df[f"{name}_score"] = test_probs[name][sel]
sample_path = os.path.join(MODEL_DIR, "sample_transactions.csv")
sample_df.to_csv(sample_path, index=False)
print(f"      [OK] {os.path.relpath(sample_path, BASE)} ({len(sample_df)} rows: 25 fraud + 25 legit)")

# Feature stats (means/stds on full data, before scaling)
stats = {
    "feature_cols": feat_cols,
    "means": df[feat_cols].mean().to_dict(),
    "stds":  df[feat_cols].std().to_dict(),
    "amount_p50": float(df["Amount"].median()),
    "amount_p95": float(df["Amount"].quantile(0.95)),
    "fraud_rate": float(df["Class"].mean()),
    "n_total":    int(len(df)),
    "n_fraud":    int(df["Class"].sum()),
    "n_train":    int(len(X_train)),
    "n_test":     int(len(X_test)),
    "n_test_fraud": int(y_test.sum()),
    "split_seed": 42,
}
with open(os.path.join(MODEL_DIR, "feature_stats.json"), "w") as f:
    json.dump(stats, f, indent=2, default=float)
print(f"      [OK] {os.path.relpath(os.path.join(MODEL_DIR, 'feature_stats.json'), BASE)}")

print()
print("-" * 72)
print(" [DONE] Full-dataset models ready. Launch with: py -m streamlit run dashboard_full.py")
print("-" * 72)

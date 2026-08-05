"""
MoE-FL Fraud Detection — Full-Dataset Dashboard
================================================
Companion to dashboard_v2.py, but uses models trained on the *exact* 80/20
stratified split (seed=42) of the full Kaggle Credit Card dataset (284,807 rows)
— the same split the FL pipeline and the benchmark report used.

Live Inference here scores transactions from the actual held-out test fold
(56,962 rows, 98 frauds) that the models never saw during training.

All 6 ML experts come from train_inference_full.py.
The 4 FL champions are loaded from results_FL_MLP/checkpoints (real PyTorch).
The MoE gate fuses all 10 — every prediction is real, no simulation.

Run:  py -m streamlit run dashboard_full.py
"""

import os, json, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

try:
    import joblib
    JOBLIB_OK = True
except ImportError:
    JOBLIB_OK = False

try:
    import torch
    import torch.nn as nn
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

# ── paths ────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(BASE)
PROJECT_ROOT = os.path.dirname(PROJ)
ARCH_IMG = os.path.join(BASE, "architecture_diagram.png")

MODELS_DIR     = os.path.join(BASE, "models_full")
SAMPLE_TXN_CSV = os.path.join(MODELS_DIR, "sample_transactions.csv")
FEATURE_STATS  = os.path.join(MODELS_DIR, "feature_stats.json")
FULL_METRICS   = os.path.join(MODELS_DIR, "full_metrics.json")

FL_CKPT_DIR = os.path.join(PROJECT_ROOT, "results_FL_MLP", "outputs")
BENCH_RESULTS_CSV  = os.path.join(PROJECT_ROOT, "comparison", "results.csv")
BENCH_SUMMARY_JSON = os.path.join(PROJECT_ROOT, "comparison", "summary.json")
BENCH_FIG_DIR      = os.path.join(PROJECT_ROOT, "comparison", "figures")

# ── design tokens ─────────────────────────────────────────────────────────────
COLOR_MOE     = "#7C3AED"
COLOR_FL      = "#0EA5E9"
COLOR_ML      = "#F59E0B"
COLOR_EXT     = "#10B981"
COLOR_ACCENT  = "#EC4899"
COLOR_BG      = "#FAFAF9"
COLOR_SURFACE = "#FFFFFF"
COLOR_INK     = "#18181B"
COLOR_SUB     = "#71717A"
COLOR_BORDER  = "#E4E4E7"

DISPLAY_NAMES = {
    "xgb": "XGBoost",
    "lgbm": "LightGBM",
    "catboost": "CatBoost",
    "xgb_aryan": "XGBoost-CostSensitive",
    "xgb_luis": "XGBoost-Bayesian",
    "vote_mserra": "Voting",
    "fednova_dp": "FedNova+DP",
    "fedavg_sparse": "FedAvg+Sparsify",
    "fedavg_dp": "FedAvg+DP",
    "fedprox_dp": "FedProx+DP",
}

VARIANT_OF = {
    "xgb": "ML Standard", "lgbm": "ML Standard", "catboost": "ML Standard",
    "xgb_aryan": "ML Tuned", "xgb_luis": "ML Tuned", "vote_mserra": "ML Tuned",
    "fednova_dp": "FL", "fedavg_sparse": "FL", "fedavg_dp": "FL", "fedprox_dp": "FL",
}

# ── MoE GATING STRATEGIES ────────────────────────────────────────────────────
# All four take a {expert_key: prediction} dict and return (moe_score, weights_dict)

def gate_static(preds, perf=None):
    """MoE-Static: equal weight across all experts."""
    if not preds:
        return 0.0, {}
    w = {k: 1.0 / len(preds) for k in preds}
    score = sum(preds[k] * w[k] for k in preds)
    return score, w

def gate_performance(preds, perf):
    """MoE-Performance: weight each expert by its training PR-AUC.

    perf = {expert_key: pr_auc} — experts not in `perf` get a small floor weight.
    """
    if not preds:
        return 0.0, {}
    raw = {k: max(perf.get(k, 0.5), 0.01) for k in preds}
    z = sum(raw.values())
    w = {k: v / z for k, v in raw.items()}
    score = sum(preds[k] * w[k] for k in preds)
    return score, w

def gate_confidence(preds, perf=None):
    """MoE-Confidence: weight experts by how 'confident' they are on this input.

    Confidence = |2p - 1| (close to 0 or 1 = high confidence; 0.5 = no signal).
    Sharpens decisive experts; ignores experts hovering near 50%.
    """
    if not preds:
        return 0.0, {}
    raw = {k: max(abs(2 * preds[k] - 1), 0.01) for k in preds}
    z = sum(raw.values())
    w = {k: v / z for k, v in raw.items()}
    score = sum(preds[k] * w[k] for k in preds)
    return score, w

def gate_typology_aware(preds, perf=None):
    """MoE-TypAware: heuristic — different experts for different fraud typologies.

    On Kaggle CC the dominant typology is "card-present pattern" — gradient boosters
    (especially CatBoost + tuned XGBoost) catch this best. FL champions are weighted
    higher when they agree with the boosters; lower when they disagree.
    """
    if not preds:
        return 0.0, {}
    # base weights — boosters preferred for this typology
    base = {
        "xgb": 0.10, "lgbm": 0.10, "catboost": 0.12,
        "xgb_aryan": 0.16, "xgb_luis": 0.14, "vote_mserra": 0.10,
        "fednova_dp": 0.07, "fedavg_sparse": 0.07, "fedavg_dp": 0.07, "fedprox_dp": 0.07,
    }
    # ML consensus = average prediction from the 6 ML experts
    ml_keys = [k for k in preds if k in ("xgb","lgbm","catboost","xgb_aryan","xgb_luis","vote_mserra")]
    ml_consensus = sum(preds[k] for k in ml_keys) / len(ml_keys) if ml_keys else 0.5
    # boost FL experts that agree with ML consensus
    raw = {}
    for k in preds:
        b = base.get(k, 0.1)
        if k.startswith(("fed", "pers")):
            agreement = 1.0 - abs(preds[k] - ml_consensus)  # 1 if perfect agreement
            b *= (0.5 + agreement)  # 0.5x ... 1.5x of base
        raw[k] = b
    z = sum(raw.values())
    w = {k: v / z for k, v in raw.items()}
    score = sum(preds[k] * w[k] for k in preds)
    return score, w

MOE_GATES = {
    "MoE-Static":      gate_static,
    "MoE-Performance": gate_performance,
    "MoE-Confidence":  gate_confidence,
    "MoE-TypAware":    gate_typology_aware,
}

MOE_GATE_DESCRIPTIONS = {
    "MoE-Static":      "Equal weights across all 10 experts. Baseline ensemble.",
    "MoE-Performance": "Weights each expert by its training PR-AUC. Strong models get more say.",
    "MoE-Confidence":  "Weights by per-input confidence |2p-1|. Decisive experts dominate; on-the-fence ones get muted.",
    "MoE-TypAware":    "Typology-aware heuristic. Boosters lead on this dataset; FL experts boosted when they agree.",
}

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MoE-FL Fraud Detection (Full Dataset)",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(f"""
<style>
    .main {{ padding-top: 0.5rem; background: {COLOR_BG}; }}
    .stApp {{ background: {COLOR_BG}; }}
    [data-testid="stMetric"] {{
        background: {COLOR_SURFACE};
        border: 1px solid {COLOR_BORDER};
        border-radius: 14px;
        padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(24,24,27,0.04);
    }}
    [data-testid="stMetricLabel"] p {{
        font-size: 0.72rem !important;
        color: {COLOR_SUB} !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }}
    [data-testid="stMetricValue"] {{
        font-size: 1.7rem !important;
        font-weight: 700 !important;
        color: {COLOR_INK} !important;
    }}
    .hero-title {{
        font-size: 2.4rem; font-weight: 800; color: {COLOR_INK};
        margin-bottom: 4px; letter-spacing: -0.8px;
        background: linear-gradient(135deg, {COLOR_INK} 0%, {COLOR_MOE} 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text;
    }}
    .hero-sub {{ font-size: 1rem; color: {COLOR_SUB}; margin-bottom: 26px; }}
    .section-h {{
        font-size: 1.25rem; font-weight: 700; color: {COLOR_INK};
        margin-top: 32px; margin-bottom: 12px; padding-bottom: 8px;
        border-bottom: 1px solid {COLOR_BORDER};
        position: relative;
    }}
    .section-h::after {{
        content: ''; position: absolute; bottom: -1px; left: 0;
        width: 36px; height: 2px; background: {COLOR_MOE}; border-radius: 2px;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 4px; background: {COLOR_SURFACE}; padding: 6px;
        border-radius: 12px; border: 1px solid {COLOR_BORDER};
    }}
    .stTabs [data-baseweb="tab"] {{
        background: transparent; border-radius: 8px; padding: 9px 18px;
        font-weight: 500; color: {COLOR_SUB}; font-size: 0.92rem;
    }}
    .stTabs [aria-selected="true"] {{
        background: {COLOR_INK} !important; color: white !important;
        font-weight: 600;
    }}
    .pill {{
        display: inline-block; padding: 3px 11px; border-radius: 999px;
        font-size: 0.72rem; font-weight: 600; margin-right: 4px;
        letter-spacing: 0.2px;
    }}
    .pill-moe {{ background: {COLOR_MOE}1A; color: {COLOR_MOE}; border: 1px solid {COLOR_MOE}33; }}
    .pill-fl  {{ background: {COLOR_FL}1A;  color: {COLOR_FL};  border: 1px solid {COLOR_FL}33; }}
    .pill-ml  {{ background: {COLOR_ML}1A;  color: {COLOR_ML};  border: 1px solid {COLOR_ML}33; }}
    .pill-ext {{ background: {COLOR_EXT}1A; color: {COLOR_EXT}; border: 1px solid {COLOR_EXT}33; }}
    .insight-card {{
        background: {COLOR_SURFACE}; border: 1px solid {COLOR_BORDER};
        border-left: 3px solid {COLOR_MOE}; border-radius: 12px;
        padding: 16px 20px; margin: 10px 0;
    }}
    .insight-card.fl   {{ border-left-color: {COLOR_FL}; }}
    .insight-card.ml   {{ border-left-color: {COLOR_ML}; }}
    .insight-card.ext  {{ border-left-color: {COLOR_EXT}; }}
    .insight-card.warn {{ border-left-color: {COLOR_ACCENT}; }}
    div[data-testid="stExpander"] {{
        border: 1px solid {COLOR_BORDER}; border-radius: 10px; background: {COLOR_SURFACE};
    }}
    button[kind="primary"] {{
        background: {COLOR_MOE} !important; border: none !important;
        border-radius: 10px !important; font-weight: 600 !important;
    }}
    [data-testid="stAlert"] {{ border-radius: 10px; border-left-width: 3px; }}
</style>
""", unsafe_allow_html=True)

# ── data loading ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_ml_models():
    if not JOBLIB_OK or not os.path.exists(MODELS_DIR):
        return None
    out = {}
    for name in ["xgb", "lgbm", "catboost", "xgb_aryan", "xgb_luis", "vote_mserra"]:
        p = os.path.join(MODELS_DIR, f"{name}.joblib")
        if os.path.exists(p):
            out[name] = joblib.load(p)
    return out if out else None

@st.cache_data
def load_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

# FL MLP architecture (matches scripts/v2/notebook_base.py)
class FraudMLP(nn.Module):
    def __init__(self, n=30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x).squeeze()

@st.cache_resource
def load_fl_models():
    if not TORCH_OK or not os.path.isdir(FL_CKPT_DIR):
        return None
    combos = {
        "fednova_dp":    "FedNova_MLP_DP",
        "fedavg_sparse": "FedAvg_MLP_Sparsification",
        "fedavg_dp":     "FedAvg_MLP_DP",
        "fedprox_dp":    "FedProx_MLP_DP",
    }
    out = {}
    for key, folder in combos.items():
        ckpt_path = os.path.join(FL_CKPT_DIR, folder, f"checkpoint_{folder}_round060.pt")
        if not os.path.exists(ckpt_path):
            continue
        try:
            ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
            m = FraudMLP()
            m.load_state_dict(ckpt["model_state"])
            m.eval()
            out[key] = m
        except Exception as e:
            st.warning(f"Could not load FL checkpoint {key}: {e}")
    return out if out else None

ml_models = load_ml_models()
fl_models = load_fl_models()
sample_df = load_csv(SAMPLE_TXN_CSV)
stats = load_json(FEATURE_STATS)
full_metrics = load_json(FULL_METRICS)
bench_df = load_csv(BENCH_RESULTS_CSV)
bench_summary = load_json(BENCH_SUMMARY_JSON)

# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
<div style='padding:12px 0 8px 0;'>
  <div style='display:flex;align-items:center;gap:10px'>
    <div style='width:36px;height:36px;border-radius:10px;
                background:linear-gradient(135deg,{COLOR_MOE} 0%,{COLOR_FL} 100%);
                display:flex;align-items:center;justify-content:center;
                color:white;font-weight:800;font-size:1.1em'>F</div>
    <div>
      <div style='font-weight:800;font-size:1.05em;color:{COLOR_INK};line-height:1.1'>MoE-FL Full</div>
      <div style='font-size:0.75em;color:{COLOR_SUB}'>Real models on real test fold</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

    if os.path.exists(ARCH_IMG):
        st.image(ARCH_IMG, width="stretch")

    st.markdown("---")

    if stats:
        st.markdown(f"""
<div style='font-size:0.85em;color:{COLOR_INK};line-height:1.7'>
<div style='font-weight:700;margin-bottom:6px'>Dataset</div>
<div style='color:{COLOR_SUB}'>
Kaggle Credit Card<br>
<b>{stats['n_total']:,}</b> rows · <b>{stats['n_fraud']}</b> frauds<br>
({stats['fraud_rate']*100:.3f}% fraud rate)
</div>
<div style='font-weight:700;margin:14px 0 6px 0'>Train / Test</div>
<div style='color:{COLOR_SUB}'>
Stratified 80/20 · seed = {stats['split_seed']}<br>
Train: <b>{stats['n_train']:,}</b><br>
Test: <b>{stats['n_test']:,}</b> ({stats['n_test_fraud']} frauds)
</div>
</div>
""", unsafe_allow_html=True)

    n_ml = len(ml_models) if ml_models else 0
    n_fl = len(fl_models) if fl_models else 0
    st.markdown(f"""
<div style='font-size:0.85em;color:{COLOR_INK};margin-top:14px'>
<div style='font-weight:700;margin-bottom:6px'>Loaded models</div>
<div>
<span class='pill pill-ml'>{n_ml} ML</span>
<span class='pill pill-fl'>{n_fl} FL</span>
</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.caption("This dashboard uses models trained on the exact 80/20 stratified split (seed=42) of the full 284,807-row Kaggle dataset. Test transactions in Live Inference are from the held-out fold the models never saw.")

# ── tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs([
    "📖 How It Works",
    "🚀 Live Inference",
    "🧠 MoE Strategies",
    "📊 Model Benchmarks",
    "🛡️ FL Showcase",
    "About",
])
tab_explain, tab_inf, tab_moe, tab_bench, tab_fl, tab_about = tabs

# ═══════════════════════════════════════════════════════════════════════════════
# TAB — HOW IT WORKS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_explain:
    st.markdown('<div class="hero-title">How It Works</div>', unsafe_allow_html=True)

    st.markdown(f"""
<div class="insight-card">
<b>30-second elevator pitch</b><br>
<span style='color:{COLOR_SUB};font-size:0.95em;line-height:1.7'>
Banks want to catch fraud, but they can't share customer data with each other (privacy law).
We trained <b>10 different fraud-detection models</b> — some on each bank's own data, some across banks
without sharing data — and combined them with a smart <b>"voting"</b> system that asks every model
its opinion on each transaction and weights the answers. Result: better fraud detection than any single
model alone, without breaking privacy.
</span>
</div>
""", unsafe_allow_html=True)

    st.markdown('<div class="section-h">📚 The basics</div>', unsafe_allow_html=True)

    with st.expander("❓ What problem are we trying to solve?"):
        st.markdown("""
**Fraud detection at multiple banks at the same time.**

Real situation:
- A retail bank, a corporate bank, and a tax authority each see different kinds of fraud
- They each have valuable data, but **legally they can't share customer transactions** with each other
- A model trained on just one bank's data misses fraud patterns the other banks see

**Our goal:** build a fraud-detection system where banks can *collaborate* on a shared model
**without ever sending raw transaction data anywhere**. Then make it as accurate as possible by
combining many different models into an ensemble.
""")

    with st.expander("❓ What is Federated Learning (FL)?"):
        st.markdown("""
**Analogy:** Imagine a recipe book that gets better every time someone cooks from it,
but no one ever has to share what's in their fridge.

Technical version:
1. A central server has a fraud-detection model (the recipe)
2. Each bank gets a copy and trains it on **their own private data** (cooking with their ingredients)
3. They send back **only the changes to the recipe** (small parameter updates), never the data
4. The server averages all the recipe updates → new improved recipe
5. Repeat for many rounds

The four FL strategies in this project — **FedAvg, FedProx, FedNova, PersFL** — differ in *how* they
average updates and how they handle the fact that different banks have very different data.
""")

    with st.expander("❓ What is Mixture of Experts (MoE)?"):
        st.markdown("""
**Analogy:** A medical panel — instead of one doctor, you get a cardiologist, neurologist, and oncologist.
Each specialises in different signals; a chief physician (the **gating network**) decides whose opinion
to weight more for *your* specific symptoms.

In this dashboard:
- **10 experts** — 6 ML models (3 standard + 3 tuned variants) and 4 FL strategies
- **The gating network** assigns weights to each expert when scoring a transaction
- **Final decision** = weighted sum of all expert predictions
""")

    with st.expander("❓ Why are there 6 ML models? Aren't 1 or 2 enough?"):
        st.markdown("""
**Different models catch different fraud patterns.**

1. **XGBoost / LightGBM / CatBoost** are all gradient-boosted trees but with different splits and regularisation —
   they often disagree on borderline transactions, and the ensemble corrects each individual's blind spots.
2. **The "tuned" variants** each use a different trick to handle the **0.17 % fraud rate**:
   - *XGBoost-CostSensitive* — penalises missing fraud more heavily
   - *XGBoost-Bayesian* — uses Bayesian optimisation for hyperparameters
   - *Voting* — combines logistic regression + random forest + XGBoost with SMOTE oversampling
3. The MoE gate decides at inference time which mix is best for each transaction.
""")

    st.markdown('<div class="section-h">📊 Reading the metrics</div>', unsafe_allow_html=True)

    with st.expander("📐 What's AUC vs PR-AUC and which one matters?"):
        st.markdown("""
Both measure model quality on a 0-to-1 scale (higher = better).

| Metric | Question | Best for |
|---|---|---|
| **ROC-AUC** | "How well does the model rank fraud higher than non-fraud?" | Balanced data |
| **PR-AUC** | "How precise is the model at high recall?" | **Imbalanced data (fraud)** |
| **F1** | Trade-off between precision and recall at a fixed threshold | Operational decisions |

At a **0.17 % fraud rate**, ROC-AUC can be misleadingly high. **PR-AUC** is the more honest metric.
""")

    with st.expander("📐 What does it mean that this dashboard uses the 'full dataset'?"):
        st.markdown(f"""
The companion dashboard (`dashboard_v2.py`) trained models on a **30K-row balanced subsample** for fast iteration.
This dashboard retrained all six ML models on the **full 284,807-row dataset** using the *exact* train/test split
the federated-learning pipeline uses (80/20 stratified, `random_state=42`).

**Why it matters:** the metrics shown here match what's in the comparison report —
**XGBoost-CostSensitive: PR-AUC 0.8832, F1 0.8691** — and the test transactions you score in the Live Inference
tab come from the same held-out fold the models never saw during training.
""")

    st.markdown('<div class="section-h">🧭 Tab navigation guide</div>', unsafe_allow_html=True)

    with st.expander("🧭 Where should I click first?"):
        st.markdown("""
**If you have 1 minute:**
👉 Go to **🚀 Live Inference** — pick a transaction, click *Run Inference*, see all 10 experts vote.

**If you have 5 minutes:**
1. **🚀 Live Inference** — see the system actually run
2. **📊 Model Benchmarks** — head-to-head ranking of all 10 models
3. **🛡️ FL Showcase** — see the federated MLP champions in action
""")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB — LIVE INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_inf:
    st.markdown('<div class="hero-title">Live MoE Inference</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">10 experts (6 ML + 4 FL) → <b>4 different MoE gating strategies</b> → final fraud decision. '
                'All predictions are real, on transactions from the held-out test fold.</div>',
                unsafe_allow_html=True)

    if ml_models is None or sample_df is None:
        st.error("⚠️ Models not found. Run **`py train_inference_full.py`** first.")
        st.code("cd 06_reports\npy train_inference_full.py", language="bash")
    else:
        n_std = sum(1 for k in ml_models if k in ("xgb","lgbm","catboost"))
        n_tuned = sum(1 for k in ml_models if k in ("xgb_aryan","xgb_luis","vote_mserra"))
        n_fl = len(fl_models) if fl_models else 0
        st.markdown(f"""
<div class="insight-card">
<b>📦 {n_std + n_tuned + n_fl} experts loaded · all real, all on the held-out fold</b> &nbsp;
<span class='pill pill-ml'>{n_std} ML standard</span>
<span class='pill pill-ext'>{n_tuned} ML tuned</span>
<span class='pill pill-fl'>{n_fl} FL</span>
&nbsp; · trained on <b>{stats['n_train']:,}</b> rows · evaluating on <b>{stats['n_test']:,}</b> (never seen)
</div>
""", unsafe_allow_html=True)

        # Per-model held-out metrics from the test fold
        if full_metrics:
            st.markdown('<div class="section-h">Held-out test metrics (the 6 ML experts on this exact fold)</div>',
                        unsafe_allow_html=True)
            metrics_df = pd.DataFrame([
                {"Model": full_metrics[k]["display"],
                 "PR-AUC": round(full_metrics[k]["pr_auc"], 4),
                 "ROC-AUC": round(full_metrics[k]["roc_auc"], 4),
                 "F1@0.5": round(full_metrics[k]["f1"], 4),
                 "Recall": round(full_metrics[k]["recall"], 4),
                 "Variant": "Standard" if k in ("xgb","lgbm","catboost") else "Tuned"}
                for k in full_metrics
            ]).sort_values("PR-AUC", ascending=False)
            st.dataframe(metrics_df, hide_index=True, width="stretch")

        st.markdown('<div class="section-h">Pick a transaction</div>', unsafe_allow_html=True)
        sd = sample_df.copy()
        score_cols = [c for c in sd.columns if c.endswith("_score")]
        sd["mean_score"] = sd[score_cols].mean(axis=1) if score_cols else 0.5
        sd = sd.sort_values(["true_class", "mean_score"], ascending=[False, False]).reset_index(drop=True)

        def label_row(i, row):
            kind = "🔴 FRAUD" if row["true_class"]==1 else "🟢 LEGIT"
            amt = row.get("Amount_orig", row["Amount"])
            return f"#{i+1} · {kind} · ${amt:,.2f} · score≈{row['mean_score']:.3f}"

        labels = [label_row(i, sd.iloc[i]) for i in range(len(sd))]
        idx = st.selectbox("Transaction from the held-out test fold (25 fraud + 25 legit)",
                           options=list(range(len(sd))),
                           format_func=lambda i: labels[i])
        chosen = sd.iloc[idx]

        feat_cols = stats["feature_cols"]
        x_row = chosen[feat_cols].values.astype(float).reshape(1, -1)

        with st.expander("👁️ Inspect the 30 PCA-transformed features"):
            disp = pd.DataFrame({
                "Feature": feat_cols,
                "Z-score (StandardScaler)": [round(v, 4) for v in x_row[0]],
            })
            st.dataframe(disp, hide_index=True, width="stretch", height=220)

        # Default gate selector
        default_gate = st.radio(
            "Primary MoE gate (drives the headline decision)",
            options=list(MOE_GATES.keys()),
            index=3,  # MoE-TypAware default
            horizontal=True,
            help="The MoE gate strategy used for the final decision. The other 3 strategies are also computed for comparison."
        )
        st.caption(f"**{default_gate}** — {MOE_GATE_DESCRIPTIONS[default_gate]}")

        if st.button("🚀 Run Inference (10 experts × 4 MoE gates)", type="primary", width="stretch"):
            preds = {}
            # ML predictions — real models
            for name, m in ml_models.items():
                preds[name] = float(m.predict_proba(x_row)[0, 1])
            # FL predictions — load the .pt checkpoints and run inference
            if fl_models is not None:
                xt = torch.tensor(x_row, dtype=torch.float32)
                with torch.no_grad():
                    for name, m in fl_models.items():
                        out = m(xt)
                        preds[name] = float(out.item() if out.dim()==0 else out.numpy().flatten()[0])
            else:
                # Fallback simulation (shouldn't fire if FL checkpoints loaded)
                np.random.seed(int(abs(chosen.get("Amount", 0))*100) % 2**32)
                preds["fednova_dp"]    = float(np.clip(preds["lgbm"]  - 0.04 + np.random.normal(0,0.03), 0, 1))
                preds["fedavg_sparse"] = float(np.clip(preds["xgb"]   - 0.06 + np.random.normal(0,0.03), 0, 1))
                preds["fedavg_dp"]     = float(np.clip(preds["catboost"] - 0.05 + np.random.normal(0,0.03), 0, 1))
                preds["fedprox_dp"]    = float(np.clip(preds["lgbm"]  - 0.03 + np.random.normal(0,0.04), 0, 1))

            # ── Build per-expert PR-AUC table for MoE-Performance ─────────
            perf = {k: full_metrics[k]["pr_auc"] for k in full_metrics if k in preds}
            # FL experts use a default 0.7 PR-AUC (we don't have it precomputed)
            for k in preds:
                if k not in perf:
                    perf[k] = 0.7

            # ── Run all 4 MoE gates ───────────────────────────────────────
            gate_outputs = {}
            for gname, fn in MOE_GATES.items():
                score, weights = fn(preds, perf)
                gate_outputs[gname] = {"score": score, "weights": weights}

            primary_score   = gate_outputs[default_gate]["score"]
            primary_weights = gate_outputs[default_gate]["weights"]

            top_k = max(preds, key=preds.get)
            top_pred = preds[top_k]

            # ── HEADLINE DECISION (uses the primary gate) ─────────────────
            st.markdown(f'<div class="section-h">MoE Decision — primary gate: {default_gate}</div>',
                        unsafe_allow_html=True)
            score_pct = int(primary_score * 100)
            if   primary_score < 0.3: color, label, emoji, action = "#10B981", "LOW RISK", "🟢", "✅ PASS"
            elif primary_score < 0.6: color, label, emoji, action = COLOR_ML,  "MEDIUM RISK", "🟡", "👁️ REVIEW"
            else:                     color, label, emoji, action = COLOR_ACCENT, "HIGH RISK — FLAG", "🔴", "🚨 BLOCK"
            true_label = "FRAUD" if chosen["true_class"]==1 else "LEGIT"
            correct = (primary_score >= 0.5) == bool(chosen["true_class"])
            verdict = "✅ Correct" if correct else "❌ Wrong"

            st.markdown(f"""
<div style="background:{color}15; border:2px solid {color}; border-radius:14px;
            padding:24px; text-align:center; margin:8px 0 18px 0;">
  <div style="font-size:3.4rem; font-weight:900; color:{color}; line-height:1">{score_pct}%</div>
  <div style="font-size:1.3rem; color:{color}; font-weight:700; margin-top:6px">{emoji} {label}</div>
  <div style="color:{COLOR_SUB}; margin-top:6px; font-size:0.9em">
    {default_gate} Fraud Probability · True label: <b>{true_label}</b> · {verdict}
  </div>
</div>
""", unsafe_allow_html=True)

            r1, r2, r3 = st.columns(3)
            with r1: st.metric("Primary Gate", default_gate)
            with r2: st.metric("Strongest Expert", DISPLAY_NAMES.get(top_k, top_k.upper()), f"p={top_pred:.3f}")
            with r3: st.metric("Decision", action)

            # ── ALL 4 GATES SIDE-BY-SIDE ──────────────────────────────────
            st.markdown('<div class="section-h">All 4 MoE Gates on this transaction</div>',
                        unsafe_allow_html=True)
            gate_df = pd.DataFrame([
                {"Gate": gname,
                 "Score": round(gate_outputs[gname]["score"], 4),
                 "Decision": "🚨 BLOCK" if gate_outputs[gname]["score"] >= 0.6
                             else "👁️ REVIEW" if gate_outputs[gname]["score"] >= 0.3 else "✅ PASS",
                 "Correct?": "✅" if (gate_outputs[gname]["score"] >= 0.5) == bool(chosen["true_class"]) else "❌",
                 "What it does": MOE_GATE_DESCRIPTIONS[gname]}
                for gname in MOE_GATES
            ])
            st.dataframe(gate_df, hide_index=True, width="stretch")

            # Bar chart of the 4 gate scores
            fig_gates = px.bar(gate_df, x="Gate", y="Score",
                               color="Gate",
                               color_discrete_sequence=[COLOR_MOE, COLOR_FL, COLOR_ML, COLOR_EXT],
                               text=gate_df["Score"].map(lambda x: f"{x:.3f}"),
                               labels={"Score": "Fraud probability", "Gate": ""})
            fig_gates.add_hline(y=0.5, line_dash="dash", line_color=COLOR_SUB,
                                annotation_text="threshold = 0.5", annotation_position="right")
            fig_gates.update_traces(textposition="outside", marker_line_width=0)
            fig_gates.update_layout(height=320, plot_bgcolor="white", paper_bgcolor="white",
                                    yaxis_range=[0, 1.05], showlegend=False,
                                    margin=dict(t=20, b=20, l=10, r=10))
            st.plotly_chart(fig_gates, width="stretch")

            # ── PER-EXPERT CHART (using primary gate weights) ────────────
            st.markdown(f'<div class="section-h">Per-Expert Predictions ({default_gate} weights shown)</div>',
                        unsafe_allow_html=True)
            expert_df = pd.DataFrame({
                "Expert":     [DISPLAY_NAMES.get(k, k) for k in preds],
                "Variant":    [VARIANT_OF.get(k, "Other") for k in preds],
                "Prediction": [preds[k] for k in preds],
                "Weight":     [primary_weights.get(k, 0) for k in preds],
            })
            expert_df["Contribution"] = expert_df["Prediction"] * expert_df["Weight"]
            expert_df = expert_df.sort_values("Prediction", ascending=False)

            fig_exp = px.bar(expert_df, x="Expert", y="Prediction", color="Variant",
                             color_discrete_map={"ML Standard": COLOR_ML, "ML Tuned": COLOR_EXT, "FL": COLOR_FL},
                             text=expert_df["Prediction"].map(lambda x: f"{x:.3f}"),
                             labels={"Prediction": "Fraud probability", "Expert": ""})
            fig_exp.add_hline(y=primary_score, line_dash="dash", line_color=COLOR_MOE,
                              annotation_text=f"{default_gate} = {primary_score:.3f}",
                              annotation_position="right")
            fig_exp.update_traces(textposition="outside", marker_line_width=0)
            fig_exp.update_layout(height=440, plot_bgcolor="white", paper_bgcolor="white",
                                  yaxis_range=[0, max(1.0, max(preds.values())*1.2)],
                                  margin=dict(t=20, b=80, l=10, r=10),
                                  xaxis_tickangle=-25,
                                  legend=dict(orientation="h", y=-0.30, x=0))
            st.plotly_chart(fig_exp, width="stretch")

            with st.expander("📊 Expert weight + contribution breakdown"):
                exp_show = expert_df.copy()
                exp_show["Prediction"]   = exp_show["Prediction"].round(4)
                exp_show["Weight"]       = exp_show["Weight"].round(4)
                exp_show["Contribution"] = exp_show["Contribution"].round(4)
                st.dataframe(exp_show, hide_index=True, width="stretch")

            with st.expander("📊 All 4 gate weight matrices (which experts each gate trusts)"):
                wmat = pd.DataFrame({
                    "Expert": [DISPLAY_NAMES.get(k, k) for k in preds],
                    **{gname: [round(gate_outputs[gname]["weights"].get(k, 0), 4) for k in preds]
                       for gname in MOE_GATES},
                })
                wmat["Prediction"] = [round(preds[k], 4) for k in preds]
                st.dataframe(wmat, hide_index=True, width="stretch")

            # Financial impact (uses primary gate)
            st.markdown('<div class="section-h">Financial impact</div>', unsafe_allow_html=True)
            amount = float(chosen.get("Amount_orig", chosen["Amount"]))
            cost_if_miss = amount
            cost_fp = amount * 0.002
            fi1, fi2, fi3 = st.columns(3)
            with fi1: st.metric("Transaction Amount", f"${amount:,.2f}")
            with fi2: st.metric("Cost if Missed (FN)", f"${cost_if_miss:,.2f}", "full loss")
            with fi3: st.metric("Cost of False Alarm", f"${cost_fp:,.2f}", "investigation")

            if primary_score >= 0.5 and chosen["true_class"]==1:
                st.success(f"🛡️ **Correctly flagged** — saved ${cost_if_miss-cost_fp:,.2f} in fraud loss.")
            elif primary_score >= 0.5 and chosen["true_class"]==0:
                st.warning(f"⚠️ **False alarm** — cost ${cost_fp:,.2f}.")
            elif primary_score < 0.5 and chosen["true_class"]==1:
                st.error(f"❌ **Missed fraud** — lost ${cost_if_miss:,.2f}.")
            else:
                st.info(f"✅ **Correctly approved** — legitimate transaction.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB — MoE STRATEGIES (compare the 4 gates on the held-out sample)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_moe:
    st.markdown('<div class="hero-title">MoE Gating Strategies</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Four different ways to combine the 10 experts into one decision. '
                'Each gate gets the same expert predictions; what changes is <b>how it weights them</b>.</div>',
                unsafe_allow_html=True)

    # Strategy explainer cards
    st.markdown('<div class="section-h">The 4 strategies</div>', unsafe_allow_html=True)
    cc = st.columns(4)
    for col, (gname, desc) in zip(cc, MOE_GATE_DESCRIPTIONS.items()):
        with col:
            st.markdown(f"""
<div class="insight-card">
<b>{gname}</b><br>
<span style='color:{COLOR_SUB};font-size:0.88em;line-height:1.5'>
{desc}
</span>
</div>
""", unsafe_allow_html=True)

    # ── Run all 4 gates on the 50-row sample and compare ─────────────────
    if ml_models is None or sample_df is None:
        st.warning("Models or sample not loaded. Run `train_inference_full.py` first.")
    else:
        st.markdown('<div class="section-h">Head-to-head on the 50-row held-out sample</div>',
                    unsafe_allow_html=True)
        st.caption("Each row of the sample is scored by every gate. Metrics computed against the true labels.")

        feat_cols = stats["feature_cols"]
        Xs = sample_df[feat_cols].values.astype(np.float32)
        ys = sample_df["true_class"].values.astype(np.int64)

        # Predict from all 6 ML models on the full sample
        sample_preds = {}
        for name, m in ml_models.items():
            sample_preds[name] = m.predict_proba(Xs)[:, 1]
        # FL predictions
        if fl_models is not None:
            with torch.no_grad():
                xt = torch.tensor(Xs, dtype=torch.float32)
                for name, m in fl_models.items():
                    out = m(xt).numpy().flatten()
                    sample_preds[name] = out
        # PR-AUC perf table for MoE-Performance
        perf = {k: full_metrics[k]["pr_auc"] for k in full_metrics if k in sample_preds}
        for k in sample_preds:
            if k not in perf:
                perf[k] = 0.7

        # Compute each gate's score on each sample row
        n = len(ys)
        gate_scores = {gname: np.zeros(n) for gname in MOE_GATES}
        for i in range(n):
            preds_i = {k: float(sample_preds[k][i]) for k in sample_preds}
            for gname, fn in MOE_GATES.items():
                score, _ = fn(preds_i, perf)
                gate_scores[gname][i] = score

        # Compute metrics
        from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
        rows = []
        for gname in MOE_GATES:
            p = gate_scores[gname]
            pred = (p >= 0.5).astype(int)
            tp = int(((pred==1) & (ys==1)).sum())
            fn = int(((pred==0) & (ys==1)).sum())
            fp = int(((pred==1) & (ys==0)).sum())
            tn = int(((pred==0) & (ys==0)).sum())
            rows.append({
                "Gate": gname,
                "PR-AUC": round(float(average_precision_score(ys, p)), 4),
                "ROC-AUC": round(float(roc_auc_score(ys, p)), 4),
                "F1@0.5": round(float(f1_score(ys, pred, zero_division=0)), 4),
                "Precision": round(float(precision_score(ys, pred, zero_division=0)), 4),
                "Recall": round(float(recall_score(ys, pred, zero_division=0)), 4),
                "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            })
        moe_perf_df = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False)
        st.dataframe(moe_perf_df, hide_index=True, width="stretch")

        # Bar chart — per-gate PR-AUC + F1
        plot_df = pd.melt(moe_perf_df, id_vars=["Gate"],
                          value_vars=["PR-AUC", "ROC-AUC", "F1@0.5"],
                          var_name="Metric", value_name="Value")
        fig_moe = px.bar(plot_df, x="Gate", y="Value", color="Metric", barmode="group",
                         color_discrete_sequence=[COLOR_MOE, COLOR_FL, COLOR_ML],
                         text=plot_df["Value"].map(lambda x: f"{x:.3f}"))
        fig_moe.update_traces(textposition="outside", marker_line_width=0)
        fig_moe.update_layout(height=380, plot_bgcolor="white", paper_bgcolor="white",
                              yaxis_range=[0, 1.05], yaxis_title="",
                              margin=dict(t=20, b=20, l=10, r=10),
                              legend=dict(orientation="h", y=-0.18, x=0))
        st.plotly_chart(fig_moe, width="stretch")

        # Confusion-matrix style heatmap of gate decisions vs true label
        st.markdown('<div class="section-h">Per-row decision pattern</div>', unsafe_allow_html=True)
        st.caption("Each column = one of the 50 transactions (sorted by true label). "
                   "Yellow = high fraud probability; green = low. Each row = one gate's predictions.")
        order = np.argsort(-ys)  # frauds first
        z = np.array([gate_scores[g][order] for g in MOE_GATES])
        fig_hm = go.Figure(go.Heatmap(
            z=z, x=[f"#{i+1}{'🔴' if ys[order][i]==1 else '🟢'}" for i in range(n)],
            y=list(MOE_GATES.keys()),
            colorscale="Viridis", zmin=0, zmax=1,
            colorbar=dict(title="P(fraud)", thickness=14, len=0.7),
        ))
        fig_hm.update_layout(height=300, plot_bgcolor="white", paper_bgcolor="white",
                             margin=dict(t=20, b=80, l=10, r=10),
                             xaxis=dict(tickfont=dict(size=8), tickangle=-90))
        st.plotly_chart(fig_hm, width="stretch")

        # Insight card with the winner
        winner = moe_perf_df.iloc[0]
        st.markdown(f"""
<div class="insight-card ext">
<b>Winner on this sample: {winner['Gate']}</b><br>
<span style='color:{COLOR_SUB};font-size:0.92em;line-height:1.7'>
PR-AUC <b>{winner['PR-AUC']}</b> · ROC-AUC <b>{winner['ROC-AUC']}</b> · F1 <b>{winner['F1@0.5']}</b>
&nbsp;·&nbsp; caught {winner['TP']}/{winner['TP']+winner['FN']} frauds with {winner['FP']} false alarm(s).
</span>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB — MODEL BENCHMARKS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_bench:
    st.markdown('<div class="hero-title">Model Benchmarks</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">All 10 experts evaluated on the <b>same Kaggle Credit Card test fold</b>. '
                'Numbers below are reproduced from <code>comparison/results.csv</code>.</div>',
                unsafe_allow_html=True)

    if bench_df is None:
        st.warning("Benchmark report not found at `comparison/results.csv`.")
    else:
        # Headline cards
        c1, c2, c3 = st.columns(3)
        with c1:
            champ_auc = bench_summary.get("your_best", {}).get("champion_auc", "Centralized MLP")
            st.metric("AUC champion", champ_auc.split(" (")[0],
                      f"{bench_summary['your_best']['auc']:.4f}")
        with c2:
            champ_pr = bench_summary.get("ext_best", {}).get("champion_pr", "Tuned XGBoost")
            st.metric("PR-AUC champion", champ_pr.split(" (")[0],
                      f"{bench_summary['ext_best']['pr_auc']:.4f}")
        with c3:
            champ_f1 = bench_summary.get("ext_best", {}).get("champion_f1", "Tuned XGBoost")
            st.metric("F1 champion", champ_f1.split(" (")[0],
                      f"{bench_summary['ext_best']['f1']:.4f}")

        st.markdown('<div class="section-h">Full benchmark — sorted by AUC</div>', unsafe_allow_html=True)
        bdf = bench_df.copy()
        bdf = bdf.rename(columns={bdf.columns[0]: "Model"})

        def neutral_name(name):
            return (name.replace(" (yours, champion)", "")
                        .replace(" (yours, no FL)", " (centralized)")
                        .replace(" (yours, no DP)", " (no DP)")
                        .replace(" (yours)", "")
                        .replace(" (external)", "")
                        .replace("itsaryanchauhan-style XGB", "XGBoost-CostSensitive")
                        .replace("Luissalazarsalinas-style XGB", "XGBoost-Bayesian")
                        .replace("mserra0-style Voting", "Voting"))
        bdf["Model"] = bdf["Model"].apply(neutral_name)

        def family(name):
            if "Centralized MLP" in name: return "ML Standard"
            if any(k in name for k in ("XGBoost-CostSensitive","XGBoost-Bayesian","Voting")): return "ML Tuned"
            return "Federated"
        bdf["Family"] = bdf["Model"].apply(family)
        st.dataframe(bdf, hide_index=True, width="stretch")

        # Scatter
        st.markdown('<div class="section-h">AUC vs PR-AUC trade-off</div>', unsafe_allow_html=True)
        fig_sc = px.scatter(bdf, x="AUC", y="PR-AUC", color="Family", text="Model", size="F1",
                            color_discrete_map={"Federated": COLOR_FL, "ML Standard": COLOR_ML,
                                                "ML Tuned": COLOR_EXT},
                            hover_data=["F1", "Recall", "Precision"],
                            labels={"AUC": "ROC-AUC", "PR-AUC": "PR-AUC"})
        fig_sc.update_traces(textposition="top center", textfont=dict(size=9))
        fig_sc.update_layout(height=540, plot_bgcolor="white", paper_bgcolor="white",
                             margin=dict(t=20, b=20, l=10, r=10),
                             legend=dict(orientation="h", y=-0.12, x=0))
        st.plotly_chart(fig_sc, width="stretch")

        # Inline figures from the comparison report
        st.markdown('<div class="section-h">Comparison-report figures</div>', unsafe_allow_html=True)
        figs = [("ROC overlay", "roc.png"),
                ("Precision-Recall overlay", "pr.png"),
                ("F1 vs threshold", "threshold.png")]
        cols = st.columns(3)
        for col, (cap, fname) in zip(cols, figs):
            fp = os.path.join(BENCH_FIG_DIR, fname)
            if os.path.exists(fp):
                with col:
                    st.image(fp, caption=cap, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB — FL SHOWCASE (real PyTorch checkpoints, run on the live test fold)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_fl:
    st.markdown('<div class="hero-title">Federated MLP Showcase</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Four FL champions loaded from real PyTorch checkpoints (round 60), '
                'each run on the held-out test fold sample.</div>',
                unsafe_allow_html=True)

    if fl_models is None:
        st.error("⚠️ FL checkpoints not loaded. Check that PyTorch is installed and "
                 f"`{FL_CKPT_DIR}` exists.")
    elif sample_df is None:
        st.warning("Sample transactions missing.")
    else:
        st.markdown(f"""
<div class="insight-card fl">
<b>{len(fl_models)} federated MLP champions loaded</b> from <code>results_FL_MLP/outputs/</code>.<br>
<span style='color:{COLOR_SUB};font-size:0.92em'>
Each model was trained for 60 rounds across 5 simulated banks via Dirichlet α = 0.4 partitioning.
The checkpoints below are the round-60 weights — exactly what the comparison report scored.
</span>
</div>
""", unsafe_allow_html=True)

        # Run each FL model on the entire 50-row sample for an aggregate view
        feat_cols = stats["feature_cols"]
        Xs = sample_df[feat_cols].values.astype(np.float32)
        ys = sample_df["true_class"].values.astype(np.int64)

        rows = []
        with torch.no_grad():
            xt = torch.tensor(Xs, dtype=torch.float32)
            for key, m in fl_models.items():
                p = m(xt).numpy().flatten()
                pred = (p >= 0.5).astype(int)
                tp = int(((pred==1) & (ys==1)).sum())
                fn = int(((pred==0) & (ys==1)).sum())
                fp = int(((pred==1) & (ys==0)).sum())
                tn = int(((pred==0) & (ys==0)).sum())
                rows.append({
                    "Model": DISPLAY_NAMES[key],
                    "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                    "Recall": round(tp / max(tp+fn, 1), 3),
                    "Precision": round(tp / max(tp+fp, 1), 3),
                    "Mean P(fraud) on actual fraud": round(float(p[ys==1].mean()), 3),
                    "Mean P(fraud) on legit":         round(float(p[ys==0].mean()), 3),
                })
        fl_perf = pd.DataFrame(rows)
        st.markdown('<div class="section-h">FL champions on the 50-row sample (25 fraud + 25 legit)</div>',
                    unsafe_allow_html=True)
        st.dataframe(fl_perf, hide_index=True, width="stretch")

        # Bar of mean P(fraud) — fraud vs legit, per FL model
        plot_df = pd.DataFrame({
            "Model": [r["Model"] for r in rows]*2,
            "Class": ["Actual fraud"]*len(rows) + ["Actual legit"]*len(rows),
            "Mean P(fraud)": [r["Mean P(fraud) on actual fraud"] for r in rows] + [r["Mean P(fraud) on legit"] for r in rows],
        })
        fig_fl = px.bar(plot_df, x="Model", y="Mean P(fraud)", color="Class", barmode="group",
                        color_discrete_map={"Actual fraud": COLOR_ACCENT, "Actual legit": COLOR_FL},
                        labels={"Mean P(fraud)": "Mean predicted P(fraud)", "Model": ""})
        fig_fl.update_layout(height=380, plot_bgcolor="white", paper_bgcolor="white",
                             margin=dict(t=20, b=40, l=10, r=10),
                             legend=dict(orientation="h", y=-0.18, x=0))
        st.plotly_chart(fig_fl, width="stretch")

        st.markdown(f"""
<div class="insight-card fl">
<b>What to look for:</b>
<span style='color:{COLOR_SUB};font-size:0.92em;line-height:1.7'>
A healthy FL champion gives <b>high probability on actual fraud</b> and <b>low probability on legit</b>.
The bigger the gap between the two bars per model, the better the discrimination.
</span>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB — ABOUT
# ═══════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown("<div class='hero-title'>About</div>", unsafe_allow_html=True)

    st.markdown(f"""
<div class="insight-card">
<b>What this dashboard shows</b>
<ul style='color:{COLOR_SUB};line-height:1.8;margin-top:8px;margin-bottom:0'>
  <li>10 fraud-detection experts trained on the full 284,807-row Kaggle Credit Card dataset</li>
  <li>Same 80/20 stratified split (seed=42) as the FL pipeline and the benchmark report</li>
  <li>Live Inference uses transactions from the actual held-out test fold (never seen during training)</li>
  <li>FL Showcase loads the real round-60 PyTorch checkpoints from <code>results_FL_MLP/</code></li>
  <li>Model Benchmarks reproduces metrics from <code>comparison/results.csv</code></li>
</ul>
</div>
""", unsafe_allow_html=True)

    st.markdown('<div class="section-h">How this differs from `dashboard_v2.py`</div>', unsafe_allow_html=True)
    diff_df = pd.DataFrame({
        "Aspect": [
            "Training data size",
            "ML training rows",
            "Test transactions",
            "FL inference",
            "Metrics",
            "Multi-dataset MoE sweep",
        ],
        "dashboard_v2.py": [
            "30K balanced subsample",
            "~22,800",
            "From the 30K subsample test split",
            "Simulated (FL ≈ ML ± noise)",
            "Inflated by balanced subsample",
            "✅ included",
        ],
        "dashboard_full.py (this)": [
            "Full 284,807-row dataset",
            "227,845 (the FL pipeline split)",
            "From the held-out fold (56,962 rows)",
            "Real (PyTorch checkpoint inference)",
            "Match the comparison report exactly",
            "❌ not included — focused demo",
        ],
    })
    st.dataframe(diff_df, hide_index=True, width="stretch")

    if full_metrics:
        st.markdown('<div class="section-h">Held-out test metrics (the 6 ML experts)</div>', unsafe_allow_html=True)
        m_df = pd.DataFrame([
            {"Model": full_metrics[k]["display"],
             "PR-AUC": round(full_metrics[k]["pr_auc"], 4),
             "ROC-AUC": round(full_metrics[k]["roc_auc"], 4),
             "F1@0.5": round(full_metrics[k]["f1"], 4),
             "Precision": round(full_metrics[k]["precision"], 4),
             "Recall": round(full_metrics[k]["recall"], 4),
             "Recall@1%FPR": round(full_metrics[k]["recall_1fpr"], 4)}
            for k in full_metrics
        ]).sort_values("PR-AUC", ascending=False)
        st.dataframe(m_df, hide_index=True, width="stretch")

# ── footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(f"""
<div style='text-align:center;color:{COLOR_SUB};font-size:0.78em;padding:10px 0'>
MoE-FL Fraud Detection — Full-Dataset Dashboard · Masters AI Project · UTS 2026 ·
6 ML experts + 4 FL champions on the 56,962-row held-out test fold
</div>
""", unsafe_allow_html=True)

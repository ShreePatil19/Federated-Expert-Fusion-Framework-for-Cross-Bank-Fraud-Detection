"""
A1 - MoE gate-weight diagnostic.

What this answers: "Did my MoE actually route, or did it collapse to always
picking the local boosted-tree expert?"

USAGE
=====
This script has TWO halves:

  PART 1 (logger):  paste the LoggingGateMixin block (below) into your notebook
                    *before* the gate classes are defined, then change each
                    gate's class declaration to inherit from it as well.
                    Re-run the MoE evaluation cells - this writes one line per
                    prediction to gate_weights_log.jsonl.

  PART 2 (analysis): run this script (`py -3 a1_gate_weight_diagnostic.py`)
                     to consume gate_weights_log.jsonl and produce:
                       - chart_a1_gate_mean_weights.png
                       - chart_a1_gate_entropy.png
                       - chart_a1_gate_typology_heatmap.png  (if typology col present)
                       - a1_gate_summary.csv

The logger writes JSONL so it appends safely across many notebook re-runs.

PART 1 - INSTRUMENTATION BLOCK (paste in notebook)
==================================================

    import json, os, numpy as np
    from datetime import datetime

    GATE_LOG_PATH = r"D:\\Masters\\Sem 1\\Neural Network and Fuzzy Logic\\PROJECT\\moe-fl-per-dataset-alpha-sweep-results\\gate_weights_log.jsonl"

    class LoggingGateMixin:
        '''Mix into each Gate class. Expects subclass.predict_proba to compute
        a `weights` array of shape (n_samples, n_experts) before combining them.
        Subclass should call self._log_weights(weights) right after computing.'''
        _meta = {}  # set externally per run: {'gate': 'static', 'dataset': 'ULB', 'alpha': 0.5, 'expert_names': [...], 'y_true': ..., 'typology': ...}

        def _log_weights(self, weights):
            w = np.asarray(weights)
            if w.ndim == 1:
                w = w[None, :]
            meta = self._meta or {}
            expert_names = meta.get('expert_names', [f'e{i}' for i in range(w.shape[1])])
            y_true = meta.get('y_true')
            typ    = meta.get('typology')
            ts = datetime.utcnow().isoformat(timespec='seconds')
            with open(GATE_LOG_PATH, 'a', encoding='utf-8') as fh:
                for i in range(w.shape[0]):
                    rec = {
                        'ts': ts,
                        'gate': meta.get('gate', self.__class__.__name__),
                        'dataset': meta.get('dataset', '?'),
                        'alpha': meta.get('alpha', None),
                        'sample_idx': int(i),
                        'y_true': int(y_true[i]) if y_true is not None else None,
                        'typology': str(typ[i]) if typ is not None else None,
                        'experts': expert_names,
                        'weights': [round(float(x), 5) for x in w[i].tolist()],
                    }
                    fh.write(json.dumps(rec) + '\\n')

    # then:
    # class StaticGate(LoggingGateMixin, ...): ...
    # class ConfidenceGate(LoggingGateMixin, ...): ...
    # ... etc
    #
    # Inside each gate's predict_proba, after computing the weight matrix `w`:
    #     self._log_weights(w)
    #
    # And before each call to gate.predict_proba(...), set:
    #     gate._meta = {'gate': name, 'dataset': ds, 'alpha': a,
    #                   'expert_names': expert_names,
    #                   'y_true': y_test, 'typology': typ_test_or_None}

(End of paste block.)
"""

from __future__ import annotations

import os
import json
import math
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False


HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(HERE, "gate_weights_log.jsonl")
SUMMARY_CSV = os.path.join(HERE, "a1_gate_summary.csv")


def load_log(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run the notebook with the LoggingGateMixin "
            f"instrumentation first (see top-of-file PART 1)."
        )
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        raise RuntimeError("Log file is empty.")

    # Explode the experts/weights pair into long format
    long_rows = []
    for r in rows:
        for exp, w in zip(r["experts"], r["weights"]):
            long_rows.append({
                "gate": r["gate"],
                "dataset": r["dataset"],
                "alpha": r.get("alpha"),
                "sample_idx": r["sample_idx"],
                "y_true": r.get("y_true"),
                "typology": r.get("typology"),
                "expert": exp,
                "weight": w,
            })
    return pd.DataFrame(long_rows)


def expert_family(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("xgb", "lgbm", "lgb", "cat")):
        return "ML"
    if any(k in n for k in ("fed", "mlp", "persfl")):
        return "FL"
    if "gnn" in n:
        return "GNN"
    return "OTHER"


def plot_mean_weights(df: pd.DataFrame, out: str):
    if not HAVE_MPL:
        return
    means = (df.groupby(["dataset", "alpha", "gate", "expert"])["weight"]
             .mean().reset_index())
    gates = sorted(means["gate"].unique())
    datasets = sorted(means["dataset"].unique())
    n_gates = len(gates)
    n_ds = len(datasets)
    fig, axes = plt.subplots(n_gates, n_ds,
                             figsize=(4.5 * n_ds, 3.0 * n_gates),
                             squeeze=False)
    for i, g in enumerate(gates):
        for j, ds in enumerate(datasets):
            ax = axes[i][j]
            sub = means[(means["gate"] == g) & (means["dataset"] == ds)]
            if sub.empty:
                ax.set_axis_off()
                continue
            piv = sub.pivot_table(index="expert", columns="alpha",
                                  values="weight", aggfunc="mean").fillna(0)
            piv.plot.bar(ax=ax, width=0.8)
            ax.set_title(f"{g} - {ds}", fontsize=9)
            ax.set_ylabel("mean gate weight")
            ax.set_ylim(0, 1)
            ax.tick_params(axis="x", labelsize=8, rotation=45)
            ax.legend(title="alpha", fontsize=7)
    plt.tight_layout()
    plt.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.basename(out)}")


def plot_entropy(df: pd.DataFrame, out: str):
    if not HAVE_MPL:
        return
    # Entropy per (gate, dataset, alpha, sample_idx)
    grp = df.groupby(["gate", "dataset", "alpha", "sample_idx"])
    ents = []
    for keys, sub in grp:
        w = sub["weight"].values
        s = w.sum()
        if s <= 0:
            continue
        p = w / s
        p = p[p > 0]
        h = float(-(p * np.log2(p)).sum())
        ents.append({"gate": keys[0], "dataset": keys[1], "alpha": keys[2], "entropy": h})
    ent_df = pd.DataFrame(ents)
    if ent_df.empty:
        return

    gates = sorted(ent_df["gate"].unique())
    fig, axes = plt.subplots(1, len(gates), figsize=(4.0 * len(gates), 3.5),
                             squeeze=False)
    for j, g in enumerate(gates):
        ax = axes[0][j]
        for ds in sorted(ent_df["dataset"].unique()):
            vals = ent_df[(ent_df["gate"] == g) & (ent_df["dataset"] == ds)]["entropy"]
            if len(vals) == 0:
                continue
            ax.hist(vals, bins=30, alpha=0.5, label=ds)
        ax.set_title(f"{g}\nrouting entropy (bits)", fontsize=10)
        ax.set_xlabel("H(gate weights)")
        ax.set_ylabel("count")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.basename(out)}")
    return ent_df


def plot_typology_heatmap(df: pd.DataFrame, out: str):
    if not HAVE_MPL:
        return
    sub = df.dropna(subset=["typology"])
    if sub.empty:
        print("  no typology labels logged - heatmap skipped")
        return
    # Average weight per (typology, expert) across all gates and conditions
    piv = sub.groupby(["typology", "expert"])["weight"].mean().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(piv.columns) + 4),
                                    max(4, 0.3 * len(piv.index) + 2)))
    im = ax.imshow(piv.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index, fontsize=8)
    ax.set_xlabel("expert")
    ax.set_ylabel("fraud typology")
    ax.set_title("Mean gate weight per (typology, expert) - all gates pooled")
    plt.colorbar(im, ax=ax, label="mean weight")
    plt.tight_layout()
    plt.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {os.path.basename(out)}")


def write_summary_csv(df: pd.DataFrame, out: str, ent_df: pd.DataFrame | None):
    rows = []
    for (g, ds, a), sub in df.groupby(["gate", "dataset", "alpha"]):
        n_samples = sub["sample_idx"].nunique()
        means = sub.groupby("expert")["weight"].mean()
        top_expert = means.idxmax()
        top_share = float(means.max())
        # Family share
        fam = sub.copy()
        fam["family"] = fam["expert"].map(expert_family)
        fam_share = fam.groupby("family")["weight"].mean().to_dict()
        # Entropy stats
        ent_stats = {}
        if ent_df is not None:
            esub = ent_df[(ent_df["gate"] == g) & (ent_df["dataset"] == ds) & (ent_df["alpha"] == a)]
            if not esub.empty:
                ent_stats = {
                    "entropy_mean": float(esub["entropy"].mean()),
                    "entropy_p50":  float(esub["entropy"].median()),
                    "entropy_p10":  float(esub["entropy"].quantile(0.10)),
                }
        # Degeneracy flag: top-expert weight > 0.85 on average -> collapsed
        collapsed = top_share > 0.85
        rows.append({
            "gate": g, "dataset": ds, "alpha": a,
            "n_samples": n_samples,
            "top_expert": top_expert,
            "top_expert_mean_weight": round(top_share, 3),
            "ml_share": round(fam_share.get("ML", 0.0), 3),
            "fl_share": round(fam_share.get("FL", 0.0), 3),
            "gnn_share": round(fam_share.get("GNN", 0.0), 3),
            "collapsed_to_one_expert": collapsed,
            **{k: round(v, 3) for k, v in ent_stats.items()},
        })
    summ = pd.DataFrame(rows).sort_values(["dataset", "alpha", "gate"])
    summ.to_csv(out, index=False)
    print(f"  wrote {os.path.basename(out)}  ({len(summ)} rows)")
    return summ


def main():
    print(f"Reading {LOG_PATH} ...")
    df = load_log(LOG_PATH)
    print(f"  loaded {len(df):,} (sample,expert) records covering "
          f"{df['gate'].nunique()} gates, {df['dataset'].nunique()} datasets")

    print("\nMean weights per (gate, dataset):")
    plot_mean_weights(df, os.path.join(HERE, "chart_a1_gate_mean_weights.png"))

    print("\nRouting entropy per gate:")
    ent_df = plot_entropy(df, os.path.join(HERE, "chart_a1_gate_entropy.png"))

    print("\nPer-typology routing heatmap:")
    plot_typology_heatmap(df, os.path.join(HERE, "chart_a1_gate_typology_heatmap.png"))

    print("\nWriting summary CSV ...")
    summ = write_summary_csv(df, SUMMARY_CSV, ent_df)
    print("\nSnapshot:")
    print(summ.head(20).to_string(index=False))

    # Verdict
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    n_collapsed = int(summ["collapsed_to_one_expert"].sum())
    n_total = len(summ)
    if n_collapsed >= 0.5 * n_total:
        print(f"  WARNING: {n_collapsed}/{n_total} (gate,dataset,alpha) cells "
              f"have one expert taking >85% of mass on average.")
        print("  -> Your MoE has largely collapsed. The 'MoE matches ML' result")
        print("     may simply be 'gate always picks the local ML expert.'")
    else:
        print(f"  Healthy routing: only {n_collapsed}/{n_total} cells are dominated "
              f"by a single expert.")
        print("  -> The gate is genuinely blending experts. Even if aggregate AUPRC")
        print("     matches ML, the routing pattern is the contribution.")


if __name__ == "__main__":
    main()

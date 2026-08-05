"""
A4 - Cost-sensitive evaluation.

What this answers: "Fraud is judged by money saved, not AUPRC. At realistic
FN/FP cost ratios, does the method ranking flip? Does the F2-optimal threshold
each method already uses leave money on the table?"

This is fully self-contained: it works on `all_benchmarks_combined.csv` without
needing predictions. We use the recorded:
  - false_positives  (count of benign txns flagged)
  - recall            (fraction of fraud caught)
  - n_test_fraud      (true positives discoverable)
  - threshold         (the F2-optimal one already chosen)

From those we derive:
  TP = recall * n_test_fraud
  FN = (1 - recall) * n_test_fraud
  FP = false_positives
  expected_loss = FN * cost_FN + FP * cost_FP

We then sweep cost_FN/cost_FP from 10 -> 5000 and re-rank methods at each ratio.

USAGE
=====
  py -3 a4_cost_sensitive_eval.py

Outputs:
  - a4_cost_results.csv           per (method, dataset, alpha, ratio) row
  - a4_cost_ranking_flips.csv     where the rank-1 method changes vs AUPRC-rank
  - chart_a4_cost_curves.png      expected-loss curves per dataset
  - chart_a4_top_method_by_ratio.png   top method as a function of FN/FP ratio
"""

from __future__ import annotations

import os
import math
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False


HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "all_benchmarks_combined.csv")
OUT_CSV = os.path.join(HERE, "a4_cost_results.csv")
FLIPS_CSV = os.path.join(HERE, "a4_cost_ranking_flips.csv")
CURVES_PNG = os.path.join(HERE, "chart_a4_cost_curves.png")
TOP_PNG = os.path.join(HERE, "chart_a4_top_method_by_ratio.png")

# Realistic ranges for fraud detection.
# FN cost (missed fraud) is typically the average fraudulent txn amount;
# FP cost is the analyst-review cost (~$2-$10 per case).
# We sweep the *ratio* FN/FP because absolute money is dataset-specific.
RATIOS = [10, 25, 50, 100, 200, 500, 1000, 2000, 5000]

# Anchor cost values for absolute loss reporting (arbitrary - only ratio matters)
COST_FP = 1.0


def derived_counts(row) -> tuple[float, float, float]:
    """Return (TP, FN, FP) given a row of the combined CSV."""
    n_fraud = float(row["n_test_fraud"]) if not pd.isna(row.get("n_test_fraud")) else 0.0
    if n_fraud == 0 and not pd.isna(row.get("total_test_fraud")):
        n_fraud = float(row["total_test_fraud"]) / float(row.get("n_eval_banks", 1) or 1)
    recall = float(row["recall"])
    tp = recall * n_fraud
    fn = (1 - recall) * n_fraud
    fp = float(row["false_positives"])
    return tp, fn, fp


def main():
    if not os.path.exists(CSV_PATH):
        raise SystemExit(f"missing {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    df["strategy"] = df["strategy"].str.lower()

    # ---- Derive TP/FN/FP per row ----
    derived = df.apply(derived_counts, axis=1, result_type="expand")
    derived.columns = ["TP", "FN", "FP"]
    base = pd.concat([df[["strategy", "model_type", "dataset", "alpha",
                          "auprc", "f2", "recall", "precision", "threshold"]],
                      derived], axis=1)

    # ---- Sweep cost ratios ----
    rows = []
    for ratio in RATIOS:
        cost_fn = ratio * COST_FP
        for _, r in base.iterrows():
            loss = r["FN"] * cost_fn + r["FP"] * COST_FP
            rows.append({
                "strategy": r["strategy"],
                "dataset": r["dataset"],
                "alpha": r["alpha"],
                "fn_fp_ratio": ratio,
                "TP": round(r["TP"], 1),
                "FN": round(r["FN"], 1),
                "FP": int(r["FP"]),
                "expected_loss": round(loss, 1),
                "auprc": r["auprc"],
            })
    cost_df = pd.DataFrame(rows)
    cost_df.to_csv(OUT_CSV, index=False)
    print(f"wrote {os.path.basename(OUT_CSV)}  ({len(cost_df)} rows)")

    # ---- Per (dataset, alpha, ratio): which method is cheapest? ----
    print("\nCheapest method per (dataset, alpha) for a few ratios:")
    summary_lines = []
    for (ds, a), sub in cost_df.groupby(["dataset", "alpha"]):
        for ratio in [10, 100, 1000]:
            r_sub = sub[sub["fn_fp_ratio"] == ratio]
            best = r_sub.loc[r_sub["expected_loss"].idxmin()]
            summary_lines.append(
                f"  {ds:<5s} a={a:.2f}  ratio={ratio:>4d}  "
                f"best={best['strategy']:<22s} loss={best['expected_loss']:>8.1f}  "
                f"FN={best['FN']:>5.1f} FP={best['FP']:>6d}"
            )
    for l in summary_lines:
        print(l)

    # ---- Detect ranking flips: AUPRC-rank-1 vs cost-rank-1 ----
    flips = []
    for (ds, a), sub in cost_df.groupby(["dataset", "alpha"]):
        # AUPRC-best (same across ratios)
        auprc_best = sub.loc[sub["auprc"].idxmax(), "strategy"]
        for ratio, rsub in sub.groupby("fn_fp_ratio"):
            cost_best = rsub.loc[rsub["expected_loss"].idxmin(), "strategy"]
            auprc_best_loss = rsub[rsub["strategy"] == auprc_best]["expected_loss"].iloc[0]
            cost_best_loss = rsub["expected_loss"].min()
            money_left = auprc_best_loss - cost_best_loss
            flips.append({
                "dataset": ds, "alpha": a, "fn_fp_ratio": ratio,
                "auprc_best": auprc_best,
                "cost_best": cost_best,
                "flip": auprc_best != cost_best,
                "money_left_on_table_units": round(money_left, 2),
            })
    flips_df = pd.DataFrame(flips)
    flips_df.to_csv(FLIPS_CSV, index=False)
    n_flips = int(flips_df["flip"].sum())
    print(f"\nRanking flips (AUPRC-best != cost-best):  {n_flips}/{len(flips_df)} cells")
    if n_flips:
        print("Examples:")
        for _, r in flips_df[flips_df["flip"]].head(8).iterrows():
            print(f"  {r['dataset']} a={r['alpha']} ratio={r['fn_fp_ratio']:>4d}  "
                  f"auprc_best={r['auprc_best']:<22s} -> cost_best={r['cost_best']:<22s}  "
                  f"saves {r['money_left_on_table_units']:.1f} cost-units")

    # ---- Plot: expected loss vs ratio for the top 6 methods per dataset ----
    if HAVE_MPL:
        datasets = sorted(cost_df["dataset"].unique())
        fig, axes = plt.subplots(1, len(datasets),
                                 figsize=(6 * len(datasets), 4.5),
                                 squeeze=False)
        for j, ds in enumerate(datasets):
            ax = axes[0][j]
            ds_sub = cost_df[cost_df["dataset"] == ds]
            # average over alpha
            avg = (ds_sub.groupby(["strategy", "fn_fp_ratio"])["expected_loss"]
                   .mean().reset_index())
            # pick top 6 methods by mean loss at ratio=100
            top = (avg[avg["fn_fp_ratio"] == 100]
                   .nsmallest(6, "expected_loss")["strategy"].tolist())
            for m in top:
                msub = avg[avg["strategy"] == m].sort_values("fn_fp_ratio")
                ax.plot(msub["fn_fp_ratio"], msub["expected_loss"],
                        marker="o", label=m, linewidth=1.5)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("FN / FP cost ratio")
            ax.set_ylabel("expected loss (cost units, log scale)")
            ax.set_title(f"{ds} - expected loss vs cost ratio\n(top 6 methods, mean over alphas)")
            ax.legend(fontsize=8, loc="best")
            ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(CURVES_PNG, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"\nwrote {os.path.basename(CURVES_PNG)}")

        # ---- Plot: top method as function of ratio (per dataset) ----
        fig, axes = plt.subplots(1, len(datasets),
                                 figsize=(6 * len(datasets), 4.0),
                                 squeeze=False)
        for j, ds in enumerate(datasets):
            ax = axes[0][j]
            ds_flips = flips_df[flips_df["dataset"] == ds]
            piv = ds_flips.pivot_table(index="fn_fp_ratio", columns="alpha",
                                       values="cost_best", aggfunc="first")
            # render as text table
            ax.set_axis_off()
            ax.set_title(f"{ds} - cost-optimal method", fontsize=11)
            cell_text = piv.values.tolist()
            tbl = ax.table(cellText=cell_text,
                           rowLabels=[f"r={int(x)}" for x in piv.index],
                           colLabels=[f"a={a}" for a in piv.columns],
                           loc="center", cellLoc="center")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8)
            tbl.scale(1, 1.4)
        plt.tight_layout()
        plt.savefig(TOP_PNG, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {os.path.basename(TOP_PNG)}")

    # ---- Plain-English verdict ----
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    fr = n_flips / len(flips_df)
    if fr >= 0.3:
        print(f"  {fr:.0%} of (dataset,alpha,ratio) cells have a different cost-optimal")
        print(f"  method than the AUPRC-optimal one. AUPRC ranking IS misleading at")
        print(f"  realistic FN/FP cost ratios - report cost-sensitive results in your")
        print(f"  paper alongside AUPRC.")
    elif fr > 0:
        print(f"  Only {fr:.0%} of cells flip. AUPRC ranking is mostly aligned with")
        print(f"  cost-optimal ranking, but worth reporting both.")
    else:
        print(f"  No flips. AUPRC ranking matches cost-optimal ranking across all")
        print(f"  swept cost ratios. AUPRC alone is a defensible headline metric here.")


if __name__ == "__main__":
    main()

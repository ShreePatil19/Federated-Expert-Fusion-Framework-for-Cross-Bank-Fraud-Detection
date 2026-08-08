"""
Pool the 3-part IBM sweep (seeds {0,42} + {1,2} + {3}), reconcile against the
paper draft, generate the comparison charts and the summary CSVs consumed by
IBM_ANALYSIS.md.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
PARTS = [ROOT / "part1", ROOT / "part2", ROOT / "part3"]
CHARTS = ROOT / "charts"
CHARTS.mkdir(exist_ok=True)

EXPECTED_SEEDS = {0, 42, 1, 2, 3}
ALPHAS = [0.05, 0.1, 0.5]

MOE = ["moe_static", "moe_performance", "moe_confidence", "moe_typology_aware"]
FL  = ["fedavg", "fedprox", "fednova", "persfl"]
ML  = ["xgb", "lgbm", "catboost"]
FAMILY = {**{s: "MoE" for s in MOE}, **{s: "FL" for s in FL}, **{s: "ML" for s in ML}}
STRATEGIES = MOE + FL + ML

# ------------------------------------------------------------------ pooling
def load_multiseed() -> pd.DataFrame:
    frames = []
    for p in PARTS:
        f = p / "all_benchmarks_multiseed.csv"
        df = pd.read_csv(f)
        df["_part"] = p.name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    seeds = set(df["seed"].unique())
    missing = EXPECTED_SEEDS - seeds
    extra = seeds - EXPECTED_SEEDS
    print(f"[pool] rows={len(df)} seeds={sorted(seeds)} missing={sorted(missing)} extra={sorted(extra)}")
    dup = df.groupby(["strategy", "alpha", "seed"]).size()
    if (dup > 1).any():
        print("[pool] WARNING duplicate (strategy, alpha, seed) rows:")
        print(dup[dup > 1])
    return df

def check_centralised() -> pd.DataFrame:
    frames = []
    for p in PARTS:
        df = pd.read_csv(p / "a2_centralised_results.csv")
        df["_part"] = p.name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    key = ["strategy", "model_type", "dataset"]
    drift = df.groupby(key)["auprc"].agg(["min", "max", "mean", "std", "count"])
    drift["range"] = drift["max"] - drift["min"]
    max_range = drift["range"].max()
    print(f"[central] max AUPRC drift across parts = {max_range:.6f}")
    if max_range > 1e-6:
        print("[central] WARNING baselines drifted across parts:")
        print(drift)
    else:
        print("[central] OK — centralised baselines identical across parts, using part1 as canonical.")
    drift.to_csv(ROOT / "central_drift.csv")
    return df[df["_part"] == "part1"].copy()

# ------------------------------------------------------------------ per-cell stats
def per_cell_stats(df: pd.DataFrame, metric: str = "auprc") -> pd.DataFrame:
    g = df.groupby(["strategy", "alpha"])[metric].agg(["mean", "std", "count"])
    g = g.rename(columns={"mean": f"{metric}_mean", "std": f"{metric}_std", "count": "n_seeds"})
    return g.reset_index()

def wilcoxon_families(df: pd.DataFrame) -> pd.DataFrame:
    """Per-alpha Wilcoxon: MoE_mean vs FL_mean per seed."""
    rows = []
    for alpha in ALPHAS:
        sub = df[df["alpha"] == alpha]
        pivot = sub.pivot_table(index="seed", columns="strategy", values="auprc", aggfunc="mean")
        moe_no_oracle = ["moe_static", "moe_performance", "moe_confidence"]
        moe_all       = MOE
        fl_all        = FL
        ml_all        = ML
        for label, moe_cols in [("MoE_no_oracle", moe_no_oracle), ("MoE_all", moe_all)]:
            for other_label, other_cols in [("FL", fl_all), ("ML", ml_all)]:
                if not all(c in pivot.columns for c in moe_cols + other_cols):
                    continue
                a = pivot[moe_cols].mean(axis=1)
                b = pivot[other_cols].mean(axis=1)
                if len(a) < 3 or (a - b).abs().sum() == 0:
                    stat = float("nan"); p = float("nan")
                else:
                    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
                    stat = res.statistic; p = res.pvalue
                d = (a.mean() - b.mean())
                rows.append({
                    "alpha": alpha, "test": f"{label} vs {other_label}",
                    "n_seeds": int(len(a)),
                    "moe_mean": round(a.mean(), 5),
                    "other_mean": round(b.mean(), 5),
                    "delta_mean": round(d, 5),
                    "W": stat, "p": p,
                })
    out = pd.DataFrame(rows)
    return out

def wilcoxon_vs_fedavg(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for alpha in ALPHAS:
        sub = df[df["alpha"] == alpha]
        pivot = sub.pivot_table(index="seed", columns="strategy", values="auprc", aggfunc="mean")
        if "fedavg" not in pivot.columns:
            continue
        base = pivot["fedavg"]
        for strat in [s for s in STRATEGIES if s != "fedavg" and s in pivot.columns]:
            v = pivot[strat]
            diff = v - base
            if len(v) < 3 or diff.abs().sum() == 0:
                W = float("nan"); p = float("nan")
            else:
                res = wilcoxon(v, base, zero_method="wilcox", alternative="two-sided")
                W = res.statistic; p = res.pvalue
            rows.append({
                "alpha": alpha, "strategy": strat, "n_seeds": int(len(v)),
                "mean_delta_vs_fedavg": round(diff.mean(), 5),
                "W": W, "p": p,
            })
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ charts
def chart_alpha_sweep(stats: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(ALPHAS))
    colors = {
        **{s: plt.cm.Purples(0.4 + i * 0.15) for i, s in enumerate(MOE)},
        **{s: plt.cm.Blues(0.4 + i * 0.15)   for i, s in enumerate(FL)},
        **{s: plt.cm.Oranges(0.4 + i * 0.2)  for i, s in enumerate(ML)},
    }
    markers = {"MoE": "s", "FL": "o", "ML": "^"}
    for strat in STRATEGIES:
        sub = stats[stats["strategy"] == strat].set_index("alpha").reindex(ALPHAS)
        y = sub["auprc_mean"].values
        e = sub["auprc_std"].values
        ax.errorbar(
            x, y, yerr=e,
            marker=markers[FAMILY[strat]],
            color=colors[strat],
            label=strat,
            linewidth=1.5, capsize=3, alpha=0.9,
        )
    ax.set_xticks(x); ax.set_xticklabels([f"alpha={a}" for a in ALPHAS])
    ax.set_ylabel("AUPRC (mean ± std, 5 seeds)")
    ax.set_title("IBM HI-Small: AUPRC vs Dirichlet α — pooled 5-seed sweep")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=140); plt.close(fig)

def chart_seed_scatter(df: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    for ax, alpha in zip(axes, ALPHAS):
        sub = df[df["alpha"] == alpha]
        pivot = sub.pivot_table(index="seed", columns="strategy", values="auprc", aggfunc="mean")
        cols = [c for c in STRATEGIES if c in pivot.columns]
        data = [pivot[c].dropna().values for c in cols]
        bp = ax.boxplot(data, tick_labels=cols, widths=0.6, patch_artist=True, showmeans=True)
        for patch, c in zip(bp["boxes"], cols):
            fam = FAMILY[c]
            color = {"MoE": "#8e44ad", "FL": "#2980b9", "ML": "#e67e22"}[fam]
            patch.set_facecolor(color); patch.set_alpha(0.35)
        ax.set_title(f"α = {alpha}")
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", rotation=60)
    axes[0].set_ylabel("AUPRC (per seed)")
    fig.suptitle("IBM HI-Small: AUPRC per seed by strategy — 5-seed distribution", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)

def chart_family_means(df: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(9, 5))
    rows = []
    for alpha in ALPHAS:
        sub = df[df["alpha"] == alpha]
        for fam, members in [("MoE (no oracle)", ["moe_static","moe_performance","moe_confidence"]),
                             ("MoE-TypAware (oracle)", ["moe_typology_aware"]),
                             ("FL",  FL), ("ML (local)", ML)]:
            sel = sub[sub["strategy"].isin(members)]
            rows.append({"alpha": alpha, "family": fam,
                         "mean": sel["auprc"].mean(),
                         "std":  sel["auprc"].std(ddof=1),
                         "n":    len(sel)})
    fam_df = pd.DataFrame(rows)
    width = 0.2
    x = np.arange(len(ALPHAS))
    fams = ["FL", "ML (local)", "MoE (no oracle)", "MoE-TypAware (oracle)"]
    colors = ["#2980b9", "#e67e22", "#8e44ad", "#c0392b"]
    for i, (fam, color) in enumerate(zip(fams, colors)):
        sub = fam_df[fam_df["family"] == fam].set_index("alpha").reindex(ALPHAS)
        ax.bar(x + (i - 1.5) * width, sub["mean"].values, width, yerr=sub["std"].values,
               label=fam, color=color, alpha=0.85, capsize=3)
    ax.set_xticks(x); ax.set_xticklabels([f"alpha={a}" for a in ALPHAS])
    ax.set_ylabel("AUPRC (family mean, all seeds × members)")
    ax.set_title("IBM HI-Small: family-level AUPRC by α")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=140); plt.close(fig)
    fam_df.to_csv(ROOT / "family_means.csv", index=False)

def chart_collapse_map(df: pd.DataFrame, out: Path):
    """Which strategies hit F1 = 0 in any seed at each alpha? Paper's key claim on IBM."""
    fig, ax = plt.subplots(figsize=(9, 5))
    strategies = STRATEGIES
    grid = np.zeros((len(strategies), len(ALPHAS)))
    for i, s in enumerate(strategies):
        for j, a in enumerate(ALPHAS):
            sub = df[(df["strategy"] == s) & (df["alpha"] == a)]
            grid[i, j] = (sub["f1"] == 0).sum()
    im = ax.imshow(grid, cmap="Reds", aspect="auto", vmin=0, vmax=5)
    ax.set_xticks(range(len(ALPHAS))); ax.set_xticklabels([f"alpha={a}" for a in ALPHAS])
    ax.set_yticks(range(len(strategies))); ax.set_yticklabels(strategies)
    for i in range(len(strategies)):
        for j in range(len(ALPHAS)):
            ax.text(j, i, f"{int(grid[i,j])}/5", ha="center", va="center",
                    color="white" if grid[i,j] > 2 else "black", fontsize=9)
    ax.set_title("IBM HI-Small: seeds with F1 = 0 (out of 5) — collapse map")
    fig.colorbar(im, ax=ax, label="seeds collapsed")
    fig.tight_layout()
    fig.savefig(out, dpi=140); plt.close(fig)
    return grid

# ------------------------------------------------------------------ gate typology
def gate_typology() -> pd.DataFrame:
    frames = []
    for p in PARTS:
        df = pd.read_csv(p / "a1_gate_summary.csv")
        df["_part"] = p.name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    # For each gate × alpha, check whether top_expert is consistent across parts
    stab = df.groupby(["gate", "alpha"])["top_expert"].agg(lambda s: s.value_counts().to_dict())
    stab.to_csv(ROOT / "gate_stability.csv")
    return df

# ------------------------------------------------------------------ cost / ranking flips
def cost_and_flips() -> tuple[pd.DataFrame, pd.DataFrame]:
    cost_frames, flip_frames = [], []
    for p in PARTS:
        c = pd.read_csv(p / "a4_cost_results.csv"); c["_part"] = p.name; cost_frames.append(c)
        f = pd.read_csv(p / "a4_cost_ranking_flips.csv"); f["_part"] = p.name; flip_frames.append(f)
    cost = pd.concat(cost_frames, ignore_index=True)
    flips = pd.concat(flip_frames, ignore_index=True)
    return cost, flips

# ------------------------------------------------------------------ main
def main():
    df = load_multiseed()
    df.to_csv(ROOT / "ibm_pooled_multiseed.csv", index=False)

    central = check_centralised()
    print("[central] canonical numbers (part1):")
    print(central[["strategy", "dataset", "auprc", "f1", "precision", "recall"]].to_string(index=False))

    stats = per_cell_stats(df, "auprc")
    stats.to_csv(ROOT / "auprc_per_cell.csv", index=False)
    print("\n[stats] AUPRC mean±std per (strategy, alpha):")
    print(stats.pivot(index="strategy", columns="alpha", values="auprc_mean").round(4).to_string())

    wf = wilcoxon_families(df); wf.to_csv(ROOT / "wilcoxon_family.csv", index=False)
    wa = wilcoxon_vs_fedavg(df); wa.to_csv(ROOT / "wilcoxon_vs_fedavg.csv", index=False)
    print("\n[wilcoxon] families:"); print(wf.to_string(index=False))

    chart_alpha_sweep(stats, CHARTS / "alpha_sweep_auprc.png")
    chart_seed_scatter(df, CHARTS / "seed_distribution.png")
    chart_family_means(df, CHARTS / "family_means.png")
    grid = chart_collapse_map(df, CHARTS / "collapse_map.png")
    print("\n[collapse] F1=0 seed count grid (rows=strategy, cols=alpha):")
    print(pd.DataFrame(grid, index=STRATEGIES, columns=[f"alpha={a}" for a in ALPHAS]))

    gate = gate_typology()
    print("\n[gate] top_expert per (gate, alpha, part):")
    print(gate[["gate", "alpha", "top_expert", "top_expert_mean_weight", "_part"]].to_string(index=False))

    cost, flips = cost_and_flips()
    print(f"\n[cost] rows={len(cost)}  flips_rows={len(flips)}")
    cost.to_csv(ROOT / "cost_pooled.csv", index=False)
    flips.to_csv(ROOT / "cost_flips_pooled.csv", index=False)
    print("[cost] cost-optimal strategy per (alpha, part):")
    if "best_strategy" in cost.columns:
        print(cost.groupby(["alpha", "_part"])["best_strategy"].value_counts())
    else:
        print(cost.head(3).to_string(index=False))

    print("\n[done] outputs in", ROOT)

if __name__ == "__main__":
    main()

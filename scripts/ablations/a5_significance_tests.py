"""
Significance testing for the FL + MoE cross-bank fraud detection benchmark.

Re-runs Friedman + Nemenyi post-hoc on the current (August) seeded results.

Scope notes that matter for interpretation:
  * FedNova is EXCLUDED. It was run in the original sweep but is out of scope
    for the paper. Dropping it changes the method count k, which changes the
    Nemenyi critical difference, so ranks here are NOT comparable to any
    earlier report that included FedNova.
  * moe_typology_aware is an ORACLE gate (uses privileged typology labels at
    inference). It is reported separately and excluded from the deployable
    comparison.
  * The cross-dataset sweep is single-seed (42) with 9 (dataset, alpha) blocks.
    Friedman over 9 blocks is valid as a within-condition ranking but is
    underpowered; it is not a seed-variance claim.

Usage:
    python scripts/ablations/a5_significance_tests.py \
        --input  results/combined/all_benchmarks_seed42.csv \
        --outdir results/statistics
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

EXCLUDED_STRATEGIES = ("fednova",)
ORACLE_STRATEGIES = ("moe_typology_aware",)

FAMILY = {
    "fedavg": "FL", "fedprox": "FL", "persfl": "FL", "fednova": "FL",
    "xgb": "ML", "lgbm": "ML", "catboost": "ML",
    "moe_static": "MoE", "moe_performance": "MoE", "moe_confidence": "MoE",
    "moe_typology_aware": "MoE-oracle",
}

# Studentized range q_0.05 / sqrt(2), infinite df, indexed by number of methods.
NEMENYI_Q05 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
    8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268,
}

DEFAULT_BLOCK_KEYS = ["dataset", "alpha"]


def load_matrix(path: Path, metric: str, block_keys: list[str]) -> pd.DataFrame:
    """Return a (block x strategy) matrix of the metric, with FedNova dropped."""
    df = pd.read_csv(path)
    missing = {"strategy", metric, *block_keys} - set(df.columns)
    if missing:
        raise SystemExit(f"{path} is missing required columns: {sorted(missing)}")

    df = df[~df["strategy"].isin(EXCLUDED_STRATEGIES)].copy()

    # Average over any replication not named in block_keys so each cell is scalar.
    matrix = df.pivot_table(
        index=block_keys, columns="strategy", values=metric, aggfunc="mean"
    )

    incomplete = matrix.columns[matrix.isna().any()].tolist()
    if incomplete:
        raise SystemExit(
            "These strategies are missing cells and would bias the ranking: "
            f"{incomplete}. Fill or drop them before testing."
        )
    return matrix


def friedman(matrix: pd.DataFrame) -> dict:
    """Friedman test treating rows as blocks. Ranks: 1 = best (highest metric)."""
    ranks = matrix.rank(axis=1, ascending=False)
    n_blocks, k = matrix.shape
    stat, p = stats.friedmanchisquare(*[matrix[c].to_numpy() for c in matrix.columns])

    # Iman-Davenport F correction: Friedman's chi-square is conservative.
    if n_blocks * (k - 1) - stat != 0:
        f_stat = ((n_blocks - 1) * stat) / (n_blocks * (k - 1) - stat)
        p_f = stats.f.sf(f_stat, k - 1, (k - 1) * (n_blocks - 1))
    else:
        f_stat, p_f = float("nan"), float("nan")

    return {
        "mean_ranks": ranks.mean().sort_values(),
        "n_blocks": n_blocks,
        "k": k,
        "chi2": stat,
        "p_chi2": p,
        "f_stat": f_stat,
        "p_f": p_f,
    }


def nemenyi_cd(k: int, n_blocks: int) -> float:
    if k not in NEMENYI_Q05:
        raise SystemExit(f"No tabulated Nemenyi q for k={k}")
    return NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6.0 * n_blocks))


def _maximal_cliques(values: list[float], cd: float) -> list[tuple[int, int]]:
    """Maximal runs of consecutive methods whose rank spread is within CD."""
    k = len(values)
    spans: list[tuple[int, int]] = []
    for i in range(k):
        j = i
        while j + 1 < k and values[j + 1] - values[i] <= cd:
            j += 1
        if j > i:
            spans.append((i, j))
    # Drop any span fully contained in another
    return [s for s in spans
            if not any(o != s and o[0] <= s[0] and s[1] <= o[1] for o in spans)]


def plot_cd(mean_ranks: pd.Series, cd: float, out: Path, title: str) -> None:
    """Demsar critical-difference diagram (best rank on the left)."""
    ranks = mean_ranks.sort_values()
    names, values = list(ranks.index), [float(v) for v in ranks.values]
    k = len(names)

    lo = np.floor(min(values)) - 0.4
    hi = np.ceil(max(values)) + 0.4
    left = [i for i in range(k) if i < (k + 1) // 2]
    right = [i for i in range(k) if i >= (k + 1) // 2]
    rows = max(len(left), len(right))

    ROW = 1.0                       # vertical gap between leader lines
    cliques = _maximal_cliques(values, cd)
    clique_band = 0.34 * len(cliques) + 0.25
    depth = clique_band + rows * ROW + 0.6

    fig_h = 0.34 * rows + 1.9
    fig, ax = plt.subplots(figsize=(9.5, fig_h))
    ax.set_xlim(lo, hi)
    ax.set_ylim(-depth, 1.5)
    ax.axis("off")                  # rank 1 sits at the left edge

    # Rank axis
    ax.plot([lo, hi], [0, 0], "k-", lw=1.1)
    for tick in np.arange(np.ceil(lo), np.floor(hi) + 1):
        ax.plot([tick, tick], [0, 0.11], "k-", lw=1.0)
        ax.text(tick, 0.17, f"{int(tick)}", ha="center", va="bottom", fontsize=9)

    # CD ruler, anchored at the best rank
    x0 = min(values)
    ax.plot([x0, x0 + cd], [0.82, 0.82], "k-", lw=1.8)
    for x in (x0, x0 + cd):
        ax.plot([x, x], [0.74, 0.90], "k-", lw=1.8)
    ax.text(x0 + cd / 2, 0.96, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=10)

    # Leader lines
    for row, i in enumerate(left):
        y = -(clique_band + (row + 1) * ROW)
        ax.plot([values[i], values[i]], [0, y], "k-", lw=0.9)
        ax.plot([values[i], lo], [y, y], "k-", lw=0.9)
        ax.text(lo, y + 0.16, f"{names[i]}  ({values[i]:.2f})",
                ha="left", va="bottom", fontsize=9)
    for row, i in enumerate(reversed(right)):
        y = -(clique_band + (row + 1) * ROW)
        ax.plot([values[i], values[i]], [0, y], "k-", lw=0.9)
        ax.plot([values[i], hi], [y, y], "k-", lw=0.9)
        ax.text(hi, y + 0.16, f"({values[i]:.2f})  {names[i]}",
                ha="right", va="bottom", fontsize=9)

    # Clique bars stacked just under the axis
    for n, (i, j) in enumerate(cliques):
        y = -(0.25 + 0.34 * n)
        ax.plot([values[i] - 0.05, values[j] + 0.05], [y, y], "k-", lw=3.6,
                solid_capstyle="round")

    ax.set_title(title, fontsize=10.5, pad=14)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def family_wilcoxon(matrix: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Wilcoxon signed-rank between family means, deployable only."""
    fam_cols: dict[str, list[str]] = {}
    for col in matrix.columns:
        fam = FAMILY.get(col, "other")
        if fam == "MoE-oracle":
            continue
        fam_cols.setdefault(fam, []).append(col)

    fam_means = pd.DataFrame({f: matrix[c].mean(axis=1) for f, c in fam_cols.items()})

    rows = []
    names = sorted(fam_means.columns)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, y = fam_means[a].to_numpy(), fam_means[b].to_numpy()
            try:
                stat, p = stats.wilcoxon(x, y)
            except ValueError:
                stat, p = float("nan"), float("nan")
            rows.append({
                "family_a": a, "family_b": b,
                "mean_a": x.mean(), "mean_b": y.mean(),
                "median_diff": float(np.median(x - y)),
                "wins_a": int((x > y).sum()), "n": len(x),
                "wilcoxon_stat": stat, "p_value": p,
            })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--metric", default="auprc")
    ap.add_argument("--blocks", default=",".join(DEFAULT_BLOCK_KEYS),
                    help="Comma-separated columns defining a block, "
                         "e.g. 'dataset,alpha' or 'alpha,seed'")
    ap.add_argument("--label", default="", help="Title suffix for the CD figure")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    metric = args.metric
    block_keys = [c.strip() for c in args.blocks.split(",") if c.strip()]

    full = load_matrix(args.input, metric, block_keys)
    deployable = full.drop(columns=[c for c in ORACLE_STRATEGIES if c in full.columns])

    lines: list[str] = []
    w = lines.append
    w("=" * 78)
    w("FL + MoE cross-bank fraud detection - significance tests")
    w("=" * 78)
    w(f"Input:   {args.input}")
    w(f"Metric:  {metric}")
    w(f"Blocks:  {full.shape[0]} ({' x '.join(block_keys)})")
    w(f"Excluded: {', '.join(EXCLUDED_STRATEGIES)} (out of scope for the paper)")
    w(f"Oracle (reported separately): {', '.join(ORACLE_STRATEGIES)}")
    w("")
    w("Every (block, strategy) cell is a single run unless the input carries")
    w("multiple seeds, in which case cells are seed means. The blocks are the")
    w("unit of replication, so these tests rank methods within conditions and")
    w("do not make a seed-variance claim.")
    w("")

    for label, mat in (("ALL METHODS (oracle included)", full),
                       ("DEPLOYABLE ONLY (oracle excluded)", deployable)):
        res = friedman(mat)
        cd = nemenyi_cd(res["k"], res["n_blocks"])
        w("-" * 78)
        w(label)
        w("-" * 78)
        w(f"k = {res['k']} methods, N = {res['n_blocks']} blocks")
        w(f"Friedman chi2 = {res['chi2']:.4f}, p = {res['p_chi2']:.5f}")
        w(f"Iman-Davenport F = {res['f_stat']:.4f}, p = {res['p_f']:.5f}")
        w(f"Nemenyi CD (alpha=0.05) = {cd:.4f}")
        w("")
        w("Mean ranks (1 = best):")
        for name, rank in res["mean_ranks"].items():
            w(f"    {rank:6.3f}  {name}  [{FAMILY.get(name, '?')}]")
        w("")
        verdict = ("significant" if res["p_f"] < 0.05 else "NOT significant")
        w(f"Omnibus verdict at alpha=0.05: {verdict}.")
        if res["p_f"] >= 0.05:
            w("With no omnibus effect, the post-hoc CD groupings are descriptive only.")
        w("")

    # Artifacts from the deployable comparison
    res = friedman(deployable)
    cd = nemenyi_cd(res["k"], res["n_blocks"])
    res["mean_ranks"].rename("mean_rank").to_frame().assign(
        family=lambda d: d.index.map(FAMILY)
    ).to_csv(args.outdir / "friedman_ranks_deployable.csv")

    suffix = f" - {args.label}" if args.label else ""
    plot_cd(res["mean_ranks"], cd, args.outdir / "fig_cd_diagram.png",
            f"Critical difference, {metric.upper()}, N={res['n_blocks']} blocks"
            f" (FedNova and oracle excluded){suffix}")

    fam = family_wilcoxon(deployable)
    fam.to_csv(args.outdir / "wilcoxon_family.csv", index=False)

    w("-" * 78)
    w("FAMILY-LEVEL WILCOXON (deployable only, family means per block)")
    w("-" * 78)
    for _, r in fam.iterrows():
        w(f"  {r.family_a} vs {r.family_b}: "
          f"mean {r.mean_a:.4f} vs {r.mean_b:.4f}, "
          f"{r.wins_a}/{r.n} blocks won, p = {r.p_value:.5f}")
    w("")
    n = fam["n"].iloc[0] if len(fam) else 0
    if n and n <= 6:
        floor = stats.wilcoxon(np.arange(1, n + 1), np.zeros(n)).pvalue
        w(f"NOTE: with n = {n} blocks the smallest attainable Wilcoxon p is "
          f"{floor:.4f}. A monotone sweep cannot reach p < 0.05, so read these")
        w("as directional evidence, not significance.")
        w("")

    full[metric.upper()] = np.nan  # placeholder guard, dropped below
    full.drop(columns=[metric.upper()]).round(4).to_csv(
        args.outdir / f"{metric}_matrix.csv")

    report = args.outdir / "significance_report.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote: {report}")
    print(f"Wrote: {args.outdir / 'friedman_ranks_deployable.csv'}")
    print(f"Wrote: {args.outdir / 'wilcoxon_family.csv'}")
    print(f"Wrote: {args.outdir / 'fig_cd_diagram.png'}")
    print(f"Wrote: {args.outdir / f'{metric}_matrix.csv'}")


if __name__ == "__main__":
    main()

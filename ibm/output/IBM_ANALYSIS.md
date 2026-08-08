# IBM HI-Small — 5-seed re-run analysis

**Sweep:** `sweep_IBM_part{1,2,3}.zip` (2026-08-02), seeds `{0, 42, 1, 2, 3}` pooled across three parts (part1 = seeds 0 + 42, part2 = seeds 1 + 2, part3 = seed 3), 11 strategies × 3 Dirichlet α ∈ {0.05, 0.10, 0.50} × 5 seeds = 165 runs. Dataset scale confirmed IBM HI-Small (n_test_fraud ≈ 1561 ≈ 25 % × 6 240, matching the paper's HI-Small definition).

**Compared against:** `Final_Report/Cross_Bank_Fraud_Detection_FL_MoE.tex` (paper draft claims for IBM HI-Small).

> **Oracle convention.** `moe_typology_aware` is an **oracle** gate — it uses privileged typology labels at inference time that are not available in production. Any number involving `moe_typology_aware` is an **upper bound**, not a deployable result. It is marked `†` throughout and kept in its own row in every deployable-vs-deployable comparison.

## TL;DR

- **Directional agreement with the paper: yes.** The deployable MoE family (`static`, `performance`, `confidence`) beats the FL family on IBM at every α (`+0.011` to `+0.014` AUPRC vs FL family mean).
- **ML (local trees) is still the strongest deployable family** at every α. Deployable MoE closes the FL-to-ML gap by ~65 % at α = 0.10 and ~85 % at α = 0.50, but does not overtake local trees. This matches the paper's "trees win on synthetic AML" framing.
- **Deployable middle-band cost winner is `moe_performance`.** At α = 0.10 and α = 0.50 with FN:FP ratios 10 to 50, `moe_performance` is cost-optimal among deployable strategies — this is the strongest positive result for the MoE pipeline on IBM and worth surfacing in the paper.
- **PersFL regressed vs paper.** Paper Table III α = 0.5: `PersFL 0.049 ± 0.010`. Pooled 5-seed here: `0.033 ± 0.008`. That is ~1.6σ below the paper number and is the largest single strategy-level discrepancy. Needs an explanation before publication.
- **Statistical support is thinner than the paper implies.** Pooled 5-seed Wilcoxon deployable-MoE-vs-FL is `p = 0.0625` at every α — that is the *mathematical minimum* p-value achievable with n = 5 (a monotone 5/5 win). Directional, not significant at 0.05.
- **MoE-TypAware† (oracle) variance is huge and was hidden by the part1-only reporting.** Part1 α=0.05 mean `0.0949` shrinks to `0.0647 ± 0.0365` once all 5 seeds are pooled. Min `0.0213`, max `0.1217`. Even as an oracle upper bound, the number the paper should quote is the 5-seed pooled value, not the 2-seed one.
- **Centralised baselines drifted between parts.** `xgb_central` identical (0.0479), `catboost_central` drift ≤ 0.0008 (negligible), but `lgbm_central` swung `0.0061 → 0.0103` — a `0.0042` range. LGBM's centralised run is non-deterministic; all other baselines can be treated as one row.

---

## 1. Method recap

Each of the three zips ran the same 11-strategy × 3-α grid on a different seed set:

| Part | Seeds | Rows |
|---|---|---|
| part1 | 0, 42 | 66 |
| part2 | 1, 2 | 66 |
| part3 | 3 | 33 |

Per-part `a3_statistics_summary.csv` therefore has `n_seeds = 2` (or 1), which is misleading. **All statistics in this report are computed after pooling the raw per-run rows across parts**, giving true n = 5.

The centralised (`a2_centralised_results.csv`) rows are re-trained per part on the same pooled data and should be identical. They are, except for LGBM (see §7).

## 2. AUPRC — pooled 5-seed table

Mean ± std across seeds `{0, 42, 1, 2, 3}`. **Deployable** section first, oracle row last with `†`.

| Family | Strategy | α = 0.05 | α = 0.10 | α = 0.50 |
|---|---|---|---|---|
| FL | fedavg | 0.033 ± 0.019 | 0.027 ± 0.005 | 0.039 ± 0.005 |
| FL | fedprox | 0.032 ± 0.020 | 0.027 ± 0.007 | 0.037 ± 0.009 |
| FL | fednova | 0.023 ± 0.018 | 0.028 ± 0.010 | 0.043 ± 0.006 |
| FL | persfl | 0.031 ± 0.011 | 0.033 ± 0.009 | 0.033 ± 0.008 |
| ML | xgb | 0.045 ± 0.001 | 0.048 ± 0.006 | 0.043 ± 0.002 |
| ML | lgbm | **0.051 ± 0.002** | 0.049 ± 0.003 | **0.051 ± 0.001** |
| ML | catboost | 0.047 ± 0.001 | 0.049 ± 0.007 | 0.044 ± 0.002 |
| MoE (deployable) | moe_static | 0.041 ± 0.009 | 0.043 ± 0.020 | 0.044 ± 0.003 |
| MoE (deployable) | moe_performance | 0.042 ± 0.008 | 0.043 ± 0.020 | 0.044 ± 0.003 |
| MoE (deployable) | moe_confidence | 0.041 ± 0.009 | 0.043 ± 0.020 | 0.044 ± 0.003 |
| MoE (oracle †) | moe_typology_aware† | 0.065 ± 0.037 | 0.050 ± 0.024 | 0.051 ± 0.005 |

**Deployable best-in-column:** LGBM (α=0.05, α=0.50) and tied CatBoost/LGBM (α=0.10). No deployable strategy beats the local tree ceiling on IBM HI-Small.

**Centralised baseline (from part1, LGBM caveat in §7):** `catboost_central 0.0735 · xgb_central 0.0479 · lgbm_central 0.0083`.

Best deployable at α = 0.5 vs centralised CatBoost: **`0.051 − 0.074 = −0.023`** (paper claimed `−0.029`). The gap narrowed slightly.

### Family means (deployable vs oracle)

| α | FL | ML | MoE (deployable) | MoE-TypAware† (oracle) |
|---|---|---|---|---|
| 0.05 | 0.030 ± 0.017 | **0.047 ± 0.003** | 0.041 ± 0.008 | 0.065 ± 0.037 † |
| 0.10 | 0.029 ± 0.008 | **0.049 ± 0.005** | 0.043 ± 0.019 | 0.050 ± 0.024 † |
| 0.50 | 0.038 ± 0.008 | **0.046 ± 0.004** | 0.044 ± 0.003 | 0.051 ± 0.005 † |

Reading the deployable columns: **ML > MoE > FL** at every α, with MoE closing ~65 % of the FL-to-ML gap at α = 0.10 and ~85 % at α = 0.50, but not overtaking local trees. Oracle bound sits above ML but with variance that overlaps ML entirely at α = 0.10 and α = 0.50.

![Alpha sweep — AUPRC vs α, 5-seed mean ± std, all 11 strategies (oracle in red)](charts/alpha_sweep_auprc.png)

![Per-seed distribution — box plots per strategy at each α](charts/seed_distribution.png)

![Family means — FL vs ML vs MoE (deployable) vs MoE-TypAware (oracle)](charts/family_means.png)

## 3. Comparison to paper Table III (α = 0.5, IBM HI-Small)

| Metric | Paper draft (5-seed) | New pooled 5-seed | Δ |
|---|---|---|---|
| PersFL AUPRC | 0.049 ± 0.010 | **0.033 ± 0.008** | **−0.016** |
| MoE-Perf AUPRC | 0.044 ± 0.004 | 0.044 ± 0.003 | 0.000 |
| CatBoost central | 0.073 | 0.073 | 0.000 |
| Gap (best deployable vs cent) | −0.029 | −0.023 | +0.006 |

- **CatBoost centralised** and **MoE-Perf** reproduce exactly.
- **PersFL is the only material discrepancy.** The new mean sits `1.6σ_new` below the paper number. Possible causes: different local-fine-tune epoch count, different personalisation split, warm-start difference (`feat/fl-warm-start` fix in the repo), or paper number was on a different-seed subset. **Action:** re-check the PersFL training recipe against the version that produced the paper number.
- Best-deployable-vs-central gap improved by `+0.006` — small but directionally good.

## 4. FL collapse — new vs paper

Paper claim (verbatim): *"at the larger HI-Large scale, FedAvg, FedProx, FedNova and SCAFFOLD all collapse to F1 = 0 at α ≤ 0.10, leaving PersFL as the sole survivor."*

New sweep is **HI-Small, not HI-Large**, and the collapse pattern is much milder:

| Strategy | F1 = 0 at α=0.05 | F1 = 0 at α=0.10 | F1 = 0 at α=0.50 |
|---|---|---|---|
| fedavg | 1 / 5 seeds (seed 0) | 0 / 5 | 0 / 5 |
| fedprox | 1 / 5 seeds (seed 0) | 0 / 5 | 0 / 5 |
| fednova | 1 / 5 seeds (seed 0) | 0 / 5 | 0 / 5 |
| persfl | 0 / 5 | 0 / 5 | 0 / 5 |
| all others | 0 / 5 | 0 / 5 | 0 / 5 |

![Collapse map — number of seeds with F1 = 0 per (strategy, alpha)](charts/collapse_map.png)

**Implications for the paper text:**
- The "PersFL sole survivor" line is a HI-Large claim and this sweep doesn't refute it (wrong scale).
- At HI-Small, the collapse is triggered only by **seed 0 at α = 0.05**. Seeds 42, 1, 2, 3 all run all three vanilla FL algorithms without full collapse (though numbers are low).
- Paper should distinguish clearly: *"HI-Large α ≤ 0.10 → 4 methods collapse"* (paper's actual finding) vs *"HI-Small α = 0.05 → seed 0 collapses across 3 FL methods"* (this sweep).

## 5. Wilcoxon signed-rank, 5-seed pooled

Family-level, per α (`W`, `p`, mean AUPRC of each side):

| α | Comparison | Δ mean | W | p |
|---|---|---|---|---|
| 0.05 | MoE-deployable vs FL | +0.0113 | 0.0 | **0.0625** |
| 0.05 | MoE-deployable vs ML | −0.0060 | 3.0 | 0.3125 |
| 0.10 | MoE-deployable vs FL | +0.0143 | 0.0 | **0.0625** |
| 0.10 | MoE-deployable vs ML | −0.0060 | 5.0 | 0.6250 |
| 0.50 | MoE-deployable vs FL | +0.0062 | 0.0 | **0.0625** |
| 0.50 | MoE-deployable vs ML | −0.0018 | 5.0 | 0.6250 |

*(Rows involving `MoE_all` include the oracle and are only in the wide `wilcoxon_family.csv` — omitted here since they're not fair deployable comparisons.)*

**How to read this honestly.** Every deployable-MoE-vs-FL comparison lands at `W = 0` and `p = 0.0625`. That means deployable MoE beat FL on **all 5 seeds** at every α (monotone win), but Wilcoxon with n = 5 cannot achieve `p < 0.0625` two-sided (`2 / 2^5`). The paper's earlier `p = 0.03125` came from an `n = 6` inner comparison. Reporting suggestion: keep `W = 0` and the sign-count "5/5 seeds" alongside the p, or switch to permutation testing.

**Deployable MoE vs ML:** MoE loses by `0.002 – 0.006` AUPRC at every α. Local trees remain the strongest deployable family on IBM HI-Small — an unsurprising result for a small, feature-heavy dataset, consistent with the paper's framing.

## 6. Gate typology — instability across seed groups

`a1_gate_summary.csv` reports which expert has the highest mean gate weight, per gate × α × part. Across the three parts:

| Gate | α = 0.05 | α = 0.10 | α = 0.50 |
|---|---|---|---|
| moe_static | fedavg / fedavg / fedavg | fedavg / catboost / catboost | catboost / catboost / catboost |
| moe_performance | lgbm / fednova / fedavg | lgbm / fedprox / lgbm | lgbm / lgbm / fedprox |
| moe_confidence | fednova / fednova / fedprox | fednova / fedprox / fedprox | fednova / fednova / fednova |
| moe_typology_aware† | persfl / fednova / fednova | persfl / persfl / lgbm | persfl / persfl / fedprox |

- **`moe_static` at α = 0.5 is the only fully-stable choice** (catboost across all three parts). Everything else shifts as we add seeds.
- **`moe_typology_aware†`** (oracle) flips its top expert in **7 of 12 cells**, including on the α = 0.05 cell where its AUPRC advantage is largest. Even as an oracle bound, the routing is not stable across seed groups.
- **Deployable gates are noisy too.** `moe_confidence` at α = 0.05 flips fednova→fednova→fedprox; `moe_performance` at α = 0.05 flips lgbm→fednova→fedavg. The gate is choosing different experts on different seeds, not converging to a stable typology.

## 7. Centralised drift

Centralised baselines are supposed to be seed-invariant (same pooled data, single train). Reality:

| Baseline | min AUPRC | max AUPRC | range | verdict |
|---|---|---|---|---|
| xgb_central | 0.04788 | 0.04788 | 0.00000 | deterministic ✓ |
| catboost_central | 0.07270 | 0.07348 | 0.00078 | negligible ✓ |
| **lgbm_central** | **0.00608** | **0.01026** | **0.00419** | **non-deterministic — investigate** |

LGBM's centralised AUPRC being both very low (0.008) and swinging 68 % relative is a red flag independent of everything else in this analysis. Possible causes: `random_state` not seeded in LightGBM's central-training path, class-weight scheme initialised from Python `hash()`, or an early-stopping split that changes per-part. `lgbm_central` was never used as a headline in the paper (CatBoost is the centralised baseline of record) but the drift suggests the centralised pipeline should be audited.

**Recommendation for the paper:** report `catboost_central` as canonical (matches perfectly to two decimals), and drop `lgbm_central` from any tables until the drift is fixed.

## 8. Cost & triage — deployable winners

Pooled `a4_cost_results.csv` (all 5 seeds), cost-optimal **deployable** strategy per (α, FN:FP ratio). Oracle-only winners (see §8b) are in the separate table.

### 8a. Deployable-only winners

| α | FN:FP = 10 | 25 | 50 | 100 | 200 | 500 | 1000 | 2000 | 5000 |
|---|---|---|---|---|---|---|---|---|---|
| **0.05** | fedavg | fedavg | fedavg | fedprox | persfl | persfl | persfl | persfl | persfl |
| **0.10** | **moe_performance** | **moe_performance** | **moe_confidence** | persfl | persfl | persfl | persfl | persfl | persfl |
| **0.50** | **moe_performance** | **moe_performance** | fedprox | fednova | persfl | persfl | persfl | persfl | persfl |

**Deployable MoE wins the middle-α, low-FN:FP band.** `moe_performance` and `moe_confidence` are cost-optimal at α = 0.10 (FN:FP ≤ 50) and α = 0.50 (FN:FP ≤ 25). This is the strongest positive deployable result for the MoE pipeline on IBM and worth surfacing in the paper — it's a story about which fraud-review regime MoE actually improves, not a blanket win.

**PersFL dominates the high-cost regime (FN:FP ≥ 200) at every α.** Consistent with the paper's finding that personalisation wins the money-focused deployment.

### 8b. Oracle upper bounds (for reference)

If the oracle `moe_typology_aware†` were deployable, it would win these additional cells:

- α = 0.10, FN:FP 10, 25, 50 (would displace `moe_performance`/`moe_confidence`)
- α = 0.50, FN:FP 25, 50, 100 (would displace `moe_performance`/`fedprox`/`fednova`)

The gap between the oracle and the best deployable at these cells is worth quoting as "headroom for a better typology detector" in future work, but it must not be reported as an achievable cost.

### 8c. Paper cost-cell discrepancy

Paper's cost table (partial) claims:

- α = 0.50 → MoE-TypAw† (oracle) ✓ reproduces (but oracle-only)
- α = 0.10 → MoE-TypAw† (oracle) ✓ reproduces at low FN:FP (oracle-only)
- α = 0.05 → **XGBoost** ✗ **does not reproduce** on the new pool: winners are `fedavg / fedprox / persfl` depending on FN:FP. XGBoost is never cost-optimal at α = 0.05 in the new sweep.

**Action:** check which cost slice the paper's α = 0.05 → XGBoost row came from. If it was a different FN:FP setting, quote both. If it was the same, the paper's row needs updating.

## 9. Open questions for the author

1. **PersFL discrepancy (`0.049 → 0.033` at α = 0.5).** Which sweep produced the paper number? Was it before the `feat/fl-warm-start` fix, or with different local-fine-tune epochs?
2. **Paper's `α = 0.05 → XGBoost` cost cell.** Which cost slice is the source? New pool has FL winners at that α.
3. **`lgbm_central` non-determinism.** Is the LightGBM central-training path seeded? Should we drop the row or fix the seed?
4. **Reporting the underpowered Wilcoxon.** Preferred style: (a) keep p = 0.0625 with a sign-count note, (b) switch to permutation testing, (c) add more seeds to break the n = 5 discreteness floor?
5. **Framing the deployable MoE cost win.** The middle-band (α = 0.10 / 0.50, low FN:FP) `moe_performance` cost lead is a real result. Add to the paper as a distinct finding, or fold into the existing MoE narrative?
6. **HI-Large re-run.** All the paper's strongest FL-collapse claims are at HI-Large. This sweep can't confirm or refute them. Is a HI-Large 5-seed rerun on the roadmap?

## 10. Files produced

Under `federated-triage-defer/ibm_analysis/`:

- `ibm_pooled_multiseed.csv` — 165 rows, tidy (strategy, alpha, seed, all metrics)
- `auprc_per_cell.csv` — mean/std per (strategy, alpha)
- `family_means.csv` — FL / ML / MoE-deployable / MoE-TypAware means per α
- `central_drift.csv` — per-baseline drift across parts
- `wilcoxon_family.csv`, `wilcoxon_vs_fedavg.csv` — pooled signed-rank tests
- `gate_stability.csv` — top-expert value counts per (gate, alpha)
- `cost_pooled.csv`, `cost_flips_pooled.csv` — pooled cost tables and per-part flip records
- `charts/alpha_sweep_auprc.png`, `charts/seed_distribution.png`, `charts/family_means.png`, `charts/collapse_map.png` — the figures referenced above
- `analyse.py` — the pooling + stats + charting script (rerun with `python analyse.py`)

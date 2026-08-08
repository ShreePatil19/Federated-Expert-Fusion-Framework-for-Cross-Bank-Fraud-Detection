# A Federated Expert-Fusion Framework for Cross-Bank Fraud Detection

> Privacy-preserving fraud detection across multiple banks using Federated Learning with a Mixture-of-Experts gating mechanism. No raw transaction data ever leaves a client.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch)](https://pytorch.org)

---

## Overview

Traditional fraud detection requires pooling transaction data in a central server, which is legally and ethically problematic across separate financial institutions. This project implements a **Federated Learning (FL)** framework with **Mixture-of-Experts (MoE)** fusion where:

- Each bank trains a fraud detection model **locally on its own data**
- Only **model weights** are shared with a central aggregation server
- Raw transactions **never leave the originating institution**
- A **gating network** fuses expert predictions at inference time

The framework is benchmarked across **three real-world fraud datasets**, **three non-IID levels** (Dirichlet alpha in {0.05, 0.10, 0.50}), and **five random seeds** (0, 1, 2, 3, 42).

---

## Methods Compared

**Federated baselines:** FedAvg, FedProx, Per-FedAvg (personalized)

**Centralized baselines:** XGBoost, LightGBM, CatBoost

**MoE fusion variants:**

| Variant | Gating strategy |
|---------|----------------|
| `moe_static` | Fixed uniform expert weights |
| `moe_performance` | Weights by validation performance |
| `moe_confidence` | Weights by per-sample prediction confidence |
| `moe_typology_aware` | Conditioned on fraud typology (oracle at inference) |

---

## Datasets

| Dataset | Source | Notes |
|---------|--------|-------|
| **ULB Credit Card** | [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | 284,807 transactions, 0.17% fraud, 28 PCA features |
| **IBM AML** | IBM synthetic AML | Variants: HI/LI x Small/Medium/Large |
| **SAML** | Anti-money laundering | Typology-labelled transactions |

---

## Repository Structure

Each dataset has its own directory with `input/` (experiment notebooks) and `output/` (results).

```
.
+-- README.md
+-- .gitignore
|
+-- ULB/
|   +-- input/
|   |   +-- sweep_ULB.ipynb
|   +-- output/
|       +-- ulb_alpha{0.05,0.1,0.5}_seed{0,1,2,3,42}_benchmark.csv
|       +-- ulb_alpha{0.05,0.1,0.5}_seed{0,1,2,3,42}_fl_history.csv
|       +-- ulb_alpha{0.05,0.1,0.5}_benchmark_results.png
|       +-- all_benchmarks_combined*.csv
|       +-- a1-a4 ablation outputs + charts
|       +-- gate_weights_log.jsonl
|
+-- ibm/
|   +-- input/
|   |   +-- sweep_IBM_part{1,2,3}.ipynb
|   +-- output/
|       +-- part1/  (seeds 0, 42)
|       +-- part2/  (seeds 1, 2)
|       +-- part3/  (seed 3)
|       +-- charts/
|       +-- ibm_pooled_multiseed.csv
|       +-- IBM_ANALYSIS.md
|       +-- wilcoxon_*.csv, cost_*.csv, gate_stability.csv
|
+-- saml/
    +-- input/
    |   +-- moe-fl-saml-summary.ipynb
    |   +-- sweep_SAML_part{1,2}.ipynb
    +-- output/
        +-- saml_alpha{0.05,0.1,0.5}_seed{0,1,2,3,42}_benchmark.csv
        +-- saml_alpha{0.05,0.1,0.5}_seed{0,1,2,3,42}_fl_history.csv
        +-- saml_alpha0.5_benchmark_results.png
```

---

## Seed Coverage

All three datasets have full 5-seed coverage across all alpha levels.

| Dataset | Seeds | Alphas |
|---------|-------|--------|
| ULB Credit Card | 0, 1, 2, 3, 42 | 0.05, 0.10, 0.50 |
| IBM AML (HI-Small) | 0, 1, 2, 3, 42 | 0.05, 0.10, 0.50 |
| SAML | 0, 1, 2, 3, 42 | 0.05, 0.10, 0.50 |

---

## Key Results

Each `benchmark_*.csv` reports F1, precision, recall, AUPRC, MCC, F2, AP@k, typology coverage, specificity, FPR, client equity, worst/best bank F1, and collaboration gain.

Each `fl_history_*.csv` records per-round training history for the federated algorithms.

See `ibm/output/IBM_ANALYSIS.md` for the pooled multi-seed IBM analysis.

---

## Notes on Scope

- **FedNova** was run in the original sweep but is out of scope for the paper. It still appears as a row in the raw benchmark CSVs, which are kept as the unedited experimental record.
- **`moe_typology_aware` is an oracle gate.** It uses privileged typology labels at inference that are not available in production, so every number involving it is an upper bound, not a deployable result.

---

## References

- McMahan et al. (2017), *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg)
- Li et al. (2020), *Federated Optimization in Heterogeneous Networks* (FedProx)
- Fallah et al. (2020), *Personalized Federated Learning: A Meta-Learning Approach* (Per-FedAvg)
- Jacobs et al. (1991), *Adaptive Mixtures of Local Experts*
- Demsar (2006), *Statistical Comparisons of Classifiers over Multiple Data Sets*

# A Federated Expert-Fusion Framework for Cross-Bank Fraud Detection

> Privacy-preserving fraud detection across multiple banks using Federated Learning with a Mixture-of-Experts gating mechanism. No raw transaction data ever leaves a client.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

---

## Overview

Traditional fraud detection requires pooling transaction data in a central server, which is legally and ethically problematic across separate financial institutions. This project implements a **Federated Learning (FL)** framework with **Mixture-of-Experts (MoE)** fusion where:

- Each bank trains a fraud detection model **locally on its own data**
- Only **model weights** are shared with a central aggregation server
- Raw transactions **never leave the originating institution**
- A **gating network** fuses expert predictions at inference time

The framework is benchmarked across **three real-world fraud datasets**, **three non-IID levels**, and **five random seeds**.

---

## Architecture

```
                        +---------------------------+
                        |      GLOBAL SERVER        |
                        |  MoE Gating / Fusion      |
                        |  FL Aggregation           |
                        +-----+----------+----------+
                              |          |
              weights only    |          |    weights only
                  +-----------+          +-----------+
                  |                                  |
          +-------v--------+              +----------v-------+
          |  Bank Client 1 |              |  Bank Client N   |
          |  Local Model   |     ...      |  Local Model     |
          |  Local Data    |              |  Local Data      |
          +----------------+              +------------------+
             (non-IID Dirichlet partition per bank)
```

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

Datasets are **gitignored**. See [`data/README.md`](data/README.md) for download instructions.

**Non-IID levels:** Dirichlet alpha in {0.05, 0.10, 0.50}

**Seed coverage in the current (August) re-run:**

| Dataset | Seeds |
|---------|-------|
| IBM HI-Small | 0, 1, 2, 3, 42 |
| SAML | 42 (partial 0) |
| ULB | 42 |

SAML and ULB still need seeds 1 to 3 re-run to support a cross-dataset significance claim.

---

## Project Structure

```
.
+-- README.md
+-- CONTRIBUTING.md
+-- LICENSE
+-- requirements.txt
|
+-- notebooks/                            # Cross-dataset experiment notebooks
|   +-- alpha_sweep/
|   |   +-- moe_fl_alpha_sweep_main.ipynb    # Main experiment (all 3 datasets x 3 alphas)
|   +-- seed_runs/
|   |   +-- moe_fl_seed{0,1,2,3,42}.ipynb    # Reproducibility runs
|   +-- aggregation/
|       +-- multi_seed_aggregator.ipynb      # Aggregates seeds into combined results
|
+-- experiments/                          # Per-dataset experiments
|   +-- ulb_creditcard/
|   |   +-- results/                         # benchmark + fl_history per alpha
|   +-- ibm_aml/
|   |   +-- notebooks/                       # Per-variant alpha sweeps
|   |   +-- results/
|   |       +-- variants/                    # hi_small, hi_medium, hi_large, li_small, li_large
|   |       +-- multiseed_5x/                # 5-seed pooled re-run + cost/gate analysis
|   +-- saml/
|       +-- notebooks/                       # Per-algorithm notebooks
|       +-- results/
|
+-- results/                              # Aggregated cross-dataset results
|   +-- combined/
|   |   +-- all_benchmarks_seed42.csv        # Canonical headline results
|   +-- synthesis/                           # Pivots, winners, determinism check
|   +-- statistics/
|       +-- ibm_5seed/                       # Friedman + Nemenyi + Wilcoxon (significant)
|       +-- cross_dataset_seed42/            # Same tests, single seed (underpowered)
|
+-- scripts/
|   +-- ablations/                        # a1-a5 ablation and significance runners
|   +-- inference/                        # Trained-model inference
|   +-- reports/                          # Report + dashboard generation
|
+-- reports/
|   +-- documents/                        # research_report.pdf (seeded, canonical)
|   +-- figures/                          # Architecture diagrams
|
+-- paper/                                # SSI submission materials
|   +-- manuscript/
|   +-- figures/
|   +-- supplementary/
|
+-- demo/                                 # Demo launcher
+-- data/                                 # Datasets (gitignored)
```

---

## File Naming Convention

Result files drop the redundant dataset prefix (the folder already names the dataset):

```
experiments/<dataset>/results/
  benchmark_alpha0.05.csv        # Final metrics per method
  fl_history_alpha0.05.csv       # Per-round training history
  figures/benchmark_alpha0.05.png
```

Alpha is always two decimal places: `0.05`, `0.10`, `0.50`.

---

## Key Results

Canonical headline results: [`results/combined/all_benchmarks_seed42.csv`](results/combined/all_benchmarks_seed42.csv)

Full write-up: [`reports/documents/research_report.pdf`](reports/documents/research_report.pdf)

Each `benchmark_*.csv` reports F1, precision, recall, AUPRC, MCC, F2, AP@k, typology coverage, specificity, FPR, client equity, worst/best bank F1, and collaboration gain.

---

## Reproducing

```bash
pip install -r requirements.txt
```

1. Download datasets per [`data/README.md`](data/README.md)
2. Run `notebooks/alpha_sweep/moe_fl_alpha_sweep_main.ipynb` for the main sweep
3. Run `notebooks/seed_runs/moe_fl_seed*.ipynb` for reproducibility runs
4. Run `notebooks/aggregation/multi_seed_aggregator.ipynb` to combine
5. Run `scripts/ablations/a*.py` for ablation studies and significance tests

Seed-42 cells are byte-identical across independent reruns (see
[`results/synthesis/reproducibility.csv`](results/synthesis/reproducibility.csv), 9/9 cells matching).

---

## Statistical Significance

Re-run 2026-08-05 with FedNova excluded. See [`results/statistics/`](results/statistics/) for the full report.

| Analysis | Blocks | Verdict |
|----------|--------|---------|
| IBM HI-Small, 5 seeds | 15 (3 alpha x 5 seeds) | **Significant** (p < 0.00001) |
| Cross-dataset, seed 42 only | 9 (3 datasets x 3 alpha) | Not significant (p = 0.24) |

On IBM with 5 seeds, deployable MoE significantly beats the FL family (p = 0.0006); local trees still lead MoE but not significantly (p = 0.083).

The cross-dataset test is underpowered at one seed. **SAML and ULB still need their remaining seeds re-run** before a cross-dataset significance claim can be made.

---

## Notes on Scope

- **FedNova** was run in the original sweep but is out of scope. It is excluded from all statistical analysis, and no FedNova notebooks or model artifacts are included. It still appears as a row in the raw benchmark CSVs, which are kept as the unedited experimental record.
- **`moe_typology_aware` is an oracle gate.** It uses privileged typology labels at inference that are not available in production, so every number involving it is an upper bound, not a deployable result.
- Results here are the **August re-run**, which supersedes the April sweep. The numbers differ materially (for example ULB alpha=0.50 FedAvg moved from 0.843 to 0.771), so figures quoted from the April data need updating.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for team workflow and conventions.

---

## References

- McMahan et al. (2017) -- *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg)
- Li et al. (2020) -- *Federated Optimization in Heterogeneous Networks* (FedProx)
- Fallah et al. (2020) -- *Personalized Federated Learning: A Meta-Learning Approach* (Per-FedAvg)
- Jacobs et al. (1991) -- *Adaptive Mixtures of Local Experts*
- Demsar (2006) -- *Statistical Comparisons of Classifiers over Multiple Data Sets*

---

## License

MIT -- see [LICENSE](LICENSE) for details.

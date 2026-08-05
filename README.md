# A Federated Expert-Fusion Framework for Cross-Bank Fraud Detection

> Privacy-preserving fraud detection across multiple banks using Federated Learning with a Mixture-of-Experts gating mechanism. No raw transaction data ever leaves a client.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

---

## Overview

Traditional fraud detection requires pooling transaction data in a central server, which is legally and ethically problematic across separate financial institutions. This project implements a **Federated Learning (FL)** framework with **Mixture-of-Experts (MoE)** aggregation where:

- Each bank trains a fraud detection model **locally on its own data**
- Only **model weights** are shared with a central aggregation server
- Raw transactions **never leave the originating institution**
- A **learnable gating network** selects the best expert per sample at inference time

The framework is evaluated across **five FL aggregation strategies**, **four model backbones**, **three privacy mechanisms**, and **three real-world fraud datasets** with non-IID Dirichlet partitioning.

---

## Architecture

```
                        +---------------------------+
                        |      GLOBAL SERVER        |
                        |  MoE Gating Network       |
                        |  Expert Fusion / Agg.     |
                        |  Privacy Mechanism        |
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

## FL Algorithms

| Algorithm | Strategy | Key Idea |
|-----------|----------|----------|
| **FedAvg** | Averaging | Weighted average of client updates |
| **FedProx** | Proximal | Adds proximal term to handle heterogeneity |
| **SCAFFOLD** | Control variates | Corrects client drift with control variates |
| **Per-FedAvg** | Personalization | Meta-learning based personalized FL |
| **MOON** | Contrastive | Model-contrastive learning across clients |

## Model Backbones

| Model | Type | Notes |
|-------|------|-------|
| Logistic Regression | Linear | Baseline |
| MLP | Neural | Dense(64) -> Dense(32) -> Sigmoid |
| ResNet (Tabular) | Deep | Residual connections for tabular data |
| TabNet | Attention | Attentive feature selection |
| XGBoost + Neural | Hybrid | XGBoost leaf embeddings fed into neural classifier |

## Privacy Mechanisms

| Mechanism | Description |
|-----------|-------------|
| **Differential Privacy (DP)** | Calibrated Gaussian noise on aggregated weights |
| **Gradient Sparsification** | Top-k gradient compression to reduce leakage surface |
| **No DP (baseline)** | Unprotected baseline for comparison |

---

## Datasets

| Dataset | Source | Transactions | Fraud Rate | Features |
|---------|--------|-------------|------------|----------|
| **ULB Credit Card** | [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | 284,807 | 0.17% | 28 PCA + Amount + Time |
| **IBM AML** | IBM | Multiple variants (S/M/L) | Varies | Synthetic AML transactions |
| **SAML** | Proprietary | -- | -- | Anti-money laundering features |

All datasets are **gitignored**. See [`data/README.md`](data/README.md) for download instructions.

---

## Project Structure

```
.
+-- README.md
+-- LICENSE
+-- requirements.txt
+-- .gitignore
+-- CONTRIBUTING.md
|
+-- src/                               # Core framework
|   +-- __init__.py
|   +-- data_utils.py                  # Data loading, EDA, Dirichlet partitioning
|   +-- federated_learning.py          # FL engine, server, client
|   +-- models/                        # Model definitions
|   |   +-- logistic_regression.py
|   |   +-- mlp.py
|   |   +-- resnet_tabular.py
|   |   +-- tabnet.py
|   +-- fl_algorithms/                 # FL aggregation strategies
|   |   +-- fedavg.py
|   |   +-- fedprox.py
|   |   +-- scaffold.py
|   |   +-- persfl.py
|   |   +-- moon.py
|   +-- privacy/                       # Privacy mechanisms
|       +-- differential_privacy.py
|       +-- sparsification.py
|
+-- notebooks/                         # Experiment notebooks (numbered)
|   +-- 01_exploration/                # EDA and data analysis
|   +-- 02_fl_algorithms/              # One notebook per FL algorithm
|   +-- 03_moe_experiments/            # Mixture-of-Experts experiments
|   +-- 04_alpha_sweep/                # Dirichlet alpha sweep per dataset
|   +-- 05_benchmarks/                 # Long-epoch convergence checks
|
+-- experiments/                       # Per-dataset experiment folders
|   +-- ulb_creditcard/                # ULB Kaggle Credit Card
|   |   +-- notebooks/
|   |   +-- results/
|   |   +-- README.md
|   +-- ibm_aml/                       # IBM AML (all variants)
|   |   +-- notebooks/
|   |   +-- results/
|   |   +-- README.md
|   +-- saml/                          # SAML dataset
|       +-- notebooks/
|       +-- results/
|       +-- README.md
|
+-- results/                           # Aggregated experiment results
|   +-- fl_lr/                         # FL + Logistic Regression (CSV, JSON)
|   +-- fl_mlp/                        # FL + MLP (CSV, JSON, checkpoints)
|   +-- moe/                           # MOE experiment outputs
|   |   +-- v1_initial/
|   |   +-- v2_validation/
|   |   +-- v3_merged/                 # <-- Final research results
|   |   +-- v4_trial/
|   |   +-- v5_train_test/
|   |   +-- v6_lgbm/
|   +-- alpha_sweep/                   # Per-dataset alpha sweep
|   |   +-- raw_benchmarks/
|   |   +-- combined/
|   |   +-- statistics/
|   +-- seed_runs/                     # Reproducibility runs (seeds 0-3, 42)
|
+-- scripts/                           # Standalone training & utility scripts
|   +-- training/                      # Model training scripts
|   +-- visualization/                 # Plotting and dashboard scripts
|   +-- reports/                       # Report generation scripts
|
+-- reports/                           # Generated outputs
|   +-- figures/                       # Publication-quality figures
|   +-- dashboards/                    # Interactive HTML dashboards
|   +-- documents/                     # PDF / DOCX reports
|
+-- paper/                             # Publication materials (SSI submission)
|   +-- manuscript/                    # LaTeX / Word source files
|   +-- figures/                       # Camera-ready figures
|   +-- supplementary/                 # Supplementary materials
|
+-- demo/                              # Live demo launcher
|
+-- data/                              # Datasets (gitignored)
    +-- README.md                      # Download and placement instructions
```

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/ShreePatil19/Federated-Expert-Fusion-Framework-for-Cross-Bank-Fraud-Detection.git
cd Federated-Expert-Fusion-Framework-for-Cross-Bank-Fraud-Detection
pip install -r requirements.txt
```

### 2. Add datasets

See [`data/README.md`](data/README.md) for download links and placement instructions.

### 3. Run experiments

```bash
# Run the main FL pipeline
python main.py --data data/creditcard.csv --alpha 0.5

# With synthetic data (no download needed)
python main.py --synthetic
```

---

## Key Concepts

### Non-IID Data Partitioning

Different banks see different fraud profiles. We simulate this using **Dirichlet sampling** with parameter alpha:

```
alpha = 0.05  -->  extremely non-IID (each bank sees mostly one class)
alpha = 0.1   -->  strongly non-IID (realistic)
alpha = 0.5   -->  moderately heterogeneous
alpha -> inf  -->  IID (all banks see the same distribution)
```

### Mixture-of-Experts (MoE) Gating

Instead of a single aggregated model, the MoE gating network learns to route each input sample to the best-performing expert (FL algorithm + backbone combination), yielding a **fusion model** that outperforms any single strategy.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for team workflow, branch naming conventions, and how to add experiment results.

---

## Team

| Member | Focus Area |
|--------|------------|
| Shreeshailya Patil | FL framework, MoE fusion, ULB experiments |
| Yike | IBM AML dataset experiments |
| Nicholas | Reporting and analysis |

---

## References

- McMahan et al. (2017) -- *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg)
- Li et al. (2020) -- *Federated Optimization in Heterogeneous Networks* (FedProx)
- Karimireddy et al. (2020) -- *SCAFFOLD: Stochastic Controlled Averaging for FL*
- Fallah et al. (2020) -- *Personalized Federated Learning with Moreau Envelopes* (Per-FedAvg)
- Li et al. (2021) -- *Model-Contrastive Federated Learning* (MOON)
- Dwork & Roth (2014) -- *The Algorithmic Foundations of Differential Privacy*

---

## License

MIT -- see [LICENSE](LICENSE) for details.

# ULB Credit Card Fraud Experiments

**Dataset**: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Experiments

| Experiment | FL Algorithm | Model | Privacy | Status |
|------------|-------------|-------|---------|--------|
| FedAvg + LR | FedAvg | Logistic Regression | DP / NoDP / Sparsification | Done |
| FedAvg + MLP | FedAvg | MLP | DP / NoDP / Sparsification | Done |
| FedProx + MLP | FedProx | MLP | DP / NoDP / Sparsification | Done |
| SCAFFOLD + TabNet | SCAFFOLD | TabNet | -- | Done |
| Per-FedAvg | Per-FedAvg | MLP | DP / NoDP / Sparsification | Done |
| MOON + XGBoost | MOON | XGBoost + Neural | -- | Done |
| MoE Fusion | All | All | -- | Done |
| Alpha Sweep | All | MLP | -- | Done |

## Results

Place CSV results, benchmark plots, and summary JSONs in `results/`.

# ULB Credit Card Fraud

**Dataset**: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
284,807 transactions, 492 fraudulent (0.17%), 28 PCA features + Amount + Time.

## Notebook

Covered by the shared cross-dataset sweep:
[`notebooks/alpha_sweep/moe_fl_alpha_sweep_main.ipynb`](../../notebooks/alpha_sweep/moe_fl_alpha_sweep_main.ipynb)

## Results

| File | Contents |
|------|----------|
| `results/benchmark_alpha{0.05,0.10,0.50}.csv` | Final metrics per method |
| `results/fl_history_alpha{0.05,0.10,0.50}.csv` | Per-round FL training history |
| `results/figures/benchmark_alpha*.png` | Benchmark comparison plots |

Seed 42 is the canonical run. Additional seeds in [`results/seed_runs/`](../../results/seed_runs/).

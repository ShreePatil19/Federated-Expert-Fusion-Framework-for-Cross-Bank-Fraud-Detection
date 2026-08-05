# SAML

**Dataset**: SAML anti-money laundering dataset with fraud typology labels.

Typology labels are what make the `moe_typology_aware` gating variant possible.

## Notebooks

| Notebook | FL algorithm |
|----------|-------------|
| `notebooks/fedavg.ipynb` | FedAvg |
| `notebooks/fedprox.ipynb` | FedProx |
| `notebooks/persfl.ipynb` | Per-FedAvg |
| `notebooks/scaffold.ipynb` | SCAFFOLD |

The cross-dataset sweep is in
[`notebooks/alpha_sweep/moe_fl_alpha_sweep_main.ipynb`](../../notebooks/alpha_sweep/moe_fl_alpha_sweep_main.ipynb).

## Results

| File | Contents |
|------|----------|
| `results/benchmark_alpha{0.05,0.10,0.50}.csv` | Final metrics per method |
| `results/fl_history_alpha{0.05,0.10,0.50}.csv` | Per-round FL training history |
| `results/figures/benchmark_alpha*.png` | Benchmark comparison plots |

Write-up: `results/saml_report.docx`

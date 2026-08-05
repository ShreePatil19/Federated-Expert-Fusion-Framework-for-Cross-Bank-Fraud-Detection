# IBM AML

**Dataset**: IBM synthetic Anti-Money Laundering transaction dataset.

## Notebooks

| Notebook | Variant |
|----------|---------|
| `notebooks/small_alpha_sweep.ipynb` | HI-Small, LI-Small |
| `notebooks/hi_medium_alpha_sweep.ipynb` | HI-Medium |
| `notebooks/hi_large_alpha_sweep.ipynb` | HI-Large |
| `notebooks/li_large_alpha_sweep.ipynb` | LI-Large |

The cross-dataset sweep is in
[`notebooks/alpha_sweep/moe_fl_alpha_sweep_main.ipynb`](../../notebooks/alpha_sweep/moe_fl_alpha_sweep_main.ipynb).

## Results

`results/` holds the headline IBM results used in the cross-dataset comparison.

`results/variants/` holds the per-variant sweeps:

| Variant | Alphas covered |
|---------|---------------|
| `hi_small` | 0.05, 0.10, 0.50 |
| `li_small` | 0.05, 0.10 |
| `hi_medium` | 0.05, 0.10 |
| `hi_large` | 0.05, 0.10, 0.50 |
| `li_large` | 0.05, 0.10, 0.50 |

Write-up: `results/ibm_aml_report.docx`

> Trained model pickles are gitignored. Re-run the notebooks to regenerate.

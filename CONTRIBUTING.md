# Contributing

## Team Workflow

### Branch naming

```
<name>/<type>/<short-description>

Examples:
  shree/feat/moe-gating
  yike/exp/ibm-aml-alpha-sweep
  nick/docs/results-report
```

### Where to put your work

| What | Where |
|------|-------|
| Notebooks for a specific dataset | `experiments/<dataset>/notebooks/` |
| Results (CSV, plots) for a specific dataset | `experiments/<dataset>/results/` |
| Cross-dataset notebooks | `notebooks/alpha_sweep/` or `notebooks/seed_runs/` |
| Cross-dataset aggregated results | `results/combined/` |
| Ablation study outputs | `results/ablations/<study>/` |
| Ablation runner scripts | `scripts/ablations/` |
| Figures for the paper | `paper/figures/` |
| Reports and documents | `reports/documents/` |

### File naming

Result files drop the dataset prefix (the folder already names it) and use two-decimal alpha:

```
benchmark_alpha0.05.csv
fl_history_alpha0.10.csv
figures/benchmark_alpha0.50.png
```

Only in `results/seed_runs/` (which mixes datasets) do files keep a `<dataset>_` prefix.

### Adding experiment results

1. Create a branch from `main`
2. Place results in the appropriate `experiments/<dataset>/results/` or `results/` folder
3. Include a short note in the dataset's `README.md` describing what was run
4. Open a PR for review

### Notebook conventions

- Clear all outputs before committing (keeps diffs readable)
- Use descriptive names: `ibm_hi_large_alpha_sweep.ipynb`, not `Untitled3.ipynb`
- Add a markdown cell at the top with: experiment name, date, dataset, and a one-line summary

### Commit messages

```
feat: add MoE gating network for expert fusion
exp: IBM AML alpha=0.05 benchmark results
fix: correct DP noise scale calculation
docs: update results table in README
```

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
| Results (CSV, JSON, plots) for a specific dataset | `experiments/<dataset>/results/` |
| General-purpose notebooks (not dataset-specific) | `notebooks/<numbered-folder>/` |
| Training or utility scripts | `scripts/training/` or `scripts/visualization/` |
| Figures for the paper | `paper/figures/` |
| Reports and documents | `reports/documents/` |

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

# COSC2669 Individual Task 1 — Analysis Code

Reproducible experiment code for the Part 1 executive summary: two algorithms (SVM with
RBF kernel, MLP neural network) evaluated on two data sets (employee attrition, data
science salaries), with preprocessing pipelines, stratified cross-validation, grid
search, permutation importance, paired significance testing, and figure/table
generation.

## Files

- `run_experiments.py` — trains and evaluates both models on both data sets; writes
  `metrics.csv`, `permutation_importance.csv`, `significance_tests.csv`.
- `make_tables.py` — generates the report's LaTeX tables from the metrics CSV.
- `wordcount.py` — checks a LaTeX passage against the assignment's word limits.
- `presubmit_check.py` — pre-submission checklist runner.
- `requirements.txt` — dependency ranges (see file for why these are ranges, not exact
  pins, and the reproducibility check across Python versions).

## Reproducing

```
pip install -r requirements.txt
python3 run_experiments.py
python3 make_tables.py
```

Seed fixed at 42 throughout; results reproduce exactly across the Python/scikit-learn
versions documented in `requirements.txt`.

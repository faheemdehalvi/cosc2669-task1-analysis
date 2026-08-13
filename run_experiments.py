"""
COSC2669 Individual Task 1 - Part 1.3 experiments.

Two datasets, two algorithms (SVM with RBF kernel, MLP neural network), run on
each dataset separately.

  Dataset A - IBM HR Employee Attrition  -> target: Attrition (Yes/No)
  Dataset B - Data Science / AI salaries -> target: salary band (above/below median USD)

Outputs go to ../outputs: metrics.csv, permutation importance CSVs, figures,
and a plain-text findings dump for interpretation.

Run:  ./.venv/bin/python run_experiments.py
"""

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#52514e"
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "savefig.bbox": "tight",
    }
)

log_lines = []


def log(msg):
    print(msg)
    log_lines.append(str(msg))


# ---------------------------------------------------------------- data loading


def load_attrition():
    """IBM HR Employee Attrition. Drop zero-variance and ID columns."""
    df = pd.read_csv(DATA / "hr_attrition.csv")
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    dropped = ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]
    df = df.drop(columns=[c for c in dropped if c in df.columns])
    y = (df.pop("Attrition") == "Yes").astype(int)
    log(f"[A] attrition: {df.shape[0]} rows, {df.shape[1]} features after dropping {dropped}")
    log(f"[A] positive class (left) = {y.mean():.1%}  -> majority-class accuracy = {1 - y.mean():.1%}")
    return df, y, "Attrition (employee left)"


def load_salaries(drop_duplicates=True, top_n_categories=15):
    """
    AI / data-science salaries. Target = salary_in_usd above the median.

    Two decisions worth recording:
      * `salary` and `salary_currency` are dropped - `salary` is the same figure
        in local currency, so keeping it leaks the target outright.
      * duplicate rows are dropped by default. The file aggregates self-reported
        records, so identical rows may be different people, but leaving them in
        puts the same row in train and test and inflates the test score.
    """
    df = pd.read_csv(DATA / "ds_salaries.csv")
    n_raw = len(df)
    n_dupes = int(df.duplicated().sum())
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    df = df.drop(columns=["salary", "salary_currency"])
    median = df["salary_in_usd"].median()
    y = (df.pop("salary_in_usd") > median).astype(int)

    # collapse long-tail categories so one-hot width stays sane
    for col in ["job_title", "employee_residence", "company_location"]:
        keep = df[col].value_counts().nlargest(top_n_categories).index
        df[col] = np.where(df[col].isin(keep), df[col], "Other")

    log(
        f"[B] salaries: {n_raw} raw rows, {n_dupes} duplicates "
        f"({'dropped' if drop_duplicates else 'kept'}) -> {len(df)} rows, {df.shape[1]} features"
    )
    log(f"[B] median salary_in_usd = ${median:,.0f}; positive class (above median) = {y.mean():.1%}")
    log("[B] dropped 'salary' + 'salary_currency' (same figure in local currency = target leakage)")
    return df, y, f"Salary above median (${median:,.0f} USD)"


def make_preprocessor(X):
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(exclude=np.number).columns.tolist()
    return ColumnTransformer(
        [
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat),
        ]
    )


# ---------------------------------------------------------------- model config

# class_weight="balanced" on the SVM and a positive-class threshold sweep are the
# levers for the 16% attrition class; the salary target is balanced by design.
MODELS = {
    "SVM (RBF)": (
        SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=SEED),
        {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.01, 0.1]},
    ),
    "Neural network (MLP)": (
        MLPClassifier(max_iter=1500, early_stopping=True, random_state=SEED),
        {
            "clf__hidden_layer_sizes": [(32,), (64, 32)],
            "clf__alpha": [1e-4, 1e-2],
            "clf__learning_rate_init": [1e-3, 1e-2],
        },
    ),
}


def evaluate(name, dataset, X, y, scoring, results, curves, importances):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)

    estimator, grid = MODELS[name]
    pipe = Pipeline([("prep", make_preprocessor(X)), ("clf", estimator)])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipe, grid, scoring=scoring, cv=cv, n_jobs=-1, refit=True)
    search.fit(Xtr, ytr)
    best = search.best_estimator_

    proba = best.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()

    # 95% CI on the test error, normal approximation to the binomial
    # (valid here: n_test >= 30 and the error rate is not extreme).
    err = 1 - (tp + tn) / len(yte)
    ci = 1.96 * np.sqrt(err * (1 - err) / len(yte))

    row = {
        "dataset": dataset,
        "model": name,
        "best_params": json.dumps(
            {k.replace("clf__", ""): str(v) for k, v in search.best_params_.items()}
        ),
        f"cv_{scoring}": round(search.best_score_, 4),
        "accuracy": round((tp + tn) / len(yte), 4),
        "balanced_accuracy": round(balanced_accuracy_score(yte, pred), 4),
        "precision_pos": round(precision_score(yte, pred, zero_division=0), 4),
        "recall_pos": round(recall_score(yte, pred), 4),
        "f1_pos": round(f1_score(yte, pred), 4),
        "roc_auc": round(roc_auc_score(yte, proba), 4),
        "pr_auc": round(average_precision_score(yte, proba), 4),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "n_test": len(yte),
        "test_error": round(err, 4),
        "error_ci95_low": round(max(0.0, err - ci), 4),
        "error_ci95_high": round(min(1.0, err + ci), 4),
    }
    results.append(row)
    log(
        f"  {name:22s} acc={row['accuracy']:.3f} bal_acc={row['balanced_accuracy']:.3f} "
        f"recall+={row['recall_pos']:.3f} F1+={row['f1_pos']:.3f} "
        f"ROC-AUC={row['roc_auc']:.3f} PR-AUC={row['pr_auc']:.3f} | best={row['best_params']}"
    )
    log(
        f"    test error {err:.3f}, 95% CI [{row['error_ci95_low']:.3f}, "
        f"{row['error_ci95_high']:.3f}] on n={len(yte)}"
    )

    fpr, tpr, _ = roc_curve(yte, proba)
    prec, rec, _ = precision_recall_curve(yte, proba)
    curves.setdefault(dataset, {})[name] = {
        "fpr": fpr, "tpr": tpr, "prec": prec, "rec": rec,
        "roc_auc": row["roc_auc"], "pr_auc": row["pr_auc"],
        "base_rate": float(yte.mean()),
    }

    # SVM and MLP are both opaque, so importance has to be measured on the
    # fitted pipeline rather than read off coefficients.
    perm = permutation_importance(
        best, Xte, yte, n_repeats=10, random_state=SEED,
        scoring="roc_auc", n_jobs=-1,
    )
    imp = (
        pd.DataFrame({
            "dataset": dataset, "model": name, "feature": X.columns,
            "importance": perm.importances_mean.round(5),
            "std": perm.importances_std.round(5),
        })
        .sort_values("importance", ascending=False)
    )
    importances.append(imp)
    log("    top features: " + ", ".join(imp.head(5).feature.tolist()))
    return row


def paired_comparison(dataset, X, y, scoring, sig_rows):
    """
    Two-tailed paired t-test on the per-fold scores of the two models, using the
    SAME folds for both. A difference in mean score means little on its own -
    this says whether the gap is bigger than the fold-to-fold noise.
    """
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    fold_scores = {}
    for name, (estimator, _) in MODELS.items():
        pipe = Pipeline([("prep", make_preprocessor(X)), ("clf", estimator)])
        fold_scores[name] = cross_val_score(pipe, X, y, scoring=scoring, cv=cv, n_jobs=-1)

    a, b = list(MODELS)
    diff = fold_scores[a] - fold_scores[b]
    t_stat, p_val = stats.ttest_rel(fold_scores[a], fold_scores[b])
    wins = int((diff > 0).sum())

    log(f"  paired 10-fold {scoring}: {a} = {fold_scores[a].mean():.3f} "
        f"(SD {fold_scores[a].std():.3f}), {b} = {fold_scores[b].mean():.3f} "
        f"(SD {fold_scores[b].std():.3f})")
    log(f"  mean difference {diff.mean():+.4f}, t = {t_stat:.3f}, p = {p_val:.4f} "
        f"({'significant' if p_val < 0.05 else 'NOT significant'} at alpha=0.05); "
        f"{a} won {wins}/10 folds")

    sig_rows.append({
        "dataset": dataset, "scoring": scoring,
        "model_a": a, "mean_a": round(fold_scores[a].mean(), 4), "sd_a": round(fold_scores[a].std(), 4),
        "model_b": b, "mean_b": round(fold_scores[b].mean(), 4), "sd_b": round(fold_scores[b].std(), 4),
        "mean_diff": round(diff.mean(), 4), "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 4), "significant_at_05": bool(p_val < 0.05),
        "folds_won_by_a": wins, "n_folds": 10,
    })


def baseline(dataset, X, y, results):
    _, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    dummy = DummyClassifier(strategy="most_frequent").fit(X, y)
    pred = dummy.predict(Xte)
    results.append({
        "dataset": dataset, "model": "Baseline (majority class)", "best_params": "-",
        "accuracy": round((pred == yte).mean(), 4),
        "balanced_accuracy": round(balanced_accuracy_score(yte, pred), 4),
        "precision_pos": 0.0, "recall_pos": 0.0, "f1_pos": 0.0,
        "roc_auc": 0.5, "pr_auc": round(float(yte.mean()), 4),
        "tn": int(((pred == 0) & (yte == 0)).sum()), "fp": 0,
        "fn": int((yte == 1).sum()), "tp": 0, "n_test": len(yte),
    })
    log(f"  {'Baseline (majority)':22s} acc={results[-1]['accuracy']:.3f} recall+=0.000  <- accuracy trap")


# ------------------------------------------------------------------- figures


def fig_curves(curves):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    styles = {"SVM (RBF)": (BLUE, "-", "o"), "Neural network (MLP)": (ORANGE, "--", "s")}

    ax = axes[0]
    ds = "A: HR attrition"
    for name, c in curves[ds].items():
        col, ls, mk = styles[name]
        ax.plot(c["rec"], c["prec"], color=col, ls=ls, lw=2,
                label=f"{name} (PR-AUC {c['pr_auc']:.2f})")
    ax.axhline(list(curves[ds].values())[0]["base_rate"], color=GREY, lw=1, ls=":",
               label=f"No-skill ({list(curves[ds].values())[0]['base_rate']:.2f})")
    ax.set_xlabel("Recall (leavers found)")
    ax.set_ylabel("Precision")
    ax.set_title("(a) Attrition: precision-recall", fontsize=9, loc="left")
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    ax.set_ylim(0, 1)

    ax = axes[1]
    ds = "B: Salary band"
    for name, c in curves[ds].items():
        col, ls, mk = styles[name]
        ax.plot(c["fpr"], c["tpr"], color=col, ls=ls, lw=2,
                label=f"{name} (ROC-AUC {c['roc_auc']:.2f})")
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls=":", label="No-skill (0.50)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("(b) Salary band: ROC", fontsize=9, loc="left")
    ax.legend(fontsize=7, loc="lower right", frameon=False)

    fig.tight_layout()
    fig.savefig(FIG / "fig1_model_curves.pdf")
    fig.savefig(FIG / "fig1_model_curves.png")
    plt.close(fig)
    log("  wrote fig1_model_curves.pdf/.png")


def fig_importance(imp_all):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for ax, (ds, label, colour) in zip(
        axes,
        [("A: HR attrition", "(a) Drivers of attrition", BLUE),
         ("B: Salary band", "(b) Drivers of salary band", ORANGE)],
    ):
        sub = (
            imp_all[imp_all.dataset == ds]
            .groupby("feature", as_index=False)["importance"].mean()
            .sort_values("importance", ascending=False).head(10)
            .sort_values("importance")
        )
        ax.barh(sub.feature, sub.importance, color=colour, height=0.66)
        ax.set_xlabel("Mean drop in ROC-AUC")
        ax.set_title(label, fontsize=9, loc="left")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=7.5)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG / "fig2_permutation_importance.pdf")
    fig.savefig(FIG / "fig2_permutation_importance.png")
    plt.close(fig)
    log("  wrote fig2_permutation_importance.pdf/.png")


# ----------------------------------------------------------------------- main


def main():
    results, curves, importances, sig_rows = [], {}, [], []

    log("=" * 72)
    log("DATASET A - IBM HR Employee Attrition")
    log("=" * 72)
    Xa, ya, _ = load_attrition()
    # average_precision selects on the minority class rather than overall accuracy
    log("  CV selection metric: average_precision (minority class = leavers)")
    baseline("A: HR attrition", Xa, ya, results)
    for name in MODELS:
        evaluate(name, "A: HR attrition", Xa, ya, "average_precision", results, curves, importances)
    paired_comparison("A: HR attrition", Xa, ya, "average_precision", sig_rows)

    log("")
    log("=" * 72)
    log("DATASET B - AI / Data Science salaries")
    log("=" * 72)
    Xb, yb, _ = load_salaries()
    log("  CV selection metric: roc_auc (target is balanced by construction)")
    baseline("B: Salary band", Xb, yb, results)
    for name in MODELS:
        evaluate(name, "B: Salary band", Xb, yb, "roc_auc", results, curves, importances)
    paired_comparison("B: Salary band", Xb, yb, "roc_auc", sig_rows)

    # Sensitivity check: what the duplicate rows were worth on the test score.
    log("")
    log("=" * 72)
    log("SENSITIVITY CHECK - salary dataset with duplicate rows LEFT IN")
    log("=" * 72)
    Xd, yd, _ = load_salaries(drop_duplicates=False)
    dup_rows = []
    for name in MODELS:
        evaluate(name, "B-dup: Salary band (dupes kept)", Xd, yd, "roc_auc",
                 dup_rows, {}, [])
    results.extend(dup_rows)

    res = pd.DataFrame(results)
    res.to_csv(OUT / "metrics.csv", index=False)
    imp_all = pd.concat(importances, ignore_index=True)
    imp_all.to_csv(OUT / "permutation_importance.csv", index=False)
    pd.DataFrame(sig_rows).to_csv(OUT / "significance_tests.csv", index=False)

    log("")
    log("=" * 72)
    log("FIGURES")
    log("=" * 72)
    fig_curves(curves)
    fig_importance(imp_all)

    log("")
    log("=" * 72)
    log("HEADLINE NUMBERS (for your own interpretation)")
    log("=" * 72)
    main_res = res[~res.dataset.str.startswith("B-dup")]
    log(main_res[["dataset", "model", "accuracy", "balanced_accuracy", "recall_pos",
                  "f1_pos", "roc_auc", "pr_auc"]].to_string(index=False))
    log("")
    log("Features appearing in the top 10 of BOTH datasets (compensation-related overlap):")
    topA = set(imp_all[imp_all.dataset == "A: HR attrition"]
               .groupby("feature")["importance"].mean().nlargest(10).index)
    topB = set(imp_all[imp_all.dataset == "B: Salary band"]
               .groupby("feature")["importance"].mean().nlargest(10).index)
    log(f"  A top10: {sorted(topA)}")
    log(f"  B top10: {sorted(topB)}")
    log(f"  literal name overlap: {sorted(topA & topB) or 'none (schemas differ - compare by concept)'}")

    (OUT / "run_log.txt").write_text("\n".join(log_lines) + "\n")
    print(f"\nWrote {OUT/'metrics.csv'}, {OUT/'permutation_importance.csv'}, {OUT/'run_log.txt'}")


if __name__ == "__main__":
    main()

"""Post-hackathon portfolio evaluation: independent baselines and a simulated credit-risk study.

All inputs are generated locally. The original solver and contest evaluation are
unchanged. Reproduce with python portfolio_benchmark.py [--plots].
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
from sklearn.calibration import calibration_curve
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, average_precision_score,
    balanced_accuracy_score, brier_score_loss, f1_score, log_loss,
    mean_squared_error, precision_recall_curve, r2_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42
BASELINES = {"classification": "Logistic regression", "regression": "Ridge regression",
             "clustering": "K-means"}
DISPLAY_NAMES = {"bc": "Breast cancer", "wine": "Wine", "imb": "Imbalanced",
                 "moons": "Two moons", "diab": "Diabetes", "fried": "Friedman",
                 "bike": "Simulated bike demand", "iris": "Iris", "blobs": "Blobs (4)",
                 "moons_c": "Two moons", "blobs5": "Blobs (5)"}


def baseline_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Simple deterministic, label-free preparation for the fixed baselines."""
    out = frame.drop(columns=["row_id"], errors="ignore").copy()
    # Give the linear benchmark the same information from the generated datetime.
    if "datetime" in out:
        date = pd.to_datetime(out.pop("datetime"), errors="coerce")
        for name in ("year", "month", "day", "dayofweek", "hour"):
            out[f"datetime_{name}"] = getattr(date.dt, name)
    return out


def baseline_pipeline(frame: pd.DataFrame, task: str, k: int | None = None) -> Pipeline:
    numbers = frame.select_dtypes(include="number").columns.tolist()
    categories = [col for col in frame.columns if col not in numbers]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numbers),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), categories),
    ], sparse_threshold=0.0)
    if task == "classification":
        model = LogisticRegression(max_iter=2000, random_state=SEED)
    elif task == "regression":
        model = Ridge(alpha=1.0)
    else:
        model = KMeans(n_clusters=k, n_init=20, random_state=SEED)
    return Pipeline([("preprocess", prep), ("model", model)])


def metrics(task: str, truth, predictions) -> dict[str, float]:
    if task == "classification":
        return {"accuracy": float(accuracy_score(truth, predictions)),
                "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
                "macro_f1": float(f1_score(truth, predictions, average="macro", zero_division=0))}
    if task == "regression":
        return {"r2": float(r2_score(truth, predictions)),
                "rmse": float(np.sqrt(mean_squared_error(truth, predictions)))}
    return {"ari": float(adjusted_rand_score(truth, predictions))}


def run_engine(train: Path, output: Path, task: str, test: Path | None = None,
               target: str | None = None, k: int | None = None,
               has_id: bool = True) -> tuple[pd.DataFrame, dict, float]:
    command = [sys.executable, str(ROOT / "main.py"), "--train", str(train),
               "--out-dir", str(output), "--task", task]
    if test is not None:
        command += ["--test", str(test)]
    if target is not None:
        command += ["--target", target]
    if k is not None:
        command += ["--n-clusters", str(k)]
    if has_id:
        command += ["--id-col", "row_id"]
    start = time.perf_counter()
    proc = subprocess.run(command, capture_output=True, text=True, timeout=60)
    wall = time.perf_counter() - start
    if proc.returncode != 0:
        raise RuntimeError(f"Engine failed ({proc.returncode}): {proc.stderr[-2000:]}")
    predicted = pd.read_csv(output / "predictions.csv")
    profile = json.loads((output / "profile.json").read_text())
    source = pd.read_csv(test if test is not None else train)
    expected = source["row_id"].to_numpy() if has_id else np.arange(len(source))
    if len(predicted) != len(source) or not np.array_equal(predicted["row_id"], expected):
        raise ValueError("Prediction row count or identifiers do not match the input.")
    return predicted, profile["model_report"], wall


def evaluate_benchmarks(work: Path) -> list[dict]:
    subprocess.run([sys.executable, str(ROOT / "make_synthetic.py")], cwd=work, check=True)
    synth = work / "synth"
    results = []
    for case in json.loads((synth / "manifest.json").read_text()):
        name, task = case["name"], case["task"]
        truth_table = pd.read_csv(synth / f"{name}_truth.csv")
        if task == "clustering":
            train = synth / f"{name}.csv"
            X = baseline_features(pd.read_csv(train))
            truth = truth_table["y"]
            model = baseline_pipeline(X, task, case["k"])
            baseline = model.fit_predict(X)
            pred, info, wall = run_engine(train, work / name, task, k=case["k"])
            engine = pred["cluster"]
            train_rows = len(X)
        else:
            train, test = synth / f"{name}_train.csv", synth / f"{name}_test.csv"
            target = case.get("target", "target")
            raw = pd.read_csv(train)
            X = baseline_features(raw.drop(columns=target))
            X_test = baseline_features(pd.read_csv(test))
            truth = truth_table["target"]
            model = baseline_pipeline(X, task)
            baseline = model.fit(X, raw[target]).predict(X_test)
            pred, info, wall = run_engine(train, work / name, task, test, target,
                                          has_id=name != "bike")
            engine = pred["prediction"]
            train_rows = len(X)
        row = {"dataset": name, "label": DISPLAY_NAMES[name], "task": task,
               "training_rows": train_rows, "evaluated_rows": len(truth),
               "baseline": BASELINES[task],
               "baseline_metrics": metrics(task, truth, baseline),
               "engine_metrics": metrics(task, truth, engine),
               "engine_wall_seconds": round(wall, 3),
               "supervisor_timeout": bool(info["supervisor_timeout"]),
               "chosen_models": info.get("chosen_models")}
        results.append(row)
        print(f"{name:8} {task:15} {row['engine_metrics']} vs {row['baseline_metrics']}"
              f" ({wall:.2f}s)", flush=True)
    return results


def credit_data() -> pd.DataFrame:
    """Simulated loan cohorts, with a changing risk process in later months.

    No real applicants, transactions, outcomes, or proprietary data. All features
    precede the simulated default outcome. The toy data-generating mechanism is
    intentionally nonlinear, with controlled missingness and class imbalance.
    """
    rng = np.random.default_rng(SEED)
    n = 4800
    month = np.repeat(np.arange(24), n // 24)
    income = np.exp(rng.normal(np.log(60_000), .55, n))
    debt_ratio = rng.beta(2, 5, n) * .9
    utilization = rng.beta(2.5, 3.0, n)
    past_due = rng.poisson(.35 + .85 * utilization, n)
    loan_ratio = np.exp(rng.normal(-1.2, .6, n)).clip(.02, 1.8)
    cash_buffer = rng.gamma(2.0, 1.4, n)
    loan_term = rng.choice(["36 months", "60 months"], n, p=[.65, .35])
    # Moderate shift in the later cohorts; nonlinear relationships and interactions.
    later = month >= 18
    score = (-3.65 + 2.3 * debt_ratio + 1.35 * utilization + .58 * past_due
             + .85 * (loan_ratio > .55) - .19 * cash_buffer
             + .38 * (loan_term == "60 months") + 1.25 * (utilization > .78)
             + 1.5 * ((debt_ratio > .42) & (cash_buffer < 1.3))
             + .35 * later + .45 * later * utilization)
    outcome = rng.binomial(1, expit(score), n)
    df = pd.DataFrame({"row_id": np.arange(n), "cohort_month": month,
                       "annual_income": income, "debt_to_income": debt_ratio,
                       "credit_utilization": utilization, "prior_delinquencies": past_due,
                       "loan_to_income": loan_ratio, "liquid_buffer_months": cash_buffer,
                       "loan_term": loan_term, "is_default": outcome})
    # Independent missingness is applied only after outcome generation.
    for col in ("annual_income", "debt_to_income", "credit_utilization", "liquid_buffer_months"):
        df.loc[rng.random(n) < .07, col] = np.nan
    return df


def risk_metrics(y, p, labels) -> dict:
    return {**metrics("classification", y, labels),
            "roc_auc": float(roc_auc_score(y, p)),
            "average_precision": float(average_precision_score(y, p)),
            "brier_score": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, p, labels=[0, 1]))}


def evaluate_credit(work: Path) -> tuple[dict, dict]:
    data = credit_data()
    train = data[data.cohort_month < 18].copy()
    test = data[data.cohort_month >= 18].copy()
    target = "is_default"
    # Exclude the cohort index from predictors. It is used solely to define time order.
    train_features = train.drop(columns=["cohort_month"])
    test_features = test.drop(columns=["cohort_month", target])
    train_features.to_csv(work / "credit_train.csv", index=False)
    test_features.to_csv(work / "credit_test.csv", index=False)
    y_train = train[target].to_numpy()
    y_test = test[target].to_numpy()
    X = baseline_features(train_features.drop(columns=target))
    X_test = baseline_features(test_features)
    logistic = baseline_pipeline(X, "classification").fit(X, y_train)
    p_base = logistic.predict_proba(X_test)[:, 1]
    pred, info, wall = run_engine(work / "credit_train.csv", work / "credit",
                                  "classification", work / "credit_test.csv", target)
    p_engine = pred["proba_1"].to_numpy()
    assert np.isfinite(p_engine).all() and ((p_engine >= 0) & (p_engine <= 1)).all()
    result = {
        "scope": "Educational simulation only; not real applicant data or a validated lending model.",
        "seed": SEED, "rows": len(data), "training_rows": len(train),
        "holdout_rows": len(test), "train_cohorts": "0–17", "holdout_cohorts": "18–23",
        "training_default_rate": float(y_train.mean()), "holdout_default_rate": float(y_test.mean()),
        "baseline": "Logistic regression (fixed parameters)",
        "baseline_metrics": risk_metrics(y_test, p_base, logistic.predict(X_test)),
        "engine_metrics": risk_metrics(y_test, p_engine, pred["prediction"]),
        "engine_wall_seconds": round(wall, 3),
        "supervisor_timeout": bool(info["supervisor_timeout"]),
        "chosen_models": info.get("chosen_models"),
        "assumptions": ["No access to holdout labels during fitting or tuning.",
                        "No cohort index, outcome or row ID supplied as a predictor.",
                        "Preprocessing fitted on training features only.",
                        "Synthetic nonlinear default process with later-cohort shift.",
                        "Engine uses ordinary internal cross-validation on earlier cohorts; "
                        "no claim of a calibrated or deployable risk model."],
    }
    print("credit risk:", result["engine_metrics"], "vs", result["baseline_metrics"], flush=True)
    return result, {"truth": y_test, "engine": p_engine, "baseline": p_base}


def render_plots(rows: list[dict], risk: dict, curves: dict, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#334155", "axes.titleweight": "bold",
                         "text.color": "#172b41", "xtick.color": "#475569", "ytick.color": "#475569"})
    engine_color, baseline_color = "#0c766b", "#a7b8c6"
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4), layout="constrained")
    specs = [("classification", "macro_f1", "Classification · Macro-F1"),
             ("regression", "r2", "Regression · R²"),
             ("clustering", "ari", "Clustering · ARI")]
    for ax, (task, metric, title) in zip(axes, specs):
        subset = [r for r in rows if r["task"] == task]
        y = np.arange(len(subset))
        a = [r["baseline_metrics"][metric] for r in subset]
        b = [r["engine_metrics"][metric] for r in subset]
        ax.barh(y + .17, a, .3, label="Fixed baseline", color=baseline_color)
        ax.barh(y - .17, b, .3, label="AutoML", color=engine_color)
        ax.set_yticks(y, [r["label"] for r in subset])
        ax.invert_yaxis()
        ax.set_xlim(min(0, min(a + b) - .08), 1.1)
        ax.set_title(title, loc="left", fontsize=12, pad=12)
        ax.axvline(0, color="#94a3b8", lw=.5)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        for j, (base, eng) in enumerate(zip(a, b)):
            ax.text(base + .018, j + .17, f"{base:.2f}", va="center", fontsize=9)
            ax.text(eng + .018, j - .17, f"{eng:.2f}", va="center", fontsize=9)
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, -0.23), frameon=False, ncol=2)
    fig.suptitle("Automated model selection vs. fixed baselines\n"
                 "11 bundled benchmark datasets  |  Higher is better  |  Local evaluation, not official scores",
                 fontsize=16, fontweight="bold", ha="left", x=.015)
    fig.savefig(output_dir / "benchmark_comparison.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
    y = curves["truth"]
    for key, label, color in [("baseline", "Logistic regression", "#657a8d"),
                               ("engine", "AutoML", engine_color)]:
        p = curves[key]
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        prob_true, prob_pred = calibration_curve(y, p, n_bins=8, strategy="quantile")
        m = risk["baseline_metrics" if key == "baseline" else "engine_metrics"]
        axes[0].plot(fpr, tpr, c=color, lw=2, label=f"{label} ({m['roc_auc']:.3f})")
        axes[1].plot(recall, precision, c=color, lw=2,
                     label=f"{label} ({m['average_precision']:.3f})")
        axes[2].plot(prob_pred, prob_true, "o-", c=color, lw=2, ms=4,
                     label=f"{label} ({m['brier_score']:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", c="#abbbc9", lw=1)
    axes[1].axhline(risk["holdout_default_rate"], color="#abbbc9", ls="--", lw=1)
    axes[2].plot([0, 1], [0, 1], "--", c="#abbbc9", lw=1)
    for ax, title, xlabel, ylabel in zip(
            axes, ["ROC · AUC", "Precision–recall · AP", "Calibration · Brier score"],
            ["False positive rate", "Recall", "Mean predicted probability"],
            ["True positive rate", "Precision", "Observed default rate"]):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=(-.02, 1.02), ylim=(-.02, 1.02))
        ax.grid(alpha=.18)
        ax.legend(loc="best", fontsize=8, frameon=False)
    fig.suptitle("Simulated credit-risk classification\n"
                 "1,200 later-cohort holdout observations  |  Educational simulation, not real borrower outcomes",
                 fontsize=15, fontweight="bold", x=.015, ha="left")
    fig.savefig(output_dir / "credit_risk_evaluation.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "portfolio_results.json")
    parser.add_argument("--plots", action="store_true", help="Requires optional matplotlib.")
    parser.add_argument("--plot-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="udh-portfolio-") as directory:
        work = Path(directory)
        rows = evaluate_benchmarks(work)
        risk, curves = evaluate_credit(work)
    report = {
        "scope": "Post-hackathon portfolio evaluation; not official competition results.",
        "environment": {"python": platform.python_version(), "platform": platform.system(),
                        "numpy": np.__version__, "pandas": pd.__version__,
                        "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
                        "threads": 1},
        "protocol": {"benchmark": "Original seeded make_synthetic.py generator and holdout splits.",
                     "baselines": "Fixed logistic regression, ridge regression and K-means; "
                                  "median/mode imputation, standardization, one-hot encoding; "
                                  "no tuning on test scores.",
                     "classification_primary": "macro_f1", "regression_primary": "r2",
                     "clustering_primary": "ari",
                     "timing": "Wall time of engine CLI, excluding data generation and baseline fitting."},
        "benchmarks": rows, "credit_risk": risk,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.plots:
        args.plot_dir.mkdir(parents=True, exist_ok=True)
        render_plots(rows, risk, curves, args.plot_dir)
    print(f"Report written to {args.report}", flush=True)


if __name__ == "__main__":
    main()

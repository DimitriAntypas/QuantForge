# AutoML for Unfamiliar Tabular Data

[![CI](https://github.com/DimitriAntypas/unknown-dataset-hackathon/actions/workflows/ci.yml/badge.svg)](https://github.com/DimitriAntypas/unknown-dataset-hackathon/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DimitriAntypas/unknown-dataset-hackathon/blob/main/Unknown_Dataset_Hackathon.ipynb)

A runtime-aware automated machine learning engine for previously unseen tabular datasets. It detects data-quality issues, builds task-specific preprocessing, compares candidate models using cross-validation, and returns predictions and a structured data profile.

Originally developed for an **Introduction to Machine Learning academic hackathon**, the system supports classification, regression and clustering in a single interface under a 60-second-per-dataset contest constraint. The post-hackathon portfolio evaluation adds fixed-model baselines and a time-ordered simulated credit-risk study.

| 3 task families | Up to 9 supervised candidates | 19 passing correctness checks | 11 / 11 benchmark cases completed |
| :--- | :--- | :--- | :--- |
| Classification, regression, clustering | Cross-validation and ensemble selection | Data cleaning, robustness and timeout recovery | Local rerun: 1.9–21.2 s per case, no timeout fallback |

## Evaluation at a glance

The portfolio evaluation compares the engine with fixed logistic regression, ridge regression and K-means baselines across four classification, three regression and four clustering cases. On the chosen per-task primary metric, the engine wins seven, ties one and trails three; the full report includes every result and the experimental protocol.

![Eleven benchmark comparisons with fixed baselines](benchmark_comparison.png)

Notable results from the local portfolio run:

- **0.846 macro-F1** and **0.846 balanced accuracy** on the imbalanced classification benchmark, compared with 0.780 and 0.721 for logistic regression.
- **0.958 R²** on simulated time-dependent bike demand, compared with 0.555 for ridge regression.
- **0.886 ARI** on the noisy Iris clustering benchmark, compared with 0.581 for K-means.
- **21.2 seconds** maximum end-to-end engine runtime across all eleven cases, within the original 60-second budget on the measured machine.

These are local benchmark results, not the hackathon's official private-set scores. Baselines sometimes outperform the engine, especially on the simpler classification cases and non-convex clustering. See the [complete results and limitations](PORTFOLIO_RESULTS.md) and [machine-readable output](portfolio_results.json).

## Finance application: simulated credit risk

A separately reproducible, educational case study applies the same unchanged engine to **4,800 fully synthetic credit observations**. It uses months 0–17 for training (3,600 rows) and months 18–23 as a strictly later holdout (1,200 rows). Outcome labels, row identifiers and the cohort index are excluded from predictors. A shift in the default rate from 14.0% to 23.8% tests robustness under changing conditions.

| Later-cohort holdout metric | Logistic regression | AutoML |
|---|---:|---:|
| ROC-AUC | 0.734 | 0.734 |
| Average precision | 0.453 | 0.474 |
| Macro-F1 | 0.472 | 0.652 |
| Balanced accuracy | 0.517 | 0.638 |
| Brier score (lower is better) | 0.171 | 0.169 |

![Credit risk discrimination, precision-recall and probability calibration](credit_risk_evaluation.png)

This experiment illustrates model comparison, class imbalance, probability evaluation, temporal validation and distribution shift in a finance-oriented setting. Discrimination is nearly identical to logistic regression, while the engine improves classification balance and average precision on this one simulation. The calibration plot also shows underprediction in later cohorts, underscoring the importance of monitoring and recalibration. These are simulated outcomes, not evidence of real borrower or portfolio performance.

## Methodology

```mermaid
flowchart TD
    A["Unfamiliar table"] --> B["Training-only schema inference and data profiling"]
    B --> C["Task-specific preparation"]
    C --> D["Classification / regression"]
    C --> E["Clustering"]
    D --> F["3–5 fold validation and out-of-fold predictions"]
    F --> G["Greedy ensemble selection and full-training refit"]
    E --> H["Feature-space and clustering-method search"]
    H --> I["Internal cluster-quality scoring"]
    G --> J["Predictions + structured JSON profile"]
    I --> J
    K["Process-level time budget and checkpoints"] -.-> F
    K -.-> H
    K -.-> J
```

- **Data profiling and preprocessing:** type inference for numeric text, dates, booleans and categoricals; missing-value normalization; constant, duplicate, highly redundant and identifier-like feature handling; high-cardinality encoding; skew adjustment and scaling.
- **Supervised learning:** evaluates up to nine task-specific model configurations using out-of-fold log loss or RMSE, including gradient boosting, random forests, extra trees, linear/logistic, polynomial, neural and nearest-neighbor candidates; chooses ensemble weights and refits on training data.
- **Unsupervised learning:** evaluates feature spaces and clustering approaches including K-means, Gaussian mixtures, Ward and spectral clustering; ranks labelings using silhouette, agreement and neighborhood purity, with penalties for degenerate groups.
- **Budget control:** the CLI restricts compute to one numerical-library thread, checkpoints a prior or quick learned model, and uses a process supervisor with a maximum 52-second worker cutoff. This is a fallback mechanism, not a guarantee on arbitrary hardware or dataset size.
- **Output:** CSV predictions with row IDs (and class probabilities for classification), plus JSON diagnostics including missingness, cardinality, distributions, redundancy, model selection and runtime.

Internal CV scores are model-selection diagnostics, not independent test results. The separate benchmark and temporal holdout measure generalization without supplying evaluation labels to the engine.

## Quick start

Use Python 3.12. Install the pinned dependencies in a fresh virtual environment:

```bash
git clone https://github.com/DimitriAntypas/unknown-dataset-hackathon.git
cd unknown-dataset-hackathon
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Run the included example (no external dataset needed):**

```bash
python make_synthetic.py
python main.py --train synth/bc_train.csv --test synth/bc_test.csv --target target --task classification --id-col row_id --out-dir out/demo
```

**Use your own data:**

```bash
python main.py --train train.csv --test test.csv --target y --task regression --out-dir out
python main.py --train data.csv --task clustering --n-clusters 4 --out-dir out
```

The complete CLI options are available with `python main.py --help`. For supervised tasks, always provide a separate unlabeled test table when assessing generalization.

## Reproduce the evaluation

```bash
python -m pip install -r requirements-portfolio.txt
python portfolio_benchmark.py --plots
```

This regenerates all benchmark inputs, runs the original engine and fixed baselines, evaluates the credit-risk simulation, and creates the JSON report and both charts. Use the base requirements and omit `--plots` if you only need the numerical report.

Run the original correctness suite:

```bash
python tests/test_pipeline.py
python tests/test_fixes.py
python tests/test_review_fixes.py
```

The [CI workflow](.github/workflows/ci.yml) runs the tests and portfolio evaluation and saves a machine-readable report. [DATASETS.md](DATASETS.md) lists dataset provenance and the optional public-example validation. The [original validation report](VALIDATION.md) and historical [results](validation_results.json) remain available separately. Exact scores and elapsed times may vary with dependency versions and compute load.

## Project structure

| File | Purpose |
|---|---|
| `main.py`, `supervisor.py` | AutoML engine and runtime supervision |
| `Unknown_Dataset_Hackathon.ipynb` | Self-contained Colab demonstration |
| `make_synthetic.py`, `evaluate.py` | Original benchmark generator and evaluator |
| `portfolio_benchmark.py` | Reproducible baseline and simulated credit-risk evaluation |
| `portfolio_results.json`, `PORTFOLIO_RESULTS.md` | Full portfolio evaluation |
| `validate_real.py`, `DATASETS.md` | Optional dataset provenance and validation |
| `tests/`, `.github/workflows/` | Correctness tests and continuous integration |

## Limitations

- No official private assessment datasets, final checker or competition ranking are available in the repository.
- Compact-cluster preference limits performance on some non-convex data.
- The train-wide schema is learned before model-selection folds; internal CV can be optimistic relative to fold-local schema inference.
- Model selection is bounded in time and uses subsampling on large tables; final fits and rankings may vary with computing conditions.
- The post-hackathon examples are limited, and the credit-risk study uses synthetic data. The system is not a calibrated production credit model or financial decision tool.

## Contributors and provenance

**Original academic project team:** Georgio Sleiman, Andrew Sleiman, Carla Doumit and Dimitri Antypas.

This repository is maintained by Dimitri Antypas. The original solver, team attribution and academic validation have been preserved in the portfolio update. The [pre-portfolio repository snapshot](https://github.com/DimitriAntypas/unknown-dataset-hackathon/tree/6118ded88ccfdab810b86a19350ddb044de5b375) retains the original submission-oriented documentation and implementation.

Released under the [MIT License](LICENSE).

# Portfolio evaluation — December 2026

This post-hackathon evaluation uses the original solver unchanged. It was run locally on December 28, 2026, with the original seeded benchmark generator and a new synthetic credit-risk study. **These results are not official competition results or real financial outcomes.** The original October validation remains in [VALIDATION.md](VALIDATION.md).

## Protocol

- For supervised benchmarks, training and test tables are separated before fitting. The solver and fixed baselines receive the same training inputs; labels from the test tables are used only to score predictions.
- Fixed baseline: logistic regression for classification, ridge regression for regression and K-means for clustering, using median/mode imputation, standardization, one-hot encoding and deterministic date-part expansion where applicable. Hyperparameters are not tuned on the holdout.
- Clustering uses ARI against the generator's truth labels, which are not provided during clustering.
- Primary metrics are macro-F1, R² and ARI for classification, regression and clustering respectively. Additional metrics are shown in [portfolio_results.json](portfolio_results.json).
- Runtime measures the entire original engine CLI invocation, excluding data generation and baseline fitting. Each subprocess is capped at 60 seconds; the original process supervisor has its own cutoff and checkpoint recovery.
- The original 19 correctness checks were separately rerun successfully. The portfolio benchmark verifies prediction count and row identifiers for every case.

## Benchmark comparison

![Comparison by task](benchmark_comparison.png)

| Dataset | Task | Primary metric | Fixed baseline | AutoML | Engine seconds | Result |
|---|---|---|---:|---:|---:|---|
| Breast cancer | Classification | Macro-F1 | 0.953 | 0.949 | 6.6 | Trail |
| Wine | Classification | Macro-F1 | 0.957 | 0.943 | 5.6 | Trail |
| Imbalanced | Classification | Macro-F1 | 0.780 | 0.846 | 9.2 | Win |
| Two moons | Classification | Macro-F1 | 0.892 | 0.923 | 6.3 | Win |
| Diabetes | Regression | R² | 0.450 | 0.492 | 7.4 | Win |
| Friedman | Regression | R² | 0.709 | 0.898 | 21.2 | Win |
| Simulated bike demand | Regression | R² | 0.555 | 0.958 | 15.3 | Win |
| Iris | Clustering | ARI | 0.581 | 0.886 | 2.6 | Win |
| Blobs (4) | Clustering | ARI | 0.988 | 0.997 | 2.9 | Win |
| Two moons | Clustering | ARI | 0.585 | 0.496 | 1.9 | Trail |
| Blobs (5) | Clustering | ARI | 1.000 | 1.000 | 3.1 | Tie |

The engine completed **11/11 cases** without supervisor timeout or fallback, winning 7, tying 1 and trailing 3 on the primary metrics. End-to-end runtime ranged from 1.9 to 21.2 seconds on this environment. The notably weaker two-moons clustering result reflects the original method's preference for compact cluster structures. This is not a claim of general statistical superiority; the sample of tasks is small and fixed.

## Simulated credit risk: out-of-time holdout

This experiment demonstrates risk-model evaluation using a controlled simulation with no real applicants or outcomes. Data generation, feature definitions, nonlinear risk process and random seed are in [portfolio_benchmark.py](portfolio_benchmark.py).

| Cohort | Rows | Observed default rate |
|---|---:|---:|
| Training (months 0–17) | 3,600 | 14.0% |
| Holdout (months 18–23) | 1,200 | 23.8% |

The cohort index is used only to define the chronological split; the target and row identifiers are excluded from predictors. Both models are fitted using the earlier cohorts only. The engine selects an ensemble using its ordinary cross-validation within the earlier cohorts, not time-series cross-validation. A modest shift in the simulated default process creates a harder later-cohort evaluation.

![Credit-risk discrimination, class imbalance and calibration diagnostics](credit_risk_evaluation.png)

| Metric | Logistic regression | AutoML | Preferred direction |
|---|---:|---:|---|
| Accuracy | 0.765 | 0.777 | Higher |
| Balanced accuracy | 0.517 | 0.638 | Higher |
| Macro-F1 | 0.472 | 0.652 | Higher |
| ROC-AUC | 0.734 | 0.734 | Higher |
| Average precision | 0.453 | 0.474 | Higher |
| Brier score | 0.171 | 0.169 | Lower |
| Log loss | 0.525 | 0.521 | Lower |

**Interpretation:** ROC-AUC is almost identical (both around 0.734), so this run does not show a material gain in overall ranking ability. Macro-F1 improves by 18.0 percentage points, balanced accuracy by 12.2 percentage points, and average precision improves modestly. Brier score and log loss are marginally better for the engine. The calibration curves show probabilities are underestimating later-cohort defaults across much of the range, consistent with distribution shift. Probability calibration and the engine's class-decision adjustment are distinct: the engine's decision labels are class-weight adjusted, while the probability metrics use its original out-of-sample probability estimates.

The engine completed in 7.2 seconds with no supervisor timeout. It selected hgb_small (62.5%), logreg (25.0%), rf (12.5%). The exercise cannot establish performance in any real credit portfolio or justify lending decisions.

## Reproducibility

```bash
python -m pip install -r requirements-portfolio.txt
python portfolio_benchmark.py --plots
```

Use `--report path/to/report.json` and `--plot-dir path/to/figures` to retain this checked-in snapshot while making a fresh run. For the exact input provenance, see [DATASETS.md](DATASETS.md).

**Recorded local environment:** Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0, one numerical-library thread. This environment was available locally and did not exactly match every pinned version in requirements.txt. The CI workflow installs the repository's pinned versions and independently runs the evaluation; timing and model selection may vary. The plots are generated from the same run as the numerical report.

### Research limitations

- Single seeded benchmark suite and one simulated credit-risk scenario, not repeated or statistically tested over multiple random seeds.
- Fixed rather than optimized baseline hyperparameters; no claim of dominance over tuned algorithms.
- The original schema inference is fit on all training rows before cross-validation. Internal OOF scores should not be treated as unbiased generalization estimates; the external test split is the stronger evidence.
- The credit-risk simulation is not a real portfolio, excludes real applicant attributes, and does not assess fairness, costs or regulatory compliance. No deployment recommendation is made.
- No private hackathon data, final competition checker or official contest score has been supplied.

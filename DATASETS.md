# Datasets and reproducibility

The project includes a fully offline benchmark generator and does not redistribute third-party datasets. All results listed in the portfolio evaluation are local experiments, **not hidden-test competition scores**.

## Bundled benchmark suite

Run `python make_synthetic.py` to generate the original benchmark CSVs in `synth/`, or run `python portfolio_benchmark.py` to generate them in a temporary directory and evaluate the engine and fixed baselines.

| Case | Task | Source / construction |
|---|---|---|
| `bc` | Classification | [scikit-learn breast cancer dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html), first 12 features |
| `wine` | Classification | [scikit-learn wine dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) |
| `imb` | Classification | Seeded, approximately 90/10 imbalanced data from `make_classification` |
| `moons` | Classification | Noisy `make_moons` with irrelevant features |
| `diab` | Regression | [scikit-learn diabetes dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html) |
| `fried` | Regression | Seeded nonlinear `make_friedman1` simulation |
| `bike` | Regression | Simulated demand with time-of-day, weekday and nonlinear effects; not the Kaggle Bike Sharing dataset |
| `iris` | Clustering | [scikit-learn iris dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html) |
| `blobs` | Clustering | Seeded four-cluster `make_blobs` plus irrelevant features |
| `moons_c` | Clustering | Non-convex `make_moons` groups |
| `blobs5` | Clustering | Five clusters with heterogeneous variance |

The generated tables introduce mixed types, missingness, large differences in scale, constants, duplicate or irrelevant columns and noise. Supervised cases use the original seeded holdout split (approximately 60% train / 40% test), with held-out labels stored separately. The clustering truth labels are used only after fitting to calculate adjusted Rand index (ARI).

## Optional public examples

Download these separately from their source pages and observe their individual licensing and attribution requirements. The repository's MIT license covers the project code, not third-party datasets.

| Example | Source | Expected filename | Task |
|---|---|---|---|
| Telco Customer Churn | [Kaggle / IBM sample data](https://www.kaggle.com/blastchar/telco-customer-churn) | `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Classification |
| AI4I 2020 Predictive Maintenance | [UCI, DOI 10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C) | `ai4i2020.csv` | Classification |
| Mall Customer Segmentation | [Kaggle](https://www.kaggle.com/vjchoudhary7/customer-segmentation-tutorial-in-python) | `Mall_Customers.csv` | Clustering |

The historical measurements in [real_results.json](real_results.json) came from the original uploaded package; they were not rerun in the portfolio refresh. AI4I is itself a simulated industrial dataset. Mall example labels are not available, so five groups is simply the example's assumed cluster count.

```bash
python validate_real.py --data-dir /path/to/csv-folder --report out_public_examples.json
```

For the two classification examples, the validator uses a fixed stratified 75/25 train/test split. It excludes the AI4I outcome-related failure indicators and Product ID to reduce leakage. No network access is required at evaluation time once the CSVs are present.

## Finance-oriented portfolio case study

The credit-risk exercise in [portfolio_benchmark.py](portfolio_benchmark.py) creates 4,800 entirely fictitious observations across 24 monthly cohorts. Earlier cohorts train the classifier, and the final six cohorts form a temporal holdout. Only simulated pre-outcome credit features are provided to either model.

The exercise introduces missingness, class imbalance, nonlinear effects and a modest shift in the later-cohort default process. It measures ROC-AUC, average precision, Brier score and log loss, alongside classification metrics. It is not a real credit-risk dataset, a lending decision tool or evidence of performance on real portfolios.

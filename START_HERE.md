# Start here

The [README](README.md) is the main project guide. For an interactive introduction, open the [self-contained Google Colab notebook](https://colab.research.google.com/github/DimitriAntypas/unknown-dataset-hackathon/blob/main/Unknown_Dataset_Hackathon.ipynb).

## Run locally

Use Python 3.12 and a fresh virtual environment:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python make_synthetic.py
python main.py --train synth/bc_train.csv --test synth/bc_test.csv --target target --task classification --id-col row_id --out-dir out/demo
```

Inspect `out/demo/predictions.csv` and `out/demo/profile.json`.

## Reproduce the portfolio evaluation

```bash
python -m pip install -r requirements-portfolio.txt
python portfolio_benchmark.py --plots
```

See [the full results](PORTFOLIO_RESULTS.md) and [dataset sources](DATASETS.md). The earlier submission instructions are retained in [repository history](https://github.com/DimitriAntypas/unknown-dataset-hackathon/tree/6118ded88ccfdab810b86a19350ddb044de5b375).

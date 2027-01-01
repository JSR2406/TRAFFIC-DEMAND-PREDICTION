# Traffic Demand Prediction

Offline regression experiment for a **normalized** demand target using time, geohash location, road and weather features. There is no live traffic feed, calendar-date interpretation, routing service or verified demand forecast.

## Reproduce

Python 3.11+ (3.12 tested). The default is the bounded histogram-gradient model and historical baseline. Optional fixed-weight LightGBM, XGBoost and CatBoost retain the original ensemble workflow without training/test leakage or fitting a stacker to held-out outcomes.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python solution.py --output-dir artifacts/hgb-review
# Optional: fit on all labeled rows after evaluation and produce an unlabeled submission.
python solution.py --predict-test --output-dir artifacts/hgb-submission
# Optional native ensemble (larger package and compute requirements):
python -m pip install -r requirements-ensemble.txt
python solution.py --models hgb,lgb,xgb,cat --iterations 40 --threads 1 --output-dir artifacts/blend-review
```

Choose a new output directory each run; the existing checked-in submission and dataset are never modified. Use `--data-kind synthetic_fixture` for explicitly fictional inputs; other local CSV provenance remains unverified. Input hashes, dependency versions, split coverage, metrics, hyperparameters, and the baseline are written to `metrics.json`. Unlabeled test predictions are generated only if explicitly requested; no accuracy is available without labels.

The checked-in source data's publisher, collection procedure and reuse rights remain unknown. Review [evaluation details and limitations](docs/EVALUATION.md). Do not infer live demand from these local results or redistribute the dataset without establishing rights.

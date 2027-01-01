"""Offline normalized demand regression. No live traffic data or current forecast."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 42
REQUIRED = {"Index", "geohash", "day", "timestamp", "RoadType", "NumberofLanes",
            "LargeVehicles", "Landmarks", "Temperature", "Weather"}
BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
MODEL_NAMES = ("hgb", "lgb", "xgb", "cat")
SOURCE_NOTE = "Repository CSVs; publisher, collection process, dates and reuse rights are unverified. Offline normalized target only."


def read_versioned_csv(path: Path) -> tuple[pd.DataFrame,str]:
    raw = path.read_bytes()
    return pd.read_csv(BytesIO(raw)), hashlib.sha256(raw).hexdigest()


def time_key(frame: pd.DataFrame) -> pd.Series:
    """Relative day * 1440 + time-of-day minutes; day is not a calendar date."""
    parsed = frame["timestamp"].astype("string").str.extract(r"^(\d{1,2}):(\d{1,2})$")
    hour = pd.to_numeric(parsed[0], errors="coerce")
    minute = pd.to_numeric(parsed[1], errors="coerce")
    day = pd.to_numeric(frame["day"], errors="coerce")
    if (not np.isfinite(day.to_numpy(dtype=float)).all()
            or (day < 0).any() or (day > 1_000_000).any() or (day % 1 != 0).any()
            or hour.isna().any() or minute.isna().any()
            or not hour.between(0, 23).all() or not minute.between(0, 59).all()):
        raise ValueError("Invalid relative day or timestamp")
    return (day.astype("int64") * 1440 + hour.astype("int64") * 60 + minute.astype("int64"))


def validate(frame: pd.DataFrame, *, labeled: bool) -> pd.DataFrame:
    expected = REQUIRED | ({"demand"} if labeled else set())
    if set(frame.columns) != expected or frame.empty:
        raise ValueError("Unexpected input schema or empty frame")
    result = frame.copy()
    if result.Index.isna().any() or result.Index.duplicated().any():
        raise ValueError("Index must be present and unique")
    geo = result.geohash.astype("string")
    if not geo.str.fullmatch(r"[0123456789bcdefghjkmnpqrstuvwxyz]{6}", na=False).all():
        raise ValueError("Invalid six-character geohash")
    result["geohash"] = geo.astype(str)
    result["_time"] = time_key(result)
    if result.duplicated(["geohash", "_time"]).any():
        raise ValueError("Duplicate location/time observations")
    for name in ("day", "NumberofLanes", "Temperature"):
        numeric = pd.to_numeric(result[name], errors="coerce")
        if (result[name].notna() & numeric.isna()).any() or np.isinf(numeric.to_numpy(dtype=float)).any():
            raise ValueError(f"Invalid numeric input: {name}")
        if name != "Temperature" and (numeric.isna().any() or (numeric % 1 != 0).any()):
            raise ValueError(f"Missing/non-integer {name}")
        if name == "NumberofLanes" and (numeric <= 0).any():
            raise ValueError("NumberofLanes must be positive")
        result[name] = numeric
    if labeled:
        target = pd.to_numeric(result.demand, errors="coerce")
        if not np.isfinite(target.to_numpy(dtype=float)).all() or not target.between(0, 1).all():
            raise ValueError("Normalized demand must be finite and in [0,1]")
        result["demand"] = target
    result["_group"] = result.geohash.str[:5]
    return result.sort_values(["_time", "geohash"], kind="mergesort").reset_index(drop=True)


@dataclass(frozen=True)
class Split:
    name: str
    train: pd.DataFrame
    holdout: pd.DataFrame


def make_splits(frame: pd.DataFrame, *, fraction: float = 0.2, seed: int = SEED) -> list[Split]:
    """Strict future-time holdout and independent future/new-prefix holdout.

    Time groups are never split. The geography test excludes all training rows
    from the selected geohash-prefix groups, regardless of timestamps.
    """
    if not 0 < fraction < .5:
        raise ValueError("Holdout fraction must be between 0 and 0.5")
    times = np.sort(frame["_time"].unique())
    if len(times) < 5:
        raise ValueError("Need at least five distinct time groups")
    n_test = max(1, int(np.ceil(len(times) * fraction)))
    boundary = times[-n_test]
    historical = frame[frame["_time"] < boundary]
    future = frame[frame["_time"] >= boundary]
    # Select from input geography only, never from demand values. Restrict to
    # prefixes present in both time partitions so a real cold-location stress
    # group has observed future labels; the future labels are never inspected.
    groups = sorted(set(historical["_group"]) & set(future["_group"]))
    if len(groups) < 2:
        raise ValueError("Need at least two shared spatial prefixes for geographic holdout")
    selected = np.random.default_rng(seed).choice(groups, size=max(1, int(np.ceil(len(groups)*fraction))), replace=False)
    geo_train = historical[~historical["_group"].isin(selected)]
    geo_test = future[future["_group"].isin(selected)]
    if geo_train.empty or geo_test.empty:
        raise ValueError("Geographic holdout is empty")
    return [Split("future_time", historical, future),
            Split("future_unseen_geohash5_prefix", geo_train, geo_test)]


def decode_geohash(value: str) -> tuple[float, float]:
    lat_min, lat_max, lon_min, lon_max = -90., 90., -180., 180.
    longitude = True
    for char in value:
        bits = BASE32.index(char)
        for shift in range(4, -1, -1):
            bit = bits & (1 << shift)
            if longitude:
                mid = (lon_min + lon_max) / 2
                if bit: lon_min = mid
                else: lon_max = mid
            else:
                mid = (lat_min + lat_max) / 2
                if bit: lat_min = mid
                else: lat_max = mid
            longitude = not longitude
    return (lat_min + lat_max)/2, (lon_min + lon_max)/2


CATEGORICAL = ["geo4", "geo5", "RoadType", "Weather", "LargeVehicles", "Landmarks"]
NUMERIC = ["latitude", "longitude", "NumberofLanes", "Temperature", "day", "time_sin", "time_cos"]


def features(frame: pd.DataFrame) -> pd.DataFrame:
    """Row-local, deterministic features. No target stats, test-fit encoders or clustering."""
    out = frame[["NumberofLanes", "Temperature", "day", "RoadType", "Weather", "LargeVehicles", "Landmarks"]].copy()
    # Decode unique spatial cells once per frame; this is not fitted preprocessing.
    coords = {g: decode_geohash(g) for g in frame.geohash.unique()}
    out["latitude"] = frame.geohash.map(lambda g: coords[g][0])
    out["longitude"] = frame.geohash.map(lambda g: coords[g][1])
    out["geo4"] = frame.geohash.str[:4]
    out["geo5"] = frame.geohash.str[:5]
    radians = 2 * np.pi * (frame["_time"] % 1440) / 1440
    out["time_sin"], out["time_cos"] = np.sin(radians), np.cos(radians)
    for col in CATEGORICAL:
        out[col] = out[col].fillna("Unknown").astype(str)
    return out[NUMERIC+CATEGORICAL]


@dataclass(frozen=True)
class HistoricalBaseline:
    last_by_location: dict
    hour_medians: dict
    global_median: float

    @classmethod
    def fit(cls, training: pd.DataFrame) -> "HistoricalBaseline":
        ordered = training.sort_values("_time", kind="mergesort")
        last = ordered.groupby("geohash")["demand"].last().to_dict()
        hourly = ordered.groupby((ordered["_time"] % 1440)//60)["demand"].median().to_dict()
        return cls(last, hourly, float(ordered.demand.median()))

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        location = frame.geohash.map(self.last_by_location)
        hourly = ((frame["_time"] % 1440)//60).map(self.hour_medians)
        return location.fillna(hourly).fillna(self.global_median).to_numpy(dtype=float)


def model_pipeline(name: str, seed: int, iterations: int, threads: int) -> Pipeline:
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    if name == "hgb":
        estimator = HistGradientBoostingRegressor(max_iter=iterations, max_leaf_nodes=31,
            learning_rate=.06, random_state=seed, early_stopping=False)
    elif name == "lgb":
        from lightgbm import LGBMRegressor
        estimator = LGBMRegressor(n_estimators=iterations, learning_rate=.06, num_leaves=31,
            random_state=seed, n_jobs=threads, verbosity=-1)
    elif name == "xgb":
        from xgboost import XGBRegressor
        estimator = XGBRegressor(n_estimators=iterations, learning_rate=.06, max_depth=6,
            random_state=seed, n_jobs=threads, verbosity=0, tree_method="hist")
    elif name == "cat":
        from catboost import CatBoostRegressor
        estimator = CatBoostRegressor(iterations=iterations, learning_rate=.06, depth=6,
            random_seed=seed, thread_count=threads, verbose=False, allow_writing_files=False)
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("prepare", preprocessing), ("model", estimator)])


def bounded_prediction(pred: np.ndarray, n: int) -> np.ndarray:
    pred = np.asarray(pred, dtype=float)
    if pred.shape != (n,) or not np.isfinite(pred).all():
        raise ValueError("Invalid prediction output")
    # Target is normalized; clip both model scores and submitted predictions alike.
    return np.clip(pred, 0., 1.)


def fit_predict(training: pd.DataFrame, evaluation: pd.DataFrame, names: tuple[str,...],
                seed: int, iterations: int, threads: int) -> dict[str,np.ndarray]:
    from threadpoolctl import threadpool_limits
    x_train, x_evaluation = features(training), features(evaluation)
    predictions = {}
    with threadpool_limits(limits=threads):
        for name in names:
            estimator = model_pipeline(name, seed, iterations, threads)
            estimator.fit(x_train, training.demand.to_numpy())
            predictions[name] = bounded_prediction(estimator.predict(x_evaluation), len(evaluation))
    # Fixed equal weights; no optimization on held-out labels.
    predictions["equal_weight_blend"] = np.mean(list(predictions.values()), axis=0)
    return predictions


def metrics(y: np.ndarray, prediction: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    prediction = bounded_prediction(prediction, len(y))
    return {"count": int(len(y)), "MAE": float(mean_absolute_error(y,prediction)),
            "RMSE": float(np.sqrt(mean_squared_error(y,prediction))),
            "R2": float(r2_score(y,prediction)) if len(y)>1 and np.ptp(y)>0 else None}


def evaluate(split: Split, names: tuple[str,...], seed: int, iterations: int, threads: int) -> dict:
    train, holdout = split.train, split.holdout
    if train["_time"].max() >= holdout["_time"].min():
        raise ValueError("Nonchronological split")
    groups_overlap = set(train["_group"]) & set(holdout["_group"])
    if split.name == "future_unseen_geohash5_prefix" and groups_overlap:
        raise ValueError("Geographic split contaminated")
    y = holdout.demand.to_numpy()
    baseline = HistoricalBaseline.fit(train).predict(holdout)
    predictions = fit_predict(train, holdout, names, seed, iterations, threads)
    return {
        "train_rows": len(train), "holdout_rows": len(holdout),
        "train_time_min": int(train["_time"].min()), "train_time_max": int(train["_time"].max()),
        "holdout_time_min": int(holdout["_time"].min()), "holdout_time_max": int(holdout["_time"].max()),
        "train_time_groups": int(train["_time"].nunique()), "holdout_time_groups": int(holdout["_time"].nunique()),
        "overlapping_geohash5_prefix_count": len(groups_overlap),
        "known_location_fraction": float(holdout.geohash.isin(train.geohash).mean()),
        "baseline": metrics(y,baseline),
        "models": {name:metrics(y,pred) for name,pred in predictions.items()},
    }


def parse_models(value: str) -> tuple[str,...]:
    names=tuple(x.strip() for x in value.split(",") if x.strip())
    if not names or len(set(names))!=len(names) or not set(names).issubset(MODEL_NAMES):
        raise argparse.ArgumentTypeError("Models must be distinct names from hgb,lgb,xgb,cat")
    return names


def package_versions() -> dict:
    out={}
    for p in ("numpy","pandas","scikit-learn","threadpoolctl","lightgbm","xgboost","catboost"):
        try:out[p]=version(p)
        except PackageNotFoundError:out[p]=None
    return out


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,default=Path("train.csv"))
    parser.add_argument("--test",type=Path,default=Path("test.csv"))
    parser.add_argument("--output-dir",type=Path,default=Path("artifacts/offline-run"))
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--data-kind",choices=("local_csv_unverified","synthetic_fixture"),default="local_csv_unverified",help="Explicit labeling only; hashes record the exact input bytes")
    parser.add_argument("--holdout-fraction",type=float,default=.2)
    parser.add_argument("--models",type=parse_models,default=("hgb",),help="hgb or comma-separated hgb,lgb,xgb,cat. Fixed equal-weight blend.")
    parser.add_argument("--iterations",type=int,default=40)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--predict-test",action="store_true",help="Refit on all labels and create a new unlabeled submission file")
    args=parser.parse_args(argv)
    if args.iterations < 1 or args.iterations > 1000 or not 1 <= args.threads <= 8:
        parser.error("iterations 1–1000, threads 1–8")
    if args.output_dir.exists():
        parser.error("Output directory already exists; choose a new one. No overwrite.")
    raw_train, train_hash=read_versioned_csv(args.train)
    train=validate(raw_train,labeled=True)
    report={
        "source":("Explicitly labeled synthetic fixture; not traffic performance evidence." if args.data_kind=="synthetic_fixture" else SOURCE_NOTE if args.train.resolve()==(Path(__file__).resolve().parent/"train.csv") else "Caller-supplied local CSV; publisher, collection procedure and rights unverified."),
        "data_mode":args.data_kind, "train_sha256":train_hash,
        "train_rows":len(train), "seed":args.seed, "models":list(args.models),"iterations":args.iterations,
        "threads":args.threads,"holdout_fraction_of_time_groups":args.holdout_fraction,
        "features":{"numeric":NUMERIC,"categorical":CATEGORICAL},"libraries":package_versions(),
        "decision_rule":"fixed equal-weight blend, no tuning on holdout",
        "baseline_rule":"last known training demand by geohash, fallback training hour median then training global median; no holdout labels used",
        "evaluation":{s.name:evaluate(s,args.models,args.seed,args.iterations,args.threads) for s in make_splits(train,fraction=args.holdout_fraction,seed=args.seed)},
    }
    submission=None
    if args.predict_test:
        raw_test, test_hash=read_versioned_csv(args.test)
        test=validate(raw_test,labeled=False)
        if train["_time"].max() >= test["_time"].min():
            raise ValueError("Test must be strictly later than labeled input")
        pred=fit_predict(train,test,args.models,args.seed,args.iterations,args.threads)["equal_weight_blend"]
        # Validation sorts by time and location; restore the original file's Index order.
        original=raw_test["Index"]
        submission=pd.DataFrame({"Index":test.Index,"demand":pred}).set_index("Index").loc[original].reset_index()
        report["unlabeled_submission"]={"test_sha256":test_hash,"rows":len(submission),"metrics":None,"reason":"No test labels supplied"}
    args.output_dir.mkdir(parents=True,exist_ok=False)
    (args.output_dir/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    if submission is not None:
        submission.to_csv(args.output_dir/"submission.csv",index=False)
    print(json.dumps({"metrics_file":str(args.output_dir/"metrics.json"),"evaluation":report["evaluation"]},indent=2,allow_nan=False))
    return 0

if __name__=="__main__":
    raise SystemExit(main())

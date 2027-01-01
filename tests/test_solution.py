"""No provider/network data: synthetic regression fixtures only."""
from __future__ import annotations
import contextlib
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from solution import (
    validate, make_splits, features, HistoricalBaseline, fit_predict, evaluate,
    metrics, bounded_prediction, main, NUMERIC, CATEGORICAL,
)


def fixture(groups: int = 6, periods: int = 18) -> pd.DataFrame:
    """Versioned deterministic fictional fixture, independent of checked-in traffic CSV."""
    records = []
    for t in range(periods):
        for g in range(groups):
            records.append({
                "Index": 1000+t*groups+g, "geohash": f"u000{g}0",
                "day": 1, "timestamp": f"{t//4}:{(t%4)*15}",
                "demand": .08 + .03*g + .013*t + .005*((t+g)%3),
                "RoadType": "Residential" if g%2 else "Highway",
                "NumberofLanes": 1+g%3, "LargeVehicles": "Allowed",
                "Landmarks": "No", "Temperature": None if t%6==0 else 18+g,
                "Weather": "Sunny" if t%2 else "Rainy",
            })
    return pd.DataFrame(records)


class DemandTests(unittest.TestCase):
    def setUp(self):
        self.raw=fixture()
        self.frame=validate(self.raw.sample(frac=1,random_state=4),labeled=True)

    def test_time_and_geography_disjoint(self):
        time,geo=make_splits(self.frame)
        for split in (time,geo):
            self.assertLess(split.train._time.max(),split.holdout._time.min())
            self.assertFalse(set(split.train._time)&set(split.holdout._time))
        self.assertFalse(set(geo.train._group)&set(geo.holdout._group))
        self.assertFalse(set(geo.train.geohash)&set(geo.holdout.geohash))
        # Selection is label-independent, including changed held-out targets.
        modified=self.frame.copy();modified["demand"]=1-modified.demand
        for a,b in zip(make_splits(self.frame),make_splits(modified)):
            self.assertEqual(a.train.Index.tolist(),b.train.Index.tolist())
            self.assertEqual(a.holdout.Index.tolist(),b.holdout.Index.tolist())

    def test_bad_input_rejected(self):
        for col,val in [("timestamp","24:00"),("timestamp","12:60"),("timestamp","no-time"),
                        ("day",-1),("geohash","invalid"),("demand",1.1),("demand",np.nan),
                        ("Temperature",float("inf")),("NumberofLanes",0)]:
            with self.subTest(col=col,val=val):
                altered=self.raw.copy();altered[col]=altered[col].astype(object);altered.loc[0,col]=val
                with self.assertRaises(ValueError):validate(altered,labeled=True)
        duplicate=self.raw.copy();duplicate.loc[1,"Index"]=duplicate.loc[0,"Index"]
        with self.assertRaises(ValueError):validate(duplicate,labeled=True)
        duplicate=self.raw.copy();duplicate.loc[1,"geohash"]=duplicate.loc[0,"geohash"]
        with self.assertRaises(ValueError):validate(duplicate,labeled=True)

    def test_missing_temporal_spatial_support_fails(self):
        for fraction in (0,.5,-.1):
            with self.assertRaises(ValueError):make_splits(self.frame,fraction=fraction)
        with self.assertRaises(ValueError):make_splits(validate(fixture(groups=1),labeled=True))
        with self.assertRaises(ValueError):make_splits(validate(fixture(periods=3),labeled=True))

    def test_row_features_do_not_depend_on_labels_or_other_records(self):
        rows=self.frame.iloc[:12]
        altered=rows.copy();altered["demand"]=1-altered.demand
        left=features(rows)
        self.assertEqual(list(left.columns),NUMERIC+CATEGORICAL)
        self.assertNotIn("demand",left.columns)
        self.assertNotIn("Index",left.columns)
        pd.testing.assert_frame_equal(left,features(altered))
        pd.testing.assert_frame_equal(left.iloc[[0]],features(self.frame.iloc[[0]]))

    def test_baseline_only_uses_historical_labels(self):
        split=make_splits(self.frame)[0]
        baseline=HistoricalBaseline.fit(split.train.sample(frac=1,random_state=3))
        first=split.holdout.iloc[[0]].copy()
        expected=split.train[split.train.geohash==first.geohash.iloc[0]].sort_values("_time").demand.iloc[-1]
        self.assertAlmostEqual(baseline.predict(first)[0],expected)
        unknown=first.copy();unknown["geohash"]="z99990"
        hour=(int(unknown._time.iloc[0])%1440)//60
        self.assertAlmostEqual(baseline.predict(unknown)[0],baseline.hour_medians.get(hour,baseline.global_median))
        modified=split.holdout.copy();modified["demand"]=1-modified.demand
        np.testing.assert_array_equal(baseline.predict(split.holdout),baseline.predict(modified))

    def test_model_predictions_invariant_to_holdout_targets(self):
        split=make_splits(self.frame)[1]
        changed=split.holdout.copy();changed["demand"]=0.99;changed["Weather"]="Unseen weather"
        original=changed.copy();original["demand"]=0.0
        left=fit_predict(split.train,changed,("hgb",),42,5,1)
        right=fit_predict(split.train,original,("hgb",),42,5,1)
        np.testing.assert_array_equal(left["hgb"],right["hgb"])
        self.assertEqual(len(left["hgb"]),len(changed))
        self.assertTrue(np.all((left["hgb"]>=0)&(left["hgb"]<=1)))

    def test_numeric_metrics_and_cold_location_metadata(self):
        measured=metrics(np.array([.2,.4]),np.array([.3,.5]))
        self.assertAlmostEqual(measured["MAE"],.1)
        self.assertAlmostEqual(measured["RMSE"],.1)
        self.assertIsNone(metrics(np.array([.2,.2]),np.array([.3,.3]))["R2"])
        with self.assertRaises(ValueError):bounded_prediction(np.array([np.inf]),1)
        self.assertEqual(bounded_prediction(np.array([-1,2]),2).tolist(),[0,1])
        report=evaluate(make_splits(self.frame)[1],("hgb",),42,5,1)
        self.assertEqual(report["known_location_fraction"],0)
        self.assertEqual(report["overlapping_geohash5_prefix_count"],0)
        self.assertLess(report["train_time_max"],report["holdout_time_min"])
        self.assertEqual(report["baseline"]["count"],report["holdout_rows"])

    def test_cli_hashes_order_no_overwrite_and_unlabeled_no_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            train=self.raw
            future=fixture(periods=3).drop(columns="demand")
            future["day"]=2
            future=future.sample(frac=1,random_state=5)
            train.to_csv(path/"train.csv",index=False)
            future.to_csv(path/"test.csv",index=False)
            args=["--train",str(path/"train.csv"),"--test",str(path/"test.csv"),
                  "--output-dir",str(path/"out"),"--predict-test","--iterations","5","--threads","1","--data-kind","synthetic_fixture"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args),0)
            report=json.loads((path/"out/metrics.json").read_text())
            self.assertEqual(report["train_sha256"],hashlib.sha256((path/"train.csv").read_bytes()).hexdigest())
            self.assertEqual(report["unlabeled_submission"]["test_sha256"],hashlib.sha256((path/"test.csv").read_bytes()).hexdigest())
            self.assertIsNone(report["unlabeled_submission"]["metrics"])
            self.assertEqual(report["data_mode"],"synthetic_fixture")
            predictions=pd.read_csv(path/"out/submission.csv")
            self.assertEqual(predictions.Index.tolist(),future.Index.tolist())
            self.assertTrue(predictions.demand.between(0,1).all())
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):main(args)

    def test_cli_refuses_overlapping_unlabeled_time_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            self.raw.to_csv(path/"train.csv",index=False)
            self.raw.iloc[:3].drop(columns="demand").to_csv(path/"test.csv",index=False)
            args=["--train",str(path/"train.csv"),"--test",str(path/"test.csv"),
                  "--output-dir",str(path/"out"),"--predict-test","--iterations","2","--threads","1"]
            with self.assertRaisesRegex(ValueError,"strictly later"):
                main(args)
            self.assertFalse((path/"out").exists())

    @unittest.skipUnless(all(importlib.util.find_spec(pkg) for pkg in ("lightgbm","xgboost","catboost")),
                         "optional native model libraries not installed")
    def test_four_model_original_blend_on_synthetic_fixture(self):
        split=make_splits(self.frame)[0]
        predictions=fit_predict(split.train,split.holdout,("hgb","lgb","xgb","cat"),42,5,1)
        self.assertEqual(set(predictions),{"hgb","lgb","xgb","cat","equal_weight_blend"})
        np.testing.assert_allclose(predictions["equal_weight_blend"],np.mean([predictions[n] for n in ("hgb","lgb","xgb","cat")],axis=0))


if __name__=="__main__":
    unittest.main()

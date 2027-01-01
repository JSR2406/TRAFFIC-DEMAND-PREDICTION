# Offline evaluation and provenance

## Previous risks

The former solution created geohash/hour/day **target aggregates using all labels before shuffled KFold**, fit category encoders/frequencies and KMeans on train + unlabeled test data, and optimized/graded a stacker on the same out-of-fold predictions. Such R² is not an independent prospective estimate. Historical `submission.csv` and training logs remain unchanged and are not evidence of the repaired method.

## Protocol

- Dataset snapshot: 77,299 labeled rows across 105 relative timestamp groups on days 48–49; 41,778 unlabeled later rows across 47 groups. Day values are relative, not calendar dates. No publisher, chronology beyond the supplied fields, collection method, license or operational representativeness is established.
- Split latest 20% of **unique timestamp groups**, not shuffled rows. The earliest 84 groups are historical training and latest 21 groups are held out. No timestamp group crosses a boundary.
- Separately stress-test future demand in unseen geohash-5 prefixes. Seeded selection uses only prefix existence in historical and future records, not targets; every selected prefix is excluded from historical training, and evaluation contains only future records in those prefixes. Neither timestamp nor geographic group overlaps the training split.
- Row-local geohash decode, cyclical time-of-day and observed road/weather features. Fit imputation and categorical encoding on each historical partition only. No target-statistic features, cross-fold labels, train/test frequencies or test-fit clustering. Prediction covariates are assumed supplied and known at prediction time; actual future weather/road inputs are not verified.
- Historical baseline uses last available training demand by location, then training hour-of-day median, then training global median; no holdout labels or rolling online updates. Fixed HGB (or optional equal-weight four-family blend) with no holdout tuning. Report normalized MAE, RMSE and R², not accuracy. R² is null for constant/single-row target.
- Optional final refit on all labeled records predicts only strictly later unlabeled input, preserving original Index order and [0,1] range. No unlabeled test metrics are fabricated.

## One reproducible local run

Source: checked-in train CSV SHA-256 `9909928489632f720f6f65e051e141f98840021873694a994d62403386b99671`. Test CSV SHA-256 `378239b11a009c3cd352574db32dd8f200524659335752a9908f49be6f86e53d`. Python 3.12, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, threadpoolctl 3.6.0. HGB 40 iterations, one thread, seed 42. Initial 140-iteration run was terminated by local resource limits; the bounded run evaluated all rows in the prescribed partitions.

| Holdout | Train rows | Held-out rows | Baseline MAE | HGB MAE | Baseline RMSE | HGB RMSE | Baseline R² | HGB R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Future time groups | 62,217 | 15,082 | .06969 | .04291 | .12259 | .06643 | .11234 | .73937 |
| Future, unseen geohash-5 prefixes | 45,967 | 3,993 | .08977 | .05053 | .16492 | .08204 | -.26039 | .68808 |

In the first protocol, 99.78% of holdout rows are at locations known from historical training. In the second, location and geohash-5 overlap are zero. This is a single local benchmark on a dataset of unknown provenance, not live-world predictive accuracy or reproducible evidence about another city, season or time period. Optional native ensemble performance is not asserted from this HGB run. The refit generated 41,778 valid normalized predictions for the unlabeled file; no score is available for them.

## Remaining gates

Prospective, licensed representative data and actual feature availability at inference time; additional independent periods and neighborhoods; repeat evaluation with predeclared settings; prediction uncertainty/calibration if required; resource and deployment checks for any later service. Do not redistribute data or treat any of these metrics as a live traffic accuracy claim.

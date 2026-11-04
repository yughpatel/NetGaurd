# Results Summary

Full numbers: `results/tables/summary_all_granularities_testset.csv` (aggregate) and
`results/tables/*_per_class_report_testset.csv` (per-class). Confusion matrices are in
`results/plots/`. All figures below are on the held-out official `KDDTest+` set, which
includes attack types never seen during training.

## Best model per granularity (by macro-F1)

| granularity | best model | accuracy | f1_macro | vs. majority-class baseline (acc) |
|---|---|---|---|---|
| binary | gradient_boosting | 0.795 | 0.795 | 0.431 |
| category5 | gradient_boosting_smote | 0.777 | 0.626 | 0.431 |
| multiclass | gradient_boosting_smote | 0.720 | 0.462 | 0.431 |

Categorical features (`protocol_type`, `service`, `flag`) are one-hot encoded (122
features). The table above is from that run.

## Observations

- **Gradient boosting (`HistGradientBoostingClassifier`, class-weighted) is still the
  strongest model family**, best on every granularity. On `category5` its macro-F1
  (0.62-0.63) is about 0.07-0.10 above Random Forest and KNN.
- **One-hot encoding was roughly neutral, not the big win expected for KNN.** Compared
  with the earlier label-encoded run, `category5` KNN macro-F1 went 0.543 -> 0.553 and
  `multiclass` KNN 0.334 -> 0.349 (small gains), but binary KNN got worse (0.792 -> 0.779)
  and normal-class recall for `category5` KNN dropped from 0.98 to 0.93. Most other
  changes are within about +/-0.02, and several go down (e.g. `category5`
  gradient_boosting_smote 0.644 -> 0.626). With only 67 U2R test rows, per-class
  swings of this size are noise. Treat the encoding change as a correctness fix (no
  fake ordering between services), not as a performance improvement.
- **SMOTE matters little here.** On `binary` there are no rare classes, so the SMOTE
  variants are identical to the plain ones. On `category5` and `multiclass` the effect
  is mixed and mostly small; the largest gain is `multiclass` gradient boosting
  (0.436 -> 0.462), the largest loss is `multiclass` Random Forest (0.415 -> 0.397).
  This differs from the earlier write-up, which said SMOTE mainly helps KNN. With the
  new features KNN gains only about 0.015 from SMOTE on `category5`.
- **R2L is the real weak spot.** Even the best `category5` model finds only about 16-19%
  of R2L attacks (2,885 test rows), with very high precision (0.98). Most R2L traffic
  is classified as normal. U2R recall is about 0.27-0.33 and U2R is too small
  (67 test rows) to rank models on reliably. See the per-class reports.
- **Accuracy plateaus around 0.72-0.80 on purpose**: KDDTest+ contains attack types
  absent from KDDTrain+ (an intentional NSL-KDD generalization test). A closed-set
  classifier cannot name them, and many look like normal traffic, so more tuning will
  not close this gap.

## Using a model

- `python train_model.py category5 gradient_boosting_smote` saves `models/...joblib`
  (preprocessor and model together).
- `python predict.py <category model> input.txt out.csv [--binary <binary model>]`
  scores records; `--binary` enables the two-stage mode (binary flags attacks, the
  category model names them).

Two-stage mode on `KDDTest+` (binary gradient_boosting + category5
gradient_boosting_smote) gave accuracy 0.755, slightly below the single category5 model
(0.777). The reason is 575 rows that the binary model flags as attacks but the category
model calls normal (`attack_unclassified`); the single model gets some of those right
by calling them normal. Two-stage is better for not dropping alarms, not for accuracy.

## Open next steps

- Improve R2L detection: it is the largest gap and likely needs features or data
  beyond this dataset.
- Retrain/evaluate on a more modern dataset (e.g. CIC-IDS2017/2018) to see whether the
  relative ranking (gradient boosting > RF/KNN) holds.

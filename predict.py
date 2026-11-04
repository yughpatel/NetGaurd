"""Classify connection records with a model saved by train_model.py.

Input is a headerless NSL-KDD style file: the 41 feature columns, optionally
followed by the label and difficulty columns (which are ignored), exactly like
data/raw/KDDTest+.txt.

Usage: python predict.py models/category5_random_forest_smote.joblib input.txt [output.csv]
Two-stage (binary model flags attacks, category model names them):
       python predict.py models/category5_X.joblib input.txt out.csv --binary models/binary_X.joblib
Prints the prediction counts; writes one prediction per row if output.csv is given.
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.constants import COLUMN_NAMES

N_FEATURES = 41  # columns before attack_type / difficulty_level


def load_records(path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None)
    if df.shape[1] not in (N_FEATURES, N_FEATURES + 1, len(COLUMN_NAMES)):
        raise ValueError(f"Expected {N_FEATURES} (or 42/43) columns, got {df.shape[1]}.")
    # Label/difficulty columns are never features; fill them so the shared
    # Preprocessor sees the full schema it was fitted on.
    for i in range(df.shape[1], len(COLUMN_NAMES)):
        df[i] = 0
    df.columns = COLUMN_NAMES
    return df


def predict(bundle, df: pd.DataFrame):
    # Plain array: the model may have been fitted on one (after SMOTE).
    return bundle["model"].predict(bundle["preprocessor"].transform(df).to_numpy())


UNCLASSIFIED = "attack_unclassified"


def two_stage_predict(binary_bundle, category_bundle, df: pd.DataFrame):
    """Stage 1 (binary) decides attack vs normal. Only rows it flags get a
    category from stage 2. If stage 2 disagrees and says "normal", the row
    stays flagged as an attack but is labelled UNCLASSIFIED, so the binary
    model's alarm is never silently dropped."""
    flagged = predict(binary_bundle, df) == "attack"
    out = pd.Series("normal", index=range(len(df)), dtype=object)
    if flagged.any():
        cats = pd.Series(predict(category_bundle, df[flagged]), index=out.index[flagged])
        out[flagged] = cats.where(cats != "normal", UNCLASSIFIED)
    return out.to_numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="saved model (.joblib); the category model in two-stage mode")
    ap.add_argument("input")
    ap.add_argument("output", nargs="?")
    ap.add_argument("--binary", metavar="MODEL", help="saved binary model; enables two-stage mode")
    args = ap.parse_args(argv)

    df = load_records(args.input)
    bundle = joblib.load(args.model)
    if args.binary:
        preds = two_stage_predict(joblib.load(args.binary), bundle, df)
    else:
        preds = predict(bundle, df)
    print(pd.Series(preds).value_counts().to_string())
    if args.output:
        pd.Series(preds, name="prediction").to_csv(args.output, index_label="row")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

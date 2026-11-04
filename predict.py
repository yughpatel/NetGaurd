"""Classify connection records with a model saved by train_model.py.

Input is a headerless NSL-KDD style file: the 41 feature columns, optionally
followed by the label and difficulty columns (which are ignored), exactly like
data/raw/KDDTest+.txt.

Usage: python predict.py models/category5_random_forest_smote.joblib input.txt [output.csv]
Prints the prediction counts; writes one prediction per row if output.csv is given.
"""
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
    return bundle["model"].predict(bundle["preprocessor"].transform(df))


def main(model_path, input_path, output_path=None):
    bundle = joblib.load(model_path)
    preds = predict(bundle, load_records(input_path))
    print(pd.Series(preds).value_counts().to_string())
    if output_path:
        pd.Series(preds, name="prediction").to_csv(output_path, index_label="row")
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:4])

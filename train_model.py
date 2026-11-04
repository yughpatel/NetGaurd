"""Train one final model on all of KDDTrain+ and save it for inference.

Uses the hyperparameters already chosen by CV in run_evaluation.py (read from
results/tables/<granularity>_<model>_cv_selection.csv), so run that first.

Usage: python train_model.py [granularity] [model]
       python train_model.py category5 random_forest_smote
Saves models/<granularity>_<model>.joblib (preprocessor + model together, so
inference can never use a mismatched preprocessor).
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_loader import load_train
from src.evaluate import RESULTS_DIR
from src.pipeline import MODEL_REGISTRY, apply_smote, best_params_from_cv
from src.preprocessing import Preprocessor
from src.targets import TARGET_BUILDERS

MODELS_DIR = Path(__file__).resolve().parent / "models"


def main(granularity="category5", model_key="random_forest_smote"):
    cv_path = RESULTS_DIR / "tables" / f"{granularity}_{model_key}_cv_selection.csv"
    if not cv_path.exists():
        sys.exit(f"{cv_path} not found. Run run_evaluation.py first.")
    params, _ = best_params_from_cv(model_key, pd.read_csv(cv_path))

    train_df = load_train()
    pre = Preprocessor().fit(train_df)
    y, _ = TARGET_BUILDERS[granularity](train_df, train_df)
    X = pre.transform(train_df)
    if MODEL_REGISTRY[model_key]["smote"]:
        X, y = apply_smote(np.asarray(X), np.asarray(y))

    model = MODEL_REGISTRY[model_key]["factory"](**params)
    model.fit(X, y)

    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / f"{granularity}_{model_key}.joblib"
    joblib.dump({"preprocessor": pre, "model": model, "granularity": granularity,
                 "model_key": model_key, "params": params}, out)
    print(f"Saved {out} (params={params})")


if __name__ == "__main__":
    main(*sys.argv[1:3])

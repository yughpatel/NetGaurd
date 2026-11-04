from dataclasses import dataclass, field

import pandas as pd

from src.constants import CATEGORICAL_COLUMNS, NON_FEATURE_COLUMNS


@dataclass
class Preprocessor:
    """Fits on the training split only; reused as-is on any other split so
    there is no leakage of test-set statistics into feature scaling/encoding.

    Categorical columns are one-hot encoded (not label-encoded): label
    encoding would impose an arbitrary numeric order on protocol/service/flag
    values, which distorts distances for KNN.
    """

    categories: dict = field(default_factory=dict)
    feature_columns: list = None
    feature_min: pd.Series = None
    feature_max: pd.Series = None

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        for col in CATEGORICAL_COLUMNS:
            self.categories[col] = sorted(df[col].unique())

        features = self._encode_categoricals(df)
        self.feature_columns = list(features.columns)
        self.feature_min = features.min()
        self.feature_max = features.max()
        return self

    def _encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        features = df.drop(columns=NON_FEATURE_COLUMNS + CATEGORICAL_COLUMNS)
        dummies = {}
        for col in CATEGORICAL_COLUMNS:
            for cat in self.categories[col]:
                dummies[f"{col}_{cat}"] = (df[col] == cat).astype(float)
        # A category unseen at fit time matches no column, so it becomes an
        # all-zero row for that feature instead of crashing.
        features = pd.concat([features, pd.DataFrame(dummies, index=df.index)], axis=1)
        if self.feature_columns is not None:
            features = features[self.feature_columns]
        return features

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        features = self._encode_categoricals(df)
        feature_range = (self.feature_max - self.feature_min).replace(0, 1)
        # Not clipped to [0, 1]: values outside the training range (e.g. a
        # src_bytes flood larger than anything seen in training) stay
        # informative for distance-based models instead of being flattened.
        return (features - self.feature_min) / feature_range

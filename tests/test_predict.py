import numpy as np
import pandas as pd

from predict import UNCLASSIFIED, two_stage_predict


class Identity:
    def transform(self, df):
        return df


class RowModel:
    """Predicts from a lookup on the row's 'v' value."""
    def __init__(self, mapping):
        self.mapping = mapping

    def predict(self, X):
        return np.array([self.mapping[v] for v in X[:, 0]])


def bundle(mapping):
    return {"preprocessor": Identity(), "model": RowModel(mapping)}


def test_two_stage_routing():
    df = pd.DataFrame({"v": [0, 1, 2, 3]})
    binary = bundle({0: "normal", 1: "attack", 2: "attack", 3: "attack"})
    category = bundle({0: "dos", 1: "dos", 2: "normal", 3: "probe"})
    out = two_stage_predict(binary, category, df)
    # row 0: binary says normal, category's opinion ignored
    # row 2: flagged by binary but category says normal -> kept as an alarm
    assert list(out) == ["normal", "dos", UNCLASSIFIED, "probe"]


def test_two_stage_nothing_flagged():
    df = pd.DataFrame({"v": [0, 0]})
    binary = bundle({0: "normal"})
    category = bundle({0: "dos"})
    assert list(two_stage_predict(binary, category, df)) == ["normal", "normal"]

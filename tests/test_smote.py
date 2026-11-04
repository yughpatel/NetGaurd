import numpy as np

from src.pipeline import SMOTE_GROWTH_CAP, SMOTE_TARGET_CEILING, apply_smote


def make(counts, n_features=4, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(i * 5, 1, size=(n, n_features)) for i, n in enumerate(counts.values())])
    y = np.concatenate([[name] * n for name, n in counts.items()])
    return X, y


def count(y, cls):
    return int((np.asarray(y) == cls).sum())


def test_rare_class_grows_by_cap_and_big_class_untouched():
    X, y = make({"big": 3000, "rare": 10})
    X2, y2 = apply_smote(X, y, log=lambda *_: None)
    assert count(y2, "rare") == 10 * SMOTE_GROWTH_CAP
    assert count(y2, "big") == 3000
    assert len(X2) == len(y2)


def test_growth_never_exceeds_ceiling():
    X, y = make({"big": 5000, "mid": 400})
    _, y2 = apply_smote(X, y, log=lambda *_: None)
    assert count(y2, "mid") == SMOTE_TARGET_CEILING


def test_tiny_class_with_two_rows_still_works():
    X, y = make({"big": 500, "tiny": 2})
    _, y2 = apply_smote(X, y, log=lambda *_: None)
    assert count(y2, "tiny") == 2 * SMOTE_GROWTH_CAP


def test_single_row_class_is_left_alone():
    X, y = make({"big": 500, "lonely": 1})
    _, y2 = apply_smote(X, y, log=lambda *_: None)
    assert count(y2, "lonely") == 1


def test_original_rows_are_preserved():
    X, y = make({"big": 300, "rare": 6})
    X2, _ = apply_smote(X, y, log=lambda *_: None)
    assert np.array_equal(X2[: len(X)], X)

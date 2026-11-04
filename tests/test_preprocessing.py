import pandas as pd

from src.constants import COLUMN_NAMES
from src.preprocessing import Preprocessor


def make_df(rows):
    """Build a frame with every NSL-KDD column; unspecified numeric columns
    default to 0 and only the columns a test cares about are overridden."""
    base = {c: 0 for c in COLUMN_NAMES}
    base.update({"protocol_type": "tcp", "service": "http", "flag": "SF",
                 "attack_type": "normal"})
    return pd.DataFrame([{**base, **r} for r in rows])[COLUMN_NAMES]


def test_scaling_uses_train_statistics_only():
    train = make_df([{"src_bytes": 0}, {"src_bytes": 10}])
    test = make_df([{"src_bytes": 5}, {"src_bytes": 100}])
    pre = Preprocessor().fit(train)
    out = pre.transform(test)
    assert out["src_bytes"].tolist() == [0.5, 10.0]  # test max did not leak in


def test_fit_state_is_unchanged_by_transform():
    train = make_df([{"src_bytes": 0}, {"src_bytes": 10}])
    pre = Preprocessor().fit(train)
    before = (pre.feature_min.copy(), pre.feature_max.copy(), list(pre.feature_columns))
    pre.transform(make_df([{"src_bytes": 9999, "service": "brand_new"}]))
    assert pre.feature_min.equals(before[0])
    assert pre.feature_max.equals(before[1])
    assert pre.feature_columns == before[2]


def test_one_hot_columns_and_values():
    train = make_df([{"protocol_type": "tcp"}, {"protocol_type": "udp"}])
    pre = Preprocessor().fit(train)
    out = pre.transform(train)
    assert "protocol_type" not in out.columns
    assert out["protocol_type_tcp"].tolist() == [1.0, 0.0]
    assert out["protocol_type_udp"].tolist() == [0.0, 1.0]


def test_unseen_category_becomes_all_zero_not_crash():
    train = make_df([{"service": "http"}, {"service": "ftp"}])
    pre = Preprocessor().fit(train)
    out = pre.transform(make_df([{"service": "never_seen"}]))
    service_cols = [c for c in out.columns if c.startswith("service_")]
    assert service_cols and (out[service_cols].iloc[0] == 0).all()


def test_train_and_test_columns_match_exactly():
    train = make_df([{"service": "http"}, {"service": "ftp"}])
    test = make_df([{"service": "smtp"}])
    pre = Preprocessor().fit(train)
    assert list(pre.transform(train).columns) == list(pre.transform(test).columns)


def test_constant_column_does_not_divide_by_zero():
    train = make_df([{"duration": 7}, {"duration": 7}])
    out = Preprocessor().fit(train).transform(train)
    assert out["duration"].tolist() == [0.0, 0.0]


def test_label_and_difficulty_columns_are_not_features():
    train = make_df([{}, {}])
    out = Preprocessor().fit(train).transform(train)
    assert "attack_type" not in out.columns
    assert "difficulty_level" not in out.columns

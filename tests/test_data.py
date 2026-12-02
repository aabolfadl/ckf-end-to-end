import hashlib
from importlib import resources

import numpy as np
import pandas as pd
import pytest

from ckf_e2e import data

BUNDLED_SHA256 = "e39d4adc9e616df9ff30e9bbb80e3bf22101564fe598822adc91fd561169f3d2"


def test_bundled_file_is_the_vendored_one():
    raw = resources.files("ckf_e2e.datasets").joinpath(data.BUNDLED).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BUNDLED_SHA256


def test_load_bundled():
    df = data.load()
    assert df.shape == (30_000, 24)
    assert list(df.columns[:-1]) == list(data.FEATURES)
    assert df[data.TARGET].mean() == pytest.approx(0.2212, abs=1e-4)


def test_load_from_path(tmp_path):
    path = tmp_path / "small.csv"
    data.load().head(50).to_csv(path, index=False)
    assert len(data.load(str(path))) == 50


def test_split_is_stratified_and_deterministic():
    df = data.load()
    train, test = data.split(df)
    assert (len(train), len(test)) == (24_000, 6_000)
    assert train[data.TARGET].mean() == pytest.approx(test[data.TARGET].mean(), abs=1e-3)
    train2, test2 = data.split(df)
    pd.testing.assert_frame_equal(test, test2)


def test_xy_is_float64_in_feature_order():
    X, y = data.xy(data.load().head(3))
    assert X.dtype == np.float64 and X.shape == (3, len(data.FEATURES))
    assert X[0, 0] == 30_000.0  # LIMIT_BAL of the first row
    assert y.tolist() == [0, 1, 0]


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda df: df.drop(columns=["AGE"]), "missing columns: AGE"),
        (lambda df: df.assign(AGE=np.nan), "missing values"),
        (lambda df: df.assign(default_next_month=2), "target must be 0/1"),
    ],
)
def test_check_rejects_bad_frames(mutate, message):
    with pytest.raises(ValueError, match=message):
        data.check(mutate(data.load().head(10)))

"""The credit-default dataset and the one split every step agrees on.

The pipeline's prepare step, the Katib trials and the canary probe all call these functions,
so "the test set" means the same 6,000 rows everywhere.

The model is fit on a plain float64 matrix in ``FEATURES`` order, not on a DataFrame. That is
how KServe's sklearn server will call it: a V1 request whose ``instances`` are lists of
numbers becomes ``np.array(instances)`` (kserve/utils/utils.py, ``get_predict_input``), with
no column names. Fitting the same way keeps training and serving identical and keeps the
server's logs free of feature-name warnings.
"""

from __future__ import annotations

from importlib import resources

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES: tuple[str, ...] = (
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
)
TARGET = "default_next_month"

BUNDLED = "credit-default.csv.gz"
DEFAULT_TEST_SIZE = 0.2
DEFAULT_SEED = 42


def load(source: str = "") -> pd.DataFrame:
    """Read the dataset: the copy bundled with the package, or a CSV at a path or URL.

    ``source`` may be a local path or an http(s) URL; pandas infers gzip from a ``.gz``
    suffix. An empty string means the bundled copy, which is what the pipeline uses unless
    told otherwise.
    """
    if source:
        df = pd.read_csv(source)
    else:
        with resources.files("ckf_e2e.datasets").joinpath(BUNDLED).open("rb") as fh:
            df = pd.read_csv(fh, compression="gzip")
    check(df)
    return df


def check(df: pd.DataFrame) -> None:
    """Fail early, with a readable message, on data the model can't be trained on."""
    missing = [c for c in (*FEATURES, TARGET) if c not in df.columns]
    if missing:
        raise ValueError(f"dataset is missing columns: {', '.join(missing)}")
    if df[[*FEATURES, TARGET]].isna().any().any():
        raise ValueError("dataset has missing values")
    labels = set(df[TARGET].unique())
    if not labels <= {0, 1}:
        raise ValueError(f"target must be 0/1, found {sorted(labels)}")


def split(
    df: pd.DataFrame, test_size: float = DEFAULT_TEST_SIZE, seed: int = DEFAULT_SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split. Same inputs, same rows, on every machine."""
    train, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=df[TARGET])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Features as float64 in FEATURES order, and the 0/1 target."""
    return df[list(FEATURES)].to_numpy(dtype=np.float64), df[TARGET].to_numpy(dtype=np.int64)

"""Rebuild src/ckf_e2e/datasets/credit-default.csv.gz from OpenML.

The dataset is "Default of Credit Card Clients" (Yeh and Lien, 2009; UCI ML Repository,
https://doi.org/10.24432/C55S3H), licensed CC BY 4.0, in the version TabArena curated on
OpenML (data id 46919). It is vendored into the package so that pipeline steps and Katib
trials never depend on OpenML being up: in December 2026 its API host stopped answering the
URLs scikit-learn 1.5.2 uses, so ``fetch_openml`` is not a dependable runtime input.

Changes from the OpenML file: the three categorical columns (SEX, EDUCATION, MARRIAGE) are
written as their integer codes, and the target ``DefaultOnPaymentNextMonth`` ("No"/"Yes")
becomes ``default_next_month`` (0/1). Rows and their order are unchanged.

Usage:
    uv run python scripts/vendor_dataset.py [--parquet PATH]

Without --parquet the file is downloaded. Either way its SHA-256 must match the pin below,
and the output is byte-for-byte reproducible (gzip with a fixed mtime).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import urllib.request
from pathlib import Path

import pandas as pd

PARQUET_URL = "https://data.openml.org/datasets/0004/46919/dataset_46919.pq"
PARQUET_SHA256 = "b49c5ab1e36de1a512f30523be95e996070327acf79d503745686bcdf2fc6e77"
OUT = Path(__file__).resolve().parents[1] / "src" / "ckf_e2e" / "datasets" / "credit-default.csv.gz"

CATEGORICAL_CODES = ("SEX", "EDUCATION", "MARRIAGE")
SOURCE_TARGET = "DefaultOnPaymentNextMonth"
TARGET = "default_next_month"


def read_parquet_bytes(path: Path | None) -> bytes:
    if path is not None:
        return path.read_bytes()
    with urllib.request.urlopen(PARQUET_URL, timeout=120) as resp:
        return resp.read()


def convert(raw: bytes) -> pd.DataFrame:
    digest = hashlib.sha256(raw).hexdigest()
    if digest != PARQUET_SHA256:
        raise SystemExit(f"OpenML file changed: sha256 {digest}, expected {PARQUET_SHA256}")
    df = pd.read_parquet(io.BytesIO(raw))
    for col in CATEGORICAL_CODES:
        df[col] = df[col].astype(str).astype("int64")
    df[TARGET] = df.pop(SOURCE_TARGET).map({"No": 0, "Yes": 1}).astype("int64")
    df["AGE"] = df["AGE"].astype("int64")
    if df.isna().any().any():
        raise SystemExit("unexpected missing values")
    return df


def write(df: pd.DataFrame, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    csv = df.to_csv(index=False, lineterminator="\n").encode()
    with open(out, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
        gz.write(csv)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parquet", type=Path, help="a local copy of the OpenML Parquet file")
    args = parser.parse_args()
    df = convert(read_parquet_bytes(args.parquet))
    write(df, OUT)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"wrote {OUT} ({len(df)} rows, {df[TARGET].mean():.1%} positive, sha256 {sha})")


if __name__ == "__main__":
    main()

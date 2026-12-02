"""Watch a canary: which model version answered each request?

KServe's canary split happens inside Knative, per request, and nothing in a V1 response says
which revision produced it. The models themselves do, though: version 1 and version 2 give
different probabilities for most applicants. So the probe

1. loads both versions from the MLflow registry,
2. picks the test-set row on which their P(default) differs the most,
3. sends that row N times to the InferenceService's main (split) URL,
4. attributes each answer to the version whose probability it matches,

and reports the share that reached the new version, with a 95% Wilson interval. With
``--expect 0.10`` it exits non-zero when the interval doesn't contain 10%.

``compare`` answers the question to ask *before* promoting: on the test set, how many
decisions would change?
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from ckf_e2e import data, evaluate

TOLERANCE = 1e-6


@dataclass(frozen=True)
class ProbeRow:
    features: list[float]
    p_old: float
    p_new: float


@dataclass(frozen=True)
class Tally:
    counts: Counter
    n: int

    @property
    def new_share(self) -> float:
        return self.counts["new"] / self.n

    def interval(self) -> tuple[float, float]:
        return wilson(self.counts["new"], self.n)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # At k == 0 or k == n the exact bound is 0 or 1; floating point lands a hair inside it,
    # which would make "all 100 answers came from version 2" fail an expected share of 1.0.
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


def held_out(seed: int = data.DEFAULT_SEED) -> tuple[np.ndarray, np.ndarray]:
    """The pipeline's test rows: the probe row comes from data no model was trained on."""
    _train, test = data.split(data.load(), seed=seed)
    return data.xy(test)


def pick_row(old, new, X: np.ndarray) -> ProbeRow:
    p_old, p_new = evaluate.positive_scores(old, X), evaluate.positive_scores(new, X)
    i = int(np.argmax(np.abs(p_old - p_new)))
    if abs(p_old[i] - p_new[i]) < 1e-3:
        raise ValueError("the two versions agree on every test row; there is nothing to tell apart")
    return ProbeRow(X[i].tolist(), float(p_old[i]), float(p_new[i]))


def attribute(p: float, row: ProbeRow) -> str:
    d_old, d_new = abs(p - row.p_old), abs(p - row.p_new)
    if min(d_old, d_new) > TOLERANCE:
        return "unknown"
    return "old" if d_old < d_new else "new"


def payload(row: ProbeRow) -> dict:
    # The data are whole numbers; send them as JSON integers, the way a client would.
    return {"instances": [[int(v) if float(v).is_integer() else v for v in row.features]]}


def ask(session, url: str, model: str, row: ProbeRow, timeout: float = 10.0) -> float:
    resp = session.post(f"{url}/v1/models/{model}:predict", json=payload(row), timeout=timeout)
    resp.raise_for_status()
    (probabilities,) = resp.json()["predictions"]
    return float(probabilities[1])


def run(url: str, model: str, row: ProbeRow, n: int, session=None) -> Tally:
    import requests

    session = session or requests.Session()
    url = url.rstrip("/")
    counts = Counter(attribute(ask(session, url, model, row), row) for _ in range(n))
    return Tally(counts, n)


def load_version(name: str, version: str):
    import mlflow.sklearn

    return mlflow.sklearn.load_model(f"models:/{name}/{version}")


def report(tally: Tally, row: ProbeRow, old: str, new: str) -> str:
    lo, hi = tally.interval()
    lines = [
        f"probe row: P(default) is {row.p_old:.6f} from version {old}, {row.p_new:.6f} from {new}",
        f"{tally.n} requests: {tally.counts['old']} answered by version {old}, "
        f"{tally.counts['new']} by version {new}, {tally.counts['unknown']} by neither",
        f"share reaching version {new}: {tally.new_share:.1%} (95% interval {lo:.1%} to {hi:.1%})",
    ]
    return "\n".join(lines)


def compare(old_model, new_model, X: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    p_old = evaluate.positive_scores(old_model, X)
    p_new = evaluate.positive_scores(new_model, X)
    return {
        "old": evaluate.metrics(y, p_old, threshold),
        "new": evaluate.metrics(y, p_new, threshold),
        "decisions": evaluate.decision_flips(p_old, p_new, threshold),
    }

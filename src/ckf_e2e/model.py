"""The model: gradient-boosted trees with two hyperparameters worth tuning.

Version 1 is trained with scikit-learn's defaults (``learning_rate=0.1``,
``max_leaf_nodes=31``). Katib then searches those two hyperparameters, and version 2 is
retrained with the best pair. Everything else is fixed, so the two versions differ only in
what the experiment chose.

Early stopping holds out 10% of the training rows, chosen by ``seed``, so training is
deterministic for a given seed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ckf_e2e.data import DEFAULT_SEED

MAX_ITER = 300


@dataclass(frozen=True)
class Hyperparameters:
    learning_rate: float = 0.1
    max_leaf_nodes: int = 31

    def __post_init__(self) -> None:
        if not 0 < self.learning_rate <= 1:
            raise ValueError(f"learning_rate must be in (0, 1], got {self.learning_rate}")
        if self.max_leaf_nodes < 2:
            raise ValueError(f"max_leaf_nodes must be at least 2, got {self.max_leaf_nodes}")

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def build(hp: Hyperparameters, seed: int = DEFAULT_SEED) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=hp.learning_rate,
        max_leaf_nodes=hp.max_leaf_nodes,
        max_iter=MAX_ITER,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=seed,
    )


def fit(
    X: np.ndarray, y: np.ndarray, hp: Hyperparameters, seed: int = DEFAULT_SEED
) -> HistGradientBoostingClassifier:
    return build(hp, seed).fit(X, y)


def save(model: HistGradientBoostingClassifier, path: str | Path) -> None:
    joblib.dump(model, path)


def load(path: str | Path) -> HistGradientBoostingClassifier:
    return joblib.load(path)

"""Metrics, at the level of scores and at the level of decisions.

A credit model is used through a threshold: above it, the application is flagged. So besides
the usual ranking metrics this module reports what the model *decides* at the threshold, and
how many decisions change between two models. The last one is what matters when a canary
replaces a model that is already in production.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_THRESHOLD = 0.5


def positive_scores(model, X: np.ndarray) -> np.ndarray:
    """P(default) for each row."""
    return model.predict_proba(X)[:, 1]


def metrics(y: np.ndarray, p: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> dict[str, float]:
    flagged = p >= threshold
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, flagged)),
        "precision": float(precision_score(y, flagged, zero_division=0)),
        "recall": float(recall_score(y, flagged)),
        "flag_rate": float(flagged.mean()),
    }


def decision_flips(
    p_old: np.ndarray, p_new: np.ndarray, threshold: float = DEFAULT_THRESHOLD
) -> dict[str, float]:
    """How many rows get a different decision from the new model than from the old one."""
    old, new = p_old >= threshold, p_new >= threshold
    flips = old != new
    return {
        "flips": int(flips.sum()),
        "flip_rate": float(flips.mean()),
        "newly_flagged": int((~old & new).sum()),
        "no_longer_flagged": int((old & ~new).sum()),
    }

import numpy as np

from ckf_e2e import evaluate


def test_metrics_at_threshold():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    m = evaluate.metrics(y, p, threshold=0.5)
    assert m["flag_rate"] == 0.5
    assert m["accuracy"] == 0.5
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["roc_auc"] == 0.75


def test_decision_flips():
    old = np.array([0.2, 0.6, 0.7, 0.4])
    new = np.array([0.6, 0.6, 0.3, 0.4])
    assert evaluate.decision_flips(old, new) == {
        "flips": 2,
        "flip_rate": 0.5,
        "newly_flagged": 1,
        "no_longer_flagged": 1,
    }

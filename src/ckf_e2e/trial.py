"""One Katib trial: train with the suggested hyperparameters, print the metrics.

Katib's StdOut metrics collector reads the primary container's output and keeps every
``name=value`` pair that matches its default filter (``([\\w|-]+)\\s*=\\s*([+-]?\\d*(\\.\\d+)?
([Ee][+-]?\\d+)?)``, katib v0.19.0 pkg/metricscollector/v1beta1/common/const.go). So the
contract with the Experiment is simply: print ``roc_auc=0.781234`` on a line of its own, and
print nothing else that looks like ``word=number``.

The trial never sees the test set. It splits the pipeline's training rows again (75/25) and
reports metrics on that validation part, so the test set stays untouched for the pipeline's
evaluate step.
"""

from __future__ import annotations

from ckf_e2e import data, evaluate, model

OBJECTIVE = "roc_auc"
ADDITIONAL = ("log_loss", "average_precision")
VALIDATION_SIZE = 0.25


def run(hp: model.Hyperparameters, seed: int = data.DEFAULT_SEED, source: str = "") -> dict:
    train, _test = data.split(data.load(source), seed=seed)
    fit_rows, valid_rows = data.split(train, test_size=VALIDATION_SIZE, seed=seed)
    X, y = data.xy(fit_rows)
    Xv, yv = data.xy(valid_rows)
    est = model.fit(X, y, hp, seed)
    return evaluate.metrics(yv, evaluate.positive_scores(est, Xv))


def report(metrics: dict[str, float]) -> str:
    """The lines Katib parses: the objective first, then the additional metrics."""
    return "\n".join(f"{name}={metrics[name]:.6f}" for name in (OBJECTIVE, *ADDITIONAL))

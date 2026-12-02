import re
import subprocess
import sys

from ckf_e2e import trial

# Katib's StdOut collector filter, copied from katib v0.19.0
# (pkg/metricscollector/v1beta1/common/const.go, DefaultFilter).
KATIB_DEFAULT_FILTER = re.compile(r"([\w|-]+)\s*=\s*([+-]?\d*(\.\d+)?([Ee][+-]?\d+)?)")


def katib_parse(output: str) -> dict[str, float]:
    found = {}
    for line in output.splitlines():
        for m in KATIB_DEFAULT_FILTER.finditer(line):
            found[m.group(1)] = float(m.group(2))
    return found


def test_report_is_what_katib_reads():
    out = trial.report({"roc_auc": 0.78, "log_loss": 0.43, "average_precision": 0.55})
    assert katib_parse(out) == {"roc_auc": 0.78, "log_loss": 0.43, "average_precision": 0.55}


def test_trial_command_end_to_end():
    """Run the trial exactly as the Katib Job runs it and parse its output like Katib."""
    result = subprocess.run(
        [sys.executable, "-m", "ckf_e2e", "trial", "--learning-rate=0.05", "--max-leaf-nodes=15"],
        capture_output=True,
        text=True,
        check=True,
    )
    metrics = katib_parse(result.stdout + result.stderr)
    # Only the three metrics: anything else shaped like word=number would be a stray metric.
    assert set(metrics) == {trial.OBJECTIVE, *trial.ADDITIONAL}
    assert 0.7 < metrics["roc_auc"] < 0.85


def test_trial_never_touches_the_test_rows(monkeypatch):
    from ckf_e2e import data

    seen = []
    real_xy = data.xy

    def spy(df):
        seen.append(len(df))
        return real_xy(df)

    monkeypatch.setattr(data, "xy", spy)
    trial.run(trial.model.Hyperparameters())
    assert seen == [18_000, 6_000]  # 75/25 of the 24,000 training rows; the 6,000 test rows unused

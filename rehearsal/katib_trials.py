"""A stand-in for Katib that runs katib/experiment.yaml's trial pod in Docker.

Katib itself needs a cluster. What can go wrong in a trial, though, lives in the trial
template: the image, the init container's pip command, the volume, the command line with
its ${trialParameters.*} placeholders, and the metric lines it prints. This script takes all
of those from the Experiment YAML and runs them the way the Job would:

1. the init container's command once, into a Docker volume (with the release tarball
   replaced by ``git archive HEAD``, since the tag may not be published yet);
2. for each suggestion, the primary container's command with the placeholders filled in,
   wrapped the way Katib's webhook wraps it (``sh -c "<command> 1>metrics.log 2>&1"``);
3. the metrics file parsed with Katib's default filter, and the best trial kept.

Suggestions are random draws from the experiment's feasible space (log-uniform where the
YAML says so), not TPE: the point is the trial pod, not the search.

    python rehearsal/katib_trials.py --trials 6 --out .rehearsal/best.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
KATIB_DEFAULT_FILTER = re.compile(r"([\w|-]+)\s*=\s*([+-]?\d*(\.\d+)?([Ee][+-]?\d+)?)")
VOLUME = "ckf-e2e-katib-deps"


def docker(*args: str, capture: bool = False) -> str:
    print("$ docker " + " ".join(args), flush=True)
    result = subprocess.run(["docker", *args], check=True, text=True, capture_output=capture)
    return result.stdout if capture else ""


def suggest(parameters: list[dict], rng: random.Random) -> dict[str, str]:
    values = {}
    for p in parameters:
        space = p["feasibleSpace"]
        lo, hi = float(space["min"]), float(space["max"])
        if p["parameterType"] == "int":
            values[p["name"]] = str(rng.randint(int(lo), int(hi)))
        elif space.get("distribution") == "logUniform":
            values[p["name"]] = f"{math.exp(rng.uniform(math.log(lo), math.log(hi))):.6f}"
        else:
            values[p["name"]] = f"{rng.uniform(lo, hi):.6f}"
    return values


def fill(command: list[str], trial_parameters: list[dict], values: dict[str, str]) -> list[str]:
    by_name = {tp["name"]: values[tp["reference"]] for tp in trial_parameters}
    out = []
    for arg in command:
        for name, value in by_name.items():
            arg = arg.replace("${trialParameters." + name + "}", value)
        if "${trialParameters." in arg:
            raise ValueError(f"unfilled placeholder in {arg!r}")
        out.append(arg)
    return out


def katib_metrics(text: str) -> dict[str, float]:
    found = {}
    for line in text.splitlines():
        for m in KATIB_DEFAULT_FILTER.finditer(line):
            found[m.group(1)] = float(m.group(2))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / ".rehearsal" / "best.json")
    args = parser.parse_args()

    spec = yaml.safe_load((ROOT / "katib" / "experiment.yaml").read_text())["spec"]
    template = spec["trialTemplate"]
    pod = template["trialSpec"]["spec"]["template"]["spec"]
    (init,) = pod["initContainers"]
    (primary,) = [c for c in pod["containers"] if c["name"] == template["primaryContainerName"]]
    deps_mount = init["volumeMounts"][0]["mountPath"]
    objective = spec["objective"]["objectiveMetricName"]
    env = [f"--env={e['name']}={e['value']}" for e in primary.get("env", [])]

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "release.tar.gz"
        subprocess.run(
            [
                "git",
                "-C",
                str(ROOT),
                "archive",
                "--format=tar.gz",
                "--prefix=ckf-end-to-end/",
                "-o",
                str(archive),
                "HEAD",
            ],
            check=True,
        )
        docker("volume", "create", VOLUME)
        try:
            install = [*init["command"][:-1], "/src/release.tar.gz"]
            source = f"{archive}:/src/release.tar.gz:ro"
            deps = f"{VOLUME}:{deps_mount}"
            docker("run", "--rm", "-v", deps, "-v", source, init["image"], *install)
            results = []
            rng = random.Random(args.seed)
            for i in range(args.trials):
                values = suggest(spec["parameters"], rng)
                command = " ".join(fill(primary["command"], template["trialParameters"], values))
                log = "/var/log/katib/metrics.log"
                wrapped = f"{command} 1>{log} 2>&1 && cat {log}"
                limits = primary["resources"]["limits"]
                out = docker(
                    "run", "--rm", "-v", f"{deps}:ro", *env,
                    "--cpus", limits["cpu"], "--memory", limits["memory"].replace("Gi", "g"),
                    "--tmpfs", "/var/log/katib", primary["image"], "sh", "-c", wrapped,
                    capture=True,
                )  # fmt: skip
                metrics = katib_metrics(out)
                print(f"trial {i}: {values} -> {metrics}", flush=True)
                results.append({"parameters": values, "metrics": metrics})
        finally:
            docker("volume", "rm", "-f", VOLUME)

    best = max(results, key=lambda r: r["metrics"][objective])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(best, indent=2))
    print(f"best {objective}={best['metrics'][objective]:.6f} with {best['parameters']}")


if __name__ == "__main__":
    main()

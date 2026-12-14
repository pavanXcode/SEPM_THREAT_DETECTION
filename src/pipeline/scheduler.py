"""Nightly/batch scenario scheduler logging runs to MLflow."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import mlflow
import numpy as np

from src.pipeline.run import run_idempotent_pipeline

SCENARIO_POOL: tuple[tuple[str, list[str]], ...] = (
    ("easy", ["credential_theft"]),
    ("medium", ["credential_theft", "ransomware"]),
    ("medium", ["insider_exfiltration"]),
    ("medium", ["ddos"]),
    ("hard", ["credential_theft", "ransomware"]),
)


def run_nightly_batch(
    base_seed: int = 200,
    n_scenarios: int = 4,
    duration_s: int = 900,
) -> list[dict[str, Any]]:
    """Run 3-5 randomized scenarios using a seeded RNG and log to MLflow."""
    rng = np.random.default_rng(base_seed)
    mlflow.set_tracking_uri(f"sqlite:///{(Path.cwd() / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("sentinel-range-nightly")

    results: list[dict[str, Any]] = []
    for i in range(n_scenarios):
        seed = int(rng.integers(1000, 9999))
        diff, camps = SCENARIO_POOL[int(rng.integers(0, len(SCENARIO_POOL)))]
        res = run_idempotent_pipeline(
            seed=seed,
            difficulty=diff,
            campaigns=list(camps),
            detector_name="rules",
            duration_s=duration_s,
        )
        with mlflow.start_run(run_name=f"nightly_{i}_{seed}"):
            mlflow.log_params({"seed": seed, "difficulty": diff, "campaigns": ",".join(camps)})
            mlflow.log_metrics(
                {
                    "alerts_count": res["alerts_count"],
                    "actions_count": res["actions_count"],
                    "exfiltrated_bytes": res["exfiltrated_bytes"],
                }
            )
        results.append(res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run nightly batch of random scenarios.")
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    run_nightly_batch(base_seed=args.seed, n_scenarios=args.count)


if __name__ == "__main__":
    main()

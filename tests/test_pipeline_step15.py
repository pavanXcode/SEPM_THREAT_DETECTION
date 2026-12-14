"""Step 15 tests: idempotent pipeline, PSI drift monitor, and CI 1-hour smoke."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.drift import check_feature_drift
from src.pipeline.run import run_ci_smoke, run_idempotent_pipeline


def test_idempotent_pipeline_skips_cached_stages(tmp_path: Path) -> None:
    res1 = run_idempotent_pipeline(
        seed=7,
        difficulty="medium",
        campaigns=["credential_theft"],
        detector_name="rules",
        duration_s=600,
        config_dir=Path("configs"),
        runs_root=tmp_path / "runs",
    )
    assert "simulate" not in res1["skipped_stages"]
    assert res1["alerts_count"] > 0

    res2 = run_idempotent_pipeline(
        seed=7,
        difficulty="medium",
        campaigns=["credential_theft"],
        detector_name="rules",
        duration_s=600,
        config_dir=Path("configs"),
        runs_root=tmp_path / "runs",
    )
    assert "simulate" in res2["skipped_stages"]
    assert "features" in res2["skipped_stages"]


def test_psi_drift_detection() -> None:
    rng = np.random.default_rng(42)
    ref = pd.DataFrame({"bytes_out_sum": rng.normal(1000, 100, size=500)})
    same = pd.DataFrame({"bytes_out_sum": rng.normal(1000, 100, size=500)})
    shifted = pd.DataFrame({"bytes_out_sum": rng.normal(2500, 150, size=500)})

    ok = check_feature_drift(ref, same, ["bytes_out_sum"])
    assert ok["drift_detected"] is False

    bad = check_feature_drift(ref, shifted, ["bytes_out_sum"])
    assert bad["drift_detected"] is True
    assert "bytes_out_sum" in bad["drifted_features"]


def test_ci_smoke_1h_simulation() -> None:
    res = run_ci_smoke()
    assert res["alerts_count"] >= 1
    assert res["actions_count"] >= 1

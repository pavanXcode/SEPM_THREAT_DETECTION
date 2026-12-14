"""Automatic retrain and held-out promotion gate."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from src.detect.train import run_training_pipeline


def retrain_and_maybe_promote(
    config_dir: Path = Path("configs"),
    data_root: Path = Path("data/datasets"),
    registry_dir: Path = Path("models/promoted"),
    candidate_dir: Path = Path("models/candidate"),
    duration_s: int = 900,
) -> dict[str, Any]:
    """Train candidate models and promote only if held-out F1 improves or no model exists."""
    current_f1 = -1.0
    promoted_meta = registry_dir / "promoted.json"
    if promoted_meta.exists():
        meta = json.loads(promoted_meta.read_text(encoding="utf-8"))
        current_f1 = float(meta.get("metrics", {}).get("xgboost", {}).get("f1", -1.0))

    summary = run_training_pipeline(
        config_dir=config_dir,
        data_root=data_root,
        registry_dir=candidate_dir,
        duration_s=duration_s,
    )
    new_f1 = float(summary["metrics"]["xgboost"]["f1"])

    if new_f1 >= current_f1:
        if registry_dir.exists():
            shutil.rmtree(registry_dir)
        shutil.copytree(candidate_dir, registry_dir)
        return {"promoted": True, "old_f1": current_f1, "new_f1": new_f1}

    return {"promoted": False, "old_f1": current_f1, "new_f1": new_f1}

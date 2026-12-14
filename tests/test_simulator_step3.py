"""Unit tests for Step 3: Simulator engine, benign traffic, and Parquet writers."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pandas as pd

from src.simulator.engine import SimulatorEngine
from src.simulator.topology import NetworkTopology
from src.simulator.writers import write_run_artifacts


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_same_seed_gives_byte_identical_parquet(tmp_path: Path) -> None:
    topo = NetworkTopology.from_yaml(Path("configs/topology.yaml"))

    eng1 = SimulatorEngine(topology=topo, seed=7, duration_s=1800)
    f1, a1, d1, l1 = eng1.run_batch()
    dir1 = write_run_artifacts(tmp_path / "run1", f1, a1, d1, l1, {"seed": 7})

    eng2 = SimulatorEngine(topology=topo, seed=7, duration_s=1800)
    f2, a2, d2, l2 = eng2.run_batch()
    dir2 = write_run_artifacts(tmp_path / "run2", f2, a2, d2, l2, {"seed": 7})

    for fname in ("flows.parquet", "auth.parquet", "dns.parquet", "labels.parquet"):
        assert _sha256(dir1 / fname) == _sha256(dir2 / fname)


def test_24h_run_speed_and_diurnal_bump(tmp_path: Path) -> None:
    topo = NetworkTopology.from_yaml(Path("configs/topology.yaml"))
    t0 = time.perf_counter()
    eng = SimulatorEngine(topology=topo, seed=11, duration_s=86400)
    flows, auths, dns_events, labels = eng.run_batch()
    elapsed = time.perf_counter() - t0

    assert elapsed < 120.0, f"24h simulation took {elapsed:.2f}s (>120s)"
    out = write_run_artifacts(tmp_path / "day", flows, auths, dns_events, labels, {"seed": 11})

    df = pd.read_parquet(out / "flows.parquet")
    df["hour"] = (df["ts"] % 86400) // 3600
    hourly = df.groupby("hour").size()

    work_mean = hourly.loc[9:17].mean()
    night_mean = hourly.loc[0:5].mean()
    assert work_mean > night_mean * 3.0

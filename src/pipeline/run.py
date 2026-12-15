"""Idempotent end-to-end pipeline orchestrator and CI smoke runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.core.bus import EventBus
from src.core.config import CampaignsConfig, compute_config_hash, load_validated_config
from src.core.events import Alert
from src.core.state import NetworkState
from src.detect.ml_detector import build_detector
from src.detect.train import run_training_pipeline
from src.evaluation.report import generate_html_report
from src.features.dataset import build_labeled_dataset
from src.features.windows import StreamingWindowBuilder
from src.response.engine import ResponseEngine
from src.simulator.campaigns import CampaignScheduler
from src.simulator.engine import SimulatorEngine
from src.simulator.topology import NetworkTopology
from src.simulator.writers import write_run_artifacts


def run_idempotent_pipeline(
    seed: int = 7,
    difficulty: str = "medium",
    campaigns: list[str] | None = None,
    detector_name: str = "rules",
    duration_s: int = 900,
    config_dir: Path = Path("configs"),
    runs_root: Path = Path("data/pipeline_runs"),
    response_on: bool = True,
) -> dict[str, Any]:
    """Run simulate -> features -> train/load -> replay -> report, skipping cached stages."""
    campaigns = campaigns or ["credential_theft"]
    cfg_hash = compute_config_hash(config_dir)
    run_dir = runs_root / f"seed_{seed}_{cfg_hash}"
    topo = NetworkTopology.from_yaml(config_dir / "topology.yaml")
    camp_cfg = load_validated_config(config_dir / "campaigns.yaml", CampaignsConfig)

    skipped: list[str] = []

    # Stage 1: Simulate
    if (run_dir / "flows.parquet").exists() and (run_dir / "run.json").exists():
        skipped.append("simulate")
    else:
        rng = np.random.default_rng(seed + 1000)
        sched = CampaignScheduler(
            config=camp_cfg,
            topology=topo,
            campaign_types=campaigns,
            difficulty=difficulty,
            rng=rng,
            start_ts=0,
            duration_s=duration_s,
        )
        eng = SimulatorEngine(
            topology=topo,
            seed=seed,
            duration_s=duration_s,
            noise_multiplier=camp_cfg.difficulties[difficulty].noise,
            campaign_scheduler=sched,
        )
        flows, auths, dns_events, labels = eng.run_batch()
        write_run_artifacts(
            run_dir,
            flows,
            auths,
            dns_events,
            labels,
            {"seed": seed, "config_hash": cfg_hash, "campaigns": campaigns},
        )

    # Stage 2: Features
    if (run_dir / "windows.parquet").exists():
        skipped.append("features")
    else:
        wdf = build_labeled_dataset(run_dir, topo)
        wdf.to_parquet(run_dir / "windows.parquet", index=False)

    # Stage 3: Load/Train ML if requested
    if detector_name in ("ml", "ensemble") and not Path("models/promoted/promoted.json").exists():
        run_training_pipeline(config_dir=config_dir, duration_s=600)
    else:
        skipped.append("train")

    # Stage 4: Closed-loop streaming replay & containment check
    bus = EventBus()
    state = NetworkState(now=0)
    builder = StreamingWindowBuilder(topology=topo, bus=bus, emit_interval_s=60)
    detector = build_detector(detector_name, config_dir, topo, bus=bus)
    resp = ResponseEngine.from_yaml(
        config_dir / "playbooks.yaml", topology=topo, state=state, bus=bus, enabled=response_on
    )
    alerts: list[Alert] = []
    bus.subscribe("flow", builder.on_flow)
    bus.subscribe("auth", builder.on_auth)
    bus.subscribe("auth", resp.handle_auth)
    bus.subscribe("dns", builder.on_dns)
    bus.subscribe("window", detector.handle_window)
    bus.subscribe("alert", alerts.append)
    bus.subscribe("alert", resp.handle_alert)
    bus.subscribe("window", resp.handle_window)

    rng_live = np.random.default_rng(seed + 1000)
    sched_live = CampaignScheduler(
        config=camp_cfg,
        topology=topo,
        campaign_types=campaigns,
        difficulty=difficulty,
        rng=rng_live,
        start_ts=0,
        duration_s=duration_s,
    )
    eng_live = SimulatorEngine(
        topology=topo,
        seed=seed,
        duration_s=duration_s,
        state=state,
        bus=bus,
        campaign_scheduler=sched_live,
    )
    for tick in eng_live.run(speedup=0.0):
        builder.advance_to(tick.ts)
    builder.advance_to(duration_s)

    return {
        "run_dir": str(run_dir),
        "config_hash": cfg_hash,
        "skipped_stages": skipped,
        "alerts_count": len(alerts),
        "actions_count": len(resp.actions_history),
        "exfiltrated_bytes": sched_live.total_exfiltrated_bytes(),
    }


def run_ci_smoke(config_dir: Path = Path("configs")) -> dict[str, Any]:
    """CI smoke check: 1-hour simulation, 1 campaign, assert detection & exfiltration reduction."""
    baseline = run_idempotent_pipeline(
        seed=7,
        difficulty="medium",
        campaigns=["credential_theft"],
        detector_name="rules",
        duration_s=3600,
        config_dir=config_dir,
        runs_root=Path("data/ci_smoke"),
        response_on=False,
    )
    res = run_idempotent_pipeline(
        seed=7,
        difficulty="medium",
        campaigns=["credential_theft"],
        detector_name="rules",
        duration_s=3600,
        config_dir=config_dir,
        runs_root=Path("data/ci_smoke"),
        response_on=True,
    )
    if res["alerts_count"] < 1:
        raise AssertionError("CI smoke failed: zero alerts detected")
    if res["actions_count"] < 1:
        raise AssertionError("CI smoke failed: zero containment actions triggered")
    base_exfil = float(baseline["exfiltrated_bytes"])
    resp_exfil = float(res["exfiltrated_bytes"])
    if base_exfil <= 0.0:
        raise AssertionError("CI smoke failed: baseline produced zero exfiltration")
    reduction_pct = (base_exfil - resp_exfil) / base_exfil * 100.0
    if reduction_pct < 50.0:
        raise AssertionError(
            f"CI smoke failed: exfiltration reduction {reduction_pct:.1f}% < 50% "
            f"(baseline={base_exfil}, response={resp_exfil})"
        )
    res["baseline_exfiltrated_bytes"] = baseline["exfiltrated_bytes"]
    res["exfiltration_reduction_pct"] = round(reduction_pct, 2)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentinel Range pipeline orchestrator.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--detector", default="rules")
    parser.add_argument("--duration", type=int, default=900)
    parser.add_argument("--stage", default="all", choices=["all", "train", "ci_smoke", "report"])
    args = parser.parse_args()

    if args.stage == "train":
        res = run_training_pipeline(duration_s=args.duration)
        print(json.dumps(res["metrics"], indent=2))
    elif args.stage == "ci_smoke":
        res = run_ci_smoke()
        print(json.dumps(res, indent=2))
    elif args.stage == "report":
        generate_html_report({"n_test_seeds": 0})
    else:
        res = run_idempotent_pipeline(
            seed=args.seed, detector_name=args.detector, duration_s=args.duration
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

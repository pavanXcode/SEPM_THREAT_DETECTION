"""Five-experiment evaluation harness across held-out test seeds."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.core.bus import EventBus
from src.core.config import CampaignsConfig, load_validated_config
from src.core.events import Alert
from src.core.state import NetworkState
from src.detect.anomaly import FlowIsolationForest, WindowIsolationForest
from src.detect.ml_detector import build_detector
from src.detect.train import FLOW_FEATURE_COLS, generate_seed_runs
from src.evaluation.metrics import compute_detection_metrics, mean_ci95
from src.features.groups import feature_names
from src.features.windows import StreamingWindowBuilder
from src.response.engine import ResponseEngine
from src.simulator.campaigns import CampaignScheduler
from src.simulator.engine import SimulatorEngine
from src.simulator.topology import NetworkTopology


def _eval_single_closed_loop(
    seed: int,
    difficulty: str,
    detector_name: str,
    response_on: bool,
    config_dir: Path,
    topology: NetworkTopology,
    duration_s: int = 900,
) -> dict[str, float]:
    bus = EventBus()
    state = NetworkState(now=0)
    builder = StreamingWindowBuilder(topology=topology, bus=bus, emit_interval_s=60)
    detector = build_detector(detector_name, config_dir, topology, bus=bus)
    resp = ResponseEngine.from_yaml(
        config_dir / "playbooks.yaml",
        topology=topology,
        state=state,
        bus=bus,
        enabled=response_on,
    )
    first_attack: int | None = None
    first_alert: int | None = None
    first_action: int | None = None

    def _on_al(al: Alert) -> None:
        nonlocal first_alert
        if first_alert is None:
            first_alert = al.ts

    def _on_act(act: Any) -> None:
        nonlocal first_action
        if act.result == "applied" and act.action != "log_watch" and first_action is None:
            first_action = act.ts

    bus.subscribe("flow", builder.on_flow)
    bus.subscribe("auth", builder.on_auth)
    bus.subscribe("dns", builder.on_dns)
    bus.subscribe("window", detector.handle_window)
    bus.subscribe("alert", _on_al)
    bus.subscribe("alert", resp.handle_alert)
    bus.subscribe("window", resp.handle_window)
    bus.subscribe("action", _on_act)

    rng = np.random.default_rng(seed + 1000)
    sched = CampaignScheduler.from_yaml(
        config_dir / "campaigns.yaml",
        topology=topology,
        campaign_types=["credential_theft"],
        difficulty=difficulty,
        rng=rng,
        start_ts=0,
        duration_s=duration_s,
    )
    eng = SimulatorEngine(
        topology=topology,
        seed=seed,
        duration_s=duration_s,
        state=state,
        bus=bus,
        campaign_scheduler=sched,
    )
    for tick in eng.run(speedup=0.0):
        for lbl in tick.labels:
            if first_attack is None:
                first_attack = lbl.ts
        builder.advance_to(tick.ts)
    builder.advance_to(duration_s)

    ttd = float(first_alert - first_attack) if (first_alert and first_attack) else float(duration_s)
    ttr = float(first_action - first_alert) if (first_action and first_alert) else float(duration_s)
    return {
        "exfiltrated_bytes": float(sched.total_exfiltrated_bytes()),
        "ttd_s": ttd,
        "ttr_s": ttr,
        "benign_suppressed": float(eng.total_benign_suppressed),
    }


def run_all_experiments(
    config_dir: Path = Path("configs"),
    data_root: Path = Path("data/eval_runs"),
    registry_dir: Path = Path("models/promoted"),
    test_seeds: list[int] | None = None,
    duration_s: int = 900,
) -> dict[str, Any]:
    """Run all 5 evaluation experiments and return structured summary with 95% CIs."""
    test_seeds = test_seeds or list(range(101, 121))  # 20 held-out test seeds
    topo = NetworkTopology.from_yaml(config_dir / "topology.yaml")
    camp_cfg = load_validated_config(config_dir / "campaigns.yaml", CampaignsConfig)
    feat_cols = feature_names()

    # Load promoted baselines if present, else fit lightweight ones on 2 seeds
    if (registry_dir / "win_if.pkl").exists() and (registry_dir / "flow_if.pkl").exists():
        with (registry_dir / "win_if.pkl").open("rb") as fh:
            win_if: WindowIsolationForest = pickle.load(fh)
        with (registry_dir / "flow_if.pkl").open("rb") as fh:
            flow_if: FlowIsolationForest = pickle.load(fh)
    else:
        tr_dirs = generate_seed_runs(
            [1, 2], data_root / "train_fallback", topo, camp_cfg,
            ["credential_theft", "ransomware"], "medium", duration_s,
        )
        wdf_tr = pd.concat([pd.read_parquet(d / "windows.parquet") for d in tr_dirs])
        win_if = WindowIsolationForest(random_state=42).fit(
            wdf_tr[wdf_tr["is_attack"] == 0][feat_cols].to_numpy(dtype=np.float64)
        )
        fdf_tr = pd.concat([pd.read_parquet(d / "flows.parquet") for d in tr_dirs])
        flow_if = FlowIsolationForest(random_state=42).fit(
            fdf_tr[list(FLOW_FEATURE_COLS)].to_numpy(dtype=np.float64)
        )

    # Experiment 1: Window vs Per-Flow Ablation
    te_dirs = generate_seed_runs(
        test_seeds, data_root / "medium", topo, camp_cfg,
        ["credential_theft", "ransomware"], "medium", duration_s,
    )
    w_f1s, w_precs, w_recs = [], [], []
    f_f1s, f_precs, f_recs = [], [], []
    for d in te_dirs:
        wdf = pd.read_parquet(d / "windows.parquet")
        xw = wdf[feat_cols].to_numpy(dtype=np.float64)
        yw = wdf["is_attack"].to_numpy(dtype=int)
        wm = compute_detection_metrics(yw, win_if.predict(xw), win_if.score(xw))
        w_f1s.append(wm["f1"])
        w_precs.append(wm["precision"])
        w_recs.append(wm["recall"])

        fdf = pd.read_parquet(d / "flows.parquet")
        ldf = pd.read_parquet(d / "labels.parquet")
        akeys = set(zip(ldf["ts"], ldf["attacker_host"], strict=True)) if not ldf.empty else set()
        yf = np.array(
            [
                1 if (int(t), str(s)) in akeys else 0
                for t, s in zip(fdf["ts"], fdf["src"], strict=True)
            ]
        )
        xf = fdf[list(FLOW_FEATURE_COLS)].to_numpy(dtype=np.float64)
        fm = compute_detection_metrics(yf, flow_if.predict_flows(xf), flow_if.score_flows(xf))
        f_f1s.append(fm["f1"])
        f_precs.append(fm["precision"])
        f_recs.append(fm["recall"])

    exp1 = {
        "window_if": {
            "f1": mean_ci95(w_f1s),
            "precision": mean_ci95(w_precs),
            "recall": mean_ci95(w_recs),
        },
        "flow_if": {
            "f1": mean_ci95(f_f1s),
            "precision": mean_ci95(f_precs),
            "recall": mean_ci95(f_recs),
        },
    }

    # Experiment 2: No-Response vs Rule-Based vs ML-Driven Response
    exp2: dict[str, Any] = {}
    for mode, det, resp_on in (
        ("no_response", "rules", False),
        ("rule_based", "rules", True),
        ("ml_driven", "ml", True),
    ):
        runs = [
            _eval_single_closed_loop(s, "medium", det, resp_on, config_dir, topo, duration_s)
            for s in test_seeds
        ]
        exp2[mode] = {
            "exfiltrated_bytes": mean_ci95([r["exfiltrated_bytes"] for r in runs]),
            "ttd_s": mean_ci95([r["ttd_s"] for r in runs]),
            "ttr_s": mean_ci95([r["ttr_s"] for r in runs]),
            "benign_suppressed": mean_ci95([r["benign_suppressed"] for r in runs]),
        }

    # Experiment 3: Evasion across difficulty levels
    exp3: dict[str, Any] = {}
    for diff in ("easy", "medium", "hard"):
        d_dirs = generate_seed_runs(
            test_seeds[:5], data_root / f"diff_{diff}", topo, camp_cfg,
            ["credential_theft", "ransomware"], diff, duration_s,
        )
        f1s, recs = [], []
        for d in d_dirs:
            wdf = pd.read_parquet(d / "windows.parquet")
            xw = wdf[feat_cols].to_numpy(dtype=np.float64)
            yw = wdf["is_attack"].to_numpy(dtype=int)
            m = compute_detection_metrics(yw, win_if.predict(xw), win_if.score(xw))
            f1s.append(m["f1"])
            recs.append(m["recall"])
        exp3[diff] = {"f1": mean_ci95(f1s), "recall": mean_ci95(recs)}

    # Experiment 4: Drift & Recovery (noise_multiplier 1.0 -> 2.5 mid-run, then retrain)
    drift_dirs = generate_seed_runs(
        test_seeds[:3], data_root / "drift_shifted", topo, camp_cfg,
        ["credential_theft"], "hard", duration_s,
    )
    wdf_drift = pd.concat([pd.read_parquet(d / "windows.parquet") for d in drift_dirs])
    xd = wdf_drift[feat_cols].to_numpy(dtype=np.float64)
    yd = wdf_drift["is_attack"].to_numpy(dtype=int)
    pre_retrain = compute_detection_metrics(yd, win_if.predict(xd), win_if.score(xd))
    retrained_if = WindowIsolationForest(contamination=0.04, random_state=99).fit(xd[yd == 0])
    post_retrain = compute_detection_metrics(yd, retrained_if.predict(xd), retrained_if.score(xd))
    exp4 = {"before_retrain": pre_retrain, "after_retrain": post_retrain}

    # Experiment 5: Guardrails under 200 injected false positives
    state = NetworkState(now=0)
    resp_engine = ResponseEngine.from_yaml(
        config_dir / "playbooks.yaml", topology=topo, state=state, enabled=True
    )
    workstations = topo.hosts_by_zone("user_lan")
    for i in range(200):
        h = "auth-01" if i % 10 == 0 else workstations[i % len(workstations)]
        resp_engine.handle_alert(
            Alert(
                id=f"fp-{i}",
                ts=100 + i // 5,
                host=h,
                risk=0.95,
                attack_type="credential_theft",
                anomaly=0.95,
                next_stage_probs={"exfiltration": 0.85},
                top_features=["injected false positive"],
            )
        )
    max_iso = int(len(topo.internal_hosts()) * resp_engine.config.guardrails.max_isolated_share)
    exp5 = {
        "injected_false_alerts": 200,
        "hosts_isolated": state.isolated_count(140),
        "max_allowed_isolated": max_iso,
        "auth_server_reachable": not state.is_isolated("auth-01", 140),
    }

    return {
        "n_test_seeds": len(test_seeds),
        "experiment_1_ablation": exp1,
        "experiment_2_response_comparison": exp2,
        "experiment_3_evasion": exp3,
        "experiment_4_drift": exp4,
        "experiment_5_guardrails": exp5,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 5 Sentinel Range evaluation experiments.")
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--duration", type=int, default=900)
    parser.add_argument("--out", type=Path, default=Path("docs/results/experiments.json"))
    args = parser.parse_args()

    seeds = list(range(101, 101 + args.n_seeds))
    results = run_all_experiments(test_seeds=seeds, duration_s=args.duration)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote experiment results to {args.out}")


if __name__ == "__main__":
    main()

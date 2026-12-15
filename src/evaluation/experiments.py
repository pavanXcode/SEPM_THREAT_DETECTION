"""Five-experiment evaluation harness across held-out test seeds."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.core.bus import EventBus
from src.core.config import CampaignsConfig, ThresholdsConfig, load_validated_config
from src.core.events import Alert, Auth, Dns, Flow, Label
from src.core.state import NetworkState
from src.detect.anomaly import (
    AutoencoderAnomalyDetector,
    FlowIsolationForest,
    WindowIsolationForest,
)
from src.detect.classifier import XGBAttackClassifier
from src.detect.fusion import compute_fused_risk
from src.detect.ml_detector import build_detector
from src.detect.predictor import LSTMStagePredictor, build_stage_sequences
from src.detect.train import (
    FLOW_FEATURE_COLS,
    _extract_inferred_stage_lists,
    compute_inferred_next_stage_probs,
    generate_seed_runs,
)
from src.evaluation.metrics import compute_detection_metrics, mean_ci95
from src.features.dataset import build_labeled_dataset
from src.features.groups import feature_names
from src.features.windows import StreamingWindowBuilder
from src.response.engine import ResponseEngine
from src.simulator.campaigns import CampaignScheduler
from src.simulator.engine import SimulatorEngine
from src.simulator.topology import NetworkTopology
from src.simulator.writers import write_run_artifacts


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
    bus.subscribe("auth", resp.handle_auth)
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


def _generate_midrun_shift_runs(
    seeds: list[int],
    out_root: Path,
    topology: NetworkTopology,
    camp_cfg: CampaignsConfig,
    campaign_types: list[str],
    difficulty: str = "medium",
    duration_s: int = 900,
    pre_noise: float = 1.0,
    post_noise: float = 2.5,
) -> list[Path]:
    """Simulate runs whose benign noise_multiplier shifts mid-run at duration_s // 2."""
    t_shift = duration_s // 2
    run_dirs: list[Path] = []
    for seed in seeds:
        run_dir = out_root / f"seed_{seed}"
        if (run_dir / "windows.parquet").exists() and (run_dir / "flows.parquet").exists():
            run_dirs.append(run_dir)
            continue
        rng = np.random.default_rng(seed + 1000)
        sched = CampaignScheduler(
            config=camp_cfg,
            topology=topology,
            campaign_types=campaign_types,
            difficulty=difficulty,
            rng=rng,
            start_ts=0,
            duration_s=duration_s,
        )
        eng = SimulatorEngine(
            topology=topology,
            seed=seed,
            duration_s=duration_s,
            noise_multiplier=pre_noise,
            campaign_scheduler=sched,
        )
        all_flows: list[Flow] = []
        all_auths: list[Auth] = []
        all_dns: list[Dns] = []
        all_labels: list[Label] = []
        for tick in eng.run(speedup=0.0):
            if tick.ts + 1 >= t_shift:
                eng.benign.noise_multiplier = post_noise
            all_flows.extend(tick.flows)
            all_auths.extend(tick.auths)
            all_dns.extend(tick.dns)
            all_labels.extend(tick.labels)
        write_run_artifacts(
            out_dir=run_dir,
            flows=all_flows,
            auths=all_auths,
            dns_events=all_dns,
            labels=all_labels,
            metadata={
                "seed": seed,
                "difficulty": difficulty,
                "campaigns": campaign_types,
                "t_shift": t_shift,
                "pre_noise": pre_noise,
                "post_noise": post_noise,
            },
        )
        wdf = build_labeled_dataset(run_dir, topology)
        wdf.to_parquet(run_dir / "windows.parquet", index=False)
        run_dirs.append(run_dir)
    return run_dirs


def _aggregate_seed_metrics(per_seed: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = ("f1", "precision", "recall", "pr_auc", "false_alarms_per_host_day")
    return {k: mean_ci95([m[k] for m in per_seed]) for k in keys}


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
    thresh_cfg = load_validated_config(config_dir / "thresholds.yaml", ThresholdsConfig)
    feat_cols = feature_names()
    n_hosts = len(topo.all_hosts())

    has_promoted = all(
        (registry_dir / fname).exists()
        for fname in ("win_if.pkl", "flow_if.pkl", "ae.pt", "xgb.pkl", "lstm.pt")
    )
    if has_promoted:
        with (registry_dir / "win_if.pkl").open("rb") as fh:
            win_if: WindowIsolationForest = pickle.load(fh)
        with (registry_dir / "flow_if.pkl").open("rb") as fh:
            flow_if: FlowIsolationForest = pickle.load(fh)
        ae_ckpt = torch.load(registry_dir / "ae.pt", map_location="cpu", weights_only=False)
        ae = AutoencoderAnomalyDetector(input_dim=int(ae_ckpt["input_dim"]))
        ae.net.load_state_dict(ae_ckpt["state_dict"])
        ae.threshold = float(ae_ckpt["threshold"])
        ae.scale_ref = float(ae_ckpt["scale_ref"])
        ae.scaler = ae_ckpt["scaler"]
        with (registry_dir / "xgb.pkl").open("rb") as fh:
            clf: XGBAttackClassifier = pickle.load(fh)
        lstm_ckpt = torch.load(registry_dir / "lstm.pt", map_location="cpu", weights_only=False)
        lstm = LSTMStagePredictor(seq_len=int(lstm_ckpt["seq_len"]))
        lstm.net.load_state_dict(lstm_ckpt["state_dict"])
    else:
        tr_dirs = generate_seed_runs(
            [1, 2], data_root / "train_fallback", topo, camp_cfg,
            ["credential_theft", "ransomware"], "medium", duration_s,
        )
        wdf_tr = pd.concat([pd.read_parquet(d / "windows.parquet") for d in tr_dirs])
        xw_tr = wdf_tr[feat_cols].to_numpy(dtype=np.float64)
        yw_tr = wdf_tr["is_attack"].to_numpy(dtype=int)
        win_if = WindowIsolationForest(random_state=42).fit(xw_tr[yw_tr == 0])
        fdf_tr = pd.concat([pd.read_parquet(d / "flows.parquet") for d in tr_dirs])
        flow_if = FlowIsolationForest(random_state=42).fit(
            fdf_tr[list(FLOW_FEATURE_COLS)].to_numpy(dtype=np.float64)
        )
        ae = AutoencoderAnomalyDetector(input_dim=len(feat_cols), seed=42).fit(
            xw_tr[yw_tr == 0], xw_tr[yw_tr == 0], epochs=8
        )
        clf = XGBAttackClassifier(random_state=42)
        clf.fit(
            xw_tr,
            wdf_tr["campaign_type"].astype(str).tolist(),
            xw_tr,
            wdf_tr["campaign_type"].astype(str).tolist(),
        )
        tr_in, tr_tg = build_stage_sequences(_extract_inferred_stage_lists(wdf_tr))
        lstm = LSTMStagePredictor(seq_len=4, seed=42).fit(tr_in, tr_tg, epochs=20)

    # Experiment 1: Window vs Per-Flow Ablation + AE, XGBoost & Fusion (20 held-out seeds)
    te_dirs = generate_seed_runs(
        test_seeds, data_root / "medium", topo, camp_cfg,
        ["credential_theft", "ransomware"], "medium", duration_s,
    )
    fw = thresh_cfg.fusion
    w1 = float(fw.get("w1", 0.2))
    w2 = float(fw.get("w2", 0.5))
    w3 = float(fw.get("w3", 0.3))
    exp1_raw: dict[str, list[dict[str, float]]] = {
        "window_if": [],
        "flow_if": [],
        "autoencoder": [],
        "xgboost": [],
        "fusion": [],
    }
    for d in te_dirs:
        wdf = pd.read_parquet(d / "windows.parquet")
        xw = wdf[feat_cols].to_numpy(dtype=np.float64)
        yw = wdf["is_attack"].to_numpy(dtype=int)
        exp1_raw["window_if"].append(
            compute_detection_metrics(
                yw, win_if.predict(xw), win_if.score(xw), n_hosts=n_hosts, duration_s=duration_s
            )
        )
        ae_scores = ae.score(xw)
        exp1_raw["autoencoder"].append(
            compute_detection_metrics(
                yw, ae.predict(xw), ae_scores, n_hosts=n_hosts, duration_s=duration_s
            )
        )
        xgb_probs = clf.predict_proba_dict(xw)
        xgb_atk = np.array([max(0.0, 1.0 - p.get("benign", 1.0)) for p in xgb_probs])
        xgb_pred = np.array(
            [0 if lbl == "benign" else 1 for lbl in clf.predict_labels(xw)],
            dtype=int,
        )
        exp1_raw["xgboost"].append(
            compute_detection_metrics(
                yw, xgb_pred, xgb_atk, n_hosts=n_hosts, duration_s=duration_s
            )
        )
        next_probs = compute_inferred_next_stage_probs(wdf, lstm)
        crits = np.array([topo.get_criticality(str(h)) for h in wdf["host"].tolist()])
        fused_scores = np.array(
            [
                compute_fused_risk(float(a), float(p), float(n), float(c), w1=w1, w2=w2, w3=w3)
                for a, p, n, c in zip(ae_scores, xgb_atk, next_probs, crits, strict=True)
            ],
            dtype=np.float64,
        )
        fused_pred = ((fused_scores >= thresh_cfg.alert_risk_threshold) & (xgb_atk >= 0.35)).astype(
            int
        )
        exp1_raw["fusion"].append(
            compute_detection_metrics(
                yw, fused_pred, fused_scores, n_hosts=n_hosts, duration_s=duration_s
            )
        )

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
        exp1_raw["flow_if"].append(
            compute_detection_metrics(
                yf,
                flow_if.predict_flows(xf),
                flow_if.score_flows(xf),
                n_hosts=n_hosts,
                duration_s=duration_s,
            )
        )

    exp1 = {name: _aggregate_seed_metrics(rows) for name, rows in exp1_raw.items()}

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

    # Experiment 4: Drift & Recovery (pre-shift fit, mid-run shift 1.0->2.5, 20 held-out seeds)
    t_shift = duration_s // 2
    post_duration = max(1, duration_s - t_shift)
    pre_train_dirs = _generate_midrun_shift_runs(
        [1, 2, 3, 4], data_root / "drift_train_pre", topo, camp_cfg,
        ["credential_theft"], "medium", duration_s, pre_noise=1.0, post_noise=2.5,
    )
    wdf_pre_tr = pd.concat([pd.read_parquet(d / "windows.parquet") for d in pre_train_dirs])
    pre_benign = wdf_pre_tr[(wdf_pre_tr["t_start"] < t_shift) & (wdf_pre_tr["is_attack"] == 0)]
    pre_if = WindowIsolationForest(contamination=0.04, random_state=42).fit(
        pre_benign[feat_cols].to_numpy(dtype=np.float64)
    )

    adapt_dirs = _generate_midrun_shift_runs(
        [5, 6, 7, 8], data_root / "drift_adapt_post", topo, camp_cfg,
        ["credential_theft"], "medium", duration_s, pre_noise=1.0, post_noise=2.5,
    )
    wdf_adapt = pd.concat([pd.read_parquet(d / "windows.parquet") for d in adapt_dirs])
    post_benign = wdf_adapt[(wdf_adapt["t_start"] >= t_shift) & (wdf_adapt["is_attack"] == 0)]
    retrained_if = WindowIsolationForest(contamination=0.04, random_state=99).fit(
        post_benign[feat_cols].to_numpy(dtype=np.float64)
    )

    drift_te_dirs = _generate_midrun_shift_runs(
        test_seeds, data_root / "drift_shifted", topo, camp_cfg,
        ["credential_theft"], "medium", duration_s, pre_noise=1.0, post_noise=2.5,
    )
    pre_seed_metrics: list[dict[str, float]] = []
    post_seed_metrics: list[dict[str, float]] = []
    for d in drift_te_dirs:
        wdf_d = pd.read_parquet(d / "windows.parquet")
        post_df = wdf_d[wdf_d["t_start"] >= t_shift]
        if post_df.empty:
            post_df = wdf_d
        xd = post_df[feat_cols].to_numpy(dtype=np.float64)
        yd = post_df["is_attack"].to_numpy(dtype=int)
        pre_seed_metrics.append(
            compute_detection_metrics(
                yd, pre_if.predict(xd), pre_if.score(xd), n_hosts=n_hosts, duration_s=post_duration
            )
        )
        post_seed_metrics.append(
            compute_detection_metrics(
                yd,
                retrained_if.predict(xd),
                retrained_if.score(xd),
                n_hosts=n_hosts,
                duration_s=post_duration,
            )
        )
    exp4 = {
        "n_seeds": len(drift_te_dirs),
        "t_shift": t_shift,
        "before_retrain": _aggregate_seed_metrics(pre_seed_metrics),
        "after_retrain": _aggregate_seed_metrics(post_seed_metrics),
    }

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

"""End-to-end dataset generation, baseline/ML training, MLflow logging, and promotion."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml

from src.core.config import CampaignsConfig, load_validated_config
from src.detect.anomaly import (
    AutoencoderAnomalyDetector,
    FlowIsolationForest,
    WindowIsolationForest,
)
from src.detect.classifier import XGBAttackClassifier
from src.detect.explain import ShapExplainer
from src.detect.fusion import fit_fusion_weights
from src.detect.ml_detector import infer_stage_token
from src.detect.predictor import LSTMStagePredictor, MarkovStagePredictor, build_stage_sequences
from src.evaluation.metrics import compute_detection_metrics, compute_stage_accuracy
from src.features.dataset import assert_no_label_leakage, build_labeled_dataset
from src.features.groups import feature_names
from src.simulator.campaigns import CampaignScheduler
from src.simulator.engine import SimulatorEngine
from src.simulator.topology import NetworkTopology
from src.simulator.writers import write_run_artifacts

FLOW_FEATURE_COLS: tuple[str, ...] = ("dst_port", "bytes_out", "bytes_in", "packets", "duration")


def generate_seed_runs(
    seeds: list[int],
    out_root: Path,
    topology: NetworkTopology,
    campaigns_cfg: CampaignsConfig,
    campaign_types: list[str],
    difficulty: str = "medium",
    duration_s: int = 1200,
) -> list[Path]:
    """Simulate and cache Parquet runs for each seed."""
    run_dirs: list[Path] = []
    for seed in seeds:
        run_dir = out_root / f"seed_{seed}"
        if (run_dir / "flows.parquet").exists() and (run_dir / "windows.parquet").exists():
            run_dirs.append(run_dir)
            continue
        rng = np.random.default_rng(seed + 1000)
        sched = CampaignScheduler(
            config=campaigns_cfg,
            topology=topology,
            campaign_types=campaign_types,
            difficulty=difficulty,
            rng=rng,
            start_ts=0,
            duration_s=duration_s,
        )
        noise_mult = campaigns_cfg.difficulties[difficulty].noise
        eng = SimulatorEngine(
            topology=topology,
            seed=seed,
            duration_s=duration_s,
            noise_multiplier=noise_mult,
            campaign_scheduler=sched,
        )
        flows, auths, dns_events, labels = eng.run_batch()
        write_run_artifacts(
            out_dir=run_dir,
            flows=flows,
            auths=auths,
            dns_events=dns_events,
            labels=labels,
            metadata={"seed": seed, "difficulty": difficulty, "campaigns": campaign_types},
        )
        wdf = build_labeled_dataset(run_dir, topology)
        wdf.to_parquet(run_dir / "windows.parquet", index=False)
        run_dirs.append(run_dir)
    return run_dirs


def _load_window_split(run_dirs: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for idx, d in enumerate(run_dirs):
        wdf = pd.read_parquet(d / "windows.parquet")
        wdf["__run_id"] = idx
        frames.append(wdf)
    return pd.concat(frames, ignore_index=True)


def _load_flow_split(run_dirs: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for d in run_dirs:
        fdf = pd.read_parquet(d / "flows.parquet")
        ldf = pd.read_parquet(d / "labels.parquet")
        if ldf.empty:
            fdf["is_attack"] = 0
        else:
            attack_keys = set(zip(ldf["ts"], ldf["attacker_host"], strict=True))
            fdf["is_attack"] = [
                1 if (int(ts), str(src)) in attack_keys else 0
                for ts, src in zip(fdf["ts"], fdf["src"], strict=True)
            ]
        frames.append(fdf)
    return pd.concat(frames, ignore_index=True)


def _extract_inferred_stage_lists(df: pd.DataFrame) -> list[list[str]]:
    """Build per-host stage token sequences using the live feature-based tokeniser."""
    lists: list[list[str]] = []
    attack_df = df[df["is_attack"] == 1].sort_values("t_start")
    group_cols = ["__run_id", "host"] if "__run_id" in attack_df.columns else ["host"]
    for _, grp in attack_df.groupby(group_cols, sort=False):
        seq = [infer_stage_token(row) for row in grp.to_dict(orient="records")]
        if seq:
            lists.append(seq)
    return lists


def compute_inferred_next_stage_probs(
    df: pd.DataFrame,
    lstm: LSTMStagePredictor,
) -> np.ndarray:
    """Replay windows in time order per host to get LSTM next-stage risk, matching live."""
    n = len(df)
    out = np.zeros(n, dtype=np.float64)
    host_seqs: dict[tuple[Any, str], list[str]] = {}
    has_run_id = "__run_id" in df.columns
    ordered_indices = np.argsort(df["t_start"].to_numpy(dtype=np.int64), kind="mergesort")
    records = df.to_dict(orient="records")
    for pos in ordered_indices:
        row = records[int(pos)]
        key = (row["__run_id"] if has_run_id else 0, str(row["host"]))
        seq = host_seqs.setdefault(key, [])
        tok = infer_stage_token(row)
        if not seq or seq[-1] != tok:
            seq.append(tok)
            if len(seq) > 6:
                del seq[0]
        probs = lstm.predict_proba(seq)
        out[int(pos)] = max((v for k, v in probs.items() if k != "none"), default=0.0)
    return out


def run_training_pipeline(
    config_dir: Path = Path("configs"),
    data_root: Path = Path("data/datasets"),
    registry_dir: Path = Path("models/promoted"),
    train_seeds: list[int] | None = None,
    val_seeds: list[int] | None = None,
    test_seeds: list[int] | None = None,
    campaign_types: list[str] | None = None,
    duration_s: int = 1200,
) -> dict[str, Any]:
    """Generate/load splits, train baselines + ML models, log to MLflow, and promote."""
    train_seeds = train_seeds or list(range(1, 21))
    val_seeds = val_seeds or list(range(21, 26))
    test_seeds = test_seeds or list(range(26, 31))
    campaign_types = campaign_types or ["credential_theft", "ransomware"]

    topo = NetworkTopology.from_yaml(config_dir / "topology.yaml")
    camp_cfg = load_validated_config(config_dir / "campaigns.yaml", CampaignsConfig)

    tr_dirs = generate_seed_runs(
        train_seeds, data_root, topo, camp_cfg, campaign_types, "medium", duration_s
    )
    va_dirs = generate_seed_runs(
        val_seeds, data_root, topo, camp_cfg, campaign_types, "medium", duration_s
    )
    te_dirs = generate_seed_runs(
        test_seeds, data_root, topo, camp_cfg, campaign_types, "medium", duration_s
    )

    df_tr = _load_window_split(tr_dirs)
    df_va = _load_window_split(va_dirs)
    df_te = _load_window_split(te_dirs)

    feat_cols = feature_names()
    assert_no_label_leakage(feat_cols)

    x_tr = df_tr[feat_cols].to_numpy(dtype=np.float64)
    y_tr = df_tr["is_attack"].to_numpy(dtype=int)
    x_va = df_va[feat_cols].to_numpy(dtype=np.float64)
    y_va = df_va["is_attack"].to_numpy(dtype=int)
    x_te = df_te[feat_cols].to_numpy(dtype=np.float64)
    y_te = df_te["is_attack"].to_numpy(dtype=int)

    mlflow.set_tracking_uri(f"sqlite:///{(Path.cwd() / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("sentinel-range")

    # 1. Baselines: Window IF vs Per-Flow IF
    win_if = WindowIsolationForest(contamination=0.04, random_state=42)
    win_if.fit(x_tr[y_tr == 0])
    win_if_metrics = compute_detection_metrics(y_te, win_if.predict(x_te), win_if.score(x_te))

    flow_tr = _load_flow_split(tr_dirs)
    flow_te = _load_flow_split(te_dirs)
    flow_if = FlowIsolationForest(contamination=0.04, random_state=42)
    x_flow_tr_norm = flow_tr[flow_tr["is_attack"] == 0][list(FLOW_FEATURE_COLS)].to_numpy(
        dtype=np.float64
    )
    flow_if.fit(x_flow_tr_norm)
    x_flow_te = flow_te[list(FLOW_FEATURE_COLS)].to_numpy(dtype=np.float64)
    y_flow_te = flow_te["is_attack"].to_numpy(dtype=int)
    flow_if_metrics = compute_detection_metrics(
        y_flow_te, flow_if.predict_flows(x_flow_te), flow_if.score_flows(x_flow_te)
    )

    # 2. Autoencoder
    ae = AutoencoderAnomalyDetector(input_dim=len(feat_cols), seed=42)
    ae.fit(x_tr[y_tr == 0], x_va[y_va == 0], epochs=15)
    ae_metrics = compute_detection_metrics(y_te, ae.predict(x_te), ae.score(x_te))

    # 3. XGBoost Classifier
    clf = XGBAttackClassifier(random_state=42)
    xgb_params = clf.fit(
        x_tr,
        df_tr["campaign_type"].astype(str).tolist(),
        x_va,
        df_va["campaign_type"].astype(str).tolist(),
    )
    te_preds_lbl = clf.predict_labels(x_te)
    te_preds_bin = np.array([0 if lbl == "benign" else 1 for lbl in te_preds_lbl], dtype=int)
    te_probs = clf.predict_proba_dict(x_te)
    te_attack_prob = np.array([1.0 - p.get("benign", 1.0) for p in te_probs], dtype=np.float64)
    xgb_metrics = compute_detection_metrics(y_te, te_preds_bin, te_attack_prob)

    # Recall on brute_force and exfiltration stages specifically
    stage_recalls: dict[str, float] = {}
    for st_name in ("brute_force", "exfiltration"):
        mask = df_te["stage"].to_numpy() == st_name
        if np.sum(mask) > 0:
            stage_recalls[f"xgb_recall_{st_name}"] = float(np.mean(te_preds_bin[mask] == 1))
            stage_recalls[f"win_if_recall_{st_name}"] = float(
                np.mean(win_if.predict(x_te)[mask] == 1)
            )

    # 4. Stage Predictors: Markov vs LSTM (using live inferred stage tokens)
    tr_in, tr_tg = build_stage_sequences(_extract_inferred_stage_lists(df_tr))
    te_in, te_tg = build_stage_sequences(_extract_inferred_stage_lists(df_te))

    markov = MarkovStagePredictor().fit(tr_in, tr_tg)
    markov_probs = [markov.predict_proba(s) for s in te_in]
    markov_acc = compute_stage_accuracy(te_tg, markov_probs)

    lstm = LSTMStagePredictor(seq_len=4, seed=42).fit(tr_in, tr_tg, epochs=40)
    lstm_probs = [lstm.predict_proba(s) for s in te_in]
    lstm_acc = compute_stage_accuracy(te_tg, lstm_probs)

    # 5. Fusion weights fit on validation using live inferred stage tokens
    va_ae_scores = ae.score(x_va)
    va_probs = clf.predict_proba_dict(x_va)
    va_attack_prob = np.array([1.0 - p.get("benign", 1.0) for p in va_probs], dtype=np.float64)
    va_next_prob = compute_inferred_next_stage_probs(df_va, lstm)
    va_crit = np.array(
        [topo.get_criticality(str(h)) for h in df_va["host"].tolist()],
        dtype=np.float64,
    )
    fusion_weights = fit_fusion_weights(
        va_ae_scores, va_attack_prob, va_next_prob, va_crit, y_va
    )

    # Update configs/thresholds.yaml fusion weights
    thresh_path = config_dir / "thresholds.yaml"
    thresh_raw = yaml.safe_load(thresh_path.read_text(encoding="utf-8"))
    thresh_raw["fusion"] = fusion_weights
    thresh_path.write_text(yaml.safe_dump(thresh_raw, sort_keys=False), encoding="utf-8")

    # 6. Verify SHAP explainer works on test sample
    explainer = ShapExplainer(clf.model, feat_cols)
    sample_reasons = explainer.explain_row(x_te[0], class_idx=0, width_s=60)

    # 7. Log to MLflow & save promoted model registry
    with mlflow.start_run(run_name="step11_train_all"):
        mlflow.log_params(
            {
                "n_train_seeds": len(train_seeds),
                "n_val_seeds": len(val_seeds),
                "n_test_seeds": len(test_seeds),
                "xgb_max_depth": xgb_params.get("max_depth", 3),
                "xgb_n_estimators": xgb_params.get("n_estimators", 60),
                "ae_threshold": ae.threshold,
            }
        )
        mlflow.log_metrics(
            {
                "win_if_f1": win_if_metrics["f1"],
                "win_if_pr_auc": win_if_metrics["pr_auc"],
                "flow_if_f1": flow_if_metrics["f1"],
                "flow_if_pr_auc": flow_if_metrics["pr_auc"],
                "ae_f1": ae_metrics["f1"],
                "xgb_f1": xgb_metrics["f1"],
                "xgb_pr_auc": xgb_metrics["pr_auc"],
                "markov_top1": markov_acc["top1_acc"],
                "lstm_top1": lstm_acc["top1_acc"],
                **stage_recalls,
            }
        )

    registry_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": ae.net.state_dict(),
            "input_dim": ae.input_dim,
            "threshold": ae.threshold,
            "scale_ref": ae.scale_ref,
            "scaler": ae.scaler,
        },
        registry_dir / "ae.pt",
    )
    with (registry_dir / "xgb.pkl").open("wb") as fh:
        pickle.dump(clf, fh)
    torch.save(
        {"state_dict": lstm.net.state_dict(), "seq_len": lstm.seq_len, "vocab": lstm.vocab},
        registry_dir / "lstm.pt",
    )
    with (registry_dir / "win_if.pkl").open("wb") as fh:
        pickle.dump(win_if, fh)
    with (registry_dir / "flow_if.pkl").open("wb") as fh:
        pickle.dump(flow_if, fh)
    with (registry_dir / "markov.pkl").open("wb") as fh:
        pickle.dump(markov, fh)
    (registry_dir / "feature_cols.json").write_text(
        json.dumps(feat_cols, indent=2), encoding="utf-8"
    )
    summary = {
        "promoted": True,
        "feature_cols": feat_cols,
        "fusion_weights": fusion_weights,
        "sample_shap": sample_reasons,
        "metrics": {
            "window_if": win_if_metrics,
            "flow_if": flow_if_metrics,
            "autoencoder": ae_metrics,
            "xgboost": xgb_metrics,
            "markov": markov_acc,
            "lstm": lstm_acc,
            "stage_recalls": stage_recalls,
        },
    }
    (registry_dir / "promoted.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Sentinel Range ML models.")
    parser.add_argument("--duration", type=int, default=1200)
    args = parser.parse_args()
    res = run_training_pipeline(duration_s=args.duration)
    print(json.dumps(res["metrics"], indent=2))


if __name__ == "__main__":
    main()

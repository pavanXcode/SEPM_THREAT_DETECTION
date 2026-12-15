"""Step 14 tests: 5-experiment harness and HTML report generation."""

from __future__ import annotations

from pathlib import Path

from src.evaluation.experiments import run_all_experiments
from src.evaluation.report import generate_html_report


def test_five_experiments_and_html_report(tmp_path: Path) -> None:
    results = run_all_experiments(
        config_dir=Path("configs"),
        data_root=tmp_path / "eval_runs",
        registry_dir=Path("models/promoted"),
        test_seeds=[101, 102, 103],
        duration_s=600,
    )

    out_html = tmp_path / "report.html"
    generate_html_report(results, out_html=out_html, config_dir=Path("configs"))

    assert out_html.exists()
    html = out_html.read_text(encoding="utf-8")
    for heading in (
        "Experiment 1",
        "Experiment 2",
        "Experiment 3",
        "Experiment 4",
        "Experiment 5",
    ):
        assert heading in html
    assert "data:image/png;base64," in html

    exp1 = results["experiment_1_ablation"]
    for key in ("window_if", "flow_if", "autoencoder", "xgboost", "fusion"):
        assert key in exp1
        assert "false_alarms_per_host_day" in exp1[key]

    exp4 = results["experiment_4_drift"]
    assert exp4["n_seeds"] == 3
    assert "false_alarms_per_host_day" in exp4["before_retrain"]
    assert "f1" in exp4["after_retrain"] and "ci95" in exp4["after_retrain"]["f1"]

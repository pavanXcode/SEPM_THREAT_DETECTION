"""HTML evaluation report generator from Jinja2 template and matplotlib charts."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
from jinja2 import Environment, FileSystemLoader

from src.core.config import compute_config_hash
from src.evaluation.experiments import run_all_experiments
from src.simulator.writers import _get_git_commit

matplotlib.use("Agg")

TEMPLATE_DIR = Path(__file__).parent / "templates"


def _render_exp2_chart(exp2: dict[str, Any]) -> str:
    modes = list(exp2.keys())
    means = [exp2[m]["exfiltrated_bytes"]["mean"] / 1000.0 for m in modes]
    cis = [exp2[m]["exfiltrated_bytes"]["ci95"] / 1000.0 for m in modes]

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    colors = ["#ef4444", "#3b82f6", "#22c55e"]
    ax.bar(modes, means, yerr=cis, capsize=5, color=colors[: len(modes)])
    ax.set_ylabel("Exfiltrated Data (KB)")
    ax.set_title("Damage Avoided: Exfiltrated Bytes by Response Mode")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_html_report(
    results: dict[str, Any],
    out_html: Path = Path("docs/results/report.html"),
    config_dir: Path = Path("configs"),
) -> Path:
    """Render ``out_html`` from ``results`` using Jinja2."""
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)), autoescape=True)
    tmpl = env.get_template("report.html.j2")
    chart_b64 = _render_exp2_chart(results["experiment_2_response_comparison"])

    html = tmpl.render(
        git_commit=_get_git_commit(),
        config_hash=compute_config_hash(config_dir),
        results=results,
        exp1=results["experiment_1_ablation"],
        exp2=results["experiment_2_response_comparison"],
        exp3=results["experiment_3_evasion"],
        exp4=results["experiment_4_drift"],
        exp5=results["experiment_5_guardrails"],
        chart_exp2_b64=chart_b64,
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Sentinel Range HTML evaluation report.")
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--duration", type=int, default=900)
    parser.add_argument("--json-in", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("docs/results/report.html"))
    args = parser.parse_args()

    if args.json_in is not None and args.json_in.exists():
        results = json.loads(args.json_in.read_text(encoding="utf-8"))
    else:
        seeds = list(range(101, 101 + args.n_seeds))
        results = run_all_experiments(test_seeds=seeds, duration_s=args.duration)
        json_out = args.out.parent / "experiments.json"
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    out_path = generate_html_report(results, out_html=args.out)
    print(f"Generated report at {out_path}")


if __name__ == "__main__":
    main()

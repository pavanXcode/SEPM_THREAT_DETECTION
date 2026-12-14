"""Dataset assembly, label joining, DuckDB aggregation, and leakage checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from src.core.events import LABEL_COLUMNS, Window
from src.features.groups import feature_names
from src.features.windows import build_windows_from_parquet
from src.simulator.topology import NetworkTopology


class LabelLeakageError(ValueError):
    """Raised when forbidden ground-truth label columns appear in model inputs."""


def assert_no_label_leakage(columns: list[str] | set[str]) -> None:
    """Fail immediately if any forbidden label column is present in feature columns."""
    leaked = sorted(set(columns) & set(LABEL_COLUMNS))
    if leaked:
        raise LabelLeakageError(f"Forbidden label columns leaked into features: {leaked}")


def windows_to_dataframe(windows: list[Window]) -> pd.DataFrame:
    """Convert ``Window`` contracts to a flat DataFrame and verify no label leakage."""
    if not windows:
        cols = ["host", "t_start", "width_s", *feature_names()]
        return pd.DataFrame(columns=cols)
    rows = []
    for w in windows:
        assert_no_label_leakage(w.features.keys())
        row = {"host": w.host, "t_start": w.t_start, "width_s": w.width_s}
        row.update(w.features)
        rows.append(row)
    return pd.DataFrame(rows)


def join_windows_with_labels(
    windows_df: pd.DataFrame,
    labels_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach ground-truth labels to windows for offline training and evaluation only."""
    df = windows_df.copy()
    if labels_df.empty or df.empty:
        df["is_attack"] = 0
        df["campaign_id"] = "benign"
        df["campaign_type"] = "benign"
        df["stage"] = "benign"
        return df

    con = duckdb.connect(":memory:")
    con.register("win_tbl", df)
    con.register("lbl_tbl", labels_df)
    joined = con.execute(
        """
        SELECT
            w.*,
            COALESCE(MAX(CASE WHEN l.stage IS NOT NULL THEN 1 ELSE 0 END), 0) AS is_attack,
            COALESCE(ANY_VALUE(l.campaign_id), 'benign') AS campaign_id,
            COALESCE(ANY_VALUE(l.stage), 'benign') AS stage
        FROM win_tbl w
        LEFT JOIN lbl_tbl l
          ON w.host = l.attacker_host
         AND l.ts >= w.t_start
         AND l.ts < (w.t_start + w.width_s)
        GROUP BY ALL
        ORDER BY w.t_start, w.host, w.width_s
        """
    ).df()
    con.close()

    joined["campaign_type"] = joined["campaign_id"].apply(
        lambda cid: "benign" if cid == "benign" else str(cid).rsplit("-", 1)[0]
    )
    return joined


def build_labeled_dataset(
    run_dir: Path,
    topology: NetworkTopology,
) -> pd.DataFrame:
    """Build a labeled window dataset from a simulated run directory."""
    windows = build_windows_from_parquet(run_dir, topology)
    wdf = windows_to_dataframe(windows)
    labels_df = pd.read_parquet(run_dir / "labels.parquet")
    return join_windows_with_labels(wdf, labels_df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build window feature dataset from run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--topology", type=Path, default=Path("configs/topology.yaml"))
    args = parser.parse_args()

    topo = NetworkTopology.from_yaml(args.topology)
    df = build_labeled_dataset(args.run_dir, topo)
    out_path = args.run_dir / "windows.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Wrote {len(df)} windows to {out_path}")


if __name__ == "__main__":
    main()

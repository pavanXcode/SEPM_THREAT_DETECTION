"""Deterministic Parquet and run-metadata writers."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from src.core.events import Auth, Dns, Flow, Label

FLOW_SCHEMA = pa.schema(
    [
        ("ts", pa.int64()),
        ("src", pa.string()),
        ("dst", pa.string()),
        ("dst_port", pa.int32()),
        ("proto", pa.string()),
        ("bytes_out", pa.int64()),
        ("bytes_in", pa.int64()),
        ("packets", pa.int32()),
        ("duration", pa.float64()),
        ("flags", pa.string()),
    ]
)

AUTH_SCHEMA = pa.schema(
    [
        ("ts", pa.int64()),
        ("user", pa.string()),
        ("src", pa.string()),
        ("dst", pa.string()),
        ("success", pa.bool_()),
    ]
)

DNS_SCHEMA = pa.schema(
    [
        ("ts", pa.int64()),
        ("host", pa.string()),
        ("domain", pa.string()),
    ]
)

LABEL_SCHEMA = pa.schema(
    [
        ("ts", pa.int64()),
        ("campaign_id", pa.string()),
        ("stage", pa.string()),
        ("attacker_host", pa.string()),
        ("victim_host", pa.string()),
    ]
)


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _write_table(records: list[Any], schema: pa.Schema, path: Path) -> None:
    if records:
        rows = [r.to_dict() for r in records]
        table = pa.Table.from_pylist(rows, schema=schema)
    else:
        empty_cols: dict[str, list[Any]] = {name: [] for name in schema.names}
        table = pa.Table.from_pydict(empty_cols, schema=schema)
    pq.write_table(table, path, compression="snappy")


def write_run_artifacts(
    out_dir: Path,
    flows: list[Flow],
    auths: list[Auth],
    dns_events: list[Dns],
    labels: list[Label],
    metadata: dict[str, Any],
) -> Path:
    """Write flows, auth, dns, labels Parquet files and run.json to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_table(flows, FLOW_SCHEMA, out_dir / "flows.parquet")
    _write_table(auths, AUTH_SCHEMA, out_dir / "auth.parquet")
    _write_table(dns_events, DNS_SCHEMA, out_dir / "dns.parquet")
    _write_table(labels, LABEL_SCHEMA, out_dir / "labels.parquet")

    run_meta = dict(metadata)
    run_meta.setdefault("git_commit", _get_git_commit())
    (out_dir / "run.json").write_text(
        json.dumps(run_meta, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return out_dir

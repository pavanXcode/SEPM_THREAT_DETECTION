"""Frozen shared event contracts for Sentinel Range.

All modules communicate exclusively using these contracts.
Label fields are isolated in ``Label`` and ``LABEL_COLUMNS`` and must never
reach a detector or model input.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

LABEL_COLUMNS: frozenset[str] = frozenset(
    {
        "campaign_id",
        "stage",
        "is_attack",
        "scenario",
        "attacker_host",
        "victim_host",
        "campaign_type",
    }
)


class FrozenContract(BaseModel):
    """Base frozen contract with JSON serialization helpers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    def to_json(self) -> str:
        """Serialize the contract to a JSON string."""
        return self.model_dump_json()

    def to_dict(self) -> dict[str, Any]:
        """Convert the contract to a plain Python dictionary."""
        return self.model_dump()


class Flow(FrozenContract):
    ts: int
    src: str
    dst: str
    dst_port: int
    proto: str
    bytes_out: int
    bytes_in: int
    packets: int
    duration: float
    flags: str


class Auth(FrozenContract):
    ts: int
    user: str
    src: str
    dst: str
    success: bool


class Dns(FrozenContract):
    ts: int
    host: str
    domain: str


class Label(FrozenContract):
    """Ground-truth attack label; never passed to detectors or ML models."""

    ts: int
    campaign_id: str
    stage: str
    attacker_host: str
    victim_host: str


class Window(FrozenContract):
    host: str
    t_start: int
    width_s: Literal[60, 300]
    features: dict[str, float] = Field(default_factory=dict)


class Alert(FrozenContract):
    id: str
    ts: int
    host: str
    risk: float
    attack_type: str
    anomaly: float
    class_probs: dict[str, float] = Field(default_factory=dict)
    next_stage_probs: dict[str, float] = Field(default_factory=dict)
    top_features: list[str] = Field(default_factory=list)


class Action(FrozenContract):
    id: str
    ts: int
    host_or_target: str
    action: str
    reason_alert_id: str
    expires_at: int
    reversible: bool
    guardrail_notes: str
    result: str

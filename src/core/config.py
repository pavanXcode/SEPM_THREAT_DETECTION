"""YAML configuration loader and schema validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

T = TypeVar("T", bound=BaseModel)


class ConfigValidationError(ValueError):
    """Raised when a YAML configuration file is missing, malformed, or invalid."""


class ZoneConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    role: str
    count: int = Field(ge=1)
    criticality: float = Field(ge=0.0, le=1.0)
    prefix: str


class ConnectionRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    from_zone: str
    to_zone: str
    ports: list[int] = Field(min_length=1)

    @field_validator("ports")
    @classmethod
    def _validate_ports(cls, v: list[int]) -> list[int]:
        for port in v:
            if not (1 <= port <= 65535):
                raise ValueError(f"Port {port} out of range 1..65535")
        return v


class TopologyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    zones: list[ZoneConfig] = Field(min_length=1)
    allowed_connections: list[ConnectionRule] = Field(min_length=1)
    allowlist_hosts: list[str] = Field(default_factory=list)


class ThresholdsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detector: str = Field(default="rules", pattern="^(rules|ml|ensemble)$")
    rules: dict[str, float] = Field(default_factory=dict)
    fusion: dict[str, float] = Field(default_factory=dict)
    stage_transitions: dict[str, dict[str, float]] = Field(default_factory=dict)
    autoencoder_threshold: float = Field(default=0.5, ge=0.0)
    alert_risk_threshold: float = Field(default=0.35, ge=0.0, le=1.0)


class PlaybookRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    priority: int = Field(ge=1)
    min_risk: float = Field(ge=0.0, le=1.0)
    max_risk: float = Field(default=1.0, ge=0.0, le=1.0)
    predicted_stage: str | None = None
    attack_type: str | None = None
    role: str | None = None
    min_criticality: float = Field(default=0.0, ge=0.0, le=1.0)
    action: str
    duration_s: int = Field(ge=1)
    cooldown_s: int = Field(ge=0)
    rollback_below_risk: float = Field(default=0.25, ge=0.0, le=1.0)
    requires_approval: bool = False


class GuardrailsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allowlist_hosts: list[str] = Field(default_factory=list)
    max_actions_per_minute: int = Field(default=10, ge=1)
    max_isolated_share: float = Field(default=0.15, gt=0.0, le=1.0)
    approval_mode_for_critical: bool = False


class PlaybooksConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    guardrails: GuardrailsConfig
    playbooks: list[PlaybookRule] = Field(min_length=1)


class CampaignDifficulty(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speed: float = Field(gt=0.0)
    noise: float = Field(ge=0.0)
    overlap: bool = False
    evasion: bool = False


class CampaignsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    difficulties: dict[str, CampaignDifficulty] = Field(min_length=1)
    campaigns: dict[str, dict[str, Any]] = Field(min_length=1)


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML file and ensure the root is a mapping."""
    if not path.exists():
        raise ConfigValidationError(f"Config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigValidationError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigValidationError(f"Expected mapping at root of {path}, got {type(raw).__name__}")
    return raw


def load_validated_config(path: Path, model_cls: type[T]) -> T:
    """Load and validate a YAML file against a Pydantic model."""
    raw = load_yaml_file(path)
    try:
        return model_cls.model_validate(raw)
    except ValidationError as exc:
        raise ConfigValidationError(f"Schema validation failed for {path}: {exc}") from exc


def compute_config_hash(config_dir: Path) -> str:
    """Compute a deterministic SHA-256 hash across all YAML files in ``config_dir``."""
    h = hashlib.sha256()
    yaml_files = sorted(config_dir.glob("*.yaml"))
    for path in yaml_files:
        data = load_yaml_file(path)
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
        h.update(path.name.encode("utf-8"))
        h.update(canonical.encode("utf-8"))
    return h.hexdigest()[:16]

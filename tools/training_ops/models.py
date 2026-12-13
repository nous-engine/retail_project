"""Pure-Python schemas and passcode verification for Team 29 MLOps Training Control Plane."""

from __future__ import annotations

import hmac
import re
from datetime import UTC, datetime
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

HostName = Literal["kaggle", "colab", "lightning"]
RunStatus = Literal["not_started", "claimed", "running", "done", "failed"]
TierName = Literal["mandatory", "optional"]

SHA1_HEX_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
EXP_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
ALLOWED_URL_HOSTS = (
    "kaggle.com",
    "colab.research.google.com",
    "lightning.ai",
    "huggingface.co",
    "github.com",
)
MAX_MANIFEST_BYTES = 500 * 1024


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def validate_exp_id(value: str, *, field_name: str = "exp_id") -> str:
    """Validate that exp_id is a path-safe lowercase slug matching ^[a-z0-9][a-z0-9_-]{1,63}$."""
    if not EXP_ID_RE.fullmatch(value):
        raise ValueError(
            f"{field_name} must match ^[a-z0-9][a-z0-9_-]{{1,63}}$ (path-safe slug), got {value!r}"
        )
    return value


def validate_sha40(value: str, *, field_name: str = "sha") -> str:
    """Validate that value is a 40-character lowercase hexadecimal commit SHA."""
    cleaned = value.strip()
    if not SHA1_HEX_RE.fullmatch(cleaned):
        raise ValueError(f"{field_name} must be a 40-char lowercase hex SHA, got {value!r}")
    return cleaned


def validate_https_url(value: str, *, field_name: str = "url") -> str:
    """Validate https:// URL without userinfo credentials against allowlisted hosts."""
    cleaned = value.strip()
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"{field_name} must not contain whitespace: {value!r}")
    parsed = urlparse(cleaned)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"{field_name} must be a valid https:// URL, got {value!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"{field_name} must not contain userinfo credentials: {value!r}")
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or not any(
        host == allowed or host.endswith(f".{allowed}") for allowed in ALLOWED_URL_HOSTS
    ):
        allowed_csv = ", ".join(ALLOWED_URL_HOSTS)
        raise ValueError(f"{field_name} host {host!r} is not in allowlist ({allowed_csv})")
    return cleaned


def verify_passcode(provided: str, expected: str) -> bool:
    """Constant-time passcode verification rejecting empty strings."""
    if not expected or not expected.strip():
        return False
    if not provided or not provided.strip():
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


class Cp1Baseline(BaseModel):
    """Pre-seeded CP1 baseline reference row for the CP2 leaderboard."""

    model_config = ConfigDict(extra="forbid")

    exp_id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    host: HostName = "kaggle"
    map50: float = Field(ge=0.0, le=1.0)
    map50_95: float = Field(ge=0.0, le=1.0)
    best_mae: float = Field(ge=0.0)
    best_rmse: float = Field(ge=0.0)
    hf_commit_sha: str
    run_url: str
    manifest_path: str = Field(min_length=1)

    @field_validator("hf_commit_sha")
    @classmethod
    def _check_hf_sha(cls, value: str) -> str:
        return validate_sha40(value, field_name="hf_commit_sha")

    @field_validator("run_url")
    @classmethod
    def _check_run_url(cls, value: str) -> str:
        return validate_https_url(value, field_name="run_url")


class ExperimentSpec(BaseModel):
    """Orchestration specification for a single CP2 training experiment."""

    model_config = ConfigDict(extra="forbid")

    exp_id: str = Field(min_length=2, max_length=64)
    experiment_code: str = Field(min_length=1)
    variant: str = Field(min_length=1)
    tier: TierName = "mandatory"
    is_smoke: bool = False
    expected_split: Literal["val", "test"] = "val"
    title: str = Field(min_length=1)
    model: str = Field(min_length=1)
    config_path: str = Field(min_length=1)
    imgsz: int = Field(gt=0)
    tiling: bool = False
    recommended_host: HostName
    allowed_hosts: list[HostName] = Field(min_length=1)
    discouraged_hosts: list[HostName] = Field(default_factory=list)
    expected_manifests: int = Field(ge=1)
    expected_modes: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    requires_hf_push: bool = True
    blocked_reason: str | None = None

    @field_validator("exp_id")
    @classmethod
    def _check_exp_id(cls, value: str) -> str:
        return validate_exp_id(value, field_name="exp_id")

    @field_validator("expected_modes")
    @classmethod
    def _check_expected_modes(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for mode in value:
            norm = mode.strip()
            if not norm:
                raise ValueError("expected_modes entries must be non-empty strings")
            cleaned.append(norm)
        if len(set(cleaned)) != len(cleaned):
            raise ValueError(f"expected_modes must not contain duplicates: {cleaned!r}")
        return cleaned

    @model_validator(mode="after")
    def _validate_hosts(self) -> ExperimentSpec:
        if self.recommended_host not in self.allowed_hosts:
            raise ValueError(
                f"{self.exp_id}: recommended_host {self.recommended_host!r} "
                f"must be in allowed_hosts {self.allowed_hosts}"
            )
        if self.expected_modes and len(self.expected_modes) != self.expected_manifests:
            raise ValueError(
                f"{self.exp_id}: expected_modes length ({len(self.expected_modes)}) "
                f"must equal expected_manifests ({self.expected_manifests})"
            )
        return self


class ExperimentMatrix(BaseModel):
    """Top-level orchestration catalog parsed from configs/experiment_matrix.yaml."""

    model_config = ConfigDict(extra="forbid")

    repo_url: str
    default_pinned_sha: str
    dataset_slug: str = Field(min_length=1)
    hf_repo_id: str = Field(min_length=1)
    teammates: list[str] = Field(min_length=1)
    expected_split_sha256: dict[str, str] = Field(default_factory=dict)
    cp1_baseline: Cp1Baseline
    experiments: list[ExperimentSpec] = Field(min_length=1)

    @field_validator("repo_url")
    @classmethod
    def _check_repo_url(cls, value: str) -> str:
        return validate_https_url(value, field_name="repo_url")

    @field_validator("default_pinned_sha")
    @classmethod
    def _check_default_sha(cls, value: str) -> str:
        return validate_sha40(value, field_name="default_pinned_sha")

    @field_validator("expected_split_sha256")
    @classmethod
    def _check_split_shas(cls, value: dict[str, str]) -> dict[str, str]:
        cleaned: dict[str, str] = {}
        for split_name, sha in value.items():
            norm_split = split_name.strip()
            if not norm_split:
                raise ValueError("expected_split_sha256 keys must be non-empty")
            if norm_split in cleaned:
                raise ValueError(
                    f"Duplicate normalized split key in expected_split_sha256: {norm_split!r}"
                )
            norm_sha = sha.strip()
            if not SHA256_HEX_RE.fullmatch(norm_sha):
                raise ValueError(
                    f"expected_split_sha256[{split_name!r}] must be 64-char hex, got {sha!r}"
                )
            cleaned[norm_split] = norm_sha
        return cleaned

    @model_validator(mode="after")
    def _validate_unique_experiments(self) -> ExperimentMatrix:
        by_id: dict[str, ExperimentSpec] = {}
        for exp in self.experiments:
            if exp.exp_id in by_id:
                raise ValueError(f"Duplicate exp_id in experiment matrix: {exp.exp_id!r}")
            by_id[exp.exp_id] = exp

        for exp in self.experiments:
            for dep in exp.depends_on:
                if dep == exp.exp_id:
                    raise ValueError(f"{exp.exp_id}: self-dependency is not allowed")
                if dep not in by_id:
                    raise ValueError(f"{exp.exp_id}: unknown dependency {dep!r}")

        # 3-color DFS to reject dependency cycles.
        visit_state: dict[str, int] = {}

        def _dfs(node_id: str) -> None:
            state = visit_state.get(node_id, 0)
            if state == 1:
                raise ValueError(f"Dependency cycle detected involving {node_id!r}")
            if state == 2:
                return
            visit_state[node_id] = 1
            for dep_id in by_id[node_id].depends_on:
                _dfs(dep_id)
            visit_state[node_id] = 2

        for exp_id in by_id:
            if visit_state.get(exp_id, 0) == 0:
                _dfs(exp_id)

        return self

    def get_experiment(self, exp_id: str) -> ExperimentSpec:
        """Return the ExperimentSpec matching exp_id, or raise KeyError."""
        for exp in self.experiments:
            if exp.exp_id == exp_id:
                return exp
        raise KeyError(f"Unknown experiment ID: {exp_id!r}")


class SubmittedManifestSummary(BaseModel):
    """Compact validated summary extracted from an uploaded EvalManifest JSON."""

    model_config = ConfigDict(extra="forbid")

    mode: str = Field(min_length=1)
    split: Literal["val", "test"] = "val"
    imgsz: int | list[int] | None = None
    map50: float = Field(ge=0.0, le=1.0)
    map50_95: float = Field(ge=0.0, le=1.0)
    best_mae: float = Field(ge=0.0)
    best_rmse: float = Field(ge=0.0)
    split_manifest_sha256: str = Field(min_length=1)
    max_det_comparable_to_1000: bool
    pred_hit_max_det_cap_images: int = Field(ge=0)
    filename: str = Field(min_length=1)


class RunState(BaseModel):
    """Mutable orchestration state for a single experiment persisted per-run in HF Hub."""

    model_config = ConfigDict(extra="forbid")

    exp_id: str = Field(min_length=2, max_length=64)
    status: RunStatus = "not_started"
    owner: str | None = None
    host: HostName | None = None
    pinned_sha: str | None = None
    run_url: str | None = None
    hf_commit_sha: str | None = None
    manifests: list[SubmittedManifestSummary] = Field(default_factory=list)
    error_note: str | None = None
    updated_at_utc: str = Field(default_factory=utc_now_iso)

    @field_validator("exp_id")
    @classmethod
    def _check_exp_id(cls, value: str) -> str:
        return validate_exp_id(value, field_name="exp_id")

    @field_validator("pinned_sha")
    @classmethod
    def _check_pinned_sha(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_sha40(value, field_name="pinned_sha")

    @field_validator("hf_commit_sha")
    @classmethod
    def _check_hf_commit_sha(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_sha40(value, field_name="hf_commit_sha")

    @field_validator("run_url")
    @classmethod
    def _check_run_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_https_url(value, field_name="run_url")


class BoardConfig(BaseModel):
    """Admin-managed active pinned SHA override persisted at ops/config.json."""

    model_config = ConfigDict(extra="forbid")

    active_pinned_sha: str | None = None
    updated_by: str | None = None
    updated_at_utc: str = Field(default_factory=utc_now_iso)

    @field_validator("active_pinned_sha")
    @classmethod
    def _check_active_sha(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_sha40(value, field_name="active_pinned_sha")


class HostAvailability(BaseModel):
    """Live availability and next-run recommendation for a single GPU host."""

    model_config = ConfigDict(extra="forbid")

    host: HostName
    active_runs: list[str] = Field(default_factory=list)
    status_label: Literal["Free / Idle", "Busy"]
    recommended_exp_id: str | None = None
    recommendation_text: str = Field(min_length=1)


class MissionAvailabilitySummary(BaseModel):
    """Aggregate mission status counts and per-host GPU recommendations."""

    model_config = ConfigDict(extra="forbid")

    running_count: int = Field(ge=0)
    claimed_count: int = Field(ge=0)
    mandatory_open_ready: int = Field(ge=0)
    optional_open_ready: int = Field(ge=0)
    done_count: int = Field(ge=0)
    blocked_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    hosts: dict[HostName, HostAvailability]


class GuideStep(BaseModel):
    """Single numbered step in a host-specific training launch guide."""

    model_config = ConfigDict(extra="forbid")

    step_number: int = Field(ge=1)
    title: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    code: str | None = None
    code_language: str = "bash"
    tip: str | None = None


class HostRunGuide(BaseModel):
    """Structured step-by-step launch guide for a specific cloud GPU host."""

    model_config = ConfigDict(extra="forbid")

    host: HostName
    summary: str = Field(min_length=1)
    steps: list[GuideStep] = Field(min_length=1)
    warnings: list[str] = Field(default_factory=list)

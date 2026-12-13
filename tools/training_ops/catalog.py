"""Catalog loader, dependency evaluation, host guardrails, and launcher codegen."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from tools.training_ops.models import (
    SHA256_HEX_RE,
    ExperimentMatrix,
    ExperimentSpec,
    HostName,
    RunState,
    validate_sha40,
)

DEFAULT_MATRIX_PATH = Path(__file__).resolve().parents[2] / "configs" / "experiment_matrix.yaml"
DEFAULT_SPLITS_CSV = Path(__file__).resolve().parents[2] / "data" / "manifests" / "splits.csv"


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys."""


def _construct_unique_mapping(
    loader: yaml.SafeLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate YAML mapping key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def load_experiment_matrix(path: Path = DEFAULT_MATRIX_PATH) -> ExperimentMatrix:
    """Load and validate the orchestration catalog from YAML."""
    if not path.is_file():
        raise FileNotFoundError(f"Experiment matrix YAML not found: {path}")
    raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeySafeLoader)
    return ExperimentMatrix.model_validate(raw)


def resolve_expected_split_shas(
    matrix: ExperimentMatrix,
    *,
    splits_csv_path: Path | None = None,
) -> dict[str, str]:
    """Resolve expected split SHA-256 values, preferring catalog over splits.csv fallback."""
    resolved: dict[str, str] = {}
    csv_path = splits_csv_path if splits_csv_path is not None else DEFAULT_SPLITS_CSV
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                split_name = (row.get("split") or "").strip()
                dataset_name = (row.get("dataset") or "").strip()
                split_sha = (row.get("split_sha256") or "").strip()
                if (
                    split_name in {"val", "test"}
                    and (not dataset_name or dataset_name == "sku110k")
                    and SHA256_HEX_RE.fullmatch(split_sha)
                ):
                    resolved[split_name] = split_sha

    # Catalog expected_split_sha256 takes precedence over main's CP1 splits.csv.
    resolved.update(matrix.expected_split_sha256)
    return resolved


def evaluate_dependencies(
    spec: ExperimentSpec,
    run_states: Mapping[str, RunState],
) -> tuple[bool, list[str]]:
    """Return (is_ready, blocking_reasons) for an experiment given current run states."""
    reasons: list[str] = []
    if spec.blocked_reason:
        reasons.append(f"Blocked: {spec.blocked_reason}")
    for dep_id in spec.depends_on:
        dep_state = run_states.get(dep_id)
        dep_status = dep_state.status if dep_state is not None else "not_started"
        if dep_status != "done":
            reasons.append(f"Requires '{dep_id}' status == 'done' (currently: '{dep_status}')")
    return (len(reasons) == 0, reasons)


def get_host_warnings(spec: ExperimentSpec, host: HostName) -> list[str]:
    """Return platform-specific guardrail warnings for running spec on host."""
    warnings: list[str] = []
    if host not in spec.allowed_hosts:
        allowed = ", ".join(spec.allowed_hosts)
        warnings.append(f"Host '{host}' is not in allowed_hosts ([{allowed}]) for '{spec.exp_id}'.")
    if host in spec.discouraged_hosts:
        if host == "colab" and spec.imgsz >= 1280:
            warnings.append(
                f"Colab Free is discouraged for {spec.imgsz}px unattended runs "
                f"(disconnect/VRAM risk); prefer '{spec.recommended_host}'."
            )
        else:
            warnings.append(
                f"Host '{host}' is discouraged for '{spec.exp_id}'; "
                f"prefer '{spec.recommended_host}'."
            )
    if host == "lightning":
        warnings.append(
            "Lightning AI storage guardrail: keep caches in KAGGLEHUB_CACHE=/tmp/kagglehub_cache "
            "and outputs in /tmp/runs (10 GB free persistent storage cap; clean /tmp afterward)."
        )
    if spec.tiling:
        warnings.append("Static 640x640 tiling run: enables tiling and expects 1 manifest file.")
    return warnings


def _render_kaggle_instructions(
    matrix: ExperimentMatrix,
    spec: ExperimentSpec,
    active_sha: str,
) -> tuple[list[str], str]:
    checklist = [
        "Open a Kaggle GPU notebook/script (P100 or T4x2) with Internet enabled.",
        f"Attach Kaggle dataset '{matrix.dataset_slug}' (or let kagglehub download it).",
        "Add Kaggle User Secret 'HF_TOKEN' (read/write access to private HF Hub).",
        f"Verify pinned Git SHA is {active_sha[:12]} and run the cell below.",
    ]

    if spec.experiment_code in {"D2", "D3"}:
        code_lower = spec.experiment_code.lower()
        entrypoint = f"notebooks/kaggle/{code_lower}_sku110k/train_{code_lower}.py"
    else:
        entrypoint = "-m src.training.train_detector"

    flag_lines = [
        f'    "--config", "{spec.config_path}",',
        '    "--data-yaml", "/kaggle/working/sku110k.yaml",',
        f'    "--imgsz", "{spec.imgsz}",',
    ]
    if spec.tiling:
        flag_lines.append('    "--tiling",')
    flag_lines.append('    "--strict-splits",')
    if spec.is_smoke or not spec.requires_hf_push:
        flag_lines.append('    "--smoke-dual-head",')
    else:
        flag_lines.append('    "--push-hf",')

    flags_block = "\n".join(flag_lines)
    entry_list = (
        f'    "{entrypoint}",'
        if not entrypoint.startswith("-m ")
        else '    "-m",\n    "src.training.train_detector",'
    )

    code = f'''import os
import subprocess
import sys
from pathlib import Path
import yaml
from kaggle_secrets import UserSecretsClient

REPO_URL = "{matrix.repo_url}"
PINNED_SHA = "{active_sha}"
DATASET_SLUG = "{matrix.dataset_slug}"
REPO_DIR = Path("/kaggle/working/retail_project")

hf_token = UserSecretsClient().get_secret("HF_TOKEN")
assert hf_token and hf_token.strip(), "Missing Kaggle secret HF_TOKEN"

if not REPO_DIR.exists():
    subprocess.run(["git", "clone", REPO_URL, str(REPO_DIR)], check=True)
subprocess.run(["git", "fetch", "--all"], cwd=REPO_DIR, check=True)
subprocess.run(["git", "checkout", PINNED_SHA], cwd=REPO_DIR, check=True)

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.4.225", "huggingface_hub>=0.24", "kagglehub", "pydantic", "pyyaml", "mlflow"],
    check=True,
)

default_mount = Path("/kaggle/input/sku110k-yolo-team29")
if not (default_mount / "images" / "val").is_dir():
    import kagglehub
    dataset_root = Path(kagglehub.dataset_download(DATASET_SLUG))
else:
    dataset_root = default_mount

Path("/kaggle/working/sku110k.yaml").write_text(
    yaml.safe_dump(
        {{
            "path": str(dataset_root),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": 1,
            "names": {{0: "product"}},
        }},
        sort_keys=False,
    ),
    encoding="utf-8",
)

cmd = [
    sys.executable,
{entry_list}
{flags_block}
]
env = {{**os.environ, "HF_TOKEN": hf_token.strip(), "GIT_REF": PINNED_SHA, "SKU110K_DIR": str(dataset_root)}}
subprocess.run(cmd, cwd=REPO_DIR, env=env, check=True)
'''
    return checklist, code


def _render_colab_instructions(
    matrix: ExperimentMatrix,
    spec: ExperimentSpec,
    active_sha: str,
) -> tuple[list[str], str]:
    checklist = [
        "Connect to a Colab GPU runtime (T4 or L4).",
        "Store 'HF_TOKEN' in Colab Secrets (key icon on left sidebar) with notebook access enabled.",
        f"Verify pinned Git SHA is {active_sha[:12]} and run the cell below.",
    ]

    tiling_val = "True" if spec.tiling else "False"
    push_flag_line = '    "--push-hf",\n' if spec.requires_hf_push else ""
    modes_override_line = (
        f'base_cfg.setdefault("ultralytics", {{}})["nms_modes"] = {list(spec.expected_modes)!r}\n'
        if spec.tiling and spec.expected_modes
        else ""
    )

    code = f'''import os
import subprocess
import sys
from pathlib import Path
import yaml
from google.colab import userdata

REPO_URL = "{matrix.repo_url}"
PINNED_SHA = "{active_sha}"
DATASET_SLUG = "{matrix.dataset_slug}"
REPO_DIR = Path("/content/retail_project")

hf_token = userdata.get("HF_TOKEN")
assert hf_token and hf_token.strip(), "Missing Colab Secret HF_TOKEN"

if not REPO_DIR.exists():
    subprocess.run(["git", "clone", REPO_URL, str(REPO_DIR)], check=True)
subprocess.run(["git", "fetch", "--all"], cwd=REPO_DIR, check=True)
subprocess.run(["git", "checkout", PINNED_SHA], cwd=REPO_DIR, check=True)

subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "ultralytics>=8.4.225",
        "huggingface_hub>=0.24",
        "kagglehub",
        "pydantic",
        "pyyaml",
        "mlflow",
    ],
    check=True,
)

import kagglehub

dataset_root = Path(kagglehub.dataset_download(DATASET_SLUG))
Path("/content/sku110k.yaml").write_text(
    yaml.safe_dump(
        {{
            "path": str(dataset_root),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": 1,
            "names": {{0: "product"}},
        }},
        sort_keys=False,
    ),
    encoding="utf-8",
)

base_cfg = yaml.safe_load((REPO_DIR / "{spec.config_path}").read_text(encoding="utf-8"))
base_cfg["run_id"] = "{spec.exp_id}"
base_cfg["imgsz"] = {spec.imgsz}
base_cfg.setdefault("tiling", {{}})["enabled"] = {tiling_val}
{modes_override_line}override_cfg_path = Path("/content/{spec.exp_id}_override.yaml")
override_cfg_path.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")

cmd = [
    sys.executable,
    "-m",
    "src.training.train_detector",
    "--config",
    str(override_cfg_path),
    "--data-yaml",
    "/content/sku110k.yaml",
    "--output-dir",
    "/content/runs/{spec.exp_id}",
    "--manifest-out",
    "/content/outputs/{spec.exp_id}.json",
    "--strict-splits",
    "--splits-csv",
    "/content/retail_project/data/manifests/splits.csv",
{push_flag_line}]
env = {{**os.environ, "HF_TOKEN": hf_token.strip()}}
subprocess.run(cmd, cwd=REPO_DIR, env=env, check=True)
'''
    return checklist, code


def _render_lightning_instructions(
    matrix: ExperimentMatrix,
    spec: ExperimentSpec,
    active_sha: str,
) -> tuple[list[str], str]:
    checklist = [
        "Launch a Lightning AI Studio GPU instance (T4 or L4) and open a terminal.",
        "Start a detached tmux session so browser disconnects do not kill training.",
        "Keep KAGGLEHUB_CACHE=/tmp/kagglehub_cache and outputs under /tmp/runs (10 GB persistent quota).",
        "Enter your HF_TOKEN at the no-echo prompt before running, then clean /tmp after upload.",
    ]

    tiling_py = "True" if spec.tiling else "False"
    push_flag_suffix = " \\\n  --push-hf" if spec.requires_hf_push else ""
    modes_override_line = (
        f'cfg.setdefault("ultralytics", {{}})["nms_modes"] = {list(spec.expected_modes)!r}\n'
        if spec.tiling and spec.expected_modes
        else ""
    )

    code = f'''tmux new -s {spec.exp_id}

read -r -s -p "HF_TOKEN: " HF_TOKEN && echo && export HF_TOKEN
export KAGGLEHUB_CACHE=/tmp/kagglehub_cache
mkdir -p /tmp/kagglehub_cache /tmp/runs /tmp/outputs

git clone {matrix.repo_url} /tmp/retail_project
cd /tmp/retail_project
git checkout {active_sha}

pip install -q "ultralytics>=8.4.225" "huggingface_hub>=0.24" kagglehub pydantic pyyaml mlflow

python - <<'PY'
from pathlib import Path
import kagglehub, yaml

dataset_root = Path(kagglehub.dataset_download("{matrix.dataset_slug}"))
Path("/tmp/sku110k.yaml").write_text(
    yaml.safe_dump({{
        "path": str(dataset_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {{0: "product"}},
    }}, sort_keys=False),
    encoding="utf-8",
)
cfg = yaml.safe_load(Path("{spec.config_path}").read_text(encoding="utf-8"))
cfg["run_id"] = "{spec.exp_id}"
cfg["imgsz"] = {spec.imgsz}
cfg.setdefault("tiling", {{}})["enabled"] = {tiling_py}
{modes_override_line}Path("/tmp/{spec.exp_id}_override.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY

python -m src.training.train_detector \\
  --config /tmp/{spec.exp_id}_override.yaml \\
  --data-yaml /tmp/sku110k.yaml \\
  --output-dir /tmp/runs/{spec.exp_id} \\
  --manifest-out /tmp/outputs/{spec.exp_id}.json \\
  --strict-splits \\
  --splits-csv /tmp/retail_project/data/manifests/splits.csv{push_flag_suffix}

# Clean up /tmp caches after verifying manifest upload in the Control Plane:
# rm -rf /tmp/runs /tmp/kagglehub_cache
'''
    return checklist, code


def render_run_instructions(
    matrix: ExperimentMatrix,
    spec: ExperimentSpec,
    host: HostName,
    active_sha: str,
) -> tuple[list[str], str]:
    """Return (setup_checklist, copy_paste_code) tailored for host and pinned SHA."""
    validated_sha = validate_sha40(active_sha, field_name="active_sha")
    if host == "kaggle":
        return _render_kaggle_instructions(matrix, spec, validated_sha)
    if host == "colab":
        return _render_colab_instructions(matrix, spec, validated_sha)
    if host == "lightning":
        return _render_lightning_instructions(matrix, spec, validated_sha)
    raise ValueError(f"Unsupported host: {host!r}")

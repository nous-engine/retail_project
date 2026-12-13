"""Catalog loader, dependency evaluation, host guardrails, and launcher codegen."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml

from tools.training_ops.models import (
    SHA256_HEX_RE,
    ExperimentMatrix,
    ExperimentSpec,
    GuideStep,
    HostAvailability,
    HostName,
    HostRunGuide,
    MissionAvailabilitySummary,
    RunState,
    validate_sha40,
)

DEFAULT_MATRIX_PATH = Path(__file__).resolve().parents[2] / "configs" / "experiment_matrix.yaml"
DEFAULT_SPLITS_CSV = Path(__file__).resolve().parents[2] / "data" / "manifests" / "splits.csv"
HOST_ORDER: tuple[HostName, ...] = ("kaggle", "colab", "lightning")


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


def summarize_mission_and_hosts(
    matrix: ExperimentMatrix,
    run_states: Mapping[str, RunState],
) -> MissionAvailabilitySummary:
    """Summarize mission progress counts and live idle-GPU recommendations per host."""
    running_count = 0
    claimed_count = 0
    mandatory_open_ready = 0
    optional_open_ready = 0
    done_count = 0
    blocked_count = 0
    failed_count = 0
    ready_open_specs: list[tuple[int, ExperimentSpec]] = []
    ready_failed_specs: list[tuple[int, ExperimentSpec]] = []

    for idx, spec in enumerate(matrix.experiments):
        state = run_states.get(spec.exp_id, RunState(exp_id=spec.exp_id))
        is_ready, _ = evaluate_dependencies(spec, run_states)
        if state.status == "done":
            done_count += 1
        elif state.status == "running":
            running_count += 1
        elif state.status == "claimed":
            claimed_count += 1
        elif state.status == "failed":
            failed_count += 1
            if is_ready:
                ready_failed_specs.append((idx, spec))
        elif not is_ready:
            blocked_count += 1
        else:
            if spec.tier == "mandatory":
                mandatory_open_ready += 1
            else:
                optional_open_ready += 1
            ready_open_specs.append((idx, spec))

    hosts: dict[HostName, HostAvailability] = {}
    for host_name in HOST_ORDER:
        active_runs: list[str] = []
        for spec in matrix.experiments:
            run_state = run_states.get(spec.exp_id)
            if (
                run_state is not None
                and run_state.status in {"claimed", "running"}
                and run_state.host == host_name
            ):
                active_runs.append(spec.exp_id)

        eligible: list[tuple[int, ExperimentSpec, bool]] = [
            (idx, spec, False)
            for idx, spec in ready_open_specs
            if host_name in spec.allowed_hosts and host_name not in spec.discouraged_hosts
        ] + [
            (idx, spec, True)
            for idx, spec in ready_failed_specs
            if host_name in spec.allowed_hosts and host_name not in spec.discouraged_hosts
        ]
        eligible.sort(
            key=lambda item: (
                1 if item[2] else 0,
                0 if item[1].tier == "mandatory" else 1,
                0 if item[1].recommended_host == host_name else 1,
                item[0],
            )
        )
        recommended_spec = eligible[0][1] if eligible else None
        is_retry_candidate = eligible[0][2] if eligible else False
        recommended_exp_id = recommended_spec.exp_id if recommended_spec else None

        status_label: Literal["Free / Idle", "Busy"]
        if active_runs:
            status_label = "Busy"
            active_csv = ", ".join(active_runs)
            if recommended_spec is not None:
                tier_label = "Mandatory" if recommended_spec.tier == "mandatory" else "Optional"
                retry_suffix = " (Retry)" if is_retry_candidate else ""
                recommendation_text = (
                    f"{len(active_runs)} active ({active_csv}) — spare capacity can also take "
                    f"{recommended_spec.exp_id} ({tier_label}){retry_suffix}"
                )
            else:
                recommendation_text = (
                    f"{len(active_runs)} active ({active_csv}) — no other eligible open runs"
                )
        else:
            status_label = "Free / Idle"
            if recommended_spec is not None:
                tier_label = "Mandatory" if recommended_spec.tier == "mandatory" else "Optional"
                retry_suffix = " (Retry)" if is_retry_candidate else ""
                recommendation_text = (
                    f"Free — great fit for {recommended_spec.exp_id} ({tier_label}){retry_suffix}"
                )
            else:
                recommendation_text = "Free — no eligible open runs right now"

        hosts[host_name] = HostAvailability(
            host=host_name,
            active_runs=active_runs,
            status_label=status_label,
            recommended_exp_id=recommended_exp_id,
            recommendation_text=recommendation_text,
        )

    return MissionAvailabilitySummary(
        running_count=running_count,
        claimed_count=claimed_count,
        mandatory_open_ready=mandatory_open_ready,
        optional_open_ready=optional_open_ready,
        done_count=done_count,
        blocked_count=blocked_count,
        failed_count=failed_count,
        hosts=hosts,
    )


def describe_action_button_help(
    state: RunState,
    write_unlocked: bool,
    is_ready: bool,
    blocked_reasons: Sequence[str],
    selected_host: HostName,
    spec: ExperimentSpec,
    can_release_or_fail: bool,
) -> dict[str, str]:
    """Return dynamic hover tooltips explaining action buttons and exact disabled reasons."""
    host_allowed = selected_host in spec.allowed_hosts

    def _disabled_prefix() -> list[str]:
        reasons: list[str] = []
        if not write_unlocked:
            reasons.append("Enter TEAM_PASSCODE in the left sidebar to unlock write access.")
        return reasons

    # Claim button tooltip
    claim_base = "Reserve this experiment under your name and lock the active Git SHA."
    claim_reasons = _disabled_prefix()
    if not host_allowed:
        allowed_csv = ", ".join(spec.allowed_hosts)
        claim_reasons.append(
            f"Host '{selected_host}' is not allowed for '{spec.exp_id}' (allowed: {allowed_csv})."
        )
    if not is_ready:
        blocker_text = "; ".join(blocked_reasons) if blocked_reasons else "unmet dependencies"
        claim_reasons.append(f"Unmet dependency/blocker: {blocker_text}.")
    if state.status == "claimed":
        claim_reasons.append(
            f"Already claimed by {state.owner or 'another teammate'} on {state.host or 'unknown host'}."
        )
    elif state.status == "running":
        claim_reasons.append(
            f"Currently running under {state.owner or 'a teammate'} on {state.host or 'unknown host'}."
        )
    elif state.status == "done":
        claim_reasons.append("Experiment is already marked 'done'.")
    claim_help = (
        f"{claim_base} Ready to claim on {selected_host}."
        if not claim_reasons
        else f"{claim_base} Disabled: {' '.join(claim_reasons)}"
    )

    # Mark Running button tooltip
    running_base = "Mark this experiment as actively running on your chosen GPU host."
    running_reasons = _disabled_prefix()
    if not host_allowed:
        running_reasons.append(f"Host '{selected_host}' is not allowed for '{spec.exp_id}'.")
    if not is_ready:
        blocker_text = "; ".join(blocked_reasons) if blocked_reasons else "unmet dependencies"
        running_reasons.append(f"Unmet dependency/blocker: {blocker_text}.")
    if state.status == "not_started":
        running_reasons.append("Click 'Claim Run' first before marking it running.")
    elif state.status == "running":
        running_reasons.append(f"Already marked running by {state.owner or 'a teammate'}.")
    elif state.status == "done":
        running_reasons.append("Experiment is already marked 'done'.")
    running_help = (
        f"{running_base} Ready to mark running."
        if not running_reasons
        else f"{running_base} Disabled: {' '.join(running_reasons)}"
    )

    # Release Run button tooltip
    release_base = "Release this claim back to 'not_started' so another teammate can take it."
    release_reasons = _disabled_prefix()
    if state.status not in {"claimed", "running"}:
        release_reasons.append(
            f"Only 'claimed' or 'running' runs can be released (current status: '{state.status}')."
        )
    elif not can_release_or_fail:
        release_reasons.append(
            f"Already claimed by {state.owner or 'another teammate'} — tick 'Admin override' to release."
        )
    release_help = (
        f"{release_base} Ready to release."
        if not release_reasons
        else f"{release_base} Disabled: {' '.join(release_reasons)}"
    )

    # Mark Failed button tooltip
    failed_base = "Record an OOM, timeout, or error note and mark this run as 'failed'."
    failed_reasons = _disabled_prefix()
    if state.status not in {"claimed", "running", "failed"}:
        failed_reasons.append(
            f"Claim or start the run first before marking failed (current status: '{state.status}')."
        )
    elif not can_release_or_fail:
        failed_reasons.append(
            f"Owned by {state.owner or 'another teammate'} — tick 'Admin override' to mark failed."
        )
    failed_help = (
        f"{failed_base} Enter a failure note in the box inside this expander to enable."
        if not failed_reasons
        else f"{failed_base} Disabled: {' '.join(failed_reasons)}"
    )

    return {
        "claim": claim_help,
        "running": running_help,
        "release": release_help,
        "failed": failed_help,
    }


def describe_next_step_callout(
    state: RunState,
    *,
    write_unlocked: bool,
    is_ready: bool,
) -> str:
    """Return the action-oriented next-step guidance callout for the Claim & Run Wizard."""
    if state.status == "not_started":
        if not write_unlocked:
            return (
                "👉 **What to Do Next:** Enter the team passcode in the left sidebar, then click "
                "**Claim Run** above to reserve this experiment."
            )
        if not is_ready:
            return (
                "👉 **What to Do Next:** Wait for the blocking dependency above to finish, or "
                "pick another ready experiment from the dropdown."
            )
        return (
            "👉 **What to Do Next:** Click **Claim Run** above, then follow the numbered launch "
            "guide below to start training."
        )
    if state.status == "claimed":
        return (
            "👉 **What to Do Next:** Follow the numbered guide below to start training on your GPU "
            "host, then come back and click **Mark Running** above."
        )
    if state.status == "running":
        return (
            "👉 **What to Do Next:** Wait for your GPU job to finish, download the `.json` "
            "manifest(s), and upload them in **Tab 3 (Submit Results & Upload Manifest)**."
        )
    if state.status == "failed":
        return (
            "👉 **What to Do Next:** Review the failure note above, then click **Claim Run** to "
            "retry (or **Mark Running** once restarted on a GPU host)."
        )
    return (
        "👉 **What to Do Next:** This run is complete! Check **CP2 Leaderboard** or pick the next "
        "open experiment above."
    )


def _numbered_steps(raw_steps: list[dict[str, str | None]]) -> list[GuideStep]:
    return [
        GuideStep(
            step_number=idx,
            title=str(item["title"]),
            instruction=str(item["instruction"]),
            code=item.get("code"),
            code_language=str(item.get("code_language") or "bash"),
            tip=item.get("tip"),
        )
        for idx, item in enumerate(raw_steps, start=1)
    ]


def _build_kaggle_guide(
    matrix: ExperimentMatrix,
    spec: ExperimentSpec,
    active_sha: str,
) -> HostRunGuide:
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

    if spec.requires_hf_push:
        secret_block = (
            "from kaggle_secrets import UserSecretsClient\n\n"
            'hf_token = UserSecretsClient().get_secret("HF_TOKEN")\n'
            'assert hf_token and hf_token.strip(), "Missing Kaggle secret HF_TOKEN"\n'
        )
        env_block = (
            "env = {\n"
            "    **os.environ,\n"
            '    "PYTHONUNBUFFERED": "1",\n'
            '    "HF_TOKEN": hf_token.strip(),\n'
            '    "GIT_REF": PINNED_SHA,\n'
            '    "SKU110K_DIR": str(dataset_root),\n'
            "}"
        )
    else:
        secret_block = ""
        env_block = (
            "env = {\n"
            "    **os.environ,\n"
            '    "PYTHONUNBUFFERED": "1",\n'
            '    "GIT_REF": PINNED_SHA,\n'
            '    "SKU110K_DIR": str(dataset_root),\n'
            "}"
        )

    code = f'''import json
import os
import subprocess
import sys
from pathlib import Path
import yaml
{secret_block}
REPO_URL = "{matrix.repo_url}"
PINNED_SHA = "{active_sha}"
DATASET_SLUG = "{matrix.dataset_slug}"
REPO_DIR = Path("/tmp/retail_bootstrap")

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
        "pydantic",
        "pyyaml",
        "mlflow",
    ],
    check=True,
)

data_yaml = next(Path("/kaggle/input").rglob("sku110k.yaml"), None)
dataset_root = (
    data_yaml.parent
    if data_yaml is not None
    else next(
        (
            p.parent.parent
            for p in Path("/kaggle/input").rglob("val")
            if p.is_dir() and p.parent.name == "images"
        ),
        None,
    )
)
assert dataset_root is not None, (
    f"Could not find sku110k.yaml or images/val under /kaggle/input — attach '{{DATASET_SLUG}}' first."
)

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
{env_block}
subprocess.run(cmd, cwd=REPO_DIR, env=env, check=True)

for manifest_file in sorted(Path("/kaggle/working").rglob("*.json")):
    try:
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    except Exception:
        continue
    if not isinstance(payload, dict) or "headline_metrics" not in payload:
        continue
    params = payload.get("inference_params", {{}})
    metrics = payload.get("headline_metrics", {{}})
    count_metrics = metrics.get("count", {{}})
    print(
        f"[MANIFEST] {{manifest_file.name}} | "
        f"mode={{params.get('nms_mode')}} | "
        f"max_det={{params.get('max_det')}} | "
        f"comparable_to_1000={{params.get('max_det_comparable_to_1000')}} | "
        f"mAP@50={{metrics.get('map50')}} | "
        f"MAE={{count_metrics.get('mae')}}"
    )
'''

    raw_steps: list[dict[str, str | None]] = [
        {
            "title": "Create New Kaggle Notebook",
            "instruction": (
                f"Open [https://www.kaggle.com/code](https://www.kaggle.com/code) → "
                f"click **+ Create → New Notebook** and name it `team29-{spec.exp_id}`."
            ),
        },
        {
            "title": "Configure GPU & Internet",
            "instruction": (
                "Right sidebar **Session options**: set **Accelerator** to **`GPU T4 x2`** "
                "(NEVER choose `TPU v5e-8` — YOLO requires CUDA GPU) and toggle **Internet → ON** "
                "(required to pull GitHub/PyPI/HF)."
            ),
        },
        {
            "title": "Attach SKU-110K Dataset",
            "instruction": (
                f"Right sidebar **+ Add Input → Datasets**: search `{matrix.dataset_slug}` "
                "and click **+**."
            ),
        },
    ]
    if spec.requires_hf_push:
        raw_steps.append(
            {
                "title": "Add HF_TOKEN Secret",
                "instruction": (
                    "Top menu **Add-ons → Secrets**: add `HF_TOKEN` (your Hugging Face Write "
                    "token) and **tick its checkbox** on the left so Kaggle injects it."
                ),
            }
        )
    raw_steps.extend(
        [
            {
                "title": "Paste & Run Cell 1",
                "instruction": (
                    f"Copy the Python cell below and paste it into **Cell 1** "
                    f"*(exact Git commit `{active_sha[:12]}` is locked inside the code "
                    "automatically — no manual SHA verification needed)*."
                ),
                "code": code,
                "code_language": "python",
            },
            {
                "title": "Commit & Run in Background",
                "instruction": (
                    "Click **Save Version → Save & Run All (Commit)** *(do NOT leave an "
                    "interactive draft session open; Kaggle allows max 2 concurrent batch GPU "
                    "runs per account)*."
                ),
            },
            {
                "title": "Mark Running & Upload Output",
                "instruction": (
                    "**Come back to this page and click `Mark Running` above.** You can close "
                    "the Kaggle tab; once finished, open Kaggle's **Output** tab, download the "
                    "`.json` file(s), copy the Kaggle URL & HF Commit SHA, and upload them in "
                    "**Tab 3 (Submit Results)**."
                ),
            },
        ]
    )

    return HostRunGuide(
        host="kaggle",
        summary=f"Kaggle batch GPU guide for `{spec.exp_id}` ({spec.title})",
        steps=_numbered_steps(raw_steps),
        warnings=get_host_warnings(spec, "kaggle"),
    )


def _build_colab_guide(
    matrix: ExperimentMatrix,
    spec: ExperimentSpec,
    active_sha: str,
) -> HostRunGuide:
    tiling_val = "True" if spec.tiling else "False"
    push_flag_line = '    "--push-hf",\n' if spec.requires_hf_push else ""
    modes_override_line = (
        f'base_cfg.setdefault("ultralytics", {{}})["nms_modes"] = {list(spec.expected_modes)!r}\n'
        if spec.tiling and spec.expected_modes
        else ""
    )
    split_override_line = 'base_cfg["split"] = "test"\n' if spec.variant == "test" else ""

    if spec.requires_hf_push:
        secret_import = "from google.colab import userdata\n"
        secret_fetch = (
            '\nhf_token = userdata.get("HF_TOKEN")\n'
            'assert hf_token and hf_token.strip(), "Missing Colab Secret HF_TOKEN"\n'
        )
        env_line = 'env = {**os.environ, "HF_TOKEN": hf_token.strip()}'
    else:
        secret_import = ""
        secret_fetch = ""
        env_line = "env = {**os.environ}"

    code = f'''import os
import subprocess
import sys
from pathlib import Path
import yaml
{secret_import}
REPO_URL = "{matrix.repo_url}"
PINNED_SHA = "{active_sha}"
DATASET_SLUG = "{matrix.dataset_slug}"
REPO_DIR = Path("/content/retail_project")
{secret_fetch}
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
{modes_override_line}{split_override_line}override_cfg_path = Path("/content/{spec.exp_id}_override.yaml")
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
{env_line}
subprocess.run(cmd, cwd=REPO_DIR, env=env, check=True)

from google.colab import files

for manifest_file in sorted(Path("/content/outputs").glob("*.json")):
    print(f"Downloading {{manifest_file.name}}...")
    files.download(str(manifest_file))
'''

    raw_steps: list[dict[str, str | None]] = [
        {
            "title": "Open New Colab Notebook",
            "instruction": (
                "Open [https://colab.research.google.com](https://colab.research.google.com) → "
                "**New Notebook**."
            ),
        },
        {
            "title": "Select T4 GPU Runtime",
            "instruction": "Top menu **Runtime → Change runtime type → T4 GPU → Save**.",
        },
    ]
    if spec.requires_hf_push:
        raw_steps.append(
            {
                "title": "Add HF_TOKEN Secret",
                "instruction": (
                    "Left sidebar **Key icon (Secrets)** → add `HF_TOKEN` and toggle "
                    "**Notebook access ON**."
                ),
            }
        )
    raw_steps.extend(
        [
            {
                "title": "Paste & Run Cell 1",
                "instruction": (
                    f"Copy the code block below, paste into **Cell 1**, and press **▶ Run** "
                    f"*(exact Git commit `{active_sha[:12]}` is already locked inside the code)*. "
                    "Generated `.json` manifest(s) auto-download at the end of the cell."
                ),
                "code": code,
                "code_language": "python",
            },
            {
                "title": "Mark Running & Keep Tab Open",
                "instruction": (
                    "**Come back to this page and click `Mark Running` above.** Keep the Colab "
                    "browser tab open until the cell finishes (closing it disconnects free Colab)."
                ),
            },
            {
                "title": "Upload Downloaded Manifests",
                "instruction": (
                    "Upload the auto-downloaded `.json` manifest(s) + Colab URL + printed HF "
                    "Commit SHA in **Tab 3 (Submit Results)**."
                ),
            },
        ]
    )

    return HostRunGuide(
        host="colab",
        summary=f"Google Colab guide for `{spec.exp_id}` ({spec.title})",
        steps=_numbered_steps(raw_steps),
        warnings=get_host_warnings(spec, "colab"),
    )


def _build_lightning_guide(
    matrix: ExperimentMatrix,
    spec: ExperimentSpec,
    active_sha: str,
) -> HostRunGuide:
    tiling_py = "True" if spec.tiling else "False"
    push_flag_suffix = " \\\n  --push-hf" if spec.requires_hf_push else ""
    modes_override_line = (
        f'cfg.setdefault("ultralytics", {{}})["nms_modes"] = {list(spec.expected_modes)!r}\n'
        if spec.tiling and spec.expected_modes
        else ""
    )
    split_override_line = 'cfg["split"] = "test"\n' if spec.variant == "test" else ""

    block_1 = f"""set -euo pipefail
mkdir -p ~/manifests
if [ ! -d ~/retail_project ]; then
  git clone {matrix.repo_url} ~/retail_project
fi
cd ~/retail_project
git fetch --all
git checkout {active_sha}

python -m pip install -q --upgrade "ultralytics>=8.4.225" "huggingface_hub>=0.24" kagglehub pydantic pyyaml mlflow"""

    block_2 = f"tmux new -s {spec.exp_id}"

    block_3 = f"""set -euo pipefail
export KAGGLEHUB_CACHE=/tmp/kagglehub_cache
mkdir -p /tmp/kagglehub_cache /tmp/runs /tmp/outputs ~/manifests
cd ~/retail_project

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
{modes_override_line}{split_override_line}Path("/tmp/{spec.exp_id}_override.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY

read -r -s -p "HF_TOKEN: " HF_TOKEN && echo && export HF_TOKEN

python -m src.training.train_detector \\
  --config /tmp/{spec.exp_id}_override.yaml \\
  --data-yaml /tmp/sku110k.yaml \\
  --output-dir /tmp/runs/{spec.exp_id} \\
  --manifest-out /tmp/outputs/{spec.exp_id}.json \\
  --strict-splits \\
  --splits-csv ~/retail_project/data/manifests/splits.csv{push_flag_suffix}

cp /tmp/outputs/*.json ~/manifests/
rm -rf /tmp/runs/{spec.exp_id}"""

    raw_steps: list[dict[str, str | None]] = [
        {
            "title": "Create Free CPU Studio",
            "instruction": (
                "Open [https://lightning.ai](https://lightning.ai) → **+ New Studio** "
                "(leave on **CPU (Free)** during setup so you don't burn GPU credits). "
                "Open the **Terminal** tab at the bottom."
            ),
        },
        {
            "title": "Block 1 — Persistent Repo & Package Setup (Free CPU Studio)",
            "instruction": (
                "Paste Block 1 in Terminal *(installs packages and clones only the ~5 MB repo "
                "into persistent `~/retail_project` so it survives the CPU→GPU machine switch; "
                "do NOT download `SKU-110K` into `/tmp` on CPU)*."
            ),
            "code": block_1,
            "code_language": "bash",
        },
        {
            "title": "Switch to GPU",
            "instruction": (
                "Top-right machine menu → switch to **`1× L4 (24 GB)`** "
                "*(recommended for `1280px` / `D4`)* or **`1× T4 (16 GB)`** "
                "*(note: switching restarts the instance and wipes `/tmp`, which is why "
                "the dataset download happens in Block 3 below)*."
            ),
        },
        {
            "title": "Block 2 — Open Background Terminal (tmux)",
            "instruction": (
                f"Paste `tmux new -s {spec.exp_id}` *(starts a persistent background terminal "
                "window so training keeps running even if you close your browser)*."
            ),
            "code": block_2,
            "code_language": "bash",
        },
        {
            "title": "Block 3 — GPU Run, `/tmp` Dataset & Fail-Safe Cleanup",
            "instruction": (
                "Paste Block 3 inside that `tmux` window *(starts with `set -euo pipefail`, "
                "downloads `SKU-110K` into ephemeral `/tmp/kagglehub_cache`, prompts "
                '`read -r -s -p "HF_TOKEN: " HF_TOKEN` silently, copies `.json` manifests to '
                "`~/manifests/`, and only cleans `/tmp` if training succeeds)*."
            ),
            "code": block_3,
            "code_language": "bash",
        },
        {
            "title": "Mark Running & Detach Safely",
            "instruction": (
                "**Come back to this page and click `Mark Running` above.** Then back in "
                "Lightning Terminal, press **`Ctrl + B`**, release both keys, and press **`D`** "
                "to detach. You can now close the browser tab!"
            ),
        },
        {
            "title": "Collect Output & Stop Billing",
            "instruction": (
                f"Re-open Terminal later → run `tmux attach -t {spec.exp_id}` to check "
                "completion. Download `.json` from `~/manifests/` in the left file tree, click "
                "**Stop Studio** (top right) so credits stop ticking, and upload in "
                "**Tab 3 (Submit Results)**."
            ),
        },
    ]

    return HostRunGuide(
        host="lightning",
        summary=f"Lightning AI Studio guide for `{spec.exp_id}` ({spec.title})",
        steps=_numbered_steps(raw_steps),
        warnings=get_host_warnings(spec, "lightning"),
    )


def build_host_run_guide(
    matrix: ExperimentMatrix,
    spec: ExperimentSpec,
    host: HostName,
    active_sha: str,
) -> HostRunGuide:
    """Build a structured click-by-click launch guide tailored for host and pinned SHA."""
    validated_sha = validate_sha40(active_sha, field_name="active_sha")
    if host == "kaggle":
        return _build_kaggle_guide(matrix, spec, validated_sha)
    if host == "colab":
        return _build_colab_guide(matrix, spec, validated_sha)
    if host == "lightning":
        return _build_lightning_guide(matrix, spec, validated_sha)
    raise ValueError(f"Unsupported host: {host!r}")


def render_run_instructions(
    matrix: ExperimentMatrix,
    spec: ExperimentSpec,
    host: HostName,
    active_sha: str,
) -> tuple[list[str], str]:
    """Return (setup_checklist, copy_paste_code) tailored for host and pinned SHA."""
    guide = build_host_run_guide(matrix, spec, host, active_sha)
    checklist = [f"**{step.title}:** {step.instruction}" for step in guide.steps]
    code = "\n\n".join(step.code for step in guide.steps if step.code)
    return checklist, code

"""Harvest validated manifests from Private HF Hub into evals/manifests and Kaggle README."""

from __future__ import annotations

import argparse
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tools.training_ops.catalog import (
    DEFAULT_MATRIX_PATH,
    load_experiment_matrix,
    resolve_expected_split_shas,
)
from tools.training_ops.models import ExperimentMatrix, ExperimentSpec, RunState
from tools.training_ops.store import BoardStore, HFHubBoardStore
from tools.training_ops.validator import pick_primary_manifest, validate_uploaded_manifests

logger = logging.getLogger(__name__)

DEFAULT_EVALS_DIR = Path("evals/manifests")
DEFAULT_README_PATH = Path("notebooks/kaggle/README.md")
_CODE_VARIANT_RE = re.compile(r"^`?([A-Za-z0-9_-]+)`?\s*\(\s*`?([A-Za-z0-9_-]+)`?\s*\)$")


@dataclass(frozen=True)
class HarvestResult:
    """Summary of files downloaded and README rows updated during harvest."""

    downloaded_paths: list[Path]
    updated_readme: bool
    updated_exp_ids: list[str]
    head_sha: str


def _pick_representative_run(
    candidates: list[tuple[ExperimentSpec, RunState]],
) -> tuple[ExperimentSpec, RunState] | None:
    non_empty = [
        (spec, state) for spec, state in candidates if state.status == "done" and state.manifests
    ]
    if not non_empty:
        return None
    return max(
        non_empty,
        key=lambda pair: (
            pick_primary_manifest(pair[1].manifests).map50,
            pair[0].imgsz,
            pair[0].exp_id,
        ),
    )


def _qualify_manifest_filename(exp_id: str, safe_name: str) -> str:
    """Prefix safe_name with '<exp_id>__' unless it already starts with exp_id."""
    if safe_name.startswith(f"{exp_id}_") or safe_name.startswith(f"{exp_id}."):
        return safe_name
    return f"{exp_id}__{safe_name}"


def update_kaggle_readme(
    readme_text: str,
    matrix: ExperimentMatrix,
    runs_by_id: Mapping[str, RunState],
    *,
    evals_rel_dir: str = "evals/manifests",
    manifest_paths: Mapping[tuple[str, str], Path] | None = None,
    readme_path: Path | None = None,
    evals_dir: Path | None = None,
) -> tuple[str, list[str]]:
    """Update matching experiment rows in notebooks/kaggle/README.md idempotently."""
    specs_by_id = {exp.exp_id: exp for exp in matrix.experiments}
    specs_by_code_variant = {
        (exp.experiment_code.lower(), exp.variant.lower()): exp for exp in matrix.experiments
    }
    by_code: dict[str, list[tuple[ExperimentSpec, RunState]]] = {}
    for exp in matrix.experiments:
        state = runs_by_id.get(exp.exp_id)
        if state is None or state.status != "done" or not state.manifests:
            continue
        if exp.requires_hf_push and not exp.is_smoke:
            by_code.setdefault(exp.experiment_code, []).append((exp, state))

    updated_ids: list[str] = []
    out_lines: list[str] = []
    clean_evals_rel = evals_rel_dir.strip("/")

    for line in readme_text.splitlines(keepends=True):
        line_ending = "\n" if line.endswith("\n") else ""
        stripped = line.rstrip("\r\n")
        if line.endswith("\r\n"):
            line_ending = "\r\n"

        if not stripped.startswith("|") or not stripped.endswith("|"):
            out_lines.append(line)
            continue

        cells = stripped.split("|")
        # Expected 8 columns -> split("|") produces 10 elements (leading & trailing empty strings)
        if len(cells) != 10:
            out_lines.append(line)
            continue

        raw_cell = cells[1].strip()
        raw_key = raw_cell.strip("`")
        if raw_key in {"Exp ID", ":---"}:
            out_lines.append(line)
            continue

        chosen: tuple[ExperimentSpec, RunState] | None = None
        candidate_spec = specs_by_id.get(raw_key)
        if candidate_spec is None:
            cv_match = _CODE_VARIANT_RE.fullmatch(raw_cell)
            if cv_match is not None:
                candidate_spec = specs_by_code_variant.get(
                    (cv_match.group(1).lower(), cv_match.group(2).lower())
                )
        if candidate_spec is not None:
            candidate_state = runs_by_id.get(candidate_spec.exp_id)
            if (
                not candidate_spec.is_smoke
                and candidate_state
                and candidate_state.status == "done"
                and candidate_state.manifests
            ):
                chosen = (candidate_spec, candidate_state)
        elif raw_key in by_code:
            chosen = _pick_representative_run(by_code[raw_key])

        if chosen is None:
            out_lines.append(line)
            continue

        spec, state = chosen
        primary = pick_primary_manifest(state.manifests)
        viewer_cell = f"[Run]({state.run_url})" if state.run_url else "Pending"
        git_cell = f"`{state.pinned_sha[:7]}`" if state.pinned_sha else "Pending"
        hf_cell = (
            f"`{matrix.hf_repo_id}@{state.hf_commit_sha}`" if state.hf_commit_sha else "Pending"
        )
        metrics_cell = f"`mAP@50 = {primary.map50:.4f}`, `MAE = {primary.best_mae:.2f}`"
        primary_safe = Path(primary.filename).name
        qualified_name = _qualify_manifest_filename(spec.exp_id, primary_safe)
        if manifest_paths is not None and (spec.exp_id, primary_safe) in manifest_paths:
            dest_path = manifest_paths[(spec.exp_id, primary_safe)]
        elif evals_dir is not None:
            dest_path = evals_dir / qualified_name
        else:
            dest_path = Path(clean_evals_rel) / qualified_name

        if readme_path is not None:
            manifest_href = os.path.relpath(
                dest_path.resolve(), readme_path.parent.resolve()
            ).replace("\\", "/")
            if evals_dir is not None and not evals_dir.is_absolute():
                manifest_label = dest_path.as_posix()
            else:
                manifest_label = manifest_href.lstrip("./")
        else:
            manifest_label = f"{clean_evals_rel}/{dest_path.name}"
            manifest_href = f"../../{manifest_label}"
        manifest_cell = f"[`{manifest_label}`]({manifest_href})"

        new_cells = [
            cells[0],
            f" {cells[1].strip()} ",
            f" {cells[2].strip()} ",
            f" {cells[3].strip()} ",
            f" {viewer_cell} ",
            f" {git_cell} ",
            f" {hf_cell} ",
            f" {metrics_cell} ",
            f" {manifest_cell} ",
            cells[9],
        ]
        out_lines.append("|".join(new_cells) + line_ending)
        updated_ids.append(spec.exp_id)

    return "".join(out_lines), updated_ids


def harvest_from_store(
    matrix: ExperimentMatrix,
    store: BoardStore,
    *,
    evals_dir: Path = DEFAULT_EVALS_DIR,
    readme_path: Path = DEFAULT_README_PATH,
    dry_run: bool = False,
) -> HarvestResult:
    """Download validated manifests for done non-smoke runs and update Kaggle README table."""
    exp_ids = [exp.exp_id for exp in matrix.experiments]
    head_sha, runs_by_id, _ = store.load_snapshot(exp_ids)
    expected_split_shas = resolve_expected_split_shas(matrix)

    downloaded_paths: list[Path] = []
    written_paths: dict[tuple[str, str], Path] = {}
    for exp in matrix.experiments:
        if exp.is_smoke:
            continue
        state = runs_by_id.get(exp.exp_id)
        if state is None or state.status != "done" or not state.manifests:
            continue

        downloaded_files: list[tuple[str, bytes]] = []
        for manifest in state.manifests:
            safe_name = Path(manifest.filename).name
            raw_bytes = store.download_manifest(exp.exp_id, safe_name, revision=head_sha)
            downloaded_files.append((safe_name, raw_bytes))

        validate_uploaded_manifests(exp, downloaded_files, expected_split_shas)

        for safe_name, raw_bytes in downloaded_files:
            qualified_name = _qualify_manifest_filename(exp.exp_id, safe_name)
            dest = evals_dir / qualified_name
            if not dry_run:
                evals_dir.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw_bytes)
            downloaded_paths.append(dest)
            written_paths[(exp.exp_id, safe_name)] = dest

    updated_readme = False
    updated_exp_ids: list[str] = []
    if readme_path.is_file():
        original = readme_path.read_text(encoding="utf-8")
        new_text, updated_exp_ids = update_kaggle_readme(
            original,
            matrix,
            runs_by_id,
            manifest_paths=written_paths,
            readme_path=readme_path,
            evals_dir=evals_dir,
        )
        if new_text != original:
            updated_readme = True
            if not dry_run:
                readme_path.write_text(new_text, encoding="utf-8")

    return HarvestResult(
        downloaded_paths=downloaded_paths,
        updated_readme=updated_readme,
        updated_exp_ids=updated_exp_ids,
        head_sha=head_sha,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.training_ops.harvest",
        description="Harvest validated CP2 manifests from Private HF Hub and update Kaggle README.",
    )
    parser.add_argument(
        "--matrix",
        type=Path,
        default=DEFAULT_MATRIX_PATH,
        help="Path to configs/experiment_matrix.yaml.",
    )
    parser.add_argument(
        "--evals-dir",
        type=Path,
        default=DEFAULT_EVALS_DIR,
        help="Destination directory for downloaded JSON eval manifests.",
    )
    parser.add_argument(
        "--readme",
        type=Path,
        default=DEFAULT_README_PATH,
        help="Path to notebooks/kaggle/README.md.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview downloads and README updates without writing local files.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for harvesting completed manifests from Private HF Hub."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "HF_TOKEN environment variable is required to harvest from Private HF Hub."
        )

    matrix = load_experiment_matrix(args.matrix)
    store = HFHubBoardStore(repo_id=matrix.hf_repo_id, token=token)
    result = harvest_from_store(
        matrix,
        store,
        evals_dir=args.evals_dir,
        readme_path=args.readme,
        dry_run=bool(args.dry_run),
    )
    logger.info(
        "Harvested %d manifest(s) at head %s (dry_run=%s, readme_updated=%s, exps=%s)",
        len(result.downloaded_paths),
        result.head_sha[:12],
        args.dry_run,
        result.updated_readme,
        result.updated_exp_ids,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

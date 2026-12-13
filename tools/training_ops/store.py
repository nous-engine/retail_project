"""Optimistically-locked persistence store backed by Private HF Hub or in-memory snapshots."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

from tools.training_ops.models import BoardConfig, RunState


class BoardStoreError(RuntimeError):
    """Base error for training control-plane persistence failures."""


class ConcurrentUpdateError(BoardStoreError):
    """Raised when a commit parent SHA is stale due to a concurrent teammate update."""


def _validate_manifest_filename(filename: str) -> str:
    cleaned = filename.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise BoardStoreError(f"Unsafe manifest filename: {filename!r}")
    return cleaned


def _hf_download_exceptions() -> tuple[type[BaseException], ...]:
    import huggingface_hub.errors as hf_errors
    from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError

    remote_not_found = getattr(hf_errors, "RemoteEntryNotFoundError", EntryNotFoundError)
    if isinstance(remote_not_found, type) and issubclass(remote_not_found, BaseException):
        return (EntryNotFoundError, remote_not_found, HfHubHTTPError)
    return (EntryNotFoundError, HfHubHTTPError)


def _is_hf_not_found_error(exc: BaseException) -> bool:
    import huggingface_hub.errors as hf_errors
    from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError

    if isinstance(exc, EntryNotFoundError):
        return True
    remote_not_found = getattr(hf_errors, "RemoteEntryNotFoundError", None)
    if isinstance(remote_not_found, type) and isinstance(exc, remote_not_found):
        return True
    if isinstance(exc, HfHubHTTPError):
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        return status_code == 404
    return False


class BoardStore(Protocol):
    """Persistence contract for per-run orchestration state, config, and manifests."""

    def get_head_revision(self) -> str:
        """Return the current 40-char commit SHA of the board store."""

    def load_snapshot(
        self, exp_ids: Sequence[str] | None = None
    ) -> tuple[str, dict[str, RunState], BoardConfig]:
        """Load (head_sha, run_states, board_config) at a single consistent head revision."""

    def load_all_runs(self, exp_ids: Sequence[str]) -> tuple[dict[str, RunState], str]:
        """Load all run states at a consistent head revision, returning (states, head_sha)."""

    def load_config(self) -> tuple[BoardConfig, str]:
        """Load admin BoardConfig at the current head revision, returning (config, head_sha)."""

    def save_run(
        self,
        state: RunState,
        *,
        expected_parent_sha: str,
        commit_message: str,
        manifest_files: Sequence[tuple[str, bytes]] = (),
    ) -> str:
        """Atomically commit a RunState and optional manifest JSON files with optimistic locking."""

    def save_config(
        self,
        config: BoardConfig,
        *,
        expected_parent_sha: str,
        commit_message: str,
    ) -> str:
        """Atomically commit BoardConfig with optimistic locking."""

    def download_manifest(
        self,
        exp_id: str,
        filename: str,
        *,
        revision: str | None = None,
    ) -> bytes:
        """Download raw manifest bytes for a run from ops/manifests/<exp_id>/<filename>."""


class HFHubBoardStore:
    """Private Hugging Face Hub store using parent_commit CAS and force_download reads."""

    def __init__(self, repo_id: str, token: str | None = None) -> None:
        self._repo_id = repo_id.strip()
        if not self._repo_id:
            raise ValueError("repo_id must be non-empty.")
        self._token = token.strip() if token and token.strip() else None

    def get_head_revision(self) -> str:
        from huggingface_hub import HfApi

        api = HfApi(token=self._token)
        info = api.repo_info(repo_id=self._repo_id, repo_type="model", token=self._token)
        sha = getattr(info, "sha", None)
        if not isinstance(sha, str) or not sha.strip():
            raise BoardStoreError(f"Could not resolve head SHA for HF repo {self._repo_id!r}.")
        return sha.strip()

    def _download_json_text(self, path_in_repo: str, revision: str) -> str:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=self._repo_id,
            filename=path_in_repo,
            repo_type="model",
            revision=revision,
            force_download=True,
            token=self._token,
        )
        return Path(str(downloaded)).read_text(encoding="utf-8")

    def _load_runs_at_revision(
        self,
        head_sha: str,
        exp_ids: Sequence[str] | None = None,
    ) -> tuple[dict[str, RunState], set[str]]:
        from huggingface_hub import HfApi

        api = HfApi(token=self._token)
        existing_files = set(
            api.list_repo_files(
                repo_id=self._repo_id,
                revision=head_sha,
                repo_type="model",
                token=self._token,
            )
        )
        not_found_catch = _hf_download_exceptions()

        states: dict[str, RunState] = {}
        if exp_ids is None:
            run_paths = sorted(
                path
                for path in existing_files
                if path.startswith("ops/runs/") and path.endswith(".json")
            )
            for rel_path in run_paths:
                try:
                    raw_text = self._download_json_text(rel_path, head_sha)
                    state = RunState.model_validate_json(raw_text)
                    states[state.exp_id] = state
                except not_found_catch as exc:
                    if not _is_hf_not_found_error(exc):
                        raise BoardStoreError(
                            f"Failed to read {rel_path!r} from HF Hub: {exc}"
                        ) from exc
                    continue
        else:
            for exp_id in exp_ids:
                rel_path = f"ops/runs/{exp_id}.json"
                if rel_path not in existing_files:
                    states[exp_id] = RunState(exp_id=exp_id, status="not_started")
                    continue
                try:
                    raw_text = self._download_json_text(rel_path, head_sha)
                    states[exp_id] = RunState.model_validate_json(raw_text)
                except not_found_catch as exc:
                    if not _is_hf_not_found_error(exc):
                        raise BoardStoreError(
                            f"Failed to read {rel_path!r} from HF Hub: {exc}"
                        ) from exc
                    states[exp_id] = RunState(exp_id=exp_id, status="not_started")

        return states, existing_files

    def _load_config_at_revision(
        self,
        head_sha: str,
        *,
        existing_files: set[str] | None = None,
    ) -> BoardConfig:
        if existing_files is not None and "ops/config.json" not in existing_files:
            return BoardConfig()
        not_found_catch = _hf_download_exceptions()
        try:
            raw_text = self._download_json_text("ops/config.json", head_sha)
            return BoardConfig.model_validate_json(raw_text)
        except not_found_catch as exc:
            if not _is_hf_not_found_error(exc):
                raise BoardStoreError(
                    f"Failed to read 'ops/config.json' from HF Hub: {exc}"
                ) from exc
            return BoardConfig()

    def load_snapshot(
        self, exp_ids: Sequence[str] | None = None
    ) -> tuple[str, dict[str, RunState], BoardConfig]:
        head_sha = self.get_head_revision()
        states, existing_files = self._load_runs_at_revision(head_sha, exp_ids)
        config = self._load_config_at_revision(head_sha, existing_files=existing_files)
        return head_sha, states, config

    def load_all_runs(self, exp_ids: Sequence[str]) -> tuple[dict[str, RunState], str]:
        head_sha = self.get_head_revision()
        states, _ = self._load_runs_at_revision(head_sha, exp_ids)
        return states, head_sha

    def load_config(self) -> tuple[BoardConfig, str]:
        head_sha = self.get_head_revision()
        return self._load_config_at_revision(head_sha), head_sha

    def _commit_operations(
        self,
        operations: Sequence[tuple[str, bytes]],
        *,
        expected_parent_sha: str,
        commit_message: str,
    ) -> str:
        from huggingface_hub import CommitInfo, CommitOperationAdd, HfApi
        from huggingface_hub.errors import HfHubHTTPError

        if not self._token:
            raise BoardStoreError("HF_TOKEN is required for write operations to Private HF Hub.")

        api = HfApi(token=self._token)
        commit_ops = [
            CommitOperationAdd(path_in_repo=path_in_repo, path_or_fileobj=payload)
            for path_in_repo, payload in operations
        ]
        try:
            result = api.create_commit(
                repo_id=self._repo_id,
                repo_type="model",
                operations=commit_ops,
                commit_message=commit_message,
                parent_commit=expected_parent_sha,
                token=self._token,
                run_as_future=False,
            )
        except HfHubHTTPError as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            msg_lower = str(exc).lower()
            if (
                status_code in {409, 412}
                or "parent_commit" in msg_lower
                or "precondition" in msg_lower
                or "conflict" in msg_lower
            ):
                raise ConcurrentUpdateError(
                    "Board state changed on HF Hub while editing. Click Refresh Board and retry."
                ) from exc
            raise BoardStoreError(f"HF Hub commit failed: {exc}") from exc

        if isinstance(result, CommitInfo) and result.oid:
            return result.oid
        oid = getattr(result, "oid", None)
        if isinstance(oid, str) and oid:
            return oid
        return self.get_head_revision()

    def save_run(
        self,
        state: RunState,
        *,
        expected_parent_sha: str,
        commit_message: str,
        manifest_files: Sequence[tuple[str, bytes]] = (),
    ) -> str:
        ops: list[tuple[str, bytes]] = [
            (
                f"ops/runs/{state.exp_id}.json",
                (state.model_dump_json(indent=2) + "\n").encode("utf-8"),
            )
        ]
        for raw_filename, raw_bytes in manifest_files:
            safe_name = _validate_manifest_filename(raw_filename)
            ops.append((f"ops/manifests/{state.exp_id}/{safe_name}", raw_bytes))
        return self._commit_operations(
            ops,
            expected_parent_sha=expected_parent_sha,
            commit_message=commit_message,
        )

    def save_config(
        self,
        config: BoardConfig,
        *,
        expected_parent_sha: str,
        commit_message: str,
    ) -> str:
        payload = (config.model_dump_json(indent=2) + "\n").encode("utf-8")
        return self._commit_operations(
            [("ops/config.json", payload)],
            expected_parent_sha=expected_parent_sha,
            commit_message=commit_message,
        )

    def download_manifest(
        self,
        exp_id: str,
        filename: str,
        *,
        revision: str | None = None,
    ) -> bytes:
        from huggingface_hub import hf_hub_download

        safe_name = _validate_manifest_filename(filename)
        rev = revision or self.get_head_revision()
        downloaded = hf_hub_download(
            repo_id=self._repo_id,
            filename=f"ops/manifests/{exp_id}/{safe_name}",
            repo_type="model",
            revision=rev,
            force_download=True,
            token=self._token,
        )
        return Path(str(downloaded)).read_bytes()


class MemoryBoardStore:
    """In-memory BoardStore with exact parent_commit optimistic locking for tests and dry runs."""

    def __init__(self, initial_sha: str = "0" * 40) -> None:
        self._head_sha: str = initial_sha
        self._snapshots: dict[str, dict[str, bytes]] = {initial_sha: {}}

    def get_head_revision(self) -> str:
        return self._head_sha

    def _snapshot(self, revision: str | None = None) -> dict[str, bytes]:
        rev = revision or self._head_sha
        if rev not in self._snapshots:
            raise BoardStoreError(f"Unknown revision: {rev!r}")
        return self._snapshots[rev]

    def _load_runs_from_tree(
        self,
        tree: Mapping[str, bytes],
        exp_ids: Sequence[str] | None = None,
    ) -> dict[str, RunState]:
        states: dict[str, RunState] = {}
        if exp_ids is None:
            for path in sorted(tree):
                if path.startswith("ops/runs/") and path.endswith(".json"):
                    state = RunState.model_validate_json(tree[path].decode("utf-8"))
                    states[state.exp_id] = state
        else:
            for exp_id in exp_ids:
                path = f"ops/runs/{exp_id}.json"
                if path in tree:
                    states[exp_id] = RunState.model_validate_json(tree[path].decode("utf-8"))
                else:
                    states[exp_id] = RunState(exp_id=exp_id, status="not_started")
        return states

    def _load_config_from_tree(self, tree: Mapping[str, bytes]) -> BoardConfig:
        raw = tree.get("ops/config.json")
        if raw is None:
            return BoardConfig()
        return BoardConfig.model_validate_json(raw.decode("utf-8"))

    def load_snapshot(
        self, exp_ids: Sequence[str] | None = None
    ) -> tuple[str, dict[str, RunState], BoardConfig]:
        rev = self.get_head_revision()
        tree = self._snapshots[rev]
        return rev, self._load_runs_from_tree(tree, exp_ids), self._load_config_from_tree(tree)

    def load_all_runs(self, exp_ids: Sequence[str]) -> tuple[dict[str, RunState], str]:
        rev = self.get_head_revision()
        return self._load_runs_from_tree(self._snapshots[rev], exp_ids), rev

    def load_config(self) -> tuple[BoardConfig, str]:
        rev = self.get_head_revision()
        return self._load_config_from_tree(self._snapshots[rev]), rev

    def _commit(
        self,
        updates: Sequence[tuple[str, bytes]],
        *,
        expected_parent_sha: str,
        commit_message: str,
    ) -> str:
        if expected_parent_sha != self._head_sha:
            raise ConcurrentUpdateError(
                f"Stale parent_commit {expected_parent_sha!r}; current head is {self._head_sha!r}."
            )
        next_tree = dict(self._snapshots[self._head_sha])
        digest = hashlib.sha1()
        digest.update(self._head_sha.encode("utf-8"))
        digest.update(commit_message.encode("utf-8"))
        for path, data in sorted(updates, key=lambda item: item[0]):
            next_tree[path] = bytes(data)
            digest.update(path.encode("utf-8"))
            digest.update(data)
        new_sha = digest.hexdigest()
        self._snapshots[new_sha] = next_tree
        self._head_sha = new_sha
        return new_sha

    def save_run(
        self,
        state: RunState,
        *,
        expected_parent_sha: str,
        commit_message: str,
        manifest_files: Sequence[tuple[str, bytes]] = (),
    ) -> str:
        updates: list[tuple[str, bytes]] = [
            (
                f"ops/runs/{state.exp_id}.json",
                (state.model_dump_json(indent=2) + "\n").encode("utf-8"),
            )
        ]
        for raw_filename, raw_bytes in manifest_files:
            safe_name = _validate_manifest_filename(raw_filename)
            updates.append((f"ops/manifests/{state.exp_id}/{safe_name}", raw_bytes))
        return self._commit(
            updates,
            expected_parent_sha=expected_parent_sha,
            commit_message=commit_message,
        )

    def save_config(
        self,
        config: BoardConfig,
        *,
        expected_parent_sha: str,
        commit_message: str,
    ) -> str:
        payload = (config.model_dump_json(indent=2) + "\n").encode("utf-8")
        return self._commit(
            [("ops/config.json", payload)],
            expected_parent_sha=expected_parent_sha,
            commit_message=commit_message,
        )

    def download_manifest(
        self,
        exp_id: str,
        filename: str,
        *,
        revision: str | None = None,
    ) -> bytes:
        safe_name = _validate_manifest_filename(filename)
        tree = self._snapshot(revision)
        path = f"ops/manifests/{exp_id}/{safe_name}"
        if path not in tree:
            raise FileNotFoundError(f"Manifest not found in store: {path}")
        return tree[path]

    def dump_state_json(self, path: str) -> dict[str, object]:
        """Helper for tests to inspect raw committed JSON at head revision."""
        return dict(json.loads(self._snapshots[self._head_sha][path].decode("utf-8")))

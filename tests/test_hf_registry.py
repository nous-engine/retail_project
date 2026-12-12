"""Offline unit tests for Private Hugging Face Hub Registry Helper (`src/data/hf_registry.py`)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
from src.data.hf_registry import DEFAULT_HF_REPO_ID, pull_artifact, push_artifact

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def test_missing_or_blank_token_raises_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """push_artifact and pull_artifact fail fast when HF_TOKEN is missing or blank."""
    artifact = tmp_path / "weights.pt"
    artifact.write_bytes(b"weights")

    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(ValueError, match="HF_TOKEN"):
        push_artifact(artifact, "weights/best.pt", "upload")
    with pytest.raises(ValueError, match="HF_TOKEN"):
        pull_artifact("weights/best.pt", VALID_SHA, tmp_path / "cache")

    monkeypatch.setenv("HF_TOKEN", "   ")
    with pytest.raises(ValueError, match="HF_TOKEN"):
        push_artifact(artifact, "weights/best.pt", "upload")
    with pytest.raises(ValueError, match="HF_TOKEN"):
        pull_artifact("weights/best.pt", VALID_SHA, tmp_path / "cache")


@pytest.mark.parametrize(
    "bad_path",
    [
        "/weights/best.pt",
        "../weights/best.pt",
        "weights/../secret.pt",
        "   ",
    ],
)
def test_path_in_repo_rejects_traversal_and_leading_slash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_path: str
) -> None:
    """Reject leading '/' and '..' traversal segments in path_in_repo."""
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    artifact = tmp_path / "weights.pt"
    artifact.write_bytes(b"weights")

    with pytest.raises(ValueError, match="path_in_repo"):
        push_artifact(artifact, bad_path, "upload")
    with pytest.raises(ValueError, match="path_in_repo"):
        pull_artifact(bad_path, VALID_SHA, tmp_path / "cache")


@pytest.mark.parametrize(
    "bad_rev",
    [
        "main",
        "HEAD",
        "0123456",
        "0123456789ABCDEF0123456789ABCDEF01234567",
        "0123456789abcdef0123456789abcdef0123456g",
        "",
    ],
)
def test_pull_artifact_enforces_pinned_sha_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_rev: str
) -> None:
    """pull_artifact enforces a 40-char lowercase hex commit SHA unless require_pinned=False."""
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    with pytest.raises(ValueError, match="40-char lowercase hex commit SHA"):
        pull_artifact("weights/best.pt", bad_rev, tmp_path / "cache")


def test_push_and_pull_happy_paths_with_mocked_hf_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify push_artifact and pull_artifact happy paths using offline mocked huggingface_hub."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_REPO_ID", raising=False)
    captured: dict[str, object] = {}

    class _FakeCommitInfo:
        commit_url = "https://huggingface.co/nous-engine/retail-cv-bi-artifacts/commit/" + VALID_SHA

    class _FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            captured["api_token"] = token

        def upload_file(self, **kwargs: object) -> _FakeCommitInfo:
            captured["upload_kwargs"] = kwargs
            return _FakeCommitInfo()

    def _fake_hf_hub_download(**kwargs: object) -> str:
        captured["download_kwargs"] = kwargs
        out = Path(str(kwargs["local_dir"])) / str(kwargs["filename"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"downloaded-weights")
        return str(out)

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = _FakeHfApi  # type: ignore[attr-defined]
    fake_hf.hf_hub_download = _fake_hf_hub_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    local_file = tmp_path / "best.pt"
    local_file.write_bytes(b"pt-bytes")

    # Explicit token overrides missing HF_TOKEN
    commit_url = push_artifact(
        local_path=local_file,
        path_in_repo="weights/detection/best.pt",
        commit_message="feat: upload test weights",
        token="hf_explicit_token",
    )
    assert commit_url.endswith(VALID_SHA)
    assert captured["api_token"] == "hf_explicit_token"
    assert captured["upload_kwargs"] == {
        "path_or_fileobj": str(local_file),
        "path_in_repo": "weights/detection/best.pt",
        "repo_id": DEFAULT_HF_REPO_ID,
        "repo_type": "model",
        "commit_message": "feat: upload test weights",
    }

    # Pull with pinned SHA and env HF_TOKEN
    monkeypatch.setenv("HF_TOKEN", "hf_env_token")
    cache_dir = tmp_path / "hf_cache"
    out_path = pull_artifact(
        path_in_repo="weights/detection/best.pt",
        revision=VALID_SHA,
        local_dir=cache_dir,
    )
    assert out_path == cache_dir / "weights/detection/best.pt"
    assert out_path.read_bytes() == b"downloaded-weights"
    assert captured["download_kwargs"] == {
        "repo_id": DEFAULT_HF_REPO_ID,
        "filename": "weights/detection/best.pt",
        "revision": VALID_SHA,
        "repo_type": "model",
        "local_dir": str(cache_dir),
        "token": "hf_env_token",
    }

    # Explicit require_pinned=False allows branch/tag revision
    unpinned_out = pull_artifact(
        path_in_repo="manifests/eval.csv",
        revision="main",
        local_dir=cache_dir,
        require_pinned=False,
    )
    assert unpinned_out.is_file()

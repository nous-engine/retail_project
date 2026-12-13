"""Offline validation tests for thin Kaggle script launchers and index."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

CP1_HF_SHA = "1b1449d76141035377280448292818c0be15fc26"
_SECRET_LITERAL_RE = re.compile(r"hf_[A-Za-z0-9]{10,}")
_PRIVATE_DATASET_KEYWORDS = ("indian", "store", "i2", "private", "shopper", "custom")
_PUBLIC_BENCHMARK_SLUG_RE = re.compile(
    r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]*(?:sku110k|rpc)[A-Za-z0-9_.-]*$",
    re.IGNORECASE,
)


def test_kaggle_kernel_metadata_json() -> None:
    """Validate Kaggle script kernel metadata for D2 SKU-110K."""
    meta_path = Path("notebooks/kaggle/d2_sku110k/kernel-metadata.json")
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["code_file"] == "train_d2.py"
    assert meta["language"] == "python"
    assert meta["kernel_type"] == "script"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert isinstance(meta["dataset_sources"], list)
    for slug in meta["dataset_sources"]:
        assert isinstance(slug, str)
        lowered = slug.lower()
        for keyword in _PRIVATE_DATASET_KEYWORDS:
            assert keyword not in lowered
        assert _PUBLIC_BENCHMARK_SLUG_RE.fullmatch(slug) is not None


def test_kaggle_readme_experiment_index_and_cp1_sha() -> None:
    """Verify notebooks/kaggle/README.md includes the experiment index and CP1 SHA."""
    readme_path = Path("notebooks/kaggle/README.md")
    text = readme_path.read_text(encoding="utf-8")
    assert "Exp ID | Model | Config | Kaggle Viewer URL" in text
    assert CP1_HF_SHA in text
    assert "team29-cp1-visual-demo" in text
    for exp_id in ("`D2`", "`D3`", "`D4`", "`R2`", "`R6`"):
        assert exp_id in text


def test_train_d2_ast_and_no_hardcoded_secrets() -> None:
    """AST-parse train_d2.py and assert thin launcher + zero hardcoded tokens."""
    script_path = Path("notebooks/kaggle/d2_sku110k/train_d2.py")
    source = script_path.read_text(encoding="utf-8")
    assert len(source.splitlines()) <= 160
    assert _SECRET_LITERAL_RE.search(source) is None

    tree = ast.parse(source, filename=str(script_path))
    func_names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert "main" in func_names
    assert 'if __name__ == "__main__":' in source

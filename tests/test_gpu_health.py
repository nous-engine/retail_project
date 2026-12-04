"""Unit tests for Ollama /health/gpu residency parsing and error handling."""

from __future__ import annotations

from urllib.error import URLError

import pytest
from src.inference.gpu_health import check_ollama_gpu_health, parse_ps_payload


def test_parse_ps_payload_full_gpu_ok() -> None:
    payload = {
        "models": [
            {
                "name": "qwen3.5:4b",
                "size": 3_070_000_000,
                "size_vram": 3_070_000_000,
            }
        ]
    }
    report = parse_ps_payload(payload, expected_model="qwen3.5:4b")
    assert report.status == "ok"
    assert report.target_loaded is True
    assert report.all_full_gpu is True
    assert report.loaded_models[0].gpu_percent == 100.0


def test_parse_ps_payload_detects_cpu_spillover() -> None:
    payload = {
        "models": [
            {
                "name": "qwen3.5:4b",
                "size": 3_070_000_000,
                "size_vram": 2_000_000_000,
            }
        ]
    }
    report = parse_ps_payload(payload, expected_model="qwen3.5:4b")
    assert report.status == "degraded"
    assert report.target_loaded is True
    assert report.all_full_gpu is False
    assert "spillover" in report.detail.lower()


def test_parse_ps_payload_missing_target_model() -> None:
    report = parse_ps_payload({"models": []}, expected_model="qwen3.5:4b")
    assert report.status == "degraded"
    assert report.target_loaded is False
    assert report.all_full_gpu is False


def test_check_ollama_gpu_health_handles_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_url_error(*args: object, **kwargs: object) -> object:
        raise URLError("connection refused")

    monkeypatch.setattr("src.inference.gpu_health.urlopen", _raise_url_error)
    report = check_ollama_gpu_health(ollama_url="http://localhost:11434")
    assert report.status == "unreachable"
    assert report.target_loaded is False


def test_check_ollama_gpu_health_rejects_invalid_scheme() -> None:
    with pytest.raises(ValueError, match="Unsupported Ollama URL scheme"):
        check_ollama_gpu_health(ollama_url="file:///etc/passwd")

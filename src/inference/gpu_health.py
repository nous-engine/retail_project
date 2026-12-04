"""Host Ollama GPU residency and constrained-JSON health checks (/health/gpu)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from typing import Any, Literal
from urllib.error import URLError
from urllib.request import Request, urlopen

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3.5:4b"

WARM_PING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "brand": {"type": ["string", "null"]},
        "category": {"type": ["string", "null"]},
        "status": {"type": "string", "enum": ["ok"]},
    },
    "required": ["brand", "category", "status"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class ModelResidency:
    """Memory residency snapshot for one loaded Ollama model."""

    name: str
    size_bytes: int
    size_vram_bytes: int
    gpu_percent: float
    is_full_gpu: bool


@dataclass(frozen=True)
class GpuHealthReport:
    """Structured health report reusable by CLI checks and FastAPI /health/gpu."""

    status: Literal["ok", "degraded", "unreachable"]
    ollama_url: str
    expected_model: str
    loaded_models: list[ModelResidency]
    target_loaded: bool
    all_full_gpu: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return asdict(self)


def _validate_base_url(ollama_url: str) -> str:
    cleaned = ollama_url.rstrip("/")
    if not cleaned.startswith(("http://", "https://")):
        msg = f"Unsupported Ollama URL scheme: {ollama_url}"
        raise ValueError(msg)
    return cleaned


def parse_ps_payload(
    payload: dict[str, Any],
    ollama_url: str = DEFAULT_OLLAMA_URL,
    expected_model: str = DEFAULT_MODEL,
) -> GpuHealthReport:
    """Evaluate an Ollama /api/ps JSON payload for 100% GPU residency."""
    raw_models = payload.get("models", [])
    if not isinstance(raw_models, list):
        return GpuHealthReport(
            status="degraded",
            ollama_url=ollama_url,
            expected_model=expected_model,
            loaded_models=[],
            target_loaded=False,
            all_full_gpu=False,
            detail="Malformed /api/ps response: 'models' is not a list.",
        )

    loaded: list[ModelResidency] = []
    for item in raw_models:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", ""))
        size_bytes = int(item.get("size", 0) or 0)
        size_vram_bytes = int(item.get("size_vram", 0) or 0)
        gpu_pct = round((size_vram_bytes / size_bytes) * 100.0, 1) if size_bytes > 0 else 0.0
        is_full_gpu = size_bytes > 0 and size_vram_bytes >= size_bytes
        loaded.append(
            ModelResidency(
                name=name,
                size_bytes=size_bytes,
                size_vram_bytes=size_vram_bytes,
                gpu_percent=gpu_pct,
                is_full_gpu=is_full_gpu,
            )
        )

    target_loaded = any(
        m.name == expected_model or m.name.startswith(f"{expected_model}:") for m in loaded
    )
    all_full_gpu = bool(loaded) and all(m.is_full_gpu for m in loaded)

    if target_loaded and all_full_gpu:
        return GpuHealthReport(
            status="ok",
            ollama_url=ollama_url,
            expected_model=expected_model,
            loaded_models=loaded,
            target_loaded=True,
            all_full_gpu=True,
            detail=f"{expected_model} is 100% GPU-resident.",
        )

    if not target_loaded:
        detail = f"Expected model '{expected_model}' is not currently loaded."
    else:
        spilled = [f"{m.name} ({m.gpu_percent}% GPU)" for m in loaded if not m.is_full_gpu]
        detail = f"CPU/sysmem spillover detected: {', '.join(spilled)}."

    return GpuHealthReport(
        status="degraded",
        ollama_url=ollama_url,
        expected_model=expected_model,
        loaded_models=loaded,
        target_loaded=target_loaded,
        all_full_gpu=all_full_gpu,
        detail=detail,
    )


def warm_ping_ollama(
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Send a constrained-JSON ping (think=False, num_ctx=4096) to load model."""
    base_url = _validate_base_url(ollama_url)
    body = json.dumps(
        {
            "model": model,
            "stream": False,
            "think": False,
            "keep_alive": "60s",
            "options": {"temperature": 0, "num_ctx": 4096},
            "format": WARM_PING_SCHEMA,
            "messages": [
                {
                    "role": "user",
                    "content": ('Return brand="Parle-G", category="Biscuits", status="ok".'),
                }
            ],
        }
    ).encode("utf-8")
    req = Request(
        f"{base_url}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
        raw: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    content = raw.get("message", {}).get("content", "{}")
    parsed: dict[str, Any] = json.loads(content)
    return parsed


def check_ollama_gpu_health(
    ollama_url: str = DEFAULT_OLLAMA_URL,
    expected_model: str = DEFAULT_MODEL,
    timeout_s: float = 5.0,
) -> GpuHealthReport:
    """Query Ollama /api/ps and assert 100% GPU residency for expected_model."""
    base_url = _validate_base_url(ollama_url)
    req = Request(f"{base_url}/api/ps", method="GET")
    try:
        with urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            payload: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return GpuHealthReport(
            status="unreachable",
            ollama_url=base_url,
            expected_model=expected_model,
            loaded_models=[],
            target_loaded=False,
            all_full_gpu=False,
            detail=f"Failed to query {base_url}/api/ps: {exc}",
        )
    return parse_ps_payload(payload, ollama_url=base_url, expected_model=expected_model)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 only when 100% GPU residency holds."""
    parser = argparse.ArgumentParser(
        description="Verify host Ollama 100% GPU residency for Stage 3/5 models."
    )
    parser.add_argument("--url", default=DEFAULT_OLLAMA_URL, help="Ollama base URL.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Expected model tag.")
    parser.add_argument(
        "--warm",
        action="store_true",
        help="Send a constrained-JSON warm ping before inspecting /api/ps.",
    )
    parser.add_argument("--timeout", type=float, default=5.0, help="/api/ps timeout.")
    args = parser.parse_args(argv)

    if args.warm:
        try:
            warm_ping_ollama(ollama_url=args.url, model=args.model)
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            print(f"Warm ping failed: {exc}", file=sys.stderr)
            return 1

    report = check_ollama_gpu_health(
        ollama_url=args.url, expected_model=args.model, timeout_s=args.timeout
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

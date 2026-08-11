"""Explicit model compatibility policy for the transcription pipeline.

The project intentionally supports a small, tested set of model families.  Keep
the public names here so the CLI, Streamlit UI and runtime checks cannot drift.
"""

from __future__ import annotations

import re


SUPPORTED_LLM_FAMILIES = {
    "gemma4": "Gemma 4",
    "qwen3.6": "Qwen 3.6",
}

SUPPORTED_ASR_FAMILIES = {
    "whisper": "Whisper",
    "parakeet": "Parakeet",
}

# ASR backend names are implementation details.  Both MLX Whisper and
# faster-whisper are the same public, supported Whisper family.
ASR_BACKEND_FAMILIES = {
    "mlx": "whisper",
    "faster-whisper": "whisper",
    "parakeet": "parakeet",
}

_LLM_PATTERNS = {
    "gemma4": re.compile(r"(?:^|[/_.:-])gemma[-_.]?4(?:$|[/_.:-])", re.IGNORECASE),
    "qwen3.6": re.compile(r"(?:^|[/_.:-])qwen[-_.]?3[._-]?6(?:$|[/_.:-])", re.IGNORECASE),
}


def llm_family(model_id: str) -> str | None:
    """Return the supported family key for a concrete model identifier."""
    for family, pattern in _LLM_PATTERNS.items():
        if pattern.search(model_id.strip()):
            return family
    return None


def is_supported_llm(model_id: str) -> bool:
    return llm_family(model_id) is not None


def asr_family(backend: str) -> str | None:
    return ASR_BACKEND_FAMILIES.get(backend)


def require_supported_llm(model_id: str) -> str:
    family = llm_family(model_id)
    if family is None:
        names = ", ".join(SUPPORTED_LLM_FAMILIES.values())
        raise ValueError(f"LLM «{model_id or '—'}» не поддерживается; поддерживаются только: {names}")
    return family


def require_supported_asr(backend: str) -> str:
    family = asr_family(backend)
    if family is None:
        names = ", ".join(SUPPORTED_ASR_FAMILIES.values())
        raise ValueError(f"ASR «{backend or '—'}» не поддерживается; поддерживаются только: {names}")
    return family


def support_lines() -> list[str]:
    """Human-readable compatibility matrix used by CLI and UI."""
    return [
        "LLM: Gemma 4, Qwen 3.6",
        "ASR: Whisper, Parakeet",
        "Другие семейства моделей не поддерживаются.",
    ]

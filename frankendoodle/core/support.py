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

# Единственный ASR — Parakeet; выбора бэкенда нет, поэтому и проверять нечего.
SUPPORTED_ASR = "Parakeet"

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


def require_supported_llm(model_id: str) -> str:
    family = llm_family(model_id)
    if family is None:
        names = ", ".join(SUPPORTED_LLM_FAMILIES.values())
        raise ValueError(f"LLM «{model_id or '—'}» не поддерживается; поддерживаются только: {names}")
    return family


def support_lines() -> list[str]:
    """Human-readable compatibility matrix used by CLI and UI."""
    return [
        "LLM: " + ", ".join(SUPPORTED_LLM_FAMILIES.values()),
        f"ASR: {SUPPORTED_ASR}",
        "Другие семейства моделей не поддерживаются.",
    ]

"""The public compatibility matrix is explicit and enforced."""

import pytest

from lecture2pdf.support import (
    asr_family,
    llm_family,
    require_supported_asr,
    require_supported_llm,
)


@pytest.mark.parametrize(
    ("model_id", "family"),
    [
        ("google/gemma-4-31B-it", "gemma4"),
        ("gemma4:31b", "gemma4"),
        ("mlx-community/gemma-4-31b-it-4bit", "gemma4"),
        ("Qwen/Qwen3.6-35B-A3B", "qwen3.6"),
        ("qwen3.6:35b-a3b", "qwen3.6"),
    ],
)
def test_supported_llm_families(model_id, family):
    assert llm_family(model_id) == family
    assert require_supported_llm(model_id) == family


@pytest.mark.parametrize(
    "model_id",
    ["Qwen/Qwen3.7-35B-A3B", "google/gemma-3-27b-it", "a/b"],
)
def test_other_llm_families_are_not_supported(model_id):
    assert llm_family(model_id) is None
    with pytest.raises(ValueError, match="не поддерживается"):
        require_supported_llm(model_id)


@pytest.mark.parametrize(
    ("backend", "family"),
    [("parakeet", "parakeet"), ("mlx", "whisper"), ("faster-whisper", "whisper")],
)
def test_only_whisper_and_parakeet_asr_are_supported(backend, family):
    assert asr_family(backend) == family
    assert require_supported_asr(backend) == family


def test_unknown_asr_is_rejected():
    with pytest.raises(ValueError, match="не поддерживается"):
        require_supported_asr("wav2vec")

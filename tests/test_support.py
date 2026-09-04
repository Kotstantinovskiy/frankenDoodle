"""The public compatibility matrix is explicit and enforced."""

import pytest

from frankendoodle.core.support import llm_family, require_supported_llm, support_lines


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


def test_support_lines_name_both_families_and_parakeet():
    lines = support_lines()
    assert any("Gemma 4" in line and "Qwen 3.6" in line for line in lines)
    assert any("Parakeet" in line for line in lines)

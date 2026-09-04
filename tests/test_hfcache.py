"""Список моделей из кэша Hugging Face.

Сам CUDA-бэкенд здесь не проверяется: для него нужна видеокарта NVIDIA,
которой на машине разработки нет. Тестируется то, что от неё не зависит —
выбор модели и настройки.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from frankendoodle.ai import hfcache
from frankendoodle.core.config import Settings
from frankendoodle.ai.llm import HFClient, LLMError, VLLMClient, _HF_CACHE, make_client, supports_vision


@dataclass
class FakeFile:
    file_name: str


@dataclass
class FakeRevision:
    size_on_disk: int
    files: list


@dataclass
class FakeRepo:
    repo_id: str
    repo_type: str
    size_on_disk: int
    repo_path: Path
    revisions: list


@dataclass
class FakeCache:
    repos: list


def repo(name, size, files, repo_type="model"):
    return FakeRepo(
        repo_id=name,
        repo_type=repo_type,
        size_on_disk=size,
        repo_path=Path("/cache") / name,
        revisions=[FakeRevision(size, [FakeFile(f) for f in files])],
    )


LLM_FILES = ["config.json", "model.safetensors", "tokenizer.json"]
VLM_FILES = LLM_FILES + ["preprocessor_config.json"]


def patch_cache(monkeypatch, repos):
    monkeypatch.setattr(
        "huggingface_hub.scan_cache_dir", lambda *a, **k: FakeCache(repos), raising=False
    )


def test_lists_models_largest_first(monkeypatch):
    patch_cache(
        monkeypatch,
        [
            repo("small/model", 3_000_000_000, LLM_FILES),
            repo("google/gemma-4-31B-it", 70_000_000_000, VLM_FILES),
        ],
    )
    models = hfcache.list_cached_models()
    assert [m.repo_id for m in models] == ["google/gemma-4-31B-it", "small/model"]
    assert models[0].size_gb == pytest.approx(70.0)
    assert models[0].supported is True
    assert models[1].supported is False


def test_multimodal_weights_are_marked(monkeypatch):
    patch_cache(
        monkeypatch,
        [repo("vlm/model", 1, VLM_FILES), repo("text/model", 1, LLM_FILES)],
    )
    marks = {m.repo_id: m.multimodal for m in hfcache.list_cached_models()}
    assert marks == {"vlm/model": True, "text/model": False}


def test_datasets_and_partial_downloads_are_skipped(monkeypatch):
    patch_cache(
        monkeypatch,
        [
            repo("some/dataset", 1, LLM_FILES, repo_type="dataset"),
            repo("broken/download", 1, ["model.safetensors"]),  # без config.json
            repo("good/model", 1, LLM_FILES),
        ],
    )
    assert [m.repo_id for m in hfcache.list_cached_models()] == ["good/model"]


def test_asr_weights_are_not_offered_as_llm(monkeypatch):
    """Parakeet лежит в том же кэше, но в списке языковых моделей ему не место."""
    patch_cache(
        monkeypatch,
        [
            repo("nvidia/parakeet-tdt-0.6b-v3", 1, VLM_FILES),
            repo("q/llm", 1, LLM_FILES),
        ],
    )
    assert [m.repo_id for m in hfcache.list_cached_models()] == ["q/llm"]


def test_broken_cache_gives_empty_list(monkeypatch):
    def boom(*a, **k):
        raise OSError("кэш недоступен")

    monkeypatch.setattr("huggingface_hub.scan_cache_dir", boom, raising=False)
    assert hfcache.list_cached_models() == []


# --------------------------------------------------------------------------- #
def test_backend_selects_the_right_client():
    cfg = Settings(llm_backend="cuda", hf_model="google/gemma-4-31B-it")
    assert type(make_client(cfg)) is HFClient


def test_vllm_backend_selects_http_client():
    cfg = Settings(llm_backend="vllm", hf_model="google/gemma-4-31B-it")
    assert type(make_client(cfg)) is VLLMClient
    assert cfg.llm_model_id == "google/gemma-4-31B-it"


def test_vllm_images_use_openai_data_urls(monkeypatch):
    monkeypatch.setattr("frankendoodle.ai.llm.encode_image", lambda path, width: "jpeg-data")
    client = VLLMClient(
        Settings(llm_backend="vllm", hf_model="google/gemma-4-31B-it")
    )
    messages = [{"role": "user", "content": "опиши"}]
    blocks = client._messages(messages, [Path("/tmp/slide.png")])[0]["content"]
    assert blocks[0]["image_url"]["url"] == "data:image/jpeg;base64,jpeg-data"
    assert blocks[1] == {"type": "text", "text": "опиши"}


def test_other_llm_families_are_rejected():
    with pytest.raises(LLMError, match="поддерживаются только"):
        make_client(Settings(llm_backend="cuda", hf_model="some/other-model"))


def test_model_id_follows_the_backend():
    cfg = Settings(llm_backend="cuda", hf_model="Qwen/Qwen3.6-35B-A3B")
    assert cfg.llm_model_id == "Qwen/Qwen3.6-35B-A3B"


def test_quantisation_is_part_of_the_cache_key():
    """INT4, INT8 и bf16 не должны переиспользовать ответы друг друга."""
    int4 = Settings(llm_backend="cuda", hf_model="a/b", hf_load_4bit=True)
    int8 = Settings(
        llm_backend="cuda", hf_model="a/b", hf_load_4bit=False, hf_load_8bit=True
    )
    bf16 = Settings(llm_backend="cuda", hf_model="a/b", hf_load_4bit=False)
    assert {int4.hf_quantization, int8.hf_quantization, bf16.hf_quantization} == {
        "int4",
        "int8",
        "bf16",
    }
    assert len({int4.llm_key(), int8.llm_key(), bf16.llm_key()}) == 3


def test_generation_failure_surfaces_instead_of_hanging():
    """Раньше исключение оставалось в потоке, а чтение стримера ждало вечно.

    Стример без токенов и без `end()` блокируется на очереди без таймаута,
    поэтому нехватка VRAM подвешивала весь пайплайн без единой строки в логе.
    """
    import threading
    from types import SimpleNamespace

    class ExplodingModel:
        def generate(self, **kwargs):
            raise RuntimeError("CUDA out of memory")

    handler = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda *a, **k: ""))
    client = HFClient(Settings(llm_backend="cuda", hf_model="a/b"))
    outcome: dict = {}

    def call() -> None:
        try:
            client._generate(ExplodingModel(), handler, {}, 16, None)
        except BaseException as exc:  # noqa: BLE001 — ровно это и проверяем
            outcome["error"] = exc

    worker = threading.Thread(target=call, daemon=True)
    worker.start()
    worker.join(timeout=30)

    assert not worker.is_alive(), "чтение стримера повисло после ошибки генерации"
    assert isinstance(outcome.get("error"), LLMError)
    assert "CUDA out of memory" in str(outcome["error"])


def test_check_without_model_explains_how_to_download():
    with pytest.raises(LLMError, match="uv run hf download"):
        HFClient(Settings(llm_backend="cuda", hf_model="")).check()


def test_images_go_into_the_last_user_message():
    messages = [
        {"role": "system", "content": "правила"},
        {"role": "user", "content": "вопрос"},
    ]
    payload = HFClient._to_multimodal(messages, [Path("/tmp/a.png"), Path("/tmp/b.png")])
    assert payload[0] == {"role": "system", "content": "правила"}
    blocks = payload[1]["content"]
    assert [b["type"] for b in blocks] == ["image", "image", "text"]
    assert blocks[-1]["text"] == "вопрос"


def test_text_requests_reuse_an_already_loaded_vision_model():
    cfg = Settings(llm_backend="cuda", hf_model="a/b", hf_load_4bit=True)
    client = HFClient(cfg)
    vision_key = "vlm::a/b::int4"
    text_key = "lm::a/b::int4"
    loaded = (object(), object())
    _HF_CACHE[vision_key] = loaded
    _HF_CACHE.pop(text_key, None)
    try:
        assert client._load(vision=False) is loaded
        assert _HF_CACHE[text_key] is loaded
    finally:
        _HF_CACHE.pop(vision_key, None)
        _HF_CACHE.pop(text_key, None)


def test_vision_support_needs_transformers(monkeypatch):
    cfg = Settings(llm_backend="cuda")
    monkeypatch.setitem(__import__("sys").modules, "transformers", None)
    assert supports_vision(cfg) is False

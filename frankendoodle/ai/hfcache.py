"""Что уже скачано из Hugging Face.

Выбор модели для CUDA-бэкенда идёт списком из кэша, а не полем для ввода пути:
так видно, что реально лежит на диске и сколько занимает, и нельзя опечататься
в имени репозитория. Чтобы модель появилась в списке, её достаточно скачать —

    uv run hf download Qwen/Qwen3.6-35B-A3B

— и обновить страницу.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ..core.support import llm_family

log = logging.getLogger("frankenDoodle.hfcache")

# Веса ASR и прочего, что не является языковой моделью, в списке только мешают
IGNORED_MARKERS = (
    "parakeet",
    "wav2vec",
    "silero",
    "vad",
    "embedding",
    "clip-vit",
)


@dataclass
class CachedModel:
    repo_id: str
    size_bytes: int
    path: Path
    multimodal: bool
    family: str | None

    @property
    def size_gb(self) -> float:
        return self.size_bytes / 1e9

    @property
    def supported(self) -> bool:
        return self.family is not None


def _looks_multimodal(files: set[str]) -> bool:
    return any(name in files for name in ("preprocessor_config.json", "processor_config.json"))


def list_cached_models() -> list[CachedModel]:
    """Скачанные языковые модели, крупные сверху."""
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:  # pragma: no cover — без Hub-клиента список недоступен
        return []

    try:
        cache = scan_cache_dir()
    except Exception as exc:  # noqa: BLE001 — битый кэш не повод падать
        log.warning("не смог прочитать кэш Hugging Face: %s", exc)
        return []

    models: list[CachedModel] = []
    for repo in cache.repos:
        if repo.repo_type != "model":
            continue
        if any(marker in repo.repo_id.lower() for marker in IGNORED_MARKERS):
            continue
        revisions = sorted(repo.revisions, key=lambda r: -r.size_on_disk)
        if not revisions:
            continue
        files = {Path(f.file_name).name for f in revisions[0].files}
        if "config.json" not in files:
            continue  # не модель, а датасет или обрывок загрузки
        models.append(
            CachedModel(
                repo_id=repo.repo_id,
                size_bytes=repo.size_on_disk,
                path=repo.repo_path,
                multimodal=_looks_multimodal(files),
                family=llm_family(repo.repo_id),
            )
        )
    return sorted(models, key=lambda m: -m.size_bytes)


def cache_root() -> Path:
    """Папка кэша Hugging Face; без Hub-клиента — его стандартное расположение."""
    try:
        from huggingface_hub import constants
    except ImportError:  # pragma: no cover
        return Path.home() / ".cache" / "huggingface" / "hub"
    return Path(constants.HF_HUB_CACHE)

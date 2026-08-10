"""Дорисовка кадра — там, где взять правду из записи неоткуда.

Единственное место в пайплайне, где пиксели придумываются. Поэтому область
работы всегда ограничена: модель получает кадр целиком (иначе она не поймёт,
что дорисовывать) и правит его целиком, но в итоговую картинку попадает только
маска лектора. Всё остальное на доске остаётся побайтово прежним, а если маску
построить не удалось — дорисовки не происходит вовсе.

Модель — `Qwen/Qwen-Image-Edit-2509`, 20B, через diffusers. Она правит кадр по
инструкции: умеет продолжить оборванный штрих — и ровно поэтому может дописать
штрих, которого не было. Из-за этого дорисовка выключена по умолчанию.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

from .config import Settings

log = logging.getLogger("lecture2pdf.imageedit")

Box = tuple[int, int, int, int]

INSTRUCTION = (
    "Remove the person standing in front of the blackboard and reconstruct the "
    "board behind them: the same background colour and chalk texture. Continue "
    "only the strokes of handwriting that are visibly cut off at the edges of "
    "the person. Do not add, remove or rewrite any other text or formula."
)


class EditorError(RuntimeError):
    pass


class ImageEditor(Protocol):
    def edit(self, image: Path, out: Path) -> Path | None: ...

    def check(self) -> str: ...


class QwenImageEditor:
    """Qwen-Image-Edit через diffusers.

    20B: в bf16 просит около 40 ГБ, в 4 битах помещается заметно скромнее, и
    сборки под MLX для Apple Silicon существуют.
    """

    pipeline_name = "QwenImageEditPlusPipeline"

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.repo = cfg.qwen_image_model
        self._pipe = None

    def _load(self):
        if self._pipe is not None:
            return self._pipe
        try:
            import diffusers
            import torch
        except ImportError as exc:
            raise EditorError("Нужны diffusers и torch: uv sync --extra inpaint") from exc

        pipeline = getattr(diffusers, self.pipeline_name, None)
        if pipeline is None:
            raise EditorError(
                f"В установленном diffusers нет {self.pipeline_name} — "
                "обновите: uv add -U diffusers"
            )
        log.info("загружаю %s (это надолго)", self.repo)
        pipe = pipeline.from_pretrained(self.repo, torch_dtype=torch.bfloat16)
        device = _best_device() if self.cfg.inpaint_device == "auto" else self.cfg.inpaint_device

        # 20B в bf16 — это ~40 ГБ, целиком в память видеокарты они не лезут почти
        # нигде. Выгрузка держит на устройстве только тот блок, который сейчас
        # считает, а остальное — в обычной памяти: медленнее, но запускается.
        if self.cfg.inpaint_offload:
            try:
                pipe.enable_model_cpu_offload(device=device)
                log.info("дорисовка: поблочная выгрузка на %s", device)
            except (AttributeError, TypeError, ValueError) as exc:
                log.warning("выгрузка недоступна (%s), гружу модель целиком", exc)
                pipe.to(device)
        else:
            pipe.to(device)
        self._pipe = pipe
        return pipe

    def check(self) -> str:
        try:
            from huggingface_hub import scan_cache_dir
        except ImportError:
            return f"не проверить наличие {self.repo}"
        if self.repo in {r.repo_id for r in scan_cache_dir().repos}:
            return f"OK: {self.repo}"
        return f"Модели «{self.repo}» нет в кэше Hugging Face.\nuv run hf download {self.repo}"

    def edit(self, image: Path, out: Path) -> Path | None:
        from PIL import Image

        pipe = self._load()
        with Image.open(image) as source:
            painted = pipe(image=source.convert("RGB"), prompt=INSTRUCTION).images[0]
        out.parent.mkdir(parents=True, exist_ok=True)
        painted.convert("RGB").save(out)
        return out


def _best_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


EDITORS = {"qwen": QwenImageEditor}


def make_editor(cfg: Settings) -> ImageEditor | None:
    factory = EDITORS.get(cfg.inpaint_backend)
    return factory(cfg) if factory else None


# --------------------------------------------------------------------------- #
# Вклейка
# --------------------------------------------------------------------------- #
def blend_mask(base: Path, patch: Path, mask: Path, feather: int = 2) -> bool:
    """То же по маске лектора: написанное рядом с ним остаётся нетронутым."""
    from PIL import Image, ImageFilter

    try:
        with Image.open(base) as b, Image.open(patch) as p, Image.open(mask) as m:
            target = b.convert("RGB")
            source = p.convert("RGB")
            holes = m.convert("L")
            if source.size != target.size:
                source = source.resize(target.size, Image.LANCZOS)
            if holes.size != target.size:
                holes = holes.resize(target.size, Image.NEAREST)
            if feather > 0:
                holes = holes.filter(ImageFilter.GaussianBlur(feather))
            target.paste(source, (0, 0), holes)
            target.save(base)
    except (OSError, ValueError) as exc:
        log.warning("не смог вклеить дорисовку в %s: %s", base.name, exc)
        return False
    return True

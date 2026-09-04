"""Мелкие утилиты: хэши, кэш на диске, таймкоды, прогресс."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("frankenDoodle")


def ensure_lzma() -> None:
    """Provide ``lzma`` on minimal Linux Python builds without ``_lzma``.

    Both Parakeet's audio stack and Gemma 4's torchvision processor import
    modules that unconditionally import ``lzma``.  The binary-compatible
    The ordinary Python 3.11+ builds used by the application already include
    it. Minimal custom vLLM environments install the backport explicitly.
    """
    try:
        import lzma  # noqa: F401
    except ModuleNotFoundError:
        import backports.lzma as lzma

        sys.modules["lzma"] = lzma


# --------------------------------------------------------------------------- #
# Прогресс
# --------------------------------------------------------------------------- #
ProgressFn = Callable[[str, float, str], None]
"""(stage, fraction 0..1, message) -> None"""


@dataclass
class Progress:
    """Обёртка, чтобы пайплайн не знал, куда именно он рапортует."""

    fn: ProgressFn | None = None
    stage: str = ""

    def stage_start(self, stage: str, message: str = "") -> None:
        self.stage = stage
        self(0.0, message or stage)

    def __call__(self, fraction: float, message: str = "") -> None:
        frac = min(max(fraction, 0.0), 1.0)
        log.info("[%s %3d%%] %s", self.stage, int(frac * 100), message)
        if self.fn:
            try:
                self.fn(self.stage, frac, message)
            except Exception:  # UI не должен ронять пайплайн
                log.exception("progress callback failed")


# --------------------------------------------------------------------------- #
# Файлы и кэш
# --------------------------------------------------------------------------- #
def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def file_fingerprint(path: Path, chunk: int = 1 << 20) -> str:
    """Быстрый отпечаток большого файла: размер + начало + середина + конец.

    Имя файла в отпечаток не входит: переименование видео не должно ломать
    кэш, а другой файл с тем же именем — подхватывать чужой.
    """
    size = path.stat().st_size
    h = hashlib.sha1()
    h.update(str(size).encode())
    with path.open("rb") as f:
        for offset in (0, max(0, size // 2 - chunk // 2), max(0, size - chunk)):
            f.seek(offset)
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


def text_key(*parts: Any) -> str:
    payload = json.dumps(parts, ensure_ascii=False, default=str, sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text("utf-8"))
    except (json.JSONDecodeError, OSError):
        log.warning("битый кэш: %s", path)
        return None


def write_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), "utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# Время
# --------------------------------------------------------------------------- #
def fmt_ts(seconds: float, always_hours: bool = False) -> str:
    seconds = max(0.0, float(seconds))
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if h or always_hours:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def fmt_duration(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} ч {m} мин"
    if m:
        return f"{m} мин {s} с"
    return f"{s} с"


# --------------------------------------------------------------------------- #
# Внешние бинарники
# --------------------------------------------------------------------------- #
def which(name: str) -> str | None:
    return shutil.which(name)


def require_ffmpeg() -> None:
    missing = [b for b in ("ffmpeg", "ffprobe") if not which(b)]
    if missing:
        raise RuntimeError(
            f"Не найдены {', '.join(missing)}. Установите: brew install ffmpeg"
        )


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    log.debug("$ %s", " ".join(cmd))
    proc = subprocess.run(
        cmd, capture_output=True, text=True, errors="replace", **kwargs
    )
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-15:]
        raise RuntimeError(
            f"Команда провалилась ({proc.returncode}): {' '.join(cmd[:6])} ...\n"
            + "\n".join(tail)
        )
    return proc


def videotoolbox_available() -> bool:
    """Аппаратный декодер H.264/HEVC на Apple Silicon — на 3-часовом видео это разница в разы."""
    if os.environ.get("FRANKENDOODLE_NO_HWACCEL"):
        return False
    try:
        out = run(["ffmpeg", "-hide_banner", "-hwaccels"]).stdout
    except (RuntimeError, FileNotFoundError):
        return False
    return "videotoolbox" in out

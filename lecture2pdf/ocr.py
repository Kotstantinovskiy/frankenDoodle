"""OCR слайдов.

По умолчанию — нативный Apple Vision (pyobjc): он уже есть в macOS, работает
быстро, хорошо читает русский и английский и не тянет за собой ни tesseract,
ни весов моделей. Если Vision недоступен — пробуем tesseract, иначе молча
отдаём пустую строку (тогда модель работает по картинке слайда и по звуку).
"""

from __future__ import annotations

import functools
import logging
import subprocess
from pathlib import Path

log = logging.getLogger("lecture2pdf.ocr")


@functools.lru_cache(maxsize=1)
def _vision():
    try:
        import Quartz  # noqa: F401
        import Vision  # noqa: F401
    except ImportError:
        return None
    return (Quartz, Vision)


@functools.lru_cache(maxsize=1)
def backend_name() -> str:
    if _vision() is not None:
        return "apple-vision"
    from .utils import which

    if which("tesseract"):
        return "tesseract"
    return "none"


def ocr_image(path: Path, languages: tuple[str, ...] = ("ru-RU", "en-US")) -> str:
    backend = backend_name()
    try:
        if backend == "apple-vision":
            return _ocr_vision(path, languages)
        if backend == "tesseract":
            return _ocr_tesseract(path)
    except Exception as exc:  # OCR никогда не должен ронять пайплайн
        log.warning("OCR не удался для %s: %s", path.name, exc)
    return ""


def _ocr_vision(path: Path, languages: tuple[str, ...]) -> str:
    mods = _vision()
    assert mods is not None
    Quartz, Vision = mods
    from Foundation import NSURL

    url = NSURL.fileURLWithPath_(str(path))
    src = Quartz.CGImageSourceCreateWithURL(url, None)
    if src is None:
        return ""
    image = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
    if image is None:
        return ""

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setRecognitionLanguages_(list(languages))
    request.setUsesLanguageCorrection_(True)

    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(image, {})
    ok, err = handler.performRequests_error_([request], None)
    if not ok:
        log.debug("Vision вернул ошибку: %s", err)
        return ""

    observations = request.results() or []
    lines: list[tuple[float, float, str]] = []
    for obs in observations:
        candidates = obs.topCandidates_(1)
        if not candidates:
            continue
        text = candidates[0].string()
        if not text:
            continue
        box = obs.boundingBox()
        # у Vision начало координат внизу слева — переворачиваем, чтобы
        # получить нормальный порядок чтения сверху вниз
        lines.append((1.0 - box.origin.y, box.origin.x, str(text)))

    lines.sort(key=lambda t: (round(t[0], 2), t[1]))
    return "\n".join(t[2] for t in lines).strip()


def _ocr_tesseract(path: Path) -> str:
    proc = subprocess.run(
        ["tesseract", str(path), "stdout", "-l", "rus+eng", "--psm", "3"],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()

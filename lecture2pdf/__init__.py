"""lecture2pdf — локальная суммаризация видеолекций в PDF.

Whisper (MLX) для речи, Qwen3.6-35B-A3B для конспекта, слайды берутся прямо
с экрана и дедуплицируются. Всё считается на машине, наружу ничего не уходит.
"""

from .config import Settings  # noqa: F401
from .models import LectureDoc, Section, Slide, Transcript  # noqa: F401

__version__ = "0.1.0"
__all__ = ["Settings", "LectureDoc", "Section", "Slide", "Transcript"]

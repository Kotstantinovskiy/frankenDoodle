"""frankenDoodle — локальная суммаризация видеолекций в PDF.

Parakeet для речи, Gemma 4 или Qwen 3.6 для конспекта; слайды берутся прямо
с экрана и дедуплицируются. Всё считается на машине, наружу ничего не уходит.
"""

from .core import LectureDoc, Section, Settings, Slide, Transcript

__version__ = "0.1.0"
__all__ = ["Settings", "LectureDoc", "Section", "Slide", "Transcript"]

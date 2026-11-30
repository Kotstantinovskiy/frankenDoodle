"""frankenDoodle — lecture video to Markdown, LaTeX, and PDF via local Parakeet ASR and an agent skill."""

from .core import LectureDoc, Section, Settings, Slide, Transcript

__version__ = "0.1.0"
__all__ = ["Settings", "LectureDoc", "Section", "Slide", "Transcript"]

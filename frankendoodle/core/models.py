"""Структуры данных, которые ходят между этапами пайплайна.

Всё сериализуется в JSON — этапы кэшируются на диск, чтобы трёхчасовую лекцию
не пересчитывать с нуля после падения или правки настроек.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class MediaInfo:
    path: str
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    has_video: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Segment:
    """Кусок расшифровки с таймкодами."""

    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Segment":
        return cls(start=float(d["start"]), end=float(d["end"]), text=d["text"])


@dataclass
class Transcript:
    segments: list[Segment]
    language: str | None = None

    def to_dict(self) -> dict:
        return {"language": self.language, "segments": [s.to_dict() for s in self.segments]}

    @classmethod
    def from_dict(cls, d: dict) -> "Transcript":
        return cls(
            segments=[Segment.from_dict(s) for s in d["segments"]],
            language=d.get("language"),
        )


@dataclass
class Slide:
    """Уникальный слайд: картинка + все интервалы, когда он был на экране."""

    index: int
    image: str  # путь к png
    occurrences: list[tuple[float, float]] = field(default_factory=list)
    captured_at: float | None = None
    phash: str = ""  # hex
    # capture mode of the pane the frame came from: "slides", "board" or "screencast"
    pane: str = ""
    # the frame is material for the note writer, not a picture for the PDF:
    # board snapshots and slides the dedup reviewer marked as poorly captured
    is_reference_only: bool = False

    @property
    def start(self) -> float:
        return min(o[0] for o in self.occurrences) if self.occurrences else 0.0

    @property
    def end(self) -> float:
        return max(o[1] for o in self.occurrences) if self.occurrences else 0.0

    @property
    def screen_time(self) -> float:
        return sum(e - s for s, e in self.occurrences)

    @property
    def frame_time(self) -> float:
        """Момент именно сохранённого кадра; для старого кэша — середина показа."""
        if self.captured_at is not None:
            return self.captured_at
        return self.start + 0.5 * max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["occurrences"] = [list(o) for o in self.occurrences]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Slide":
        return cls(
            index=d["index"],
            image=d["image"],
            occurrences=[tuple(o) for o in d.get("occurrences", [])],
            captured_at=d.get("captured_at"),
            phash=d.get("phash", ""),
            pane=str(d.get("pane") or ""),
            is_reference_only=bool(d.get("is_reference_only", False)),
        )


@dataclass
class Section:
    """Единица работы LLM: кусок расшифровки + относящиеся к нему слайды."""

    index: int
    start: float
    end: float
    slide_indices: list[int]
    transcript_text: str
    # заполняется после прохода LLM
    title: str = ""
    body_md: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Section":
        known = {
            "index",
            "start",
            "end",
            "slide_indices",
            "transcript_text",
            "title",
            "body_md",
        }
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class LectureDoc:
    """Итоговый документ до рендеринга."""

    title: str
    source_name: str
    duration: float
    abstract: str = ""
    outline: list[str] = field(default_factory=list)
    sections: list[Section] = field(default_factory=list)
    glossary: list[tuple[str, str]] = field(default_factory=list)
    # Legacy field retained so previously generated document.json files still load.
    # Renderers intentionally do not create a separate formula index anymore.
    key_formulas: list[str] = field(default_factory=list)
    slides: list[Slide] = field(default_factory=list)
    # folder with the SVG figures the note writers drew, referenced by `[[FIGURE:name|...]]`
    figures_dir: str = ""

    def slide_by_index(self, i: int) -> Slide | None:
        for s in self.slides:
            if s.index == i:
                return s
        return None

    def figure_path(self, name: str) -> Path | None:
        """Path of the SVG behind `[[FIGURE:name|...]]`, or None when there is no such file."""
        if not self.figures_dir:
            return None
        path = Path(self.figures_dir) / f"{name}.svg"
        return path if path.is_file() else None

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "source_name": self.source_name,
            "duration": self.duration,
            "abstract": self.abstract,
            "outline": self.outline,
            "sections": [s.to_dict() for s in self.sections],
            "glossary": [list(g) for g in self.glossary],
            "key_formulas": self.key_formulas,
            "slides": [s.to_dict() for s in self.slides],
            "figures_dir": self.figures_dir,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LectureDoc":
        return cls(
            title=d["title"],
            source_name=d["source_name"],
            duration=d["duration"],
            abstract=d.get("abstract", ""),
            outline=d.get("outline", []),
            sections=[Section.from_dict(s) for s in d.get("sections", [])],
            glossary=[tuple(g) for g in d.get("glossary", [])],
            key_formulas=d.get("key_formulas", []),
            slides=[Slide.from_dict(s) for s in d.get("slides", [])],
            figures_dir=d.get("figures_dir", ""),
        )

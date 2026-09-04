"""Уже обработанные видео: что лежит в рабочей папке и как это открыть заново.

Результат каждого прогона целиком остаётся на диске, но после перезапуска
Streamlit о нём забывает — состояние сессии живёт только до перезагрузки
страницы. Здесь рабочая папка перечитывается с диска, поэтому к готовому
конспекту можно вернуться в любой момент, ничего не пересчитывая.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from .config import Settings
from .models import LectureDoc, MediaInfo, Transcript
from .utils import file_fingerprint, read_json

log = logging.getLogger("frankenDoodle.library")

SUFFIXES = {"pdf": ".pdf", "md": ".md", "tex": ".tex"}


@dataclass
class RunRecord:
    """Один прогон — ровно то, что нужно показать строкой в списке."""

    work_dir: Path
    title: str
    source_name: str
    duration: float
    sections: int
    slides: int
    finished_at: float
    size_bytes: int
    engine: str = ""
    pdf: Path | None = None
    md: Path | None = None
    tex: Path | None = None
    transcript: Path | None = None

    @property
    def has_output(self) -> bool:
        return self.pdf is not None


def _directory_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _find_outputs(work_dir: Path) -> dict[str, Path]:
    out_dir = work_dir / "out"
    found: dict[str, Path] = {}
    if not out_dir.is_dir():
        return found
    for name, suffix in SUFFIXES.items():
        files = sorted(out_dir.rglob(f"*{suffix}"), key=lambda p: -p.stat().st_mtime)
        if files:
            found[name] = files[0]
    transcripts = sorted(out_dir.glob("*_transcript.txt"))
    if transcripts:
        found["transcript"] = transcripts[0]
    return found


def read_run(work_dir: Path) -> RunRecord | None:
    """Собирает описание прогона по тому, что лежит на диске."""
    document = work_dir / "document.json"
    data = read_json(document)
    if not data:
        return None

    meta = read_json(work_dir / "run.json") or {}
    outputs = _find_outputs(work_dir)
    try:
        return RunRecord(
            work_dir=work_dir,
            title=data.get("title") or work_dir.name,
            source_name=data.get("source_name") or work_dir.name,
            duration=float(data.get("duration") or 0.0),
            sections=len(data.get("sections", [])),
            slides=len(data.get("slides", [])),
            finished_at=document.stat().st_mtime,
            size_bytes=_directory_size(work_dir),
            engine=meta.get("engine", ""),
            pdf=outputs.get("pdf"),
            md=outputs.get("md"),
            tex=outputs.get("tex"),
            transcript=outputs.get("transcript"),
        )
    except (OSError, ValueError, TypeError):
        log.warning("не смог прочитать прогон в %s", work_dir, exc_info=True)
        return None


def list_runs(work_root: Path | str) -> list[RunRecord]:
    """Все прогоны, свежие сверху."""
    root = Path(work_root)
    if not root.is_dir():
        return []
    runs = []
    for path in root.iterdir():
        if not path.is_dir() or path.name == "uploads":
            continue
        record = read_run(path)
        if record:
            runs.append(record)
    return sorted(runs, key=lambda r: -r.finished_at)


def uploaded_source(record: RunRecord, work_root: Path | str) -> Path | None:
    """Копия исходного видео в `uploads/`, если прогон делался через загрузку.

    Имени файла мало: в `uploads/` могло остаться постороннее видео с тем же
    названием. Имя рабочей папки кончается отпечатком содержимого — по нему и
    проверяем, что это ровно тот файл.
    """
    candidate = Path(work_root) / "uploads" / record.source_name
    if not candidate.is_file():
        return None
    try:
        if file_fingerprint(candidate) != record.work_dir.name.rsplit("_", 1)[-1]:
            return None
    except OSError:
        return None
    return candidate


def delete_run(record: RunRecord, work_root: Path | str, *, with_source: bool = True) -> int:
    """Стирает прогон целиком и возвращает, сколько байт освободилось.

    Кеш этапов держит всё: звук, кадры, расшифровку, конспекты разделов. Пока
    папка на месте, повторный запуск подхватит старые ответы модели — поэтому
    «прогнать заново» и «удалить папку» это одно и то же действие.
    """
    root = Path(work_root).resolve()
    work = record.work_dir.resolve()
    # rmtree по неверному пути стирает чужие данные молча, так что проверяем
    # и происхождение папки, и то, что внутри действительно прогон
    if work == root or root not in work.parents:
        raise ValueError(f"{work} лежит вне рабочей папки {root}")
    if not (work / "document.json").is_file():
        raise ValueError(f"{work} не похожа на папку прогона")

    freed = _directory_size(work)
    source = uploaded_source(record, work_root) if with_source else None
    if source is not None:
        freed += source.stat().st_size
        source.unlink()
    shutil.rmtree(work)
    log.info("удалил прогон %s, освободилось %.0f МБ", work.name, freed / 1e6)
    return freed


def load_result(record: RunRecord, cfg: Settings):
    """Восстанавливает результат прогона, чтобы показать его тем же экраном."""
    from ..pipeline import PipelineResult

    doc = LectureDoc.from_dict(read_json(record.work_dir / "document.json"))

    transcript = Transcript(segments=[])
    candidates = sorted(record.work_dir.glob("transcript_*.json"))
    for path in candidates:
        data = read_json(path)
        if data:
            transcript = Transcript.from_dict(data)
            break

    # разрешения и частоты кадров в сохранённом виде нет, да она и не нужна:
    # экран результата опирается только на документ и на файлы
    info = MediaInfo(
        path=record.source_name,
        duration=record.duration,
        width=0,
        height=0,
        fps=0.0,
        has_audio=True,
        has_video=bool(doc.slides),
    )

    return PipelineResult(
        doc=doc,
        transcript=transcript,
        info=info,
        work_dir=record.work_dir,
        pdf_path=record.pdf,
        md_path=record.md,
        tex_path=record.tex,
        transcript_path=record.transcript,
        engine=record.engine,
        warnings=[],
    )

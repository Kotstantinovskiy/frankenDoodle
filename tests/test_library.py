from __future__ import annotations

import json
from pathlib import Path

import pytest

from frankendoodle.core import library
from frankendoodle.core.config import Settings
from frankendoodle.core.models import LectureDoc, Section


def make_run(
    root: Path, name: str, title: str, *, outputs: bool = True, source: str | None = None
) -> Path:
    work = root / name
    (work / "out").mkdir(parents=True, exist_ok=True)
    doc = LectureDoc(
        title=title,
        source_name=source or f"{name}.mp4",
        duration=3600.0,
        sections=[Section(1, 0, 3600, [], "", title="Раздел", body_md="текст")],
    )
    (work / "document.json").write_text(
        json.dumps(doc.to_dict(), ensure_ascii=False), "utf-8"
    )
    (work / "transcript_abc.json").write_text(
        json.dumps({"language": "ru", "segments": [{"start": 0, "end": 5, "text": "речь"}]}),
        "utf-8",
    )
    if outputs:
        (work / "out" / f"{title}.pdf").write_bytes(b"%PDF-1.4 fake")
        (work / "out" / f"{title}.md").write_text("# " + title, "utf-8")
        (work / "out" / f"{title}_transcript.txt").write_text("речь", "utf-8")
        (work / "out" / "latex").mkdir(exist_ok=True)
        (work / "out" / "latex" / "document.tex").write_text("\\documentclass{article}", "utf-8")
    return work


def test_lists_runs_newest_first(tmp_path: Path):
    import os
    import time

    first = make_run(tmp_path, "old", "Старая лекция")
    time.sleep(0.01)
    second = make_run(tmp_path, "new", "Свежая лекция")
    os.utime(first / "document.json", (1_600_000_000, 1_600_000_000))

    runs = library.list_runs(tmp_path)
    assert [r.title for r in runs] == ["Свежая лекция", "Старая лекция"]
    assert runs[0].work_dir == second


def test_uploads_folder_is_not_a_run(tmp_path: Path):
    make_run(tmp_path, "lecture", "Лекция")
    (tmp_path / "uploads").mkdir()
    (tmp_path / "uploads" / "video.mp4").write_bytes(b"x")
    assert [r.title for r in library.list_runs(tmp_path)] == ["Лекция"]


def test_directory_without_document_is_skipped(tmp_path: Path):
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "audio.wav").write_bytes(b"x")
    assert library.list_runs(tmp_path) == []


def test_run_without_outputs_is_listed_but_marked(tmp_path: Path):
    """Прогон мог упасть на рендере — показать его всё равно надо."""
    make_run(tmp_path, "half", "Недособранная", outputs=False)
    record = library.list_runs(tmp_path)[0]
    assert not record.has_output
    assert record.pdf is None


def test_record_carries_what_the_list_shows(tmp_path: Path):
    make_run(tmp_path, "lecture", "Лекция про ряды")
    record = library.list_runs(tmp_path)[0]
    assert record.title == "Лекция про ряды"
    assert record.source_name == "lecture.mp4"
    assert record.duration == 3600.0
    assert record.sections == 1
    assert record.size_bytes > 0
    assert record.pdf and record.pdf.suffix == ".pdf"
    assert record.tex and record.tex.name == "document.tex"


def test_load_result_restores_document_and_transcript(tmp_path: Path):
    make_run(tmp_path, "lecture", "Лекция")
    record = library.list_runs(tmp_path)[0]
    result = library.load_result(record, Settings(work_root=tmp_path))

    assert result.doc.title == "Лекция"
    assert len(result.doc.sections) == 1
    assert [s.text for s in result.transcript.segments] == ["речь"]
    assert result.pdf_path == record.pdf
    assert result.work_dir == record.work_dir


def test_load_result_survives_missing_transcript(tmp_path: Path):
    work = make_run(tmp_path, "lecture", "Лекция")
    (work / "transcript_abc.json").unlink()
    result = library.load_result(library.list_runs(tmp_path)[0], Settings())
    assert result.transcript.segments == []


def test_missing_root_gives_empty_list(tmp_path: Path):
    assert library.list_runs(tmp_path / "нет-такой-папки") == []


def test_delete_run_removes_the_whole_cache(tmp_path: Path):
    work = make_run(tmp_path, "lecture", "Лекция")
    other = make_run(tmp_path, "keep", "Другая")
    record = next(r for r in library.list_runs(tmp_path) if r.work_dir == work)

    freed = library.delete_run(record, tmp_path)
    assert freed > 0
    assert not work.exists()
    assert other.exists()
    assert [r.title for r in library.list_runs(tmp_path)] == ["Другая"]


def test_delete_run_refuses_paths_outside_the_work_root(tmp_path: Path):
    """Иначе опечатка в настройках стирает случайную папку пользователя."""
    import dataclasses

    make_run(tmp_path, "lecture", "Лекция")
    record = library.list_runs(tmp_path)[0]
    stranger = tmp_path.parent / "чужая-папка"
    stranger.mkdir(exist_ok=True)

    with pytest.raises(ValueError):
        library.delete_run(dataclasses.replace(record, work_dir=stranger), tmp_path)
    with pytest.raises(ValueError):
        library.delete_run(dataclasses.replace(record, work_dir=tmp_path), tmp_path)
    assert stranger.exists() and tmp_path.exists()


def test_delete_run_takes_the_uploaded_copy_with_it(tmp_path: Path):
    """Загруженное видео — наша же копия, без неё «удалить» не освобождает диск."""
    from frankendoodle.core.utils import file_fingerprint

    upload = tmp_path / "uploads" / "lecture.mp4"
    upload.parent.mkdir(parents=True)
    upload.write_bytes(b"video payload" * 100)
    make_run(tmp_path, f"lecture_{file_fingerprint(upload)}", "Лекция", source="lecture.mp4")

    record = library.list_runs(tmp_path)[0]
    assert library.uploaded_source(record, tmp_path) == upload
    library.delete_run(record, tmp_path)
    assert not upload.exists()


def test_foreign_file_with_the_same_name_is_not_touched(tmp_path: Path):
    upload = tmp_path / "uploads" / "lecture.mp4"
    upload.parent.mkdir(parents=True)
    upload.write_bytes("постороннее видео".encode())
    make_run(tmp_path, "lecture_deadbeef", "Лекция", source="lecture.mp4")

    record = library.list_runs(tmp_path)[0]
    assert library.uploaded_source(record, tmp_path) is None
    library.delete_run(record, tmp_path)
    assert upload.exists()


def test_fingerprint_survives_a_rename(tmp_path: Path):
    from frankendoodle.core.utils import file_fingerprint

    a = tmp_path / "lecture.mp4"
    a.write_bytes(b"video payload" * 100)
    before = file_fingerprint(a)
    b = a.rename(tmp_path / "renamed.mp4")
    assert file_fingerprint(b) == before
    c = tmp_path / "lecture.mp4"
    c.write_bytes(b"other payload" * 100)
    assert file_fingerprint(c) != before


def test_work_dir_is_reused_after_a_rename(tmp_path: Path):
    from frankendoodle.core.config import Settings
    from frankendoodle.pipeline import work_dir_for

    cfg = Settings(work_root=str(tmp_path / "cache"))
    video = tmp_path / "lecture.mp4"
    video.write_bytes(b"video payload" * 100)
    first = work_dir_for(video, cfg)
    assert not first.exists()  # путь — не побочный эффект
    first.mkdir(parents=True)
    renamed = video.rename(tmp_path / "renamed.mp4")
    assert work_dir_for(renamed, cfg) == first

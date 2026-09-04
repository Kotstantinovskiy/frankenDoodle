"""Тесты работы с ffmpeg: важно не то, что мы зовём, а как читаем его вывод."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

import pytest

from frankendoodle.video import media


class FakeProc:
    """Процесс, который сыпет в stderr и завершается с ошибкой."""

    def __init__(self, stderr, returncode: int = 1) -> None:
        self.stdout = io.StringIO("out_time_us=1000000\nprogress=continue\n")
        self.returncode = returncode
        self._stderr = stderr

    def wait(self) -> int:
        self._stderr.write(b"Error while decoding stream: Invalid data\n" * 400)
        self._stderr.flush()
        return self.returncode


def test_audio_extraction_keeps_stderr_off_the_pipe(tmp_path: Path, monkeypatch) -> None:
    """stderr в пайпе читается только после stdout — на этом ffmpeg и вставал.

    Прочитать его раньше мы не можем, а пока не прочитали, ffmpeg блокируется
    на записи в переполненный буфер, и оба процесса ждут друг друга.
    """
    seen: dict = {}

    def fake_popen(cmd, stdout=None, stderr=None, text=False):
        seen["stderr"] = stderr
        # файл закроют раньше, чем мы вернёмся из extract_audio
        seen["is_pipe"] = stderr is subprocess.PIPE
        seen["fileno"] = stderr.fileno()
        return FakeProc(stderr)

    monkeypatch.setattr(media, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    with pytest.raises(RuntimeError, match="Invalid data"):
        media.extract_audio(Path("lecture.mp4"), tmp_path / "audio.wav")

    # файл, а не пайп: ffmpeg пишет сколько хочет и не блокируется
    assert not seen["is_pipe"]
    assert seen["fileno"] > 0


def test_audio_extraction_reports_progress_and_succeeds(tmp_path: Path, monkeypatch) -> None:
    reported: list[tuple[float, str]] = []

    def fake_popen(cmd, stdout=None, stderr=None, text=False):
        # настоящий ffmpeg пишет во временный файл, который потом переименуют
        Path(cmd[-1]).write_bytes(b"RIFF")
        return FakeProc(stderr, returncode=0)

    monkeypatch.setattr(media, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    out = media.extract_audio(
        Path("lecture.mp4"),
        tmp_path / "audio.wav",
        duration=10.0,
        progress=lambda fraction, message="": reported.append((fraction, message)),
    )
    assert out == tmp_path / "audio.wav"
    assert (0.1, "извлечение звука 10%") in reported

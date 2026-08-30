"""Проверки интерфейса на живом Streamlit через AppTest.

Пайплайн, рабочая папка и список прогонов подменяются через `monkeypatch`:
скрипт AppTest выполняется в этом же процессе, поэтому патч, сделанный руками
внутри скрипта, остался бы и в соседних тестах — и ронял бы их.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")

from streamlit.runtime.scriptrunner_utils.exceptions import StopException  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from frankendoodle import pipeline  # noqa: E402
from frankendoodle.core import library  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
exec(open({str(ROOT / "app.py")!r}).read())
"""


def stopping(video, cfg, progress_fn=None, on_section=None, on_token=None, client=None):
    """Обрывается ровно так же, как это делает Streamlit по «Остановить»."""
    if progress_fn:
        progress_fn("asr", 0.4, "расшифровано 7/18 кусков")
    raise StopException()


def failing(video, cfg, progress_fn=None, on_section=None, on_token=None, client=None):
    if progress_fn:
        progress_fn("asr", 0.4, "расшифровано 7/18 кусков")
    raise RuntimeError("в файле нет звуковой дорожки")


@pytest.fixture
def app(tmp_path: Path, monkeypatch, request) -> AppTest:
    """Приложение с указанным файлом и подменённым пайплайном."""
    fake = getattr(request, "param", stopping)
    work = tmp_path / "work"
    work.mkdir()
    video = tmp_path / "lecture.mp4"
    video.write_bytes(b"\x00" * 4096)

    monkeypatch.setattr(pipeline, "run_pipeline", fake)
    monkeypatch.setattr(pipeline, "work_dir_for", lambda v, cfg: work)
    monkeypatch.setattr(library, "list_runs", lambda root: [])

    at = AppTest.from_string(SCRIPT).run(timeout=120)
    assert not at.exception, at.exception
    field = next(t for t in at.text_input if t.label == "Файл на диске")
    field.set_value(str(video)).run(timeout=120)
    assert not at.exception, at.exception
    return at


def press_start(at: AppTest) -> AppTest:
    return next(b for b in at.button if b.label == "Собрать конспект").click().run(timeout=120)


def test_stop_button_is_shown_while_the_pipeline_runs(app: AppTest):
    press_start(app)
    assert any(b.label == "⏹ Остановить" for b in app.button)


def test_interruption_is_not_reported_as_an_error(app: AppTest):
    """Прерывание прилетает исключением Streamlit. Если проглотить его общим
    `except`, прогон не остановится, а пользователь увидит ложную ошибку."""
    press_start(app)
    assert not app.exception
    assert not app.error


@pytest.mark.parametrize("app", [failing], indirect=True)
def test_real_failures_are_still_reported(app: AppTest):
    """Наружу пропускаем только управляющие исключения, не все подряд."""
    press_start(app)
    assert any("звуковой дорожки" in e.value for e in app.error)
    # трассировка показывается отдельным блоком «Подробности ошибки»
    assert any("звуковой дорожки" in e.message for e in app.exception)


def test_banner_explains_that_progress_survived(app: AppTest):
    app.session_state["stopped"] = True
    app.run(timeout=120)

    assert any("Остановлено" in w.value for w in app.warning)
    assert any(b.label == "Собрать конспект" for b in app.button)


@pytest.mark.parametrize("app", [failing], indirect=True)
def test_new_run_clears_the_stopped_state(app: AppTest):
    app.session_state["stopped"] = True
    press_start(app)
    assert "stopped" not in app.session_state

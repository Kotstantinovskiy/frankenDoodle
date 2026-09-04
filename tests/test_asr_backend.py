"""Настройки единственного поддерживаемого ASR — Parakeet."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from frankendoodle.ai import transcribe
from frankendoodle.core import languages
from frankendoodle.core.config import DEFAULT_PARAKEET, Settings


def test_parakeet_is_the_default():
    assert Settings().asr_model_id == DEFAULT_PARAKEET


def test_parakeet_covers_the_languages_it_claims():
    assert "ru" in languages.PARAKEET_CODES
    assert len(languages.PARAKEET_CODES) == 25
    # каждый из них должен предлагаться в интерфейсе, иначе выбрать его нельзя
    offered = {lang.code for lang in languages.PARAKEET_LANGUAGES}
    assert offered == languages.PARAKEET_CODES


# --------------------------------------------------------------------------- #
@dataclass
class FakeSentence:
    start: float
    end: float
    text: str


@dataclass
class FakeResult:
    sentences: list


class FakeParakeet:
    def __init__(self, sentences):
        self.sentences = sentences
        self.calls = 0

    def transcribe(self, path):
        self.calls += 1
        return FakeResult(self.sentences)


def test_sentences_become_segments(monkeypatch):
    fake = FakeParakeet(
        [
            FakeSentence(0.24, 1.52, " У них просто свои проблемы."),
            FakeSentence(1.6, 3.0, "  "),  # пустое предложение выкидываем
            FakeSentence(3.1, 5.0, "И вторая проблема."),
        ]
    )
    monkeypatch.setattr(transcribe, "_parakeet_model", lambda name: fake)
    monkeypatch.setitem(__import__("sys").modules, "parakeet_mlx", object())

    segments, language = transcribe._transcribe_parakeet(
        __import__("pathlib").Path("/tmp/a.wav"), Settings(language="ru")
    )

    assert [s.text for s in segments] == ["У них просто свои проблемы.", "И вторая проблема."]
    assert segments[0].start == pytest.approx(0.24)
    assert language == "ru"
    assert fake.calls == 1


# --------------------------------------------------------------------------- #
# Запуск на видеокартах
# --------------------------------------------------------------------------- #
def test_mlx_repo_is_swapped_for_the_torch_path():
    """mlx-порт transformers не откроет — нужны исходные веса NVIDIA."""
    from frankendoodle.ai.transcribe import parakeet_repo

    assert parakeet_repo("mlx-community/parakeet-tdt-0.6b-v3") == "nvidia/parakeet-tdt-0.6b-v3"
    assert parakeet_repo("nvidia/parakeet-tdt-0.6b-v3") == "nvidia/parakeet-tdt-0.6b-v3"


def test_device_and_language_do_not_invalidate_asr_cache():
    """Видеокарта решает, где считать, а язык Parakeet как подсказку не получает."""
    assert Settings(asr_device="cpu").asr_key() == Settings(asr_device="cuda:0").asr_key()
    assert Settings(language="ru").asr_key() == Settings(language="en").asr_key()
    assert Settings(parakeet_model="a").asr_key() != Settings(parakeet_model="b").asr_key()


def test_batch_size_does_not_invalidate_identical_asr_cache():
    """Batching changes scheduling, not audio boundaries, weights or decoding."""
    assert Settings(asr_batch_size=1).asr_key() == Settings(asr_batch_size=4).asr_key()


def test_timestamps_are_grouped_into_sentences():
    from frankendoodle.ai.transcribe import _segments_from_timestamps

    tokens = [
        {"text": "Привет", "start": 0.0, "end": 0.5},
        {"text": " мир.", "start": 0.5, "end": 1.0},
        {"text": " Второе", "start": 1.2, "end": 1.6},
        {"text": " предложение.", "start": 1.6, "end": 2.4},
    ]
    segments = _segments_from_timestamps(tokens, "")
    assert [s.text for s in segments] == ["Привет мир.", "Второе предложение."]
    assert segments[0].start == 0.0 and segments[0].end == 1.0
    # пауза 1.0–1.2 не приписывается второму предложению
    assert segments[1].start == 1.2 and segments[1].end == 2.4


def test_sentence_start_is_its_first_token_not_previous_end():
    from frankendoodle.ai.transcribe import _segments_from_timestamps

    tokens = [("Раз.", 0.0, 0.5), (" Два.", 30.0, 30.4)]
    segments = _segments_from_timestamps(tokens, "", offset=10.0)
    assert segments[1].start == 40.0 and segments[1].end == 40.4


def test_tuple_timestamps_are_also_understood():
    from frankendoodle.ai.transcribe import _segments_from_timestamps

    segments = _segments_from_timestamps([("Раз.", 0.0, 0.4), ("Два.", 0.4, 0.9)], "")
    assert len(segments) == 2


def test_unparsable_timestamps_give_nothing_rather_than_garbage():
    from frankendoodle.ai.transcribe import _segments_from_timestamps

    assert _segments_from_timestamps([{"text": "х"}, None, 42], "") == []


def test_batches_are_capped_by_seconds_as_well_as_count():
    from frankendoodle.ai.transcribe import plan_batches

    ten_minutes = [(i * 620.0, (i + 1) * 620.0) for i in range(8)]
    batches = plan_batches(ten_minutes, batch_size=4, max_seconds=1500.0)
    assert all(len(b) <= 2 for b in batches) and sum(len(b) for b in batches) == 8
    short = [(i * 60.0, (i + 1) * 60.0) for i in range(5)]
    assert plan_batches(short, batch_size=4, max_seconds=1500.0) == [[0, 1, 2, 3], [4]]
    assert plan_batches(short, batch_size=1) == [[0], [1], [2], [3], [4]]

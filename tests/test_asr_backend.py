"""Выбор ASR-бэкенда и откат для языков, которых Parakeet не знает."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from lecture2pdf import languages, transcribe
from lecture2pdf.config import DEFAULT_PARAKEET, Settings, default_whisper_backend


def test_parakeet_is_the_default():
    assert Settings().asr_backend == "parakeet"
    assert Settings().asr_model_id == DEFAULT_PARAKEET


@pytest.mark.parametrize("language", ["ru", "uk", "en", "de", "pl", None])
def test_european_languages_stay_on_parakeet(language):
    assert Settings(language=language).effective_asr_backend() == "parakeet"


@pytest.mark.parametrize("language", ["ja", "zh", "ko", "ar", "he", "hi"])
def test_unsupported_languages_fall_back_to_whisper(language):
    """Молча считать японский моделью на 25 европейских языках нельзя."""
    cfg = Settings(language=language)
    assert cfg.effective_asr_backend() == default_whisper_backend()
    expected_model = (
        cfg.whisper_model
        if default_whisper_backend() == "mlx"
        else cfg.faster_whisper_model
    )
    assert cfg.asr_model_id == expected_model


def test_explicit_whisper_is_not_overridden():
    cfg = Settings(asr_backend="mlx", language="ru")
    assert cfg.effective_asr_backend() == "mlx"


def test_cache_key_follows_the_real_backend():
    """Откат меняет расшифровку — старый кэш переиспользовать нельзя."""
    assert Settings(language="ru").asr_key() != Settings(language="ja").asr_key()
    # а вот выбор «parakeet» с японским и явный whisper с японским — одно и то же
    assert (
        Settings(asr_backend="parakeet", language="ja").asr_key()
        == Settings(asr_backend=default_whisper_backend(), language="ja").asr_key()
    )


def test_parakeet_covers_the_languages_it_claims():
    assert "ru" in languages.PARAKEET_CODES
    assert len(languages.PARAKEET_CODES) == 25
    # каждый из них должен предлагаться в интерфейсе, иначе выбрать его нельзя
    known = {lang.code for lang in languages.SPEECH_LANGUAGES}
    assert languages.PARAKEET_CODES <= known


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
    from lecture2pdf.transcribe import parakeet_repo

    assert parakeet_repo("mlx-community/parakeet-tdt-0.6b-v3") == "nvidia/parakeet-tdt-0.6b-v3"
    assert parakeet_repo("nvidia/parakeet-tdt-0.6b-v3") == "nvidia/parakeet-tdt-0.6b-v3"


def test_device_is_part_of_the_cache_key():
    """int8 на процессоре и float16 на карте дают разный текст."""
    assert Settings(asr_device="cpu").asr_key() != Settings(asr_device="cuda:0").asr_key()


def test_timestamps_are_grouped_into_sentences():
    from lecture2pdf.transcribe import _segments_from_timestamps

    tokens = [
        {"text": "Привет", "start": 0.0, "end": 0.5},
        {"text": " мир.", "start": 0.5, "end": 1.0},
        {"text": " Второе", "start": 1.2, "end": 1.6},
        {"text": " предложение.", "start": 1.6, "end": 2.4},
    ]
    segments = _segments_from_timestamps(tokens, "")
    assert [s.text for s in segments] == ["Привет мир.", "Второе предложение."]
    assert segments[0].start == 0.0 and segments[0].end == 1.0
    assert segments[1].end == 2.4


def test_tuple_timestamps_are_also_understood():
    from lecture2pdf.transcribe import _segments_from_timestamps

    segments = _segments_from_timestamps([("Раз.", 0.0, 0.4), ("Два.", 0.4, 0.9)], "")
    assert len(segments) == 2


def test_unparsable_timestamps_give_nothing_rather_than_garbage():
    from lecture2pdf.transcribe import _segments_from_timestamps

    assert _segments_from_timestamps([{"text": "х"}, None, 42], "") == []

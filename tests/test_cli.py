"""Консольный интерфейс: списки и диагностика, без запуска пайплайна."""

from __future__ import annotations

import pytest

from frankendoodle import cli
from frankendoodle.core import languages


def test_languages_listing_matches_what_language_accepts(capsys):
    assert cli.main(["--languages"]) == 0
    out = capsys.readouterr().out
    speech = out.split("Язык лекции", 1)[1]
    for lang in languages.PARAKEET_LANGUAGES:
        assert f"{lang.code} {lang.native}" in speech
    for lang in languages.SPEECH_LANGUAGES:
        if lang.code not in languages.PARAKEET_CODES:
            assert f"{lang.code} {lang.native}" not in speech


def test_cuda_without_model_explains_what_to_pass(capsys):
    with pytest.raises(SystemExit):
        cli.main(["x.mp4", "--backend", "cuda"])
    assert "--model" in capsys.readouterr().err


def test_capture_mode_and_precision_reach_settings(monkeypatch, tmp_path):
    captured = {}

    def fake_run(video, cfg, progress_fn=None):
        captured["cfg"] = cfg
        raise RuntimeError("стоп")

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    rc = cli.main(
        [str(video), "--backend", "cuda", "--model", "Qwen/Qwen3.6-35B-A3B",
         "--capture-mode", "board", "--precision", "8bit", "--section-chars", "8000",
         "--keep-camera-pane"]
    )
    assert rc == 1
    cfg = captured["cfg"]
    assert cfg.capture_mode == "board"
    assert cfg.split_layout is False
    assert cfg.hf_quantization == "int8"
    assert cfg.min_section_chars == 1000

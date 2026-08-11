"""Расшифровка звука локальными Whisper или Parakeet.

Трёхчасовую лекцию режем на куски по ~10 минут по паузам в речи. Это даёт
три вещи сразу: честный прогресс-бар вместо зависшего окна на 15 минут,
ограниченный расход памяти и возможность продолжить с места падения —
результат каждого куска кэшируется отдельно.
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

from .config import Settings
from .models import Segment, Transcript
from .support import require_supported_asr
from .utils import Progress, ensure_dir, ensure_lzma, read_json, run, text_key, write_json

log = logging.getLogger("lecture2pdf.asr")

CHUNK_TARGET = 600.0  # к чему стремимся, секунды
CHUNK_SLACK = 60.0  # насколько готовы подвинуть разрез ради тишины
SILENCE_RE = re.compile(r"silence_(start|end):\s*([0-9.]+)")


# --------------------------------------------------------------------------- #
# Нарезка по тишине
# --------------------------------------------------------------------------- #
def find_silences(wav: Path, noise_db: int = -32, min_dur: float = 0.35) -> list[tuple[float, float]]:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(wav),
            "-af",
            f"silencedetect=noise={noise_db}dB:d={min_dur}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        errors="replace",
    )
    silences: list[tuple[float, float]] = []
    start: float | None = None
    for kind, value in SILENCE_RE.findall(proc.stderr or ""):
        v = float(value)
        if kind == "start":
            start = v
        elif start is not None:
            silences.append((start, v))
            start = None
    return silences


def plan_chunks(duration: float, silences: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Границы кусков, по возможности попадающие в паузу между фразами."""
    if duration <= CHUNK_TARGET * 1.3:
        return [(0.0, duration)]

    cuts = [0.0]
    target = CHUNK_TARGET
    while target < duration - CHUNK_TARGET * 0.4:
        candidates = [
            (s + e) / 2
            for s, e in silences
            if abs((s + e) / 2 - target) <= CHUNK_SLACK and (s + e) / 2 > cuts[-1] + 60
        ]
        cut = min(candidates, key=lambda c: abs(c - target)) if candidates else target
        cuts.append(cut)
        target = cut + CHUNK_TARGET
    cuts.append(duration)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def slice_wav(wav: Path, start: float, end: float, out: Path) -> Path:
    ensure_dir(out.parent)
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-v",
            "error",
            "-nostats",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-to",
            f"{end:.3f}",
            "-i",
            str(wav),
            "-c",
            "copy",
            str(out),
        ]
    )
    return out


# --------------------------------------------------------------------------- #
# Бэкенды
# --------------------------------------------------------------------------- #
_PARAKEET_CACHE: dict[str, object] = {}


def parakeet_runtime() -> str | None:
    """Чем считать Parakeet здесь: 'mlx' на Apple Silicon, 'torch' на CUDA/CPU."""
    try:
        import parakeet_mlx  # noqa: F401

        return "mlx"
    except ImportError:
        pass
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return "torch"
    except ImportError:
        return None


def _parakeet_model(name: str):
    """Модель держим загруженной: на кусках по 10 минут это десятки вызовов."""
    if name not in _PARAKEET_CACHE:
        from parakeet_mlx import from_pretrained

        log.info("загружаю parakeet %s (mlx)", name)
        _PARAKEET_CACHE[name] = from_pretrained(name)
    return _PARAKEET_CACHE[name]


def parakeet_repo(name: str) -> str:
    """mlx-порт нельзя скормить transformers — подставляем исходные веса NVIDIA."""
    from .config import DEFAULT_PARAKEET_HF

    return DEFAULT_PARAKEET_HF if name.startswith("mlx-community/") else name


def _parakeet_torch_model(name: str, device: str):
    key = f"torch::{name}::{device}"
    if key not in _PARAKEET_CACHE:
        ensure_lzma()
        from transformers import AutoModelForTDT, AutoProcessor

        log.info("загружаю parakeet %s на %s (transformers)", name, device)
        processor = AutoProcessor.from_pretrained(name)
        model = AutoModelForTDT.from_pretrained(name, dtype="auto", device_map=device)
        _PARAKEET_CACHE[key] = (model, processor)
    return _PARAKEET_CACHE[key]


def read_wav_16k(path: Path):
    """PCM 16 кГц моно в float32. Через stdlib, чтобы не тащить лишний пакет."""
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, rate


def _segments_from_timestamps(timestamps, text: str, offset: float = 0.0) -> list[Segment]:
    """Токены с таймкодами -> предложения.

    Форму `decoded_timestamps` transformers меняет от версии к версии, поэтому
    разбираем терпимо: и словари, и кортежи. Если не разобрали — вернём пусто,
    и вызывающий код положит одну реплику на весь кусок.
    """
    items: list[tuple[float, float, str]] = []
    for entry in timestamps or []:
        if isinstance(entry, dict):
            token = entry.get("text") or entry.get("token") or ""
            start, end = entry.get("start"), entry.get("end")
        elif isinstance(entry, (list, tuple)) and len(entry) >= 3:
            token, start, end = entry[0], entry[1], entry[2]
        else:
            continue
        if start is None or end is None or not str(token).strip():
            continue
        items.append((float(start), float(end), str(token)))

    if not items:
        return []

    segments: list[Segment] = []
    buffer, start = "", items[0][0]
    for token_start, token_end, token in items:
        buffer += token
        if token.strip().endswith((".", "!", "?", "…")):
            if buffer.strip():
                segments.append(
                    Segment(start=offset + start, end=offset + token_end, text=buffer.strip())
                )
            buffer, start = "", token_end
    if buffer.strip():
        segments.append(
            Segment(start=offset + start, end=offset + items[-1][1], text=buffer.strip())
        )
    return segments


def _transcribe_parakeet_torch(wav: Path, cfg: Settings) -> tuple[list[Segment], str | None]:
    model, processor = _parakeet_torch_model(parakeet_repo(cfg.parakeet_model), cfg.asr_device)
    audio, rate = read_wav_16k(wav)

    inputs = processor(audio, sampling_rate=rate, return_tensors="pt")
    inputs = inputs.to(model.device, dtype=model.dtype)
    output = model.generate(**inputs, return_dict_in_generate=True)
    text, stamps = processor.decode(
        output.sequences, durations=output.durations, skip_special_tokens=True
    )
    if isinstance(text, (list, tuple)):
        text = text[0] if text else ""
    if stamps and isinstance(stamps[0], list):
        stamps = stamps[0]

    segments = _segments_from_timestamps(stamps, text)
    if not segments and str(text).strip():
        # таймкоды не разобрались — отдаём кусок целиком; привязка к слайдам
        # станет грубее, но текст не теряется
        log.warning("parakeet: таймкоды не разобраны, кладу кусок одной репликой")
        segments = [Segment(start=0.0, end=len(audio) / rate, text=str(text).strip())]
    return segments, cfg.language


def _transcribe_parakeet(wav: Path, cfg: Settings) -> tuple[list[Segment], str | None]:
    runtime = parakeet_runtime()
    if runtime == "mlx":
        model = _parakeet_model(cfg.parakeet_model)
        result = model.transcribe(str(wav))
        segments = [
            Segment(start=float(s.start), end=float(s.end), text=s.text.strip())
            for s in result.sentences
            if s.text.strip()
        ]
        # язык модель не сообщает — она определяет его сама и не отдаёт наружу
        return segments, cfg.language
    if runtime == "torch":
        return _transcribe_parakeet_torch(wav, cfg)
    raise RuntimeError(
        "Parakeet не на чем запустить: нет ни parakeet-mlx (Apple Silicon), "
        "ни transformers (uv sync --extra cuda). Либо выберите faster-whisper."
    )


def _transcribe_mlx(wav: Path, cfg: Settings) -> tuple[list[Segment], str | None]:
    try:
        import mlx_whisper
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "mlx-whisper не установлен. Поставьте: uv sync (или uv pip install mlx-whisper)"
        ) from exc

    result = mlx_whisper.transcribe(
        str(wav),
        path_or_hf_repo=cfg.whisper_model,
        language=cfg.language or None,
        initial_prompt=cfg.asr_prompt or None,
        condition_on_previous_text=False,  # иначе whisper зацикливается на паузах
        verbose=None,
    )
    segments = [
        Segment(start=float(s["start"]), end=float(s["end"]), text=str(s["text"]).strip())
        for s in result.get("segments", [])
    ]
    return segments, result.get("language")


def _transcribe_faster_whisper(wav: Path, cfg: Settings) -> tuple[list[Segment], str | None]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "faster-whisper не установлен: uv sync --extra fasterwhisper"
        ) from exc

    model = _fw_model(cfg.faster_whisper_model, cfg.asr_device)
    segments_iter, info = model.transcribe(
        str(wav),
        language=cfg.language or None,
        initial_prompt=cfg.asr_prompt or None,
        condition_on_previous_text=False,
        vad_filter=True,
    )
    segments = [
        Segment(start=float(s.start), end=float(s.end), text=s.text.strip())
        for s in segments_iter
    ]
    return segments, getattr(info, "language", None)


_FW_CACHE: dict[str, object] = {}


def _fw_model(name: str, device: str = "auto"):
    """faster-whisper на CUDA идёт в float16, на процессоре — в int8."""
    from faster_whisper import WhisperModel

    if device == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    key = f"{name}::{device}"
    if key not in _FW_CACHE:
        index = 0
        if device.startswith("cuda:"):
            device, index = "cuda", int(device.split(":", 1)[1])
        compute = "float16" if device == "cuda" else "int8"
        log.info("загружаю faster-whisper %s на %s (%s)", name, device, compute)
        _FW_CACHE[key] = WhisperModel(
            name, device=device, device_index=index, compute_type=compute
        )
    return _FW_CACHE[key]


# --------------------------------------------------------------------------- #
# Точка входа
# --------------------------------------------------------------------------- #
def transcribe(
    wav: Path,
    duration: float,
    cfg: Settings,
    cache_dir: Path,
    progress: Progress | None = None,
) -> Transcript:
    ensure_dir(cache_dir)
    if progress:
        progress.stage_start("asr", "поиск пауз для нарезки")

    silences = find_silences(wav)
    chunks = plan_chunks(duration, silences)
    log.info("расшифровка %d кусками", len(chunks))

    backends = {
        "parakeet": _transcribe_parakeet,
        "mlx": _transcribe_mlx,
        "faster-whisper": _transcribe_faster_whisper,
    }
    name = cfg.effective_asr_backend()
    try:
        require_supported_asr(name)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    backend = backends[name]
    log.info("расшифровка бэкендом %s (%s)", name, cfg.asr_model_id)
    all_segments: list[Segment] = []
    language: str | None = cfg.language

    tmp_dir = ensure_dir(cache_dir / "chunks")
    for i, (start, end) in enumerate(chunks):
        key = text_key(cfg.asr_key(), i, round(start, 2), round(end, 2))
        cached = read_json(cache_dir / f"chunk_{i:03d}_{key}.json")
        if cached is not None:
            segs = [Segment.from_dict(s) for s in cached["segments"]]
            language = cached.get("language") or language
        else:
            piece = slice_wav(wav, start, end, tmp_dir / f"chunk_{i:03d}.wav")
            segs, lang = backend(piece, cfg)
            language = lang or language
            segs = [
                Segment(start=s.start + start, end=s.end + start, text=s.text)
                for s in segs
                if s.text
            ]
            write_json(
                cache_dir / f"chunk_{i:03d}_{key}.json",
                {"language": language, "segments": [s.to_dict() for s in segs]},
            )
            piece.unlink(missing_ok=True)

        all_segments.extend(segs)
        if progress:
            progress(
                (i + 1) / len(chunks),
                f"расшифровано {i + 1}/{len(chunks)} кусков "
                f"({(i + 1) * 100 // len(chunks)}% лекции)",
            )

    all_segments.sort(key=lambda s: s.start)
    return Transcript(segments=all_segments, language=language)

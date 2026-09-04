"""Расшифровка звука локальным Parakeet.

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
from types import MethodType

from ..core.config import Settings
from ..core.models import Segment, Transcript
from ..core.utils import Progress, ensure_dir, ensure_lzma, read_json, run, text_key, write_json

log = logging.getLogger("frankenDoodle.asr")

CHUNK_TARGET = 600.0  # к чему стремимся, секунды
CHUNK_SLACK = 60.0  # насколько готовы подвинуть разрез ради тишины
# Сколько звука Parakeet получает за один батч. Четыре десятиминутных куска
# дают тензор больше 2^31 элементов, и conv2d в энкодере падает с
# «canUse32BitIndexMath» — ограничиваем не только число кусков, но и секунды.
ASR_BATCH_SECONDS = 1500.0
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


def plan_batches(
    spans: list[tuple[float, float]], batch_size: int, max_seconds: float = ASR_BATCH_SECONDS
) -> list[list[int]]:
    """Группы индексов кусков: не больше `batch_size` штук и `max_seconds` звука."""
    batches: list[list[int]] = []
    current: list[int] = []
    seconds = 0.0
    for index, (start, end) in enumerate(spans):
        length = max(0.0, end - start)
        if current and (len(current) >= batch_size or seconds + length > max_seconds):
            batches.append(current)
            current, seconds = [], 0.0
        current.append(index)
        seconds += length
    if current:
        batches.append(current)
    return batches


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


def _install_fast_parakeet_timestamp_refiner(processor) -> None:
    """Avoid an expensive tokenizer vocabulary copy for every decoded token.

    Transformers' Parakeet refiner currently reads ``_decoder_type`` inside
    the token loop.  That property calls ``get_vocab()``, so long chunks can
    spend minutes on CPU after GPU decoding has already finished.  Keep the
    exact timestamp semantics while resolving the decoder type once per
    sequence.
    """

    if not hasattr(processor, "_refine_timestamps"):
        return

    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None and hasattr(tokenizer, "get_vocab"):
        # ``_decoder_type`` is also consulted for every emitted token before
        # refinement. Tokenizers returns a fresh dict on each call, although
        # the vocabulary is immutable during inference.
        vocabulary = tokenizer.get_vocab()
        tokenizer.get_vocab = lambda *args, **kwargs: vocabulary

    def refine(self, char_offsets, frame_rate, supported_punctuation=None):
        punctuation = supported_punctuation or [
            "?", "'", "¡", "¿", "-", ":", ",", "%", "/", ".", "!"
        ]
        is_tdt = self._decoder_type == "tdt"
        for i, offset in enumerate(char_offsets):
            offset["start"] = offset["start"] * frame_rate
            offset["end"] = offset["end"] * frame_rate
            if is_tdt and offset["token"] in punctuation and i > 0:
                offset["start"] = char_offsets[i - 1]["end"]
                offset["end"] = offset["start"]
        return char_offsets

    processor._refine_timestamps = MethodType(refine, processor)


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
    from ..core.config import DEFAULT_PARAKEET_HF

    return DEFAULT_PARAKEET_HF if name.startswith("mlx-community/") else name


def _parakeet_torch_model(name: str, device: str):
    key = f"torch::{name}::{device}"
    if key not in _PARAKEET_CACHE:
        ensure_lzma()
        from transformers import AutoModelForTDT, AutoProcessor

        log.info("загружаю parakeet %s на %s (transformers)", name, device)
        processor = AutoProcessor.from_pretrained(name)
        _install_fast_parakeet_timestamp_refiner(processor)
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
    buffer, start = "", None
    for token_start, token_end, token in items:
        if start is None:
            # начало предложения — первый его токен, а не конец предыдущего:
            # иначе паузы между фразами целиком уходят следующей реплике
            start = token_start
        buffer += token
        if token.strip().endswith((".", "!", "?", "…")):
            if buffer.strip():
                segments.append(
                    Segment(start=offset + start, end=offset + token_end, text=buffer.strip())
                )
            buffer, start = "", None
    if buffer.strip() and start is not None:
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
        log.warning("parakeet: таймкоды не разобраны, кладу кусок одной репликой")
        segments = [Segment(start=0.0, end=len(audio) / rate, text=str(text).strip())]
    return segments, cfg.language


def _transcribe_parakeet_torch_batch(
    wavs: list[Path], cfg: Settings
) -> list[tuple[list[Segment], str | None]]:
    """Decode several unchanged audio chunks in one Parakeet forward pass."""
    if len(wavs) == 1:
        return [_transcribe_parakeet_torch(wavs[0], cfg)]
    model, processor = _parakeet_torch_model(parakeet_repo(cfg.parakeet_model), cfg.asr_device)
    samples = [read_wav_16k(wav) for wav in wavs]
    rates = {rate for _, rate in samples}
    if len(rates) != 1:
        raise RuntimeError(f"Parakeet получил разные sample rate: {sorted(rates)}")
    rate = rates.pop()
    audios = [audio for audio, _ in samples]

    inputs = processor(audios, sampling_rate=rate, return_tensors="pt", padding=True)
    inputs = inputs.to(model.device, dtype=model.dtype)
    output = model.generate(**inputs, return_dict_in_generate=True)
    texts, timestamps = processor.decode(
        output.sequences, durations=output.durations, skip_special_tokens=True
    )
    if isinstance(texts, str):
        texts = [texts]
    else:
        texts = list(texts)
    if len(wavs) == 1 and timestamps and not isinstance(timestamps[0], list):
        timestamp_groups = [timestamps]
    else:
        timestamp_groups = list(timestamps or [])

    results: list[tuple[list[Segment], str | None]] = []
    for i, audio in enumerate(audios):
        text = texts[i] if i < len(texts) else ""
        stamps = timestamp_groups[i] if i < len(timestamp_groups) else []
        segments = _segments_from_timestamps(stamps, text)
        if not segments and str(text).strip():
            # таймкоды не разобрались — отдаём кусок целиком; привязка к слайдам
            # станет грубее, но текст не теряется
            log.warning("parakeet: таймкоды не разобраны, кладу кусок одной репликой")
            segments = [Segment(start=0.0, end=len(audio) / rate, text=str(text).strip())]
        results.append((segments, cfg.language))
    return results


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
        "ни transformers (uv sync --extra cuda)."
    )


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

    log.info("расшифровка Parakeet (%s)", cfg.asr_model_id)
    all_segments: list[Segment] = []
    language: str | None = cfg.language

    tmp_dir = ensure_dir(cache_dir / "chunks")
    resolved: dict[int, list[Segment]] = {}
    pending: list[tuple[int, float, float, Path, Path]] = []
    for i, (start, end) in enumerate(chunks):
        key = text_key(cfg.asr_key(), i, round(start, 2), round(end, 2))
        cache_path = cache_dir / f"chunk_{i:03d}_{key}.json"
        cached = read_json(cache_path)
        if cached is not None:
            resolved[i] = [Segment.from_dict(s) for s in cached["segments"]]
            language = cached.get("language") or language
        else:
            piece = slice_wav(wav, start, end, tmp_dir / f"chunk_{i:03d}.wav")
            pending.append((i, start, end, piece, cache_path))

    batch_size = max(1, int(cfg.asr_batch_size))
    use_torch_batch = (
        batch_size > 1 and parakeet_runtime() == "torch"
    )
    batches = plan_batches(
        [(job[1], job[2]) for job in pending], batch_size if use_torch_batch else 1
    )
    done_chunks = len(chunks) - len(pending)
    for batch_index, indices in enumerate(batches):
        batch = [pending[j] for j in indices]
        if progress:
            progress(
                done_chunks / max(1, len(chunks)),
                f"распознавание {done_chunks}/{len(chunks)} кусков",
            )
        if use_torch_batch and len(batch) > 1:
            try:
                decoded = _transcribe_parakeet_torch_batch([job[3] for job in batch], cfg)
            except RuntimeError as exc:
                # индексация или память не сошлись — по одному куску надёжнее
                log.warning("батч из %d кусков не прошёл (%s), считаю по одному", len(batch), exc)
                decoded = [_transcribe_parakeet_torch(job[3], cfg) for job in batch]
        elif use_torch_batch:
            decoded = [_transcribe_parakeet_torch(batch[0][3], cfg)]
        else:
            decoded = [_transcribe_parakeet(batch[0][3], cfg)]
        done_chunks += len(batch)
        for (i, start, _end, piece, cache_path), (segs, lang) in zip(batch, decoded):
            language = lang or language
            shifted = [
                Segment(start=s.start + start, end=s.end + start, text=s.text)
                for s in segs
                if s.text
            ]
            resolved[i] = shifted
            write_json(
                cache_path,
                {"language": language, "segments": [s.to_dict() for s in shifted]},
            )
            piece.unlink(missing_ok=True)

    for i in range(len(chunks)):
        all_segments.extend(resolved[i])
        if progress:
            progress(
                (i + 1) / len(chunks),
                f"расшифровано {i + 1}/{len(chunks)} кусков "
                f"({(i + 1) * 100 // len(chunks)}% лекции)",
            )

    all_segments.sort(key=lambda s: s.start)
    return Transcript(segments=all_segments, language=language)

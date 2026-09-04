"""Работа с видеофайлом через ffmpeg: метаданные, звук, выборка кадров."""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator

import numpy as np

from ..core.models import MediaInfo
from ..core.utils import Progress, ensure_dir, require_ffmpeg, run, videotoolbox_available

log = logging.getLogger("frankenDoodle.media")

SAMPLE_W = 320
SAMPLE_H = 180


def probe(path: Path) -> MediaInfo:
    require_ffmpeg()
    proc = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    )
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = float(data.get("format", {}).get("duration") or 0.0)
    if not duration and video:
        duration = float(video.get("duration") or 0.0)

    fps = 0.0
    if video:
        raw = video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1"
        try:
            num, den = raw.split("/")
            fps = float(num) / float(den) if float(den) else 0.0
        except ValueError:
            fps = 0.0

    return MediaInfo(
        path=str(path),
        duration=duration,
        width=int(video.get("width", 0)) if video else 0,
        height=int(video.get("height", 0)) if video else 0,
        fps=fps,
        has_audio=audio is not None,
        has_video=video is not None,
    )


# --------------------------------------------------------------------------- #
# Звук
# --------------------------------------------------------------------------- #
def extract_audio(
    video: Path, out_wav: Path, duration: float = 0.0, progress: Progress | None = None
) -> Path:
    """16 кГц моно PCM для Parakeet."""
    require_ffmpeg()
    ensure_dir(out_wav.parent)
    # пишем во временный файл: обрезанный после Ctrl+C `audio.wav` иначе
    # принимался бы следующим запуском за готовый
    tmp_wav = out_wav.with_name(out_wav.stem + ".part" + out_wav.suffix)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-v",
        "error",
        "-nostats",
        "-y",
        "-i",
        str(video),
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-progress",
        "pipe:1",
        str(tmp_wav),
    ]
    # stderr — во временный файл, как и при чтении кадров: шумный декодер
    # способен переполнить буфер пайпа и подвесить ffmpeg навсегда
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, text=True)
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if line.startswith("out_time_us=") and duration > 0 and progress:
                    try:
                        done = int(line.split("=", 1)[1]) / 1e6
                    except ValueError:
                        continue
                    progress(done / duration, f"извлечение звука {done / duration:.0%}")
        finally:
            proc.wait()
        if proc.returncode != 0:
            errors.seek(0)
            err = errors.read().decode("utf-8", "replace")
            raise RuntimeError(f"ffmpeg не смог извлечь звук:\n{err[-1500:]}")
    tmp_wav.replace(out_wav)
    if progress:
        progress(1.0, "звук извлечён")
    return out_wav


# --------------------------------------------------------------------------- #
# Кадры
# --------------------------------------------------------------------------- #
def iter_gray_frames(
    video: Path,
    fps: float,
    width: int = SAMPLE_W,
    height: int = SAMPLE_H,
    use_hwaccel: bool = False,
) -> Iterator[tuple[float, np.ndarray]]:
    """Поток серых кадров (t, HxW uint8) с частотой `fps`.

    Кадры идут сырым потоком через пайп — на трёх часах это в разы быстрее и
    экономнее, чем писать тысячи png на диск.

    Аппаратное ускорение здесь **вредит**, поэтому по умолчанию выключено.
    Кадр нужен крошечный, 320×180 в оттенках серого, и вся работа — это
    масштабирование, которое делает процессор. С videotoolbox каждый
    декодированный кадр приходится тащить из памяти видеокарты обратно, и
    пересылка стоит дороже самого декодирования. Замеры на пяти минутах
    материала (M4 Pro, три разные записи):

        1920×630   videotoolbox 24.3 с   программно 1.8 с   13.6x
        1080p      videotoolbox 31.8 с   программно 2.4 с   13.3x
        720p       videotoolbox 21.0 с   программно 0.7 с   29.5x

    Байты на выходе при этом совпадают полностью — разницы в результате нет,
    только во времени.
    """
    require_ffmpeg()
    hw = use_hwaccel and videotoolbox_available()

    for attempt_hw in ([True, False] if hw else [False]):
        vf = (
            f"fps={fps},"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        )
        cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-nostats"]
        if attempt_hw:
            cmd += ["-hwaccel", "videotoolbox"]
        cmd += [
            "-i",
            str(video),
            "-an",
            "-sn",
            "-dn",
            "-vf",
            vf,
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ]
        # stderr пишем во временный файл, а не в пайп: на трёхчасовом видео
        # предупреждения декодера способны переполнить буфер и подвесить ffmpeg
        errors = tempfile.TemporaryFile()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors)
        frame_bytes = width * height
        index = 0
        try:
            assert proc.stdout is not None
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                yield index / fps, np.frombuffer(buf, dtype=np.uint8).reshape(height, width)
                index += 1
        except GeneratorExit:
            proc.kill()
            proc.wait()
            raise
        finally:
            if proc.stdout:
                proc.stdout.close()
            proc.wait()

        if index > 0:
            errors.close()
            return
        errors.seek(0)
        err = errors.read().decode("utf-8", "replace")
        errors.close()
        if attempt_hw:
            log.warning("videotoolbox не сработал, повтор без ускорения: %s", err[-300:])
            continue
        raise RuntimeError(f"Не удалось прочитать кадры из видео:\n{err[-1500:]}")


Region = tuple[float, float, float, float]  # доли кадра: x1, y1, x2, y2


def region_to_box(region: Region, width: int, height: int) -> tuple[int, int, int, int]:
    """Доли кадра -> пиксели картинки размером width×height."""
    x1, y1, x2, y2 = region
    box = (
        int(round(x1 * width)),
        int(round(y1 * height)),
        int(round(x2 * width)),
        int(round(y2 * height)),
    )
    return (max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3]))


def sampled_region_box(
    region: Region, src_w: int, src_h: int, dst_w: int = SAMPLE_W, dst_h: int = SAMPLE_H
) -> tuple[int, int, int, int]:
    """Та же панель на уменьшенном кадре из `iter_gray_frames`.

    Кадр туда вписывается с сохранением пропорций и дополняется полями до
    dst_w×dst_h, поэтому доли исходного кадра нельзя умножать на 320×180 в лоб.
    """
    if src_w <= 0 or src_h <= 0:
        return region_to_box(region, dst_w, dst_h)
    scale = min(dst_w / src_w, dst_h / src_h)
    fit_w, fit_h = int(round(src_w * scale)), int(round(src_h * scale))
    off_x, off_y = (dst_w - fit_w) // 2, (dst_h - fit_h) // 2
    x1, y1, x2, y2 = region_to_box(region, fit_w, fit_h)
    return (off_x + x1, off_y + y1, off_x + x2, off_y + y2)


def grab_frame(video: Path, t: float, out_png: Path, max_width: int = 1600) -> Path:
    """Один кадр в полном разрешении на момент `t`."""
    require_ffmpeg()
    ensure_dir(out_png.parent)
    vf = f"scale='min({max_width},iw)':-2:flags=lanczos"
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-v",
            "error",
            "-nostats",
            "-y",
            "-ss",
            f"{max(0.0, t):.3f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-vf",
            vf,
            str(out_png),
        ]
    )
    # за концом потока ffmpeg молча выходит с нулём, не создав файла
    if not out_png.is_file():
        raise RuntimeError(f"ffmpeg не выдал кадр на {t:.1f}s (за концом потока?)")
    return out_png

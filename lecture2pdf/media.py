"""Работа с видеофайлом через ffmpeg: метаданные, звук, выборка кадров."""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Iterator

import numpy as np

from .models import MediaInfo
from .utils import Progress, ensure_dir, require_ffmpeg, run, videotoolbox_available

log = logging.getLogger("lecture2pdf.media")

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
    """16 кГц моно PCM — то, что хочет whisper."""
    require_ffmpeg()
    ensure_dir(out_wav.parent)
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
        str(out_wav),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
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
        err = (proc.stderr.read() if proc.stderr else "") or ""
        raise RuntimeError(f"ffmpeg не смог извлечь звук:\n{err[-1500:]}")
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


def grab_median_frame(
    video: Path,
    t: float,
    out_png: Path,
    max_width: int = 1600,
    window: float = 24.0,
    count: int = 7,
) -> Path:
    """Кадр, из которого убран лектор: попиксельная медиана соседних кадров.

    У доски человек стоит перед тем, что нужно снять, и маской его не убрать —
    он закрывает как раз содержательную часть. Но он движется, поэтому в
    большинстве кадров окна конкретная точка доски открыта: медиана по времени
    берёт именно её, а человек исчезает.
    """
    import numpy as np
    from PIL import Image

    ensure_dir(out_png.parent)
    offsets = np.linspace(-window / 2, window / 2, count)
    frames = []
    tmp_dir = out_png.parent / ".median"
    ensure_dir(tmp_dir)
    for i, offset in enumerate(offsets):
        moment = max(0.0, t + float(offset))
        piece = tmp_dir / f"{out_png.stem}_{i}.png"
        try:
            grab_frame(video, moment, piece, max_width)
            with Image.open(piece) as img:
                frames.append(np.asarray(img.convert("RGB"), dtype=np.uint8))
        except (RuntimeError, OSError):
            continue
        finally:
            piece.unlink(missing_ok=True)

    if not frames:
        return grab_frame(video, t, out_png, max_width)
    shapes = {f.shape for f in frames}
    if len(shapes) > 1 or len(frames) < 3:
        # кадры разного размера или их слишком мало — медиана не поможет
        return grab_frame(video, t, out_png, max_width)

    median = np.median(np.stack(frames), axis=0).astype(np.uint8)
    Image.fromarray(median).save(out_png)
    return out_png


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
    return out_png

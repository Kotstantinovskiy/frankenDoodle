"""SAM 2 segmentation for lecturers, boards, and projected screens.

SAM is deliberately used as a *segmenter*, not as a detector.  A multimodal
LLM supplies one lecturer box on the middle frame; SAM 2 turns that box into a
precise silhouette and tracks the same person through the neighbouring
frames.  Pixels under those silhouettes do not participate in the temporal
median.  This fixes the important case where a lecturer stands in one place
for more than half of the window: an ordinary median would otherwise choose
the lecturer instead of the board.

After that median is built, the same class-agnostic model receives the rough
board/screen box and finds its actual contour.  Its tight bounding rectangle is
used only for cropping; SAM never invents pixels or changes the content.
"""

from __future__ import annotations

import logging
import threading
import warnings
from typing import Sequence

import numpy as np
from PIL import Image, ImageFilter

log = logging.getLogger("frankenDoodle.sam2")

DEFAULT_SAM2_MODEL = "facebook/sam2.1-hiera-tiny"
Box = tuple[int, int, int, int]

_load_lock = threading.Lock()
_inference_lock = threading.Lock()
_models: dict[tuple[str, str], tuple[object, object, object]] = {}


class Sam2Unavailable(RuntimeError):
    """SAM 2 is not installed, cannot be loaded, or cannot run."""


INSTALL_HINT = "нужен extra `sam` (на NVIDIA входит в `cuda`): uv sync --extra sam"


def available() -> bool:
    """Установлены ли torch и transformers с SAM 2 — без их импорта в тестах."""
    import importlib.util

    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


def resolve_device(requested: str = "auto") -> str:
    """Resolve ``auto`` without importing torch during ordinary CPU tests."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised on base installs
        raise Sam2Unavailable(INSTALL_HINT) from exc

    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load(model_id: str, requested_device: str):
    try:
        import torch
        from transformers import Sam2VideoModel, Sam2VideoProcessor
    except (ImportError, AttributeError) as exc:
        raise Sam2Unavailable(
            f"для SAM 2 нужны torch и transformers с Sam2VideoModel — {INSTALL_HINT}"
        ) from exc

    device = resolve_device(requested_device)
    key = (model_id, device)
    with _load_lock:
        cached = _models.get(key)
        if cached is not None:
            return cached

        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        log.info("загружаю SAM 2 %s на %s", model_id, device)
        try:
            # Пайплайн полностью локальный: загрузка весов — отдельная явная
            # команда `hf download`, во время обработки лекции сети быть не
            # должно даже для HEAD-запросов к Hub.
            model = Sam2VideoModel.from_pretrained(
                model_id, local_files_only=True
            ).to(device, dtype=dtype).eval()
            processor = Sam2VideoProcessor.from_pretrained(
                model_id, local_files_only=True
            )
        except Exception as exc:  # noqa: BLE001 - preserve a useful fallback upstream
            raise Sam2Unavailable(
                f"не удалось загрузить {model_id} из локального кэша; "
                f"выполните `uv run hf download {model_id}`: {exc}"
            ) from exc
        cached = (model, processor, dtype)
        _models[key] = cached
        return cached


def _output_mask(
    output,
    processor,
    session,
    dilation: int,
    min_share: float,
    max_share: float,
) -> np.ndarray:
    """Convert one SAM output to a validated boolean object mask."""
    scores = getattr(output, "object_score_logits", None)
    if scores is not None:
        score = float(scores.detach().float().max().cpu())
        if score <= 0.0:
            return np.zeros((session.video_height, session.video_width), dtype=bool)

    masks = processor.post_process_masks(
        [output.pred_masks],
        original_sizes=[[session.video_height, session.video_width]],
        binarize=False,
    )[0]
    values = masks.detach().float().cpu().numpy()
    while values.ndim > 2:
        values = values[0]
    mask = values > 0.0

    share = float(mask.mean())
    if share < min_share or share > max_share:
        return np.zeros(mask.shape, dtype=bool)

    dilation = max(1, int(dilation))
    if dilation > 1:
        if dilation % 2 == 0:
            dilation += 1
        mask = np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).filter(
                ImageFilter.MaxFilter(dilation)
            )
        ) > 0
    return mask


def _track_box_masks(
    frames: Sequence[np.ndarray],
    anchor_index: int,
    box: Box,
    model_id: str = DEFAULT_SAM2_MODEL,
    device: str = "auto",
    dilation: int = 9,
    min_share: float = 0.001,
    max_share: float = 0.60,
) -> list[np.ndarray]:
    """Segment the boxed object and, for video, track it in both directions."""
    if not frames:
        return []
    if not 0 <= anchor_index < len(frames):
        raise ValueError("anchor_index is outside the frame sequence")
    shapes = {frame.shape for frame in frames}
    if len(shapes) != 1 or len(next(iter(shapes))) != 3:
        raise ValueError("SAM 2 needs equally sized RGB frames")

    model, processor, dtype = _load(model_id, device)
    resolved = resolve_device(device)
    images = [Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB") for frame in frames]
    empty = np.zeros(frames[0].shape[:2], dtype=bool)
    result = [empty.copy() for _ in frames]

    try:
        import torch

        with _inference_lock, torch.inference_mode():
            session = processor.init_video_session(
                video=images,
                inference_device=resolved,
                inference_state_device="cpu",
                video_storage_device="cpu",
                dtype=dtype,
            )
            processor.add_inputs_to_inference_session(
                inference_session=session,
                frame_idx=anchor_index,
                obj_ids=1,
                input_boxes=[[[float(v) for v in box]]],
            )

            anchor = model(inference_session=session, frame_idx=anchor_index)
            result[anchor_index] = _output_mask(
                anchor, processor, session, dilation, min_share, max_share
            )

            if len(frames) > 1:
                for reverse in (False, True):
                    for output in model.propagate_in_video_iterator(
                        session,
                        start_frame_idx=anchor_index,
                        reverse=reverse,
                    ):
                        index = int(output.frame_idx)
                        if 0 <= index < len(result):
                            result[index] = _output_mask(
                                output,
                                processor,
                                session,
                                dilation,
                                min_share,
                                max_share,
                            )
    except Exception as exc:  # noqa: BLE001 - callers can safely use ordinary median
        raise Sam2Unavailable(f"SAM 2 не смог построить маски: {exc}") from exc
    return result


def lecturer_masks(
    frames: Sequence[np.ndarray],
    anchor_index: int,
    box: Box,
    model_id: str = DEFAULT_SAM2_MODEL,
    device: str = "auto",
    dilation: int = 9,
) -> list[np.ndarray]:
    """Segment and track the lecturer through a short sequence of frames.

    ``box`` is the lecturer rectangle on ``frames[anchor_index]``.  A lecturer
    should not cover most of the image, so oversized masks are rejected.
    """
    return _track_box_masks(
        frames,
        anchor_index,
        box,
        model_id=model_id,
        device=device,
        dilation=dilation,
        min_share=0.001,
        max_share=0.60,
    )


def segment_object(
    frame: np.ndarray,
    box: Box,
    model_id: str = DEFAULT_SAM2_MODEL,
    device: str = "auto",
) -> np.ndarray:
    """Segment one large object, such as a board or projected screen.

    SAM is prompted by the rough VLM rectangle.  Unlike lecturer tracking, a
    valid board is allowed to occupy nearly the whole frame.
    """
    return _track_box_masks(
        [frame],
        0,
        box,
        model_id=model_id,
        device=device,
        dilation=1,
        min_share=0.01,
        max_share=0.999,
    )[0]


def mask_bounds(
    mask: np.ndarray,
    min_area: float = 0.25,
    min_fill: float = 0.35,
    margin: int = 2,
) -> Box | None:
    """Return a tight, validated rectangle around a SAM object mask.

    ``min_area`` protects against SAM selecting a logo or one patch of writing;
    ``min_fill`` rejects sparse masks made of disconnected text strokes.  A
    tiny margin keeps antialiased board edges from being clipped.
    """
    values = np.asarray(mask, dtype=bool)
    if values.ndim != 2 or not values.any():
        return None
    height, width = values.shape
    ys, xs = np.nonzero(values)
    left = int(xs.min())
    top = int(ys.min())
    right = int(xs.max()) + 1
    bottom = int(ys.max()) + 1
    area = (right - left) * (bottom - top)
    if area / max(1, width * height) < min_area:
        return None
    if float(values[top:bottom, left:right].mean()) < min_fill:
        return None

    pad = max(0, int(margin))
    return (
        max(0, left - pad),
        max(0, top - pad),
        min(width, right + pad),
        min(height, bottom + pad),
    )


def masked_median(
    frames: Sequence[np.ndarray],
    masks: Sequence[np.ndarray] | None = None,
    chunk_rows: int = 128,
) -> np.ndarray:
    """Temporal RGB median, excluding every pixel marked in ``masks``.

    Rows are processed in chunks so fifteen 1600×900 frames do not turn into a
    several-hundred-megabyte temporary float array.  If a pixel is hidden in
    every frame, there is no real board pixel to recover; only that pixel falls
    back to the ordinary median.
    """
    if not frames:
        raise ValueError("at least one frame is required")
    stack = np.stack(frames).astype(np.uint8, copy=False)
    plain = np.median(stack, axis=0).astype(np.uint8)
    if masks is None:
        return plain

    mask_stack = np.stack(masks).astype(bool, copy=False)
    if mask_stack.shape != stack.shape[:3]:
        raise ValueError(
            f"mask shape {mask_stack.shape} does not match frames {stack.shape[:3]}"
        )
    if not mask_stack.any():
        return plain

    result = np.empty_like(plain)
    rows = stack.shape[1]
    for top in range(0, rows, max(1, int(chunk_rows))):
        bottom = min(rows, top + max(1, int(chunk_rows)))
        values = stack[:, top:bottom].astype(np.float32)
        values = np.where(mask_stack[:, top:bottom, :, None], np.nan, values)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            median = np.nanmedian(values, axis=0)
        fallback = plain[top:bottom]
        result[top:bottom] = np.where(np.isnan(median), fallback, median).astype(np.uint8)
    return result

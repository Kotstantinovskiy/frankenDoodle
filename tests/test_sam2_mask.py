from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from frankendoodle.video import cleanup, sam2_mask

BOARD = (245, 245, 240)
INK = (20, 20, 20)
PERSON = (40, 60, 90)


def frame(person: bool) -> np.ndarray:
    pixels = np.full((120, 200, 3), BOARD, dtype=np.uint8)
    pixels[55:60, 10:190] = INK
    if person:
        pixels[25:105, 75:125] = PERSON
    return pixels


def test_masked_median_ignores_a_person_present_in_the_majority():
    frames = [frame(True) for _ in range(6)] + [frame(False) for _ in range(3)]
    masks = [np.all(item == PERSON, axis=2) for item in frames]

    ordinary = sam2_mask.masked_median(frames)
    masked = sam2_mask.masked_median(frames, masks)

    assert ordinary[40, 100].tolist() == list(PERSON)
    assert masked[40, 100].tolist() == list(BOARD)
    assert masked[57, 100].tolist() == list(INK)


def test_pixel_hidden_in_every_frame_falls_back_to_ordinary_median():
    frames = [frame(True) for _ in range(5)]
    masks = [np.all(item == PERSON, axis=2) for item in frames]
    result = sam2_mask.masked_median(frames, masks, chunk_rows=17)
    assert result[40, 100].tolist() == list(PERSON)


def test_mask_bounds_follow_the_segmented_board_edge():
    mask = np.zeros((120, 200), dtype=bool)
    mask[18:104, 24:181] = True

    assert sam2_mask.mask_bounds(mask, margin=2) == (22, 16, 183, 106)


def test_mask_bounds_reject_a_small_or_fragmented_object():
    tiny = np.zeros((120, 200), dtype=bool)
    tiny[20:40, 30:60] = True
    assert sam2_mask.mask_bounds(tiny) is None

    sparse = np.zeros((120, 200), dtype=bool)
    sparse[10, 10] = True
    sparse[109, 189] = True
    assert sam2_mask.mask_bounds(sparse) is None


def test_median_patch_uses_sam_masks(tmp_path: Path, monkeypatch):
    positions = [True] * 6 + [False] * 3
    calls = {"index": 0, "sam": 0}

    def grab(_video, _time, out_png, _max_width=1600):
        Image.fromarray(frame(positions[calls["index"]])).save(out_png)
        calls["index"] += 1
        return out_png

    def segment(frames, anchor_index, box, **_kwargs):
        calls["sam"] += 1
        assert anchor_index == 4
        assert box == (70, 20, 130, 110)
        return [np.all(item == PERSON, axis=2) for item in frames]

    monkeypatch.setattr(cleanup, "grab_frame", grab)
    monkeypatch.setattr(sam2_mask, "lecturer_masks", segment)
    monkeypatch.setattr(sam2_mask, "available", lambda: True)
    image = tmp_path / "slide.png"
    anchor = frame(True)
    anchor[30, 72] = (7, 11, 13)  # внутри грубой рамки, но вне точной маски
    Image.fromarray(anchor).save(image)

    moved = cleanup.median_patch(
        Path("lecture.mp4"),
        100.0,
        image,
        (70, 20, 130, 110),
        tmp_path / "frames",
        count=9,
        sam_model="fake/sam",
    )

    result = np.asarray(Image.open(image))
    assert calls["sam"] == 1
    assert moved > cleanup.MOVED_ENOUGH
    assert result[40, 100].tolist() == list(BOARD)
    assert result[57, 100].tolist() == list(INK)
    assert result[30, 72].tolist() == [7, 11, 13]

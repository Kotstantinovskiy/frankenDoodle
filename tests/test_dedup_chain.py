from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from frankendoodle.ai.dedup import (
    chain_windows,
    compose_sheet,
    merge_slides,
    parse_groups,
    parse_review,
)
from frankendoodle.core.models import Slide


def make_slides(tmp_path: Path, count: int) -> list[Slide]:
    slides = []
    for i in range(1, count + 1):
        path = tmp_path / f"s{i}.png"
        Image.new("RGB", (200, 120), (250 - i, 250, 250)).save(path)
        slides.append(
            Slide(
                index=i,
                image=str(path),
                occurrences=[((i - 1) * 10.0, i * 10.0)],
                captured_at=i * 10.0 - 1.0,
                phash=f"{i:040x}",
            )
        )
    return slides


def test_sheet_puts_every_frame_on_one_canvas(tmp_path: Path):
    slides = make_slides(tmp_path, 4)
    sheet = compose_sheet([Path(s.image) for s in slides], tmp_path / "sheet.jpg", 300, 2)
    with Image.open(sheet) as img:
        assert img.width == 2 * 300 + 3 * 14
        assert img.height > 2 * 120


def test_sheet_survives_a_single_frame(tmp_path: Path):
    slides = make_slides(tmp_path, 1)
    sheet = compose_sheet([Path(slides[0].image)], tmp_path / "one.jpg", 200, 2)
    assert sheet.exists()


def test_parse_groups_reads_json():
    groups = parse_groups('{"groups": [{"same": [1, 2], "keep": 2}, {"same": [3], "keep": 3}]}', 3)
    assert groups == [([1, 2], 2), ([3], 3)]


def test_parse_groups_survives_markdown_and_chatter():
    raw = 'Конечно! Вот результат:\n```json\n{"groups": [{"same": [1,2,3], "keep": 3}]}\n```'
    assert parse_groups(raw, 3) == [([1, 2, 3], 3)]


def test_parse_groups_accepts_bare_lists():
    assert parse_groups('{"groups": [[1, 2], [3]]}', 3) == [([1, 2], 2), ([3], 3)]


def test_missing_frames_become_singletons():
    assert parse_groups('{"groups": [{"same": [1], "keep": 1}]}', 3) == [
        ([1], 1), ([2], 2), ([3], 3),
    ]


def test_frame_mentioned_twice_lands_in_one_group_only():
    groups = parse_groups('{"groups": [{"same": [1,2], "keep": 2}, {"same": [2,3], "keep": 3}]}', 3)
    assert groups == [([1, 2], 2), ([3], 3)]


def test_out_of_range_numbers_are_ignored():
    assert parse_groups('{"groups": [{"same": [1, 9], "keep": 9}]}', 2) == [([1], 1), ([2], 2)]


def test_garbage_answer_keeps_every_frame():
    assert parse_groups("не знаю", 3) == [([1], 1), ([2], 2), ([3], 3)]


def test_review_discards_only_explicit_non_material_frames():
    groups, discarded = parse_review(
        '{"discard": [2], "groups": [{"same": [1, 3], "keep": 3}]}', 3
    )
    assert discarded == {2}
    assert groups == [([1, 3], 3)]


def test_keep_outside_the_group_falls_back_to_the_last():
    assert parse_groups('{"groups": [{"same": [1, 2], "keep": 7}]}', 2) == [([1, 2], 2)]


def test_windows_overlap_by_one_frame(tmp_path: Path):
    slides = make_slides(tmp_path, 7)
    windows = chain_windows(slides, 4)
    assert [[s.index for s in window] for window in windows] == [[1, 2, 3, 4], [4, 5, 6, 7]]


def test_every_slide_appears_in_some_window(tmp_path: Path):
    slides = make_slides(tmp_path, 10)
    seen = {s.index for window in chain_windows(slides, 4) for s in window}
    assert seen == set(range(1, 11))


def test_single_frame_tail_is_not_asked_about_alone(tmp_path: Path):
    slides = make_slides(tmp_path, 4)
    windows = chain_windows(slides, 3)
    assert [[s.index for s in window] for window in windows] == [[1, 2, 3], [3, 4]]


def test_model_choice_selects_the_most_complete_frame(tmp_path: Path):
    slides = make_slides(tmp_path, 2)
    second_image = slides[1].image
    merged = merge_slides(slides, {(1, 2)}, preferred={2})
    assert len(merged) == 1
    assert merged[0].image == second_image
    assert merged[0].occurrences == [(0.0, 10.0), (10.0, 20.0)]


def test_without_a_hint_the_later_frame_wins(tmp_path: Path):
    slides = make_slides(tmp_path, 2)
    second_image = slides[1].image
    merged = merge_slides(slides, {(1, 2)})
    assert merged[0].image == second_image


def test_preferred_frame_wins_even_when_it_is_the_group_root(tmp_path: Path):
    slides = make_slides(tmp_path, 3)
    first_image = slides[0].image
    merged = merge_slides(slides, {(1, 2), (2, 3)}, preferred={1})
    assert len(merged) == 1
    assert merged[0].image == first_image


def test_the_later_hint_wins_when_windows_overlap(tmp_path: Path):
    slides = make_slides(tmp_path, 3)
    third_image = slides[2].image
    merged = merge_slides(slides, {(1, 2), (2, 3)}, preferred={2, 3})
    assert merged[0].image == third_image


def growing_board(tmp_path: Path, count: int) -> list[Slide]:
    slides = []
    for i in range(1, count + 1):
        pixels = np.full((240, 400), 240, dtype=np.uint8)
        pixels[: 8 * i, :] = 20
        path = tmp_path / f"g{i}.png"
        Image.fromarray(pixels).save(path)
        slides.append(
            Slide(
                index=i,
                image=str(path),
                occurrences=[((i - 1) * 10.0, i * 10.0)],
                captured_at=i * 10.0,
                phash=f"{i:040x}",
            )
        )
    return slides


def test_chain_of_same_answers_does_not_swallow_the_whole_lecture(tmp_path: Path):
    slides = growing_board(tmp_path, 12)
    same = {(left.index, right.index) for left, right in zip(slides, slides[1:])}
    merged = merge_slides(slides, same, drift_limit=0.02)
    assert len(merged) > 1
    assert sum(len(s.occurrences) for s in merged) == 12


def test_without_the_guard_everything_still_merges(tmp_path: Path):
    slides = growing_board(tmp_path, 12)
    same = {(left.index, right.index) for left, right in zip(slides, slides[1:])}
    assert len(merge_slides(slides, same, drift_limit=0.0)) == 1


def test_identical_frames_still_collapse(tmp_path: Path):
    slides = []
    for i in range(1, 6):
        path = tmp_path / f"d{i}.png"
        Image.fromarray(np.full((240, 400), 240, dtype=np.uint8)).save(path)
        slides.append(
            Slide(
                index=i,
                image=str(path),
                occurrences=[(i * 1.0, i + 1.0)],
                captured_at=float(i),
                phash="a" * 40,
            )
        )
    same = {(left.index, right.index) for left, right in zip(slides, slides[1:])}
    assert len(merge_slides(slides, same, drift_limit=0.02)) == 1

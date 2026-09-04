from __future__ import annotations

from pathlib import Path

from PIL import Image

from frankendoodle.core.config import Settings
from frankendoodle.ai.dedup_llm import (
    chain_windows,
    compose_sheet,
    deduplicate_with_llm,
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


class FakeClient:
    """Отвечает заранее заданными строками, запоминая, о чём спрашивали."""

    def __init__(self, answers: list[str]):
        self.answers = list(answers)
        self.calls: list[dict] = []

    def chat(self, messages, images=None, max_tokens=None, on_token=None) -> str:
        self.calls.append({"messages": messages, "images": list(images or [])})
        return self.answers.pop(0) if self.answers else "{}"

    def check(self) -> str:
        return "OK"


# --------------------------------------------------------------------------- #
# Сетка
# --------------------------------------------------------------------------- #
def test_sheet_puts_every_frame_on_one_canvas(tmp_path: Path):
    slides = make_slides(tmp_path, 4)
    sheet = compose_sheet([Path(s.image) for s in slides], tmp_path / "sheet.jpg", 300, 2)
    with Image.open(sheet) as img:
        # 2 колонки по 300 плюс промежутки
        assert img.width == 2 * 300 + 3 * 14
        assert img.height > 2 * 120


def test_sheet_survives_a_single_frame(tmp_path: Path):
    slides = make_slides(tmp_path, 1)
    sheet = compose_sheet([Path(slides[0].image)], tmp_path / "one.jpg", 200, 2)
    assert sheet.exists()


# --------------------------------------------------------------------------- #
# Разбор ответа
# --------------------------------------------------------------------------- #
def test_parse_groups_reads_json():
    groups = parse_groups('{"groups": [{"same": [1, 2], "keep": 2}, {"same": [3], "keep": 3}]}', 3)
    assert groups == [([1, 2], 2), ([3], 3)]


def test_parse_groups_survives_markdown_and_chatter():
    raw = 'Конечно! Вот результат:\n```json\n{"groups": [{"same": [1,2,3], "keep": 3}]}\n```'
    assert parse_groups(raw, 3) == [([1, 2, 3], 3)]


def test_parse_groups_accepts_bare_lists():
    assert parse_groups('{"groups": [[1, 2], [3]]}', 3) == [([1, 2], 2), ([3], 3)]


def test_missing_frames_become_singletons():
    """Потерять слайд хуже, чем не склеить дубль."""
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


# --------------------------------------------------------------------------- #
# Окна
# --------------------------------------------------------------------------- #
def test_windows_overlap_by_one_frame(tmp_path: Path):
    slides = make_slides(tmp_path, 7)
    windows = chain_windows(slides, 4)
    assert [[s.index for s in w] for w in windows] == [[1, 2, 3, 4], [4, 5, 6, 7]]


def test_every_slide_appears_in_some_window(tmp_path: Path):
    slides = make_slides(tmp_path, 10)
    seen = {s.index for window in chain_windows(slides, 4) for s in window}
    assert seen == set(range(1, 11))


def test_single_frame_tail_is_not_asked_about_alone(tmp_path: Path):
    slides = make_slides(tmp_path, 4)
    windows = chain_windows(slides, 3)
    assert [[s.index for s in w] for w in windows] == [[1, 2, 3], [3, 4]]


# --------------------------------------------------------------------------- #
# Склейка
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# Проход целиком
# --------------------------------------------------------------------------- #
def test_chain_merges_across_window_boundary(tmp_path: Path):
    """Группа, начавшаяся в конце окна, должна срастись с продолжением в следующем."""
    cfg = Settings(llm_dedup_window=3, doc_language="ru")
    slides = make_slides(tmp_path, 5)
    client = FakeClient(
        [
            '{"groups": [{"same": [1], "keep": 1}, {"same": [2, 3], "keep": 3}]}',
            '{"groups": [{"same": [1, 2], "keep": 2}, {"same": [3], "keep": 3}]}',
        ]
    )
    merged = deduplicate_with_llm(slides, client, cfg, tmp_path / "cache")
    # кадры 2,3,4 — один слайд: 3 и 4 связаны через общий кадр на стыке окон
    assert [s.index for s in merged] == [1, 2, 3]
    assert merged[1].occurrences == [(10.0, 20.0), (20.0, 30.0), (30.0, 40.0)]


def test_chain_asks_once_per_window(tmp_path: Path):
    cfg = Settings(llm_dedup_window=4)
    slides = make_slides(tmp_path, 7)
    client = FakeClient(["{}"] * 5)
    deduplicate_with_llm(slides, client, cfg, tmp_path / "cache")
    assert len(client.calls) == 2  # семь кадров — два окна, а не шесть пар
    assert all(len(call["images"]) == 1 for call in client.calls)


def test_chain_discards_a_frame_without_teaching_material(tmp_path: Path):
    slides = make_slides(tmp_path, 3)
    kept_images = [slides[0].image, slides[2].image]
    client = FakeClient(
        ['{"discard": [2], "groups": [{"same": [1], "keep": 1}, '
         '{"same": [3], "keep": 3}]}']
    )

    reviewed = deduplicate_with_llm(slides, client, Settings(), tmp_path / "cache")

    assert [slide.image for slide in reviewed] == kept_images
    assert [slide.index for slide in reviewed] == [1, 2]


def test_overlap_keeps_a_frame_when_discard_votes_disagree(tmp_path: Path):
    slides = make_slides(tmp_path, 5)
    shared_image = slides[2].image
    client = FakeClient(
        [
            '{"discard": [3], "groups": [{"same": [1], "keep": 1}, '
            '{"same": [2], "keep": 2}]}',
            '{"discard": [], "groups": [{"same": [1], "keep": 1}, '
            '{"same": [2], "keep": 2}, {"same": [3], "keep": 3}]}',
        ]
    )

    reviewed = deduplicate_with_llm(
        slides, client, Settings(llm_dedup_window=3), tmp_path / "cache"
    )

    assert shared_image in [slide.image for slide in reviewed]


def test_filter_still_runs_when_duplicate_merging_is_disabled(tmp_path: Path):
    slides = make_slides(tmp_path, 3)
    client = FakeClient(
        ['{"discard": [3], "groups": [{"same": [1, 2], "keep": 2}]}']
    )

    reviewed = deduplicate_with_llm(
        slides, client, Settings(llm_dedup=False), tmp_path / "cache"
    )

    assert len(reviewed) == 2
    assert reviewed[0].occurrences == [(0.0, 10.0)]
    assert reviewed[1].occurrences == [(10.0, 20.0)]


def test_chain_answer_is_cached(tmp_path: Path):
    cfg = Settings(llm_dedup_window=4)
    slides = make_slides(tmp_path, 4)
    client = FakeClient(['{"groups": [{"same": [1, 2], "keep": 2}]}'])
    first = deduplicate_with_llm(slides, client, cfg, tmp_path / "cache")

    again = FakeClient([])  # ни одного ответа: любой вызов сломает тест
    second = deduplicate_with_llm(make_slides(tmp_path, 4), again, cfg, tmp_path / "cache")
    assert not again.calls
    assert [s.index for s in second] == [s.index for s in first]


def test_dead_model_keeps_all_slides(tmp_path: Path):
    class Dead:
        def chat(self, *a, **k):
            raise RuntimeError("нет связи")

        def check(self):
            return "OK"

    cfg = Settings(llm_dedup_window=3)
    slides = make_slides(tmp_path, 4)
    merged = deduplicate_with_llm(slides, Dead(), cfg, tmp_path / "cache")
    assert len(merged) == 4


# --------------------------------------------------------------------------- #
# Ключи кэша
# --------------------------------------------------------------------------- #
def test_window_size_is_part_of_the_dedup_key():
    assert Settings(llm_dedup_window=4).dedup_key() != Settings(llm_dedup_window=6).dedup_key()


def test_window_size_does_not_invalidate_the_summaries():
    """Размер окна меняет сверку слайдов, но не конспект."""
    assert Settings(llm_dedup_window=4).llm_key() == Settings(llm_dedup_window=6).llm_key()


def test_detail_level_does_not_invalidate_visual_review():
    assert Settings(detail="brief").vision_key() == Settings(detail="detailed").vision_key()
    assert Settings(detail="brief").llm_key() != Settings(detail="detailed").llm_key()
    assert Settings(doc_language="ru").vision_key() != Settings(doc_language="en").vision_key()


def test_single_slide_is_returned_untouched(tmp_path: Path):
    slides = make_slides(tmp_path, 1)
    assert deduplicate_with_llm(slides, FakeClient([]), Settings(), tmp_path / "c") == slides


def test_preferred_frame_wins_even_when_it_is_the_group_root(tmp_path: Path):
    """Выбор представителя не должен зависеть от порядка обхода группы."""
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


# --------------------------------------------------------------------------- #
# Предохранитель против склейки всей лекции в один слайд
# --------------------------------------------------------------------------- #
def growing_board(tmp_path: Path, count: int) -> list[Slide]:
    """Доска, которую дописывают: каждый кадр чуть отличается от предыдущего,
    а первый и последний — уже совсем разные."""
    import numpy as np

    slides = []
    for i in range(1, count + 1):
        pixels = np.full((240, 400), 240, dtype=np.uint8)
        pixels[: 8 * i, :] = 20  # написанного становится больше
        path = tmp_path / f"g{i}.png"
        Image.fromarray(pixels).save(path)
        slides.append(
            Slide(index=i, image=str(path), occurrences=[((i - 1) * 10.0, i * 10.0)],
                  captured_at=i * 10.0, phash=f"{i:040x}")
        )
    return slides


def test_chain_of_same_answers_does_not_swallow_the_whole_lecture(tmp_path: Path):
    """Замер на 20 минутах у доски: модель на каждом окне отвечала «все четыре
    одинаковые», окна перекрываются на кадр — и 37 кадров схлопывались в 2."""
    slides = growing_board(tmp_path, 12)
    same = {(s.index, t.index) for s, t in zip(slides, slides[1:])}

    merged = merge_slides(slides, same, drift_limit=0.02)
    assert len(merged) > 1
    # интервалы никуда не делись
    assert sum(len(s.occurrences) for s in merged) == 12


def test_without_the_guard_everything_still_merges(tmp_path: Path):
    """Порог 0 отключает предохранитель — прежнее поведение сохраняется."""
    slides = growing_board(tmp_path, 12)
    same = {(s.index, t.index) for s, t in zip(slides, slides[1:])}
    assert len(merge_slides(slides, same, drift_limit=0.0)) == 1


def test_identical_frames_still_collapse(tmp_path: Path):
    """Предохранитель не должен мешать склеивать настоящие дубли."""
    import numpy as np

    slides = []
    for i in range(1, 6):
        path = tmp_path / f"d{i}.png"
        Image.fromarray(np.full((240, 400), 240, dtype=np.uint8)).save(path)
        slides.append(Slide(index=i, image=str(path), occurrences=[(i * 1.0, i + 1.0)],
                            captured_at=float(i), phash="a" * 40))
    same = {(s.index, t.index) for s, t in zip(slides, slides[1:])}
    assert len(merge_slides(slides, same, drift_limit=0.02)) == 1

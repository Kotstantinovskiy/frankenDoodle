from __future__ import annotations

from frankendoodle.core.models import Slide
from frankendoodle.render.slide_placement import (
    normalize_slide_markers,
    parse_figure_marker,
    parse_slide_marker,
    remove_markers,
)


def make_slide(index: int, _text: str = "") -> Slide:
    return Slide(index=index, image=f"/tmp/{index}.png")


def test_normalization_keeps_llm_position_and_caption():
    body = "Первый абзац.\n\n[[SLIDE:2|Схема цикла обучения агента]]\n\nВторой абзац."
    normalized = normalize_slide_markers(body, [make_slide(2, "Запасной текст")], "Обучение агента")
    assert normalized == body


def test_normalization_removes_duplicates_and_unknown_ids():
    body = "\n\n".join(
        [
            "Текст.",
            "[[SLIDE:2|Схема цикла обучения агента]]",
            "[[SLIDE:2|Повторная подпись]]",
            "[[SLIDE:99|Чужой слайд]]",
        ]
    )
    normalized = normalize_slide_markers(body, [make_slide(2, "Цикл обучения")])
    markers = [marker for line in normalized.splitlines() if (marker := parse_slide_marker(line))]
    assert markers == [(2, "Схема цикла обучения агента")]
    assert "99" not in normalized


def test_missing_markers_are_distributed_inside_notes_with_descriptive_captions():
    body = "Первый абзац.\n\nВторой абзац.\n\nТретий абзац."
    normalized = normalize_slide_markers(
        body,
        [
            make_slide(4, "Марковский процесс принятия решений"),
            make_slide(5, "Функция ценности состояния"),
        ],
    )
    lines = normalized.splitlines()
    markers = [parse_slide_marker(line) for line in lines if parse_slide_marker(line)]
    assert [marker[0] for marker in markers] == [4, 5]
    assert all(len(marker[1].split()) >= 2 for marker in markers)
    assert not normalized.startswith("[[SLIDE:")


def test_reference_only_slide_is_not_inserted_automatically():
    board = Slide(index=3, image="/tmp/3.png", is_reference_only=True)

    normalized = normalize_slide_markers("Текст про доску.", [board], "Доска")

    assert normalized == "Текст про доску."


def test_reference_only_slide_stays_where_the_writer_placed_it():
    board = Slide(index=3, image="/tmp/3.png", is_reference_only=True)
    body = "Текст.\n\n[[SLIDE:3|Сложный рисунок с доски]]"

    assert normalize_slide_markers(body, [board], "Доска") == body


def test_figure_marker_is_parsed_into_name_and_caption():
    marker = parse_figure_marker("[[FIGURE:sec002_fig1|Граф переходов автомата]]")

    assert marker == ("sec002_fig1", "Граф переходов автомата")


def test_figure_markers_are_removed_with_slide_markers():
    body = "До.\n\n[[FIGURE:sec002_fig1|Граф переходов]]\n\n[[SLIDE:1|Схема]]\n\nПосле."

    assert remove_markers(body) == "До.\n\nПосле."

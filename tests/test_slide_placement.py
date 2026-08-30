from __future__ import annotations

from frankendoodle.core.models import Slide
from frankendoodle.render.slide_placement import normalize_slide_markers, parse_slide_marker


def make_slide(index: int, _text: str = "") -> Slide:
    return Slide(index=index, image=f"/tmp/{index}.png")


def test_normalization_keeps_llm_position_and_caption():
    body = (
        "Первый абзац.\n\n"
        "[[SLIDE:2|Схема цикла обучения агента]]\n\n"
        "Второй абзац."
    )
    normalized = normalize_slide_markers(
        body, [make_slide(2, "Запасной текст")], "Обучение агента"
    )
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
    markers = [
        marker for line in normalized.splitlines() if (marker := parse_slide_marker(line))
    ]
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

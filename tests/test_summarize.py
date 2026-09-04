from __future__ import annotations

from frankendoodle.core.config import Settings
from frankendoodle.core.models import Section, Segment, Slide, Transcript
from frankendoodle.ai.summarize import (
    build_sections,
    parse_digest,
    parse_section_answer,
    summarize_sections,
)


def make_transcript(total_seconds: int = 600, step: int = 10) -> Transcript:
    return Transcript(
        segments=[
            Segment(start=t, end=t + step, text=f"фраза на {t} секунде " * 4)
            for t in range(0, total_seconds, step)
        ],
        language="ru",
    )


def test_sections_cover_whole_transcript():
    cfg = Settings(target_section_chars=800)
    transcript = make_transcript(1200)
    slides = [
        Slide(index=i, image=f"/tmp/s{i}.png", occurrences=[((i - 1) * 200.0, i * 200.0)])
        for i in range(1, 7)
    ]
    sections = build_sections(transcript, slides, cfg)

    assert sections
    joined = " ".join(s.transcript_text for s in sections)
    # ни одна фраза не потерялась
    for seg in transcript.segments:
        assert seg.text.strip() in joined


def test_speech_before_first_slide_is_not_lost():
    cfg = Settings()
    transcript = Transcript(
        segments=[Segment(start=0, end=30, text="вступление до первого слайда")]
        + [Segment(start=t, end=t + 10, text="основная часть") for t in range(60, 300, 10)]
    )
    slides = [Slide(index=1, image="/tmp/a.png", occurrences=[(50.0, 300.0)])]
    sections = build_sections(transcript, slides, cfg)
    assert "вступление до первого слайда" in " ".join(s.transcript_text for s in sections)


def test_sections_without_slides_fall_back_to_time_chunks():
    cfg = Settings(target_section_chars=500)
    sections = build_sections(make_transcript(600), [], cfg)
    assert len(sections) > 1
    assert all(s.slide_indices == [] for s in sections)


def test_old_cached_visual_text_fields_are_ignored_safely():
    slide = Slide.from_dict(
        {"index": 1, "image": "/tmp/a.png", "legacy_visual_text": "старый кэш"}
    )
    section = Section.from_dict(
        {
            "index": 1,
            "start": 0,
            "end": 1,
            "slide_indices": [1],
            "transcript_text": "текст",
            "legacy_slide_texts": ["старый кэш"],
        }
    )
    assert slide.image == "/tmp/a.png"
    assert section.transcript_text == "текст"


def test_tiny_section_is_merged_into_previous():
    cfg = Settings(target_section_chars=400, min_section_chars=300)
    transcript = Transcript(
        segments=[Segment(start=0, end=100, text="а" * 500), Segment(start=110, end=115, text="ок")]
    )
    slides = [
        Slide(index=1, image="/tmp/1.png", occurrences=[(0.0, 105.0)]),
        Slide(index=2, image="/tmp/2.png", occurrences=[(105.0, 120.0)]),
    ]
    sections = build_sections(transcript, slides, cfg)
    assert len(sections) == 1
    assert sections[0].slide_indices == [1, 2]


def test_parse_section_answer_extracts_title():
    raw = "TITLE: Признаки сходимости рядов\n\nТело конспекта с формулой $a_n$."
    section = Section(index=1, start=0, end=10, slide_indices=[], transcript_text="")
    title, body = parse_section_answer(raw, section)
    assert title == "Признаки сходимости рядов"
    assert body.startswith("Тело конспекта")


def test_parse_section_answer_demotes_top_headings():
    raw = "TITLE: Тест\n\n# Большой заголовок\n\nтекст"
    section = Section(index=1, start=0, end=10, slide_indices=[], transcript_text="")
    _, body = parse_section_answer(raw, section)
    assert "#### Большой заголовок" in body


def test_parse_section_answer_without_title_line():
    raw = "Просто текст без заголовка, довольно длинный."
    section = Section(index=1, start=0, end=10, slide_indices=[], transcript_text="")
    title, body = parse_section_answer(raw, section)
    assert title
    assert body == raw


def test_vllm_sections_can_run_concurrently(tmp_path):
    import threading
    import time

    class ConcurrentClient:
        def __init__(self):
            self.active = 0
            self.peak = 0
            self.lock = threading.Lock()

        def chat(self, messages, images=None, max_tokens=None, on_token=None):
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
            time.sleep(0.03)
            with self.lock:
                self.active -= 1
            return "TITLE: Раздел\n\nТекст раздела."

    sections = [
        Section(index=i, start=i, end=i + 1, slide_indices=[], transcript_text=f"текст {i}")
        for i in range(1, 5)
    ]
    client = ConcurrentClient()
    cfg = Settings(
        llm_backend="vllm",
        hf_model="google/gemma-4-31B-it",
        llm_concurrency=4,
    )
    result = summarize_sections(sections, [], client, cfg, tmp_path)
    assert client.peak == 4
    assert [section.index for section in result] == [1, 2, 3, 4]


def test_parse_digest():
    raw = """### TITLE
Числовые ряды

### ABSTRACT
Лекция про сходимость.
Второе предложение.

### OUTLINE
- Частичные суммы
- Признаки сходимости

### GLOSSARY
- **Ряд** — сумма бесконечной последовательности
- **Остаток** — хвост ряда
"""
    parsed = parse_digest(raw)
    assert parsed["title"] == "Числовые ряды"
    assert "сходимость" in parsed["abstract"]
    assert parsed["outline"] == ["Частичные суммы", "Признаки сходимости"]
    assert parsed["glossary"][0][0] == "Ряд"


def test_parse_digest_when_model_replaces_title_marker():
    """Частый случай: вместо строки «### TITLE» модель пишет само название."""
    raw = """### Числовые ряды и методы их анализа
### ABSTRACT
Лекция про сходимость.
### OUTLINE
- Признак сравнения
### GLOSSARY
- **Ряд** — сумма последовательности
"""
    parsed = parse_digest(raw)
    assert parsed["title"] == "Числовые ряды и методы их анализа"
    assert parsed["abstract"] == "Лекция про сходимость."
    assert parsed["outline"] == ["Признак сравнения"]
    assert parsed["glossary"] == [("Ряд", "сумма последовательности")]


def test_parse_digest_accepts_bold_and_russian_markers():
    raw = """**НАЗВАНИЕ:** Ряды
**АННОТАЦИЯ**
Про сходимость.
**ПЛАН**
- Пункт
"""
    parsed = parse_digest(raw)
    assert parsed["title"] == "Ряды"
    assert parsed["abstract"] == "Про сходимость."
    assert parsed["outline"] == ["Пункт"]


def test_parse_digest_survives_garbage():
    parsed = parse_digest("")
    assert parsed["title"] == ""
    assert parsed["outline"] == []


def test_glossary_keeps_hyphens_inside_terms():
    """Дефис внутри «$\\epsilon$-жадный подход» не должен резать термин."""
    raw = """### GLOSSARY
- **$\\epsilon$-жадный подход** — метод балансировки
- **Функция ценности $V^\\pi(s)$** — среднее значение
- Уравнение Беллмана - система уравнений
"""
    glossary = parse_digest(raw)["glossary"]
    assert glossary[0] == ("$\\epsilon$-жадный подход", "метод балансировки")
    assert glossary[1][0] == "Функция ценности $V^\\pi(s)$"
    assert glossary[2] == ("Уравнение Беллмана", "система уравнений")


def test_glossary_terms_lose_emphasis_markers():
    raw = "### GLOSSARY\n- **Термин** $x$ — определение\n"
    term, _ = parse_digest(raw)["glossary"][0]
    assert "*" not in term

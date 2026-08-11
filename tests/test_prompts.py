from __future__ import annotations

import pytest
from jinja2 import UndefinedError

from lecture2pdf import languages
from lecture2pdf.prompting import Prompts, available_languages, prompt_version

TEMPLATES = ("section.system", "section.user", "reduce.system", "reduce.user", "merge.system")

SECTION_CONTEXT = dict(
    index=3,
    total=40,
    start="0:12:00",
    end="0:18:30",
    slide_kind="vision",
    slide_refs=[
        {"index": 7, "image_number": 1, "ocr_text": "Признак Даламбера"},
        {"index": 9, "image_number": 2, "ocr_text": "Интегральный признак"},
    ],
    ocr_text="Признак Даламбера",
    transcript="речь лектора",
)


def render_all(language: str) -> dict[str, str]:
    prompts = Prompts(language)
    return {
        "section.system": prompts.render("section.system", detail="standard"),
        "section.user": prompts.render("section.user", **SECTION_CONTEXT),
        "reduce.system": prompts.render("reduce.system"),
        "reduce.user": prompts.render("reduce.user", source="a.mp4", duration="3 ч", digest="…"),
        "merge.system": prompts.render("merge.system"),
    }


@pytest.mark.parametrize("language", ["ru", "en"])
def test_native_languages_render_every_template(language: str):
    rendered = render_all(language)
    assert set(rendered) == set(TEMPLATES)
    assert all(text.strip() for text in rendered.values())
    assert Prompts(language).is_native


@pytest.mark.parametrize("language", [lang.code for lang in languages.DOCUMENT_LANGUAGES])
def test_every_document_language_renders(language: str):
    """Ни один язык из интерфейса не должен падать на отсутствующем шаблоне."""
    rendered = render_all(language)
    assert all(text.strip() for text in rendered.values())


def test_fallback_tells_the_model_which_language_to_write_in():
    system = Prompts("de").render("section.system", detail="standard")
    assert "German" in system and "Deutsch" in system
    assert not Prompts("de").is_native


def test_english_prompt_does_not_repeat_language_name():
    system = Prompts("en").render("section.system", detail="standard")
    assert "English (English)" not in system


def test_unknown_language_falls_back_to_english():
    prompts = Prompts("klingon")
    assert prompts.language.code == "en"
    assert prompts.render("section.system", detail="brief")


@pytest.mark.parametrize("detail", ["brief", "standard", "detailed"])
def test_detail_changes_the_instruction(detail: str):
    variants = {
        d: Prompts("ru").render("section.system", detail=d)
        for d in ("brief", "standard", "detailed")
    }
    assert len(set(variants.values())) == 3
    assert variants[detail]


def test_slide_kind_switches_the_note():
    prompts = Prompts("ru")
    vision = prompts.render("section.user", **{**SECTION_CONTEXT, "slide_kind": "vision"})
    none = prompts.render(
        "section.user",
        **{**SECTION_CONTEXT, "slide_kind": "none", "slide_refs": [], "ocr_text": ""},
    )
    assert "изображения слайдов" in vision
    assert "Слайда для этого фрагмента нет" in none
    assert "ID 7" in vision and "ID 9" in vision


@pytest.mark.parametrize("language", ["ru", "en"])
def test_section_prompt_requires_positioned_captioned_slide_markers(language):
    system = Prompts(language).render("section.system", detail="standard")
    assert "[[SLIDE:<ID>|<" in system
    assert "3" in system and "8" in system


def test_missing_variable_fails_loudly():
    """Опечатка в имени переменной должна падать, а не молча давать пустой промпт."""
    with pytest.raises(UndefinedError):
        Prompts("ru").render("section.user", index=1)


def test_prompt_version_tracks_template_contents(tmp_path):
    root = tmp_path / "prompts" / "en"
    root.mkdir(parents=True)
    (root / "x.j2").write_text("первый вариант", "utf-8")
    first = prompt_version(root.parent)
    (root / "x.j2").write_text("второй вариант", "utf-8")
    prompt_version.cache_clear()
    assert prompt_version(root.parent) != first


def test_available_languages_lists_template_folders():
    assert set(available_languages()) == set(languages.NATIVE_PROMPT_CODES)

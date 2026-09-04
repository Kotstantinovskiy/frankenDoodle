from __future__ import annotations

import pytest

from frankendoodle.core import languages


def test_document_languages_are_a_subset_of_speech_languages():
    speech = {lang.code for lang in languages.SPEECH_LANGUAGES}
    assert {lang.code for lang in languages.DOCUMENT_LANGUAGES} <= speech


@pytest.mark.parametrize("language", languages.DOCUMENT_LANGUAGES, ids=lambda l: l.code)
def test_every_document_language_has_a_full_label_set(language):
    """Язык в списке интерфейса без подписей дал бы документ вперемешку с английским."""
    table = languages.LABELS[language.code]
    assert set(table) == set(languages.LABEL_KEYS)
    assert all(value.strip() for value in table.values())


def test_unknown_language_gets_english_labels():
    assert languages.label("klingon", "glossary") == "Glossary"
    assert languages.label(None, "slide") == "Slide"


def test_labels_are_actually_translated():
    assert languages.label("ru", "glossary") == "Словарь терминов"
    assert languages.label("de", "abstract") == "Zusammenfassung"
    assert languages.label("fr", "slide") == "Diapositive"


def test_get_normalises_case_and_unknown_codes():
    assert languages.get("RU").code == "ru"
    assert languages.get(None).code == "en"
    assert languages.get("klingon").code == "en"


def test_polyglossia_names_are_set_for_document_languages():
    for language in languages.DOCUMENT_LANGUAGES:
        assert language.polyglossia


def test_duration_uses_units_of_the_document_language():
    seconds = 2 * 3600 + 15 * 60
    assert languages.format_duration(seconds, "ru") == "2 ч 15 мин"
    assert languages.format_duration(seconds, "en") == "2 h 15 min"
    assert languages.format_duration(seconds, "de") == "2 Std. 15 Min."
    # неизвестный язык не должен подмешивать русские единицы в документ
    assert languages.format_duration(seconds, "klingon") == "2 h 15 min"


def test_duration_drops_empty_leading_units():
    assert languages.format_duration(75, "en") == "1 min 15 s"
    assert languages.format_duration(9, "ru") == "9 с"

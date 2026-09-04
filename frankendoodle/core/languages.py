"""Языки: что предлагаем в интерфейсе, чем подписываем документ, что уходит в промпт.

Разделение намеренное:

* **язык речи** — один из 25 европейских языков Parakeet;
* **язык документа** — только те, для которых есть подписи разделов и, главное,
  чем их напечатать. DejaVu и штатные шрифты LaTeX закрывают латиницу,
  кириллицу и греческий; иероглифы набрать нечем, поэтому CJK здесь нет —
  лучше честно не предлагать, чем выдать PDF в квадратиках.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str
    native: str  # как язык называет себя сам — это и показываем в интерфейсе
    english: str  # как назвать его модели в промпте
    polyglossia: str = "english"  # имя языка для LaTeX-переносов


# --------------------------------------------------------------------------- #
# Каталог языков для речи и документов
# --------------------------------------------------------------------------- #
SPEECH_LANGUAGES: tuple[Language, ...] = (
    Language("ru", "Русский", "Russian", "russian"),
    Language("en", "English", "English", "english"),
    Language("uk", "Українська", "Ukrainian", "ukrainian"),
    Language("de", "Deutsch", "German", "german"),
    Language("fr", "Français", "French", "french"),
    Language("es", "Español", "Spanish", "spanish"),
    Language("it", "Italiano", "Italian", "italian"),
    Language("pt", "Português", "Portuguese", "portuguese"),
    Language("pl", "Polski", "Polish", "polish"),
    Language("cs", "Čeština", "Czech", "czech"),
    Language("nl", "Nederlands", "Dutch", "dutch"),
    Language("tr", "Türkçe", "Turkish", "turkish"),
    # остальные европейские: Parakeet их знает, поэтому в списке речи они нужны,
    # даже если конспект на них не пишется
    Language("sv", "Svenska", "Swedish", "swedish"),
    Language("da", "Dansk", "Danish", "danish"),
    Language("fi", "Suomi", "Finnish", "finnish"),
    Language("hu", "Magyar", "Hungarian", "magyar"),
    Language("ro", "Română", "Romanian", "romanian"),
    Language("sk", "Slovenčina", "Slovak", "slovak"),
    Language("sl", "Slovenščina", "Slovenian", "slovenian"),
    Language("hr", "Hrvatski", "Croatian", "croatian"),
    Language("et", "Eesti", "Estonian", "estonian"),
    Language("lv", "Latviešu", "Latvian", "latvian"),
    Language("lt", "Lietuvių", "Lithuanian", "lithuanian"),
    Language("mt", "Malti", "Maltese", "maltese"),
    Language("el", "Ελληνικά", "Greek", "greek"),
    Language("sr", "Српски", "Serbian", "serbian"),
    Language("bg", "Български", "Bulgarian", "bulgarian"),
    Language("be", "Беларуская", "Belarusian", "belarusian"),
    Language("kk", "Қазақша", "Kazakh", "russian"),
    Language("he", "עברית", "Hebrew", "hebrew"),
    Language("ar", "العربية", "Arabic", "arabic"),
    Language("hi", "हिन्दी", "Hindi", "hindi"),
    Language("ja", "日本語", "Japanese", "english"),
    Language("zh", "中文", "Chinese", "english"),
    Language("ko", "한국어", "Korean", "english"),
)

# Язык документа: подмножество, для которого есть подписи и подходящие шрифты
DOCUMENT_CODES = (
    "ru", "en", "uk", "de", "fr", "es", "it", "pt", "pl", "cs", "nl", "tr",
)

# Parakeet TDT 0.6B v3 обучен на 25 европейских языках.
PARAKEET_CODES = frozenset(
    {
        "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu",
        "it", "lt", "lv", "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
    }
)
PARAKEET_LANGUAGES = tuple(
    language for language in SPEECH_LANGUAGES if language.code in PARAKEET_CODES
)

BY_CODE = {lang.code: lang for lang in SPEECH_LANGUAGES}
DOCUMENT_LANGUAGES = tuple(BY_CODE[code] for code in DOCUMENT_CODES)

# У этих языков промпты написаны на них самих; для остальных берётся английский
# шаблон с указанием, на каком языке отвечать.
NATIVE_PROMPT_CODES = ("ru", "en")


def get(code: str | None) -> Language:
    return BY_CODE.get((code or "en").lower(), BY_CODE["en"])


def native_name(code: str | None) -> str:
    return get(code).native


# --------------------------------------------------------------------------- #
# Подписи в документе
# --------------------------------------------------------------------------- #
LABEL_KEYS = (
    "notes",
    "duration",
    "abstract",
    "contents",
    "outline",
    "glossary",
    "formulas",
    "slide",
    "generated",
)

LABELS: dict[str, dict[str, str]] = {
    "en": {
        "notes": "Video lecture notes",
        "duration": "Duration",
        "abstract": "Abstract",
        "contents": "Contents",
        "outline": "Lecture outline",
        "glossary": "Glossary",
        "formulas": "Key formulas",
        "slide": "Slide",
        "generated": "Generated locally",
    },
    "ru": {
        "notes": "Конспект видеолекции",
        "duration": "Длительность",
        "abstract": "Аннотация",
        "contents": "Содержание",
        "outline": "План лекции",
        "glossary": "Словарь терминов",
        "formulas": "Основные формулы",
        "slide": "Слайд",
        "generated": "Собрано локально",
    },
    "uk": {
        "notes": "Конспект відеолекції",
        "duration": "Тривалість",
        "abstract": "Анотація",
        "contents": "Зміст",
        "outline": "План лекції",
        "glossary": "Словник термінів",
        "formulas": "Основні формули",
        "slide": "Слайд",
        "generated": "Зібрано локально",
    },
    "de": {
        "notes": "Mitschrift der Videovorlesung",
        "duration": "Dauer",
        "abstract": "Zusammenfassung",
        "contents": "Inhalt",
        "outline": "Gliederung",
        "glossary": "Glossar",
        "formulas": "Wichtige Formeln",
        "slide": "Folie",
        "generated": "Lokal erstellt",
    },
    "fr": {
        "notes": "Notes de cours vidéo",
        "duration": "Durée",
        "abstract": "Résumé",
        "contents": "Sommaire",
        "outline": "Plan du cours",
        "glossary": "Glossaire",
        "formulas": "Formules principales",
        "slide": "Diapositive",
        "generated": "Généré localement",
    },
    "es": {
        "notes": "Apuntes de la videoclase",
        "duration": "Duración",
        "abstract": "Resumen",
        "contents": "Índice",
        "outline": "Esquema de la clase",
        "glossary": "Glosario",
        "formulas": "Fórmulas principales",
        "slide": "Diapositiva",
        "generated": "Generado localmente",
    },
    "it": {
        "notes": "Appunti della videolezione",
        "duration": "Durata",
        "abstract": "Sintesi",
        "contents": "Indice",
        "outline": "Struttura della lezione",
        "glossary": "Glossario",
        "formulas": "Formule principali",
        "slide": "Diapositiva",
        "generated": "Generato localmente",
    },
    "pt": {
        "notes": "Apontamentos da videoaula",
        "duration": "Duração",
        "abstract": "Resumo",
        "contents": "Índice",
        "outline": "Plano da aula",
        "glossary": "Glossário",
        "formulas": "Fórmulas principais",
        "slide": "Slide",
        "generated": "Gerado localmente",
    },
    "pl": {
        "notes": "Notatki z wykładu wideo",
        "duration": "Czas trwania",
        "abstract": "Streszczenie",
        "contents": "Spis treści",
        "outline": "Plan wykładu",
        "glossary": "Słownik pojęć",
        "formulas": "Najważniejsze wzory",
        "slide": "Slajd",
        "generated": "Wygenerowano lokalnie",
    },
    "cs": {
        "notes": "Poznámky k videopřednášce",
        "duration": "Délka",
        "abstract": "Abstrakt",
        "contents": "Obsah",
        "outline": "Osnova přednášky",
        "glossary": "Slovník pojmů",
        "formulas": "Klíčové vzorce",
        "slide": "Snímek",
        "generated": "Vytvořeno lokálně",
    },
    "nl": {
        "notes": "Aantekeningen videocollege",
        "duration": "Duur",
        "abstract": "Samenvatting",
        "contents": "Inhoud",
        "outline": "Opzet van het college",
        "glossary": "Begrippenlijst",
        "formulas": "Belangrijkste formules",
        "slide": "Dia",
        "generated": "Lokaal gegenereerd",
    },
    "tr": {
        "notes": "Video ders notları",
        "duration": "Süre",
        "abstract": "Özet",
        "contents": "İçindekiler",
        "outline": "Ders planı",
        "glossary": "Terimler sözlüğü",
        "formulas": "Temel formüller",
        "slide": "Slayt",
        "generated": "Yerel olarak oluşturuldu",
    },
}


def label(code: str | None, key: str) -> str:
    """Подпись раздела на языке документа; для неизвестного языка — английская."""
    table = LABELS.get((code or "en").lower(), LABELS["en"])
    return table.get(key) or LABELS["en"].get(key, key)


# --------------------------------------------------------------------------- #
# Длительность
# --------------------------------------------------------------------------- #
# Сокращения часов, минут и секунд. Для большинства языков подходит
# международное h/min/s, поэтому перечислены только отличия.
DURATION_UNITS: dict[str, tuple[str, str, str]] = {
    "en": ("h", "min", "s"),
    "ru": ("ч", "мин", "с"),
    "uk": ("год", "хв", "с"),
    "de": ("Std.", "Min.", "Sek."),
    "pl": ("godz.", "min", "s"),
    "nl": ("u", "min", "s"),
    "tr": ("sa", "dk", "sn"),
}


def format_duration(seconds: float, code: str | None = "en") -> str:
    """Длительность на языке документа.

    Отдельно от `utils.fmt_duration`: та обслуживает интерфейс, который
    всегда русский, а эта — сам документ.
    """
    hours, rest = divmod(int(max(0.0, seconds)), 3600)
    minutes, secs = divmod(rest, 60)
    h, m, s = DURATION_UNITS.get((code or "en").lower(), DURATION_UNITS["en"])
    if hours:
        return f"{hours} {h} {minutes} {m}"
    if minutes:
        return f"{minutes} {m} {secs} {s}"
    return f"{secs} {s}"

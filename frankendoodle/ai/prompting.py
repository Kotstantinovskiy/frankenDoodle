"""Загрузка промптов из Jinja2-шаблонов.

Шаблоны лежат в `frankendoodle/prompts/<язык>/*.j2` — их правят чаще всего
остального кода, и держать их в исходниках на Python неудобно.

Поиск идёт по цепочке `<язык>` → `en`, поэтому:

* для языков из `NATIVE_PROMPT_CODES` берётся промпт, написанный на этом языке;
* для всех прочих — английский шаблон, в который подставлено, на каком языке
  писать ответ. Чтобы завести родной промпт для нового языка, достаточно
  положить рядом папку с его кодом; править Python не нужно.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from ..core import languages

TEMPLATE_ROOT = Path(__file__).parents[1] / "prompts"
FALLBACK = "en"


def available_languages(root: Path = TEMPLATE_ROOT) -> list[str]:
    """Языки, для которых есть собственные шаблоны."""
    return sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob("*.j2")))


@functools.lru_cache(maxsize=8)
def prompt_version(root: Path = TEMPLATE_ROOT) -> str:
    """Отпечаток всех шаблонов.

    Входит в ключ кэша разделов: поправили формулировку в .j2 — конспект
    пересчитается, а не подтянется старый из кэша.
    """
    digest = hashlib.sha1()
    for path in sorted(root.rglob("*.j2")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


class Prompts:
    """Промпты для одного языка документа."""

    def __init__(self, language: str | None = None, root: Path = TEMPLATE_ROOT):
        self.language = languages.get(language)
        self.root = root
        search = [root / self.language.code]
        if self.language.code != FALLBACK:
            search.append(root / FALLBACK)
        self.env = Environment(
            loader=FileSystemLoader([str(p) for p in search]),
            autoescape=select_autoescape(enabled_extensions=(), default=False),
            undefined=StrictUndefined,  # опечатка в имени переменной должна падать сразу
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=False,
        )

    @property
    def is_native(self) -> bool:
        """True, если промпт написан на языке документа, а не подставлен в английский."""
        return (self.root / self.language.code).is_dir()

    def render(self, name: str, **context) -> str:
        template = self.env.get_template(f"{name}.j2")
        return template.render(
            language=self.language.code,
            language_native=self.language.native,
            language_english=self.language.english,
            **context,
        ).strip()

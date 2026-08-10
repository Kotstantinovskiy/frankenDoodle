"""Рендер LaTeX-формул в картинки через matplotlib mathtext.

Нужно для PDF-движка на ReportLab, который сам математику не умеет. mathtext
покрывает не весь LaTeX, поэтому здесь выстроена лесенка деградации:
исходная формула -> «причёсанная» -> построчная разбивка окружений -> текст.
Если у пользователя стоит tectonic, используется движок `latex` и весь этот
файл не задействуется вовсе.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("lecture2pdf.math")

_READY = False
_CACHE: dict[str, "MathImage | None"] = {}

ENV_RE = re.compile(r"\\(begin|end)\{(aligned|align\*?|gather\*?|split|cases|array)\}(\{[^}]*\})?")
UNSUPPORTED_ENV = re.compile(r"\\begin\{(pmatrix|bmatrix|vmatrix|matrix|Bmatrix)\}")


@dataclass
class MathImage:
    path: Path
    width: float  # пункты
    height: float
    depth: float  # насколько уходит ниже базовой линии


def _init() -> None:
    global _READY
    if _READY:
        return
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["mathtext.fontset"] = "stix"  # есть кириллица в \mathrm
    matplotlib.rcParams["mathtext.default"] = "it"
    _READY = True


# --------------------------------------------------------------------------- #
# Приведение LaTeX к тому, что понимает mathtext
# --------------------------------------------------------------------------- #
def _replace_braced(text: str, command: str, replacement: str) -> str:
    """`\\text{a b}` -> `\\mathrm{a\\ b}` с учётом вложенных скобок."""
    out = []
    i = 0
    token = "\\" + command + "{"
    while True:
        j = text.find(token, i)
        if j < 0:
            out.append(text[i:])
            break
        out.append(text[i:j])
        depth = 1
        k = j + len(token)
        start = k
        while k < len(text) and depth:
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
            k += 1
        body = text[start : k - 1]
        out.append("\\" + replacement + "{" + body.replace(" ", "\\ ") + "}")
        i = k
    return "".join(out)


# mathtext знает не все привычные сокращения LaTeX
ALIASES = {
    r"\le": r"\leq",
    r"\ge": r"\geq",
    r"\ne": r"\neq",
    r"\lt": "<",
    r"\gt": ">",
    r"\implies": r"\Rightarrow",
    r"\impliedby": r"\Leftarrow",
    r"\iff": r"\Leftrightarrow",
    r"\dots": r"\ldots",
    r"\bmod": r"\mathrm{mod}",
    r"\argmax": r"\mathrm{arg\,max}",
    r"\argmin": r"\mathrm{arg\,min}",
    r"\coloneqq": ":=",
    r"\varnothing": r"\emptyset",
    r"\lVert": r"\|",
    r"\rVert": r"\|",
    r"\lvert": "|",
    r"\rvert": "|",
}
_ALIAS_RE = re.compile(
    "|".join(re.escape(k) for k in sorted(ALIASES, key=len, reverse=True)) + r"(?![a-zA-Z])"
)


def sanitize(latex: str) -> str:
    s = latex.strip()
    s = s.replace("\\displaystyle", "").replace("\\textstyle", "").replace("\\limits", "")
    s = _ALIAS_RE.sub(lambda m: ALIASES[m.group(0)], s)
    s = re.sub(r"\\(?:label|tag|nonumber|notag)\{[^}]*\}", "", s)
    for command, replacement in (
        ("text", "mathrm"),
        ("textrm", "mathrm"),
        ("textbf", "mathbf"),
        ("textit", "mathit"),
        ("operatorname", "mathrm"),
        ("mathbfit", "mathbf"),
    ):
        s = _replace_braced(s, command, replacement)
    s = s.replace("\\%", "\\ \\%").replace("\\&", "\\ ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_environments(latex: str) -> list[str]:
    """Многострочные окружения -> отдельные строки (mathtext их не знает)."""
    if not ENV_RE.search(latex):
        return [latex]
    body = ENV_RE.sub("", latex)
    lines = [l.strip() for l in re.split(r"\\\\", body)]
    return [l.replace("&", " ") for l in lines if l.strip()]


def can_render(latex: str) -> bool:
    return UNSUPPORTED_ENV.search(latex) is None


# --------------------------------------------------------------------------- #
def render(latex: str, cache_dir: Path, fontsize: float = 11.0) -> MathImage | None:
    """Картинка формулы или None, если mathtext не справился."""
    key = hashlib.sha1(f"{latex}|{fontsize}".encode()).hexdigest()[:20]
    if key in _CACHE:
        return _CACHE[key]

    result = _render_uncached(latex, cache_dir, fontsize, key)
    _CACHE[key] = result
    return result


def _render_uncached(
    latex: str, cache_dir: Path, fontsize: float, key: str
) -> MathImage | None:
    _init()
    from matplotlib import mathtext
    from matplotlib.font_manager import FontProperties

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"m_{key}.png"
    prop = FontProperties(size=fontsize)

    for candidate in (latex.strip(), sanitize(latex)):
        if not candidate or not can_render(candidate):
            continue
        expr = f"${candidate}$"
        try:
            width, height, depth, _, _ = mathtext.MathTextParser("path").parse(
                expr, dpi=72, prop=prop
            )
            if not path.exists():
                mathtext.math_to_image(expr, str(path), prop=prop, dpi=320, format="png")
        except Exception as exc:  # noqa: BLE001 — падать из-за одной формулы нельзя
            log.debug("mathtext не осилил %r: %s", candidate[:60], exc)
            continue
        return MathImage(path=path, width=float(width), height=float(height), depth=float(depth))

    return None


def render_display(latex: str, cache_dir: Path, fontsize: float = 12.0) -> list[MathImage] | None:
    """Выключная формула: возвращает строки (окружения бьются построчно)."""
    lines = strip_environments(latex)
    images: list[MathImage] = []
    for line in lines:
        image = render(line, cache_dir, fontsize)
        if image is None:
            return None
        images.append(image)
    return images or None

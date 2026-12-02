"""Маленький парсер того подмножества Markdown, которое генерирует модель.

Полноценный markdown-движок здесь не нужен и даже вреден: нам важно ровно
одно — не потерять и не сломать формулы. Поэтому математика вырезается
первой, до всякого разбора выделений, а всё непонятное деградирует в текст.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .slide_placement import parse_figure_marker, parse_slide_marker


# --------------------------------------------------------------------------- #
# Инлайн
# --------------------------------------------------------------------------- #
@dataclass
class Run:
    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False
    math: bool = False


INLINE_CODE_PATTERN = r"(?P<code>`+)(?P<code_body>.+?)(?P=code)"
INLINE_MATH_PATTERN = (
    r"\\\((?P<math_paren>.+?)\\\)"
    # формула не начинается и не заканчивается пробелом — иначе «5 $ и 10 $»
    # из текста про деньги превращается в математику
    r"|(?<![\\$])\$(?P<math_dollar>(?:\\[^\n]|[^\s$\\])(?:\\.|[^$\\\n])*?)(?<!\s)\$(?!\$)"
)
_PROTECTED = re.compile(f"{INLINE_CODE_PATTERN}|{INLINE_MATH_PATTERN}", re.DOTALL)
_BOLD = re.compile(r"(?<!\*)\*\*(?P<b>[^*]+?)\*\*(?!\*)|__(?P<b2>[^_]+?)__")
_ITALIC = re.compile(r"(?<![\*\w])\*(?P<i>[^*\n]+?)\*(?!\*)|(?<![_\w])_(?P<i2>[^_\n]+?)_(?!\w)")


_PLACEHOLDER = "\x01"


def parse_inline(text: str) -> list[Run]:
    """Текст -> куски с флагами жирного, курсива, кода и формул.

    Формулы и код вырезаются первыми — внутри них разметку искать нельзя.
    Но и выбрасывать их из строки до разбора выделений тоже нельзя: модель
    постоянно пишет `**Функция ценности $V^\\pi(s)$**`, и если формула
    разрывает строку на части, звёздочки жирного оказываются в разных
    кусках и остаются в тексте как есть.

    Поэтому защищённые куски заменяются заполнителем той же длины: позиции
    сохраняются, разметка ищется по замаскированной строке, а флаги
    раскладываются обратно на исходные символы.
    """
    length = len(text)
    if not length:
        return []

    protected: dict[int, tuple[str, str, int]] = {}  # начало -> (вид, содержимое, конец)
    owner = [-1] * length  # к какому защищённому куску принадлежит символ
    masked = list(text)

    for match in _PROTECTED.finditer(text):
        if match.group("code_body") is not None:
            kind, body = "code", match.group("code_body")
        else:
            kind = "math"
            body = (match.group("math_paren") or match.group("math_dollar") or "").strip()
        protected[match.start()] = (kind, body, match.end())
        for i in range(match.start(), match.end()):
            owner[i] = match.start()
            masked[i] = _PLACEHOLDER

    bold = [False] * length
    italic = [False] * length
    drop = [False] * length

    for regex, first, second, flags in (
        (_BOLD, "b", "b2", bold),
        (_ITALIC, "i", "i2", italic),
    ):
        masked_text = "".join(masked)
        for match in regex.finditer(masked_text):
            group = first if match.group(first) is not None else second
            start, end = match.span(group)
            for i in range(start, end):
                flags[i] = True
            for i in (*range(match.start(), start), *range(end, match.end())):
                drop[i] = True
        # звёздочки жирного маскируем, чтобы курсив их не подобрал
        for i, dropped in enumerate(drop):
            if dropped:
                masked[i] = _PLACEHOLDER

    runs: list[Run] = []
    i = 0
    while i < length:
        if drop[i]:
            i += 1
            continue
        if owner[i] >= 0:
            kind, body, end = protected[owner[i]]
            if body:
                runs.append(
                    Run(
                        body,
                        bold=bold[i],
                        italic=italic[i],
                        code=kind == "code",
                        math=kind == "math",
                    )
                )
            i = end
            continue
        start = i
        while (
            i < length
            and owner[i] < 0
            and not drop[i]
            and bold[i] == bold[start]
            and italic[i] == italic[start]
        ):
            i += 1
        runs.append(Run(text[start:i], bold=bold[start], italic=italic[start]))

    return [r for r in runs if r.text]


# --------------------------------------------------------------------------- #
# Блоки
# --------------------------------------------------------------------------- #
@dataclass
class Heading:
    level: int
    runs: list[Run]


@dataclass
class Paragraph:
    runs: list[Run]


@dataclass
class ListItem:
    runs: list[Run]
    level: int = 0
    number: int | None = None


@dataclass
class ListBlock:
    items: list[ListItem] = field(default_factory=list)
    ordered: bool = False


@dataclass
class CodeBlock:
    text: str
    lang: str = ""


@dataclass
class MathBlock:
    latex: str


@dataclass
class TableBlock:
    header: list[list[Run]]
    rows: list[list[list[Run]]]


@dataclass
class Rule:
    pass


@dataclass
class SlideBlock:
    index: int
    caption: str


@dataclass
class FigureBlock:
    name: str
    caption: str


@dataclass
class QuoteBlock:
    """An aside set off by a vertical bar: `>` lines, e.g. an on-topic question from the audience."""

    blocks: list[Block]


Block = (
    Heading
    | Paragraph
    | ListBlock
    | CodeBlock
    | MathBlock
    | TableBlock
    | Rule
    | SlideBlock
    | FigureBlock
    | QuoteBlock
)

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET = re.compile(r"^(\s*)[-*+•]\s+(.*)$")
_ORDERED = re.compile(r"^(\s*)(\d+)[.)]\s+(.*)$")
_RULE = re.compile(r"^\s*([-*_])\1{2,}\s*$")
_FENCE = re.compile(r"^\s*```+\s*(\S*)\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")
_QUOTE_PREFIX = re.compile(r"^>\s?")
# `\[` и `\]` как границы выключной формулы; `\\[2pt]` (межстрочный интервал
# внутри матриц) под это не подпадает
_BRACKET_MATH = re.compile(r"(?<!\\)\\[\[\]]")


def _normalize_display_math(lines: list[str]) -> list[str]:
    r"""`\[ ... \]` -> `$$ ... $$`, не трогая содержимое код-блоков."""
    out: list[str] = []
    in_fence = False
    for line in lines:
        if _FENCE.match(line):
            in_fence = not in_fence
            out.append(line)
            continue
        out.append(line if in_fence else _BRACKET_MATH.sub("$$", line))
    return out


def parse_markdown(text: str) -> list[Block]:
    lines = _normalize_display_math((text or "").replace("\r\n", "\n").split("\n"))
    blocks: list[Block] = []
    para: list[str] = []
    i = 0

    def flush_para() -> None:
        if para:
            joined = " ".join(l.strip() for l in para).strip()
            if joined:
                blocks.append(Paragraph(parse_inline(joined)))
            para.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            flush_para()
            i += 1
            continue

        slide = parse_slide_marker(line)
        if slide:
            flush_para()
            blocks.append(SlideBlock(*slide))
            i += 1
            continue

        figure = parse_figure_marker(line)
        if figure:
            flush_para()
            blocks.append(FigureBlock(*figure))
            i += 1
            continue

        if stripped.startswith(">"):
            flush_para()
            quoted: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quoted.append(_QUOTE_PREFIX.sub("", lines[i].strip(), count=1))
                i += 1
            blocks.append(QuoteBlock(parse_markdown("\n".join(quoted))))
            continue

        fence = _FENCE.match(line)
        if fence:
            flush_para()
            lang = fence.group(1)
            i += 1
            body: list[str] = []
            while i < len(lines) and not _FENCE.match(lines[i]):
                body.append(lines[i])
                i += 1
            i += 1
            blocks.append(CodeBlock("\n".join(body), lang))
            continue

        # Выключная формула посреди строки: модель постоянно пишет
        # «...по формуле: $$x = y$$ где ...». Разворачиваем её в отдельные
        # строки, иначе она не блок и не инлайн — уедет в текст как есть,
        # а разбор выделений по дороге съест подчёркивания в индексах.
        if "$$" in stripped and not stripped.startswith("$$"):
            lines[i : i + 1] = _split_display_line(line)
            continue

        if stripped.startswith("$$"):
            flush_para()
            rest = stripped[2:]
            if "$$" in rest:
                # однострочная формула; текст после закрывающего `$$`
                # («$$x=1$$, где ...») — обычная строка, а не часть формулы
                inner, _, tail = rest.partition("$$")
                if inner.strip():
                    blocks.append(MathBlock(inner.strip()))
                if tail.strip():
                    lines[i] = tail.lstrip()
                    continue
                i += 1
                continue
            body = [rest] if rest else []
            i += 1
            while i < len(lines) and "$$" not in lines[i]:
                body.append(lines[i])
                i += 1
            if i < len(lines):
                before, _, after = lines[i].partition("$$")
                if before.strip():
                    body.append(before)
                if after.strip():
                    lines[i] = after.lstrip()
                else:
                    i += 1
            latex = "\n".join(body).strip()
            if latex:
                blocks.append(MathBlock(latex))
            continue

        if _RULE.match(line):
            flush_para()
            blocks.append(Rule())
            i += 1
            continue

        heading = _HEADING.match(line)
        if heading:
            flush_para()
            blocks.append(Heading(len(heading.group(1)), parse_inline(heading.group(2).strip())))
            i += 1
            continue

        # таблица: строка с | и следующая строка-разделитель
        if "|" in stripped and i + 1 < len(lines) and _TABLE_SEP.match(lines[i + 1]):
            flush_para()
            header = _table_row(stripped)
            i += 2
            rows = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_table_row(lines[i].strip()))
                i += 1
            blocks.append(TableBlock(header, rows))
            continue

        if _BULLET.match(line) or _ORDERED.match(line):
            flush_para()
            block, i = _parse_list(lines, i)
            blocks.append(block)
            continue

        para.append(line)
        i += 1

    flush_para()
    return [_promote_lead(block) for block in blocks]


def _promote_lead(block: Block) -> Block:
    """Абзац целиком из жирного — это подзаголовок, а не абзац.

    Модель постоянно пишет `**Функции ценности:**` отдельной строкой. Как
    абзац такая строка ничем не удерживается и остаётся внизу страницы, а
    текст к ней уезжает на следующую. Как заголовок она подчиняется общим
    правилам вёрстки и переносится вместе с содержимым.
    """
    if not isinstance(block, Paragraph) or not block.runs:
        return block
    if not all(run.bold or not run.text.strip() for run in block.runs):
        return block
    text = "".join(run.text for run in block.runs).strip()
    if not text or len(text) > 90 or text.endswith((".", "!", "?")):
        return block
    return Heading(
        5, [Run(run.text, italic=run.italic, math=run.math, code=run.code) for run in block.runs]
    )


def _split_display_line(line: str) -> list[str]:
    """`текст $$формула$$ хвост` -> три отдельных блока."""
    head, _, rest = line.partition("$$")
    body, closing, tail = rest.partition("$$")
    out: list[str] = []
    if head.strip():
        out += [head.rstrip(), ""]
    if closing:
        out += ["$$" + body.strip() + "$$", ""]
        if tail.strip():
            out.append(tail.lstrip())
    else:
        # формула открылась и продолжается на следующих строках
        out.append("$$" + body)
    return out


def _split_cells(line: str) -> list[str]:
    """Ячейки таблицы: `|` внутри формулы или кода — не разделитель.

    В математических лекциях `$|x|$` и `$\\|w\\|$` в таблицах — норма;
    наивный `split("|")` разваливал такую ячейку на несколько и терял хвост
    строки. Вне формулы `\\|` — экранированная вертикальная черта.
    """
    cells: list[str] = []
    cur: list[str] = []
    in_math = in_code = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and i + 1 < len(line):
            nxt = line[i + 1]
            if not in_math and not in_code and nxt == "|":
                cur.append("|")
            else:
                cur.append(ch + nxt)
            i += 2
            continue
        if ch == "`" and not in_math:
            in_code = not in_code
        elif ch == "$" and not in_code:
            in_math = not in_math
        elif ch == "|" and not in_math and not in_code:
            cells.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    cells.append("".join(cur))
    return cells


def _table_row(line: str) -> list[list[Run]]:
    cells = _split_cells(line.strip())
    # ведущая и замыкающая `|` дают пустые крайние ячейки
    if cells and not cells[0].strip():
        cells = cells[1:]
    if cells and not cells[-1].strip():
        cells = cells[:-1]
    return [parse_inline(c.strip()) for c in cells]


def _parse_list(lines: list[str], i: int) -> tuple[ListBlock, int]:
    ordered = bool(_ORDERED.match(lines[i]))
    block = ListBlock(ordered=ordered)
    while i < len(lines):
        line = lines[i]
        bullet = _BULLET.match(line)
        order = _ORDERED.match(line)
        if bullet:
            indent, body = bullet.group(1), bullet.group(2)
            block.items.append(ListItem(parse_inline(body), level=min(2, len(indent) // 2)))
        elif order:
            indent, num, body = order.group(1), order.group(2), order.group(3)
            block.items.append(
                ListItem(parse_inline(body), level=min(2, len(indent) // 2), number=int(num))
            )
        elif (
            line.strip()
            and line.startswith(("  ", "\t"))
            and block.items
            # выключная формула или код с отступом внутри списка — это не
            # продолжение пункта: проглотив их сюда, мы потеряли бы формулу,
            # потому что разбор инлайна `$$` не понимает
            and not line.strip().startswith(("$$", "```", "\\["))
        ):
            block.items[-1].runs.extend(parse_inline(" " + line.strip()))
        else:
            break
        i += 1
    return block, i

"""Генерация .tex из документа + компиляция в PDF (tectonic / xelatex).

Этот путь даёт настоящую LaTeX-типографику формул: matrix, align, cases —
всё, что mathtext не умеет. Включается автоматически, если в системе есть
компилятор.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path

from .. import languages
from ..config import Settings
from ..models import LectureDoc
from ..utils import fmt_ts, which
from .markdown_ast import (
    Block,
    CodeBlock,
    Heading,
    ListBlock,
    MathBlock,
    Paragraph as MdParagraph,
    Rule,
    Run,
    TableBlock,
    parse_inline,
    parse_markdown,
)

log = logging.getLogger("lecture2pdf.latex")

# команды, которым нечего делать в тексте, приехавшем из модели
FORBIDDEN = re.compile(
    r"\\(?:input|include|write\d*|immediate|openout|openin|catcode|def|let|usepackage|"
    r"documentclass|newcommand|renewcommand|csname|expandafter|read\d*|shipout)"
    r"(?![a-zA-Z])"
)

DISPLAY_ENVS = ("align", "align*", "gather", "gather*", "equation", "equation*", "multline")

ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def esc(text: str) -> str:
    return "".join(ESCAPES.get(ch, ch) for ch in text)


def clean_math(latex: str) -> str:
    """Убираем то, что не должно попадать в компилируемый документ."""
    return FORBIDDEN.sub("", latex).replace("\r", "")


def compiler() -> tuple[str, str] | None:
    """(binary, kind) или None."""
    for name in ("tectonic", "xelatex", "lualatex"):
        if which(name):
            return name, name
    return None


def available() -> bool:
    return compiler() is not None


# --------------------------------------------------------------------------- #
def _font_dir() -> Path | None:
    try:
        import matplotlib
    except ImportError:
        return None
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return path if (path / "DejaVuSerif.ttf").exists() else None


PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage{amsmath,amssymb,amsfonts,mathtools}
\usepackage{graphicx}
\usepackage{geometry}
\geometry{a4paper,left=20mm,right=20mm,top=22mm,bottom=20mm}
\usepackage{enumitem}
\setlist{nosep,leftmargin=1.4em}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{xcolor}
\definecolor{accent}{HTML}{1F4E79}
\definecolor{muted}{HTML}{666666}
\usepackage{fancyhdr}
%% nobottomtitles* не даёт заголовку раздела встать в самом низу страницы,
%% оставив весь текст на следующей
\usepackage[nobottomtitles*]{titlesec}
\usepackage{needspace}
\usepackage{fancyvrb}
\usepackage[hidelinks,bookmarksnumbered]{hyperref}
%(fonts)s
%(language)s
\titleformat{\section}{\normalfont\Large\bfseries\color{accent}}{\thesection}{0.7em}{}
\titleformat{\subsection}{\normalfont\large\bfseries}{\thesubsection}{0.6em}{}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\footnotesize\color{muted}%(header)s}
\fancyfoot[R]{\footnotesize\color{muted}\thepage}
\renewcommand{\headrulewidth}{0.2pt}
\setlength{\parskip}{0.45em}
\setlength{\parindent}{0pt}
\setcounter{tocdepth}{2}
\setcounter{secnumdepth}{1}
"""

FONT_BLOCK = r"""\usepackage{fontspec}
\setmainfont{DejaVuSerif}[Path=%(dir)s/,Extension=.ttf,UprightFont=*,BoldFont=*-Bold,ItalicFont=*-Italic,BoldItalicFont=*-BoldItalic]
\setsansfont{DejaVuSans}[Path=%(dir)s/,Extension=.ttf,UprightFont=*,BoldFont=*-Bold,ItalicFont=*-Oblique,BoldItalicFont=*-BoldOblique]
\setmonofont{DejaVuSansMono}[Path=%(dir)s/,Extension=.ttf,UprightFont=*,BoldFont=*-Bold,Scale=0.88]
"""

LANG_BLOCK = r"""\usepackage{polyglossia}
\setmainlanguage{%(main)s}
%(other)s"""


def language_block(language: languages.Language) -> str:
    """Переносы и типографика на языке документа."""
    other = "" if language.polyglossia == "english" else "\\setotherlanguage{english}"
    return LANG_BLOCK % {"main": language.polyglossia, "other": other}


class LatexRenderer:
    def __init__(self, doc: LectureDoc, cfg: Settings, images: dict[int, str] | None = None):
        self.doc = doc
        self.cfg = cfg
        self.language = languages.get(cfg.doc_language)
        # пути к картинкам для \includegraphics: подставляются ASCII-имена,
        # потому что рабочая папка легко содержит пробелы и кириллицу
        self.images = images or {}

    def t(self, key: str) -> str:
        return languages.label(self.cfg.doc_language, key)

    # ---- документ ----
    def build_tex(self) -> str:
        font_dir = _font_dir()
        fonts = FONT_BLOCK % {"dir": font_dir.as_posix()} if font_dir else ""
        header = esc(self.doc.title[:80])
        preamble = PREAMBLE % {
            "fonts": fonts,
            "language": language_block(self.language),
            "header": header,
        }

        parts = [preamble, "\\begin{document}", self._title_page()]
        if self.doc.abstract:
            parts.append(
                "\\section*{%s}\n%s"
                % (self.t("abstract"), self._markdown(self.doc.abstract))
            )
        parts.append("\\tableofcontents\n\\clearpage")
        if self.doc.outline:
            parts.append(
                "\\section*{%s}\n\\begin{itemize}\n%s\n\\end{itemize}"
                % (
                    self.t("outline"),
                    "\n".join(f"  \\item {self._inline(item)}" for item in self.doc.outline),
                )
            )
        parts.append(self._sections())
        parts.append(self._back_matter())
        parts.append("\\end{document}")
        return "\n\n".join(p for p in parts if p)

    def _title_page(self) -> str:
        return (
            "\\begin{titlepage}\n\\centering\n\\vspace*{5cm}\n"
            f"{{\\color{{accent}}\\Huge\\bfseries {esc(self.doc.title)}\\par}}\n"
            "\\vspace{1cm}\n"
            f"{{\\large {self.t('notes')}\\par}}\n"
            "\\vspace{0.4cm}\n"
            f"{{\\color{{muted}} {esc(self.doc.source_name)}\\par}}\n"
            f"{{\\color{{muted}} {self.t('duration')}: "
            f"{esc(languages.format_duration(self.doc.duration, self.cfg.doc_language))}\\par}}\n"
            "\\vfill\n"
            f"{{\\small\\color{{muted}} ASR: {esc(self.cfg.asr_model_id)}\\\\ "
            f"LLM: {esc(self.cfg.llm_model_id)}\\par}}\n"
            "\\end{titlepage}"
        )

    def _sections(self) -> str:
        out = []
        for section in self.doc.sections:
            # заголовок, слайд и первые строки текста должны начинаться вместе,
            # иначе раздел открывается картинкой в подвале страницы
            out.append("\\Needspace{0.42\\textheight}")
            # в заголовке попадаются формулы; в оглавление и закладки PDF
            # уходит вариант без разметки
            out.append(
                f"\\section[{self._plain(section.title)}]"
                f"{{{self._inline(section.title)}}}"
            )
            if self.cfg.include_timecodes:
                out.append(
                    "{\\small\\color{muted} %s\\,--\\,%s\\par}"
                    % (fmt_ts(section.start, True), fmt_ts(section.end, True))
                )
            if self.cfg.include_slides_in_pdf:
                slides = [
                    self.doc.slide_by_index(i) for i in section.slide_indices
                ]
                slides = [s for s in slides if s and Path(s.image).exists()]
                if slides:
                    out.append(self._figures(slides))
            out.append(self._markdown(section.body_md))
        return "\n\n".join(out)

    def _caption(self, slide) -> str:
        # Без таймкодов: у раздела уже есть свой интервал в заголовке, а три
        # момента показа под каждой картинкой — шум, который читать незачем.
        return esc(self.t("slide") + " " + str(slide.index))

    def _figures(self, slides: list) -> str:
        """Слайды в ряд по два: стопкой они занимают всю страницу и выдавливают текст."""
        if len(slides) == 1:
            path = self.images.get(slides[0].index, Path(slides[0].image).as_posix())
            return (
                "\\begin{center}\n"
                "\\includegraphics[width=0.70\\linewidth,height=0.26\\textheight,"
                f"keepaspectratio]{{{path}}}\\\\\n"
                f"{{\\small\\color{{muted}} {self._caption(slides[0])}}}\n"
                "\\end{center}"
            )

        cells = []
        for slide in slides:
            path = self.images.get(slide.index, Path(slide.image).as_posix())
            cells.append(
                "\\begin{minipage}[t]{0.48\\linewidth}\\centering\n"
                "\\includegraphics[width=\\linewidth,height=0.20\\textheight,"
                f"keepaspectratio]{{{path}}}\\\\\n"
                f"{{\\scriptsize\\color{{muted}} {self._caption(slide)}}}\n"
                "\\end{minipage}"
            )

        rows = [
            "\\hfill".join(cells[i : i + 2]) for i in range(0, len(cells), 2)
        ]
        return "\\begin{center}\n" + "\\\\[0.6em]\n".join(rows) + "\n\\end{center}"

    def _back_matter(self) -> str:
        out = []
        if self.doc.glossary:
            out.append("\\clearpage\n\\section*{%s}" % self.t("glossary"))
            out.append("\\addcontentsline{toc}{section}{%s}" % self.t("glossary"))
            out.append("\\begin{description}[style=nextline]")
            for term, definition in self.doc.glossary:
                # термин тоже разметка: в нём попадаются формулы
                out.append(f"  \\item[{{{self._inline(term)}}}] {self._inline(definition)}")
            out.append("\\end{description}")
        if self.doc.key_formulas:
            out.append("\\section*{%s}" % self.t("formulas"))
            out.append(
                "\\addcontentsline{toc}{section}{%s}" % self.t("formulas")
            )
            for latex in self.doc.key_formulas:
                out.append(self._display_math(latex))
        return "\n".join(out)

    # ---- markdown -> latex ----
    def _markdown(self, text: str) -> str:
        blocks = parse_markdown(text)
        chunks: list[str] = []
        for i, block in enumerate(blocks):
            rendered = self._block(block)
            if not rendered:
                continue
            # «Функция ценности задаётся так:» и формула под ней — одно целое;
            # разрыв страницы между ними читается как потерянный кусок
            following = blocks[i + 1] if i + 1 < len(blocks) else None
            if (
                isinstance(block, MdParagraph)
                and isinstance(following, (MathBlock, ListBlock))
                and rendered.rstrip().endswith(":")
            ):
                rendered += "\n\\nopagebreak[4]"
            chunks.append(rendered)
        return "\n\n".join(chunks)

    def _block(self, block: Block) -> str:
        if isinstance(block, Heading):
            command = "subsection" if block.level <= 4 else "subsubsection"
            # без запаса заголовок остаётся внизу страницы, а текст к нему
            # уезжает на следующую
            return f"\\Needspace{{5\\baselineskip}}\n\\{command}*{{{self._runs(block.runs)}}}"
        if isinstance(block, MdParagraph):
            return self._runs(block.runs)
        if isinstance(block, ListBlock):
            env = "enumerate" if block.ordered else "itemize"
            items = "\n".join(f"  \\item {self._runs(i.runs)}" for i in block.items)
            return f"\\begin{{{env}}}\n{items}\n\\end{{{env}}}"
        if isinstance(block, CodeBlock):
            return f"\\begin{{Verbatim}}[fontsize=\\small]\n{block.text}\n\\end{{Verbatim}}"
        if isinstance(block, MathBlock):
            return self._display_math(block.latex)
        if isinstance(block, TableBlock):
            return self._table(block)
        if isinstance(block, Rule):
            return "\\begin{center}\\rule{0.5\\linewidth}{0.4pt}\\end{center}"
        return ""

    def _display_math(self, latex: str) -> str:
        body = clean_math(latex).strip()
        if not body:
            return ""
        stripped = body.lstrip()
        for env in DISPLAY_ENVS:
            if stripped.startswith(f"\\begin{{{env}}}"):
                return body
        return f"\\[\n{body}\n\\]"

    def _runs(self, runs: list[Run]) -> str:
        out = []
        for run in runs:
            if run.math:
                out.append(f"${clean_math(run.text)}$")
            elif run.code:
                out.append(f"\\texttt{{{esc(run.text)}}}")
            else:
                text = esc(run.text)
                if run.bold:
                    text = f"\\textbf{{{text}}}"
                if run.italic:
                    text = f"\\emph{{{text}}}"
                out.append(text)
        return "".join(out)

    def _inline(self, text: str) -> str:
        return self._runs(parse_inline(text))

    def _plain(self, text: str) -> str:
        """Заголовок без разметки — для оглавления и закладок PDF.

        Формулы там не нужны и вредны: hyperref кладёт эту строку в закладки,
        а экранирование превратило бы `\\epsilon` в `\\textbackslash{}epsilon`.
        """
        parts = []
        for run in parse_inline(text):
            parts.append(re.sub(r"[\\{}$]", "", run.text) if run.math else run.text)
        return esc("".join(parts))

    def _table(self, block: TableBlock) -> str:
        columns = max(1, len(block.header))
        spec = "".join(["p{%.3f\\linewidth}" % (0.95 / columns)] * columns)
        lines = [f"\\begin{{center}}\\small\n\\begin{{tabular}}{{{spec}}}", "\\toprule"]
        lines.append(" & ".join(self._runs(c) for c in block.header) + " \\\\")
        lines.append("\\midrule")
        for row in block.rows:
            cells = [self._runs(c) for c in row[:columns]]
            cells += [""] * (columns - len(cells))
            lines.append(" & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}\\end{center}"]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
def compile_pdf(tex_path: Path, out_dir: Path, timeout: float = 600.0) -> Path:
    found = compiler()
    if not found:
        raise RuntimeError("Не найден LaTeX-компилятор (tectonic / xelatex)")
    binary, _ = found
    out_dir.mkdir(parents=True, exist_ok=True)

    if binary == "tectonic":
        cmd = [
            binary,
            "--outdir",
            str(out_dir),
            "--keep-logs",
            "--chatter",
            "minimal",
            str(tex_path),
        ]
    else:
        cmd = [
            binary,
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={out_dir}",
            str(tex_path),
        ]

    last_error = ""
    runs = 1 if binary == "tectonic" else 2  # tectonic сам гоняет столько проходов, сколько нужно
    for _ in range(runs):
        proc = subprocess.run(
            cmd, capture_output=True, text=True, errors="replace", timeout=timeout
        )
        last_error = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0:
            raise RuntimeError(_latex_error(last_error))

    pdf = out_dir / (tex_path.stem + ".pdf")
    if not pdf.exists():
        raise RuntimeError(f"Компилятор отработал, но PDF не появился:\n{last_error[-1500:]}")
    return pdf


def _latex_error(text: str) -> str:
    lines = text.splitlines()
    interesting = [l for l in lines if l.startswith("!") or "error" in l.lower()]
    tail = interesting[-12:] or lines[-25:]
    return "LaTeX не собрался:\n" + "\n".join(tail)


def stage_images(doc: LectureDoc, work_dir: Path) -> dict[int, str]:
    """Копирует слайды под ASCII-именами рядом с .tex.

    Рабочая папка называется по имени видеофайла, а он вполне может быть
    «Лекция 3.mp4» — пробелы и кириллица в аргументе \\includegraphics ломают
    сборку. Относительные ASCII-имена снимают вопрос целиком.
    """
    image_dir = work_dir / "img"
    image_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[int, str] = {}
    for slide in doc.slides:
        source = Path(slide.image)
        if not source.exists():
            continue
        target = image_dir / f"slide_{slide.index:03d}{source.suffix.lower()}"
        if not target.exists() or target.stat().st_mtime < source.stat().st_mtime:
            shutil.copyfile(source, target)
        mapping[slide.index] = f"img/{target.name}"
    return mapping


def render_pdf(doc: LectureDoc, cfg: Settings, out_path: Path, work_dir: Path) -> tuple[Path, Path]:
    """Возвращает (pdf, tex)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    images = stage_images(doc, work_dir)
    # имя .tex держим ASCII: заголовок лекции в имени файла компилятору ни к чему
    tex_path = work_dir / "document.tex"
    tex_path.write_text(LatexRenderer(doc, cfg, images).build_tex(), "utf-8")
    pdf = compile_pdf(tex_path, work_dir)
    shutil.copyfile(pdf, out_path)
    return out_path, tex_path

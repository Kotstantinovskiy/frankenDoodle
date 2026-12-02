"""Сборка PDF на ReportLab — запасной движок, ничего кроме pip не требует.

Формулы отрисовываются картинками через matplotlib mathtext (см. mathimg.py).
Это покрывает подавляющее большинство лекционной математики; по умолчанию
(`pdf_engine=auto`) при наличии tectonic/xelatex используется полный LaTeX из
latex_out.py.
"""

from __future__ import annotations

import logging
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

from ..core import languages
from ..core.config import Settings
from ..core.models import LectureDoc
from ..core.utils import fmt_ts
from . import mathimg
from .figures import load_figure
from .fonts import BODY, HEAD, MONO, register_fonts
from .markdown_ast import (
    Block,
    CodeBlock,
    FigureBlock,
    Heading,
    ListBlock,
    MathBlock,
    Paragraph as MdParagraph,
    QuoteBlock,
    Rule,
    Run,
    SlideBlock,
    TableBlock,
    parse_markdown,
)
from .slide_placement import normalize_slide_markers

log = logging.getLogger("frankenDoodle.pdf")

# slides and figures share one box: at most this share of the text width and page height
IMAGE_MAX_WIDTH_SHARE = 0.78
IMAGE_MAX_HEIGHT_SHARE = 0.30
ASIDE_INDENT = 10  # points between the aside's bar and its text

PAGE_W, PAGE_H = A4
MARGIN = 20 * mm
BODY_SIZE = 10.5
ACCENT = colors.HexColor("#1f4e79")
MUTED = colors.HexColor("#666666")

_NUMERIC_VALIGN: bool | None = None


# --------------------------------------------------------------------------- #
# Инлайн -> разметка ReportLab
# --------------------------------------------------------------------------- #
def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\x00", "")


def _numeric_valign_supported() -> bool:
    """ReportLab по-разному обходится с числовым valign у <img> — проверяем один раз."""
    global _NUMERIC_VALIGN
    if _NUMERIC_VALIGN is None:
        try:
            from reportlab.platypus.paragraph import imgVRange

            imgVRange(10.0, -2.0, 10.0)
            _NUMERIC_VALIGN = True
        except Exception:  # noqa: BLE001
            _NUMERIC_VALIGN = False
    return _NUMERIC_VALIGN


def runs_to_markup(
    runs: list[Run], math_dir: Path, size: float = BODY_SIZE, mono: str = MONO
) -> str:
    out: list[str] = []
    for run in runs:
        if run.math:
            out.append(_inline_math(run.text, math_dir, size, mono))
        elif run.code:
            out.append(f'<font face="{mono}" size="{size - 1:.1f}">{_escape(run.text)}</font>')
        else:
            text = _escape(run.text)
            if run.bold:
                text = f"<b>{text}</b>"
            if run.italic:
                text = f"<i>{text}</i>"
            out.append(text)
    return "".join(out) or "&nbsp;"


def _inline_math(latex: str, math_dir: Path, size: float, mono: str = MONO) -> str:
    image = mathimg.render(latex, math_dir, fontsize=size)
    if image is None:
        return f'<font face="{mono}" size="{size - 1:.1f}">{_escape(latex)}</font>'
    valign = f'valign="{-image.depth:.2f}"' if _numeric_valign_supported() else 'valign="middle"'
    return (
        f'<img src="{image.path}" width="{image.width:.2f}" height="{image.height:.2f}" {valign}/>'
    )


class HRule(Flowable):
    def __init__(self, width: float, thickness: float = 0.6, color=MUTED):
        super().__init__()
        self.width = width
        self.thickness = thickness
        self.color = color

    def wrap(self, *_args):
        return self.width, self.thickness + 6

    def draw(self):
        self.canv.setStrokeColor(self.color)
        self.canv.setLineWidth(self.thickness)
        self.canv.line(0, 3, self.width, 3)


# --------------------------------------------------------------------------- #
# Шаблон документа
# --------------------------------------------------------------------------- #
class LectureTemplate(BaseDocTemplate):
    def __init__(self, path: str, title: str, head_font: str = HEAD, **kwargs):
        super().__init__(
            path,
            pagesize=A4,
            leftMargin=MARGIN,
            rightMargin=MARGIN,
            topMargin=MARGIN,
            bottomMargin=18 * mm,
            title=title,
            author="frankenDoodle",
            **kwargs,
        )
        self.doc_title = title
        self.head_font = head_font
        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="body",
        )
        self.addPageTemplates(
            [
                PageTemplate(id="cover", frames=[frame]),
                PageTemplate(id="main", frames=[frame], onPage=self._decorate),
            ]
        )
        self._toc_entries: list[tuple[int, str, int, str]] = []

    def _decorate(self, canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont(self.head_font, 7.5)
        canvas.setFillColor(MUTED)
        title = self.doc_title
        if len(title) > 90:
            title = title[:88] + "…"
        canvas.drawString(MARGIN, PAGE_H - 12 * mm, title)
        canvas.drawRightString(PAGE_W - MARGIN, 10 * mm, str(canvas.getPageNumber()))
        canvas.setStrokeColor(colors.HexColor("#dddddd"))
        canvas.setLineWidth(0.4)
        canvas.line(MARGIN, PAGE_H - 14 * mm, PAGE_W - MARGIN, PAGE_H - 14 * mm)
        canvas.restoreState()

    def afterFlowable(self, flowable) -> None:
        if not isinstance(flowable, Paragraph):
            return
        style = flowable.style.name
        level = {"L2PH1": 0, "L2PH2": 1}.get(style)
        if level is None:
            return
        text = flowable.getPlainText()
        key = f"toc-{len(self._toc_entries)}"
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key.encode(), level=level, closed=(level > 0))
        self.notify("TOCEntry", (level, text, self.page, key))


# --------------------------------------------------------------------------- #
def _styles(unicode_ok: bool) -> dict[str, ParagraphStyle]:
    body_font = BODY if unicode_ok else "Times-Roman"
    head_font = HEAD if unicode_ok else "Helvetica"
    mono_font = MONO if unicode_ok else "Courier"
    base = getSampleStyleSheet()["Normal"]

    def style(name: str, **kwargs) -> ParagraphStyle:
        return ParagraphStyle(name, parent=base, **kwargs)

    return {
        "body": style(
            "L2PBody",
            fontName=body_font,
            fontSize=BODY_SIZE,
            leading=BODY_SIZE * 1.45,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "h1": style(
            "L2PH1",
            fontName=head_font,
            fontSize=16,
            leading=20,
            textColor=ACCENT,
            spaceBefore=16,
            spaceAfter=8,
            keepWithNext=1,
        ),
        "h2": style(
            "L2PH2",
            fontName=head_font,
            fontSize=12.5,
            leading=16,
            textColor=colors.HexColor("#2f2f2f"),
            spaceBefore=10,
            spaceAfter=5,
            keepWithNext=1,
        ),
        "h3": style(
            "L2PH3",
            fontName=head_font,
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#444444"),
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=1,
        ),
        "meta": style(
            "L2PMeta",
            fontName=head_font,
            fontSize=8,
            leading=11,
            textColor=MUTED,
            spaceAfter=6,
        ),
        "caption": style(
            "L2PCaption",
            fontName=head_font,
            fontSize=8,
            leading=11,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceBefore=2,
            spaceAfter=8,
        ),
        "bullet": style(
            "L2PBullet",
            fontName=body_font,
            fontSize=BODY_SIZE,
            leading=BODY_SIZE * 1.4,
            leftIndent=14,
            bulletIndent=3,
            bulletFontName=head_font,  # у serif-варианта DejaVu нет части маркеров
            bulletFontSize=BODY_SIZE - 1,
            spaceAfter=2,
        ),
        "bullet2": style(
            "L2PBullet2",
            fontName=body_font,
            fontSize=BODY_SIZE,
            leading=BODY_SIZE * 1.4,
            leftIndent=28,
            bulletIndent=17,
            bulletFontName=head_font,
            bulletFontSize=BODY_SIZE - 1,
            spaceAfter=2,
        ),
        "code": style(
            "L2PCode",
            fontName=mono_font,
            fontSize=8.5,
            leading=11,
            backColor=colors.HexColor("#f4f4f6"),
            borderPadding=6,
            spaceBefore=4,
            spaceAfter=6,
        ),
        "title": style(
            "L2PTitle",
            fontName=head_font,
            fontSize=24,
            leading=29,
            textColor=ACCENT,
            alignment=TA_CENTER,
            spaceAfter=10,
        ),
        "subtitle": style(
            "L2PSubtitle",
            fontName=head_font,
            fontSize=11,
            leading=15,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceAfter=4,
        ),
        "toc1": style("L2PTOC1", fontName=head_font, fontSize=10.5, leading=16),
        "toc2": style("L2PTOC2", fontName=body_font, fontSize=9.5, leading=13, leftIndent=14),
    }


# --------------------------------------------------------------------------- #
class ReportLabRenderer:
    def __init__(self, doc: LectureDoc, cfg: Settings, math_dir: Path):
        self.doc = doc
        self.cfg = cfg
        self.math_dir = math_dir
        self.unicode_ok = register_fonts()
        self.styles = _styles(self.unicode_ok)
        # без DejaVu откатываемся на встроенные шрифты везде, а не только в стилях
        self.head_font = HEAD if self.unicode_ok else "Helvetica"
        self.mono = MONO if self.unicode_ok else "Courier"
        self.frame_width = PAGE_W - 2 * MARGIN

    # ---- подписи на языке документа ----
    def t(self, key: str) -> str:
        return languages.label(self.cfg.doc_language, key)

    # ---- сборка ----
    def build(self, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        template = LectureTemplate(str(out_path), self.doc.title, head_font=self.head_font)
        story: list = []
        story += self._cover()
        story.append(NextPageTemplate("main"))
        story.append(PageBreak())
        story += self._front_matter()
        story += self._sections()
        story += self._back_matter()
        template.multiBuild(story)
        return out_path

    # ---- титул ----
    def _cover(self) -> list:
        s = self.styles
        return [
            Spacer(1, 55 * mm),
            Paragraph(_escape(self.doc.title), s["title"]),
            HRule(self.frame_width * 0.4),
            Spacer(1, 6 * mm),
            Paragraph(self.t("notes"), s["subtitle"]),
            Paragraph(_escape(self.doc.source_name), s["subtitle"]),
            Paragraph(
                self.t("duration")
                + ": "
                + languages.format_duration(self.doc.duration, self.cfg.doc_language),
                s["subtitle"],
            ),
        ]

    def _front_matter(self) -> list:
        s = self.styles
        story: list = []
        if self.doc.abstract:
            story.append(Paragraph(self.t("abstract"), s["h1"]))
            story += self._render_blocks(parse_markdown(self.doc.abstract))

        toc = TableOfContents()
        toc.levelStyles = [s["toc1"], s["toc2"]]
        story.append(Paragraph(self.t("contents"), s["h1"]))
        story.append(toc)

        if self.doc.outline:
            story.append(Paragraph(self.t("outline"), s["h1"]))
            for item in self.doc.outline:
                story.append(
                    Paragraph(
                        runs_to_markup(_inline(item), self.math_dir, mono=self.mono),
                        s["bullet"],
                        bulletText="•",
                    )
                )
        story.append(PageBreak())
        return story

    # ---- разделы ----
    def _sections(self) -> list:
        s = self.styles
        story: list = []
        used_slides: set[int] = set()
        for section in self.doc.sections:
            opening: list = [
                Paragraph(
                    runs_to_markup(_inline(section.title), self.math_dir, mono=self.mono), s["h1"]
                )
            ]
            if self.cfg.include_timecodes:
                opening.append(
                    Paragraph(
                        f"{fmt_ts(section.start, True)} – {fmt_ts(section.end, True)}",
                        s["meta"],
                    )
                )

            section_slides = [
                slide
                for index in section.slide_indices
                if index not in used_slides and (slide := self.doc.slide_by_index(index))
            ]
            used_slides.update(slide.index for slide in section_slides)
            body = normalize_slide_markers(section.body_md, section_slides, section.title)
            if not self.cfg.include_slides_in_pdf:
                body = normalize_slide_markers(body, [], section.title)
            blocks = self._render_blocks(parse_markdown(body))

            # Заголовок и начало текста уезжают на новую страницу вместе —
            # иначе раздел открывается одним заголовком в подвале.
            head = opening + blocks[:1]
            story.append(KeepTogether(head))
            story += blocks[1:]
        return story

    def _slide(self, index: int, caption: str) -> list:
        slide = self.doc.slide_by_index(index)
        if not slide:
            return []
        path = Path(slide.image)
        if not path.exists():
            return []
        try:
            from PIL import Image as PILImage

            with PILImage.open(path) as img:
                width, height = img.size
        except Exception:  # noqa: BLE001
            return []
        scale = self._fit_scale(width, height)
        picture = Image(str(path), width=width * scale, height=height * scale)
        return self._captioned(picture, caption)

    def _fit_scale(self, width: float, height: float) -> float:
        """Scale that fits a picture into the box slides and figures share."""
        page_height = PAGE_H - 2 * MARGIN
        return min(
            (self.frame_width * IMAGE_MAX_WIDTH_SHARE) / width,
            (page_height * IMAGE_MAX_HEIGHT_SHARE) / height,
        )

    def _captioned(self, picture: Flowable, caption: str) -> list:
        return [KeepTogether([picture, Paragraph(_escape(caption), self.styles["caption"])])]

    def _aside(self, block: QuoteBlock) -> list:
        """An on-topic digression: the inner blocks behind a vertical bar on the left."""
        inner = self._render_blocks(block.blocks)
        if not inner:
            return []
        table = Table([[inner]], colWidths=[self.frame_width])
        table.setStyle(
            TableStyle(
                [
                    ("LINEBEFORE", (0, 0), (0, 0), 1.2, ACCENT),
                    ("LEFTPADDING", (0, 0), (0, 0), ASIDE_INDENT),
                    ("TOPPADDING", (0, 0), (0, 0), 2),
                    ("BOTTOMPADDING", (0, 0), (0, 0), 2),
                ]
            )
        )
        return [Spacer(1, 4), table, Spacer(1, 4)]

    def _drawing(self, name: str, caption: str) -> list:
        svg_path = self.doc.figure_path(name)
        drawing = load_figure(svg_path) if svg_path else None
        if drawing is None:
            return []
        scale = self._fit_scale(drawing.width, drawing.height)
        drawing.scale(scale, scale)
        drawing.width *= scale
        drawing.height *= scale
        drawing.hAlign = "CENTER"
        return self._captioned(drawing, caption)

    # ---- блоки markdown ----
    def _render_blocks(self, blocks: list[Block]) -> list:
        story: list = []
        for block in blocks:
            story += self._render_block(block)
        return story

    def _render_block(self, block: Block) -> list:
        s = self.styles
        if isinstance(block, Heading):
            key = "h2" if block.level <= 4 else "h3"
            # keepWithNext у стиля не спасает от разрыва перед самим заголовком,
            # если под ним осталась пара строк — держим его вместе со следующим
            # блоком явно на уровне story
            return [Paragraph(runs_to_markup(block.runs, self.math_dir, mono=self.mono), s[key])]

        if isinstance(block, MdParagraph):
            return [Paragraph(runs_to_markup(block.runs, self.math_dir, mono=self.mono), s["body"])]

        if isinstance(block, ListBlock):
            out = []
            for i, item in enumerate(block.items, 1):
                style = s["bullet2"] if item.level else s["bullet"]
                bullet = f"{item.number or i}." if block.ordered else ("–" if item.level else "•")
                out.append(
                    Paragraph(
                        runs_to_markup(item.runs, self.math_dir, mono=self.mono),
                        style,
                        bulletText=bullet,
                    )
                )
            return out

        if isinstance(block, CodeBlock):
            return [Preformatted(block.text or " ", s["code"])]

        if isinstance(block, MathBlock):
            return self._display_math(block.latex)

        if isinstance(block, SlideBlock):
            return self._slide(block.index, block.caption)

        if isinstance(block, FigureBlock):
            return self._drawing(block.name, block.caption)

        if isinstance(block, QuoteBlock):
            return self._aside(block)

        if isinstance(block, TableBlock):
            return self._table(block)

        if isinstance(block, Rule):
            return [Spacer(1, 4), HRule(self.frame_width), Spacer(1, 4)]

        return []

    def _display_math(self, latex: str) -> list:
        images = mathimg.render_display(latex, self.math_dir, fontsize=BODY_SIZE + 1.5)
        if images is None:
            return [
                Preformatted(latex, self.styles["code"]),
            ]
        out: list = [Spacer(1, 3)]
        for image in images:
            width, height = image.width, image.height
            if width > self.frame_width * 0.95:
                scale = self.frame_width * 0.95 / width
                width, height = width * scale, height * scale
            out.append(Image(str(image.path), width=width, height=height, hAlign="CENTER"))
            out.append(Spacer(1, 2))
        out.append(Spacer(1, 3))
        return out

    def _table(self, block: TableBlock) -> list:
        s = self.styles
        cell = ParagraphStyle("L2PCell", parent=s["body"], alignment=0, spaceAfter=0)
        head = ParagraphStyle("L2PCellHead", parent=cell, fontName=self.head_font)
        data = [
            [
                Paragraph(runs_to_markup(c, self.math_dir, 9.5, mono=self.mono), head)
                for c in block.header
            ]
        ]
        for row in block.rows:
            row = row + [[]] * (len(block.header) - len(row))
            data.append(
                [
                    Paragraph(runs_to_markup(c, self.math_dir, 9.5, mono=self.mono), cell)
                    for c in row[: len(block.header)]
                ]
            )
        columns = max(1, len(block.header))
        table = Table(data, colWidths=[self.frame_width / columns] * columns, repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0f3f7")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        return [Spacer(1, 4), table, Spacer(1, 8)]

    # ---- хвост ----
    def _back_matter(self) -> list:
        s = self.styles
        story: list = []
        if self.doc.glossary:
            story.append(PageBreak())
            story.append(Paragraph(self.t("glossary"), s["h1"]))
            for term, definition in self.doc.glossary:
                story.append(
                    Paragraph(
                        f"<b>{runs_to_markup(_inline(term), self.math_dir, mono=self.mono)}</b> — "
                        + runs_to_markup(_inline(definition), self.math_dir, mono=self.mono),
                        s["body"],
                    )
                )
        return story


def _inline(text: str) -> list[Run]:
    from .markdown_ast import parse_inline

    return parse_inline(text)


def render_pdf(doc: LectureDoc, cfg: Settings, out_path: Path, math_dir: Path) -> Path:
    renderer = ReportLabRenderer(doc, cfg, math_dir)
    return renderer.build(out_path)

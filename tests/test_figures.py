from __future__ import annotations

from pathlib import Path

import pytest

from frankendoodle.core.models import LectureDoc
from frankendoodle.render import latex_out, markdown_out
from frankendoodle.render.figures import figure_to_pdf, svg_problem
from frankendoodle.render.pdf_reportlab import render_pdf

TREE_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="320" height="160" viewBox="0 0 320 160">
  <circle cx="160" cy="30" r="18" fill="none" stroke="black"/>
  <text x="152" y="35" font-size="14">Корень α</text>
  <line x1="150" y1="45" x2="80" y2="120" stroke="black"/>
  <polygon points="80,120 88,110 92,118" fill="black"/>
</svg>
"""


def _write_figure(figures_dir: Path, name: str, svg_text: str = TREE_SVG) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"{name}.svg"
    path.write_text(svg_text, "utf-8")
    return path


def _doc_with_figure(doc: LectureDoc, figures_dir: Path) -> LectureDoc:
    _write_figure(figures_dir, "sec001_fig1")
    doc.figures_dir = str(figures_dir)
    doc.sections[
        0
    ].body_md = (
        "Перед рисунком.\n\n[[FIGURE:sec001_fig1|Дерево разбора с корнем]]\n\nПосле рисунка."
    )
    return doc


def test_valid_svg_has_no_problem(tmp_path: Path):
    assert svg_problem(_write_figure(tmp_path, "ok")) is None


def test_truncated_svg_is_reported_as_broken_xml(tmp_path: Path):
    path = _write_figure(tmp_path, "cut", '<svg xmlns="http://www.w3.org/2000/svg"><rect')

    assert "broken XML" in svg_problem(path)


def test_non_svg_root_is_reported(tmp_path: Path):
    path = _write_figure(tmp_path, "html", "<html><body/></html>")

    assert "root element" in svg_problem(path)


def test_svg_without_font_family_still_embeds_a_cyrillic_font(tmp_path: Path):
    svg_path = _write_figure(tmp_path, "tree")
    pdf_path = tmp_path / "tree.pdf"

    assert figure_to_pdf(svg_path, pdf_path)
    assert b"DejaVuSans" in pdf_path.read_bytes()


def test_latex_includes_the_converted_figure_where_the_marker_stands(doc, cfg, tmp_path: Path):
    doc = _doc_with_figure(doc, tmp_path / "figures")
    figures = latex_out.stage_figures(doc, tmp_path / "tex")

    tex = latex_out.LatexRenderer(doc, cfg, figures=figures).build_tex()

    assert figures == {"sec001_fig1": "img/fig_sec001_fig1.pdf"}
    assert (tmp_path / "tex" / "img" / "fig_sec001_fig1.pdf").is_file()
    assert tex.index("Перед рисунком") < tex.index("fig_sec001_fig1.pdf")
    assert tex.index("fig_sec001_fig1.pdf") < tex.index("После рисунка")


def test_markdown_shows_the_svg_figure(doc, cfg, tmp_path: Path):
    doc = _doc_with_figure(doc, tmp_path / "figures")

    markdown = markdown_out.to_markdown(doc, cfg)

    assert "![Дерево разбора с корнем](" in markdown
    assert "sec001_fig1.svg)" in markdown


def test_markdown_drops_a_marker_without_figure_file(doc, cfg, tmp_path: Path):
    doc.figures_dir = str(tmp_path / "figures")
    doc.sections[0].body_md = "Текст.\n\n[[FIGURE:missing|Нет такого рисунка]]"

    markdown = markdown_out.to_markdown(doc, cfg)

    assert "FIGURE" not in markdown


def test_reportlab_pdf_is_built_with_a_figure(doc, cfg, tmp_path: Path):
    doc = _doc_with_figure(doc, tmp_path / "figures")
    out = tmp_path / "notes.pdf"

    render_pdf(doc, cfg, out, tmp_path / "math")

    assert out.read_bytes().startswith(b"%PDF")


@pytest.mark.skipif(not latex_out.available(), reason="нет tectonic/xelatex")
def test_latex_pdf_is_built_with_a_figure(doc, cfg, tmp_path: Path):
    doc = _doc_with_figure(doc, tmp_path / "figures")

    pdf, _ = latex_out.render_pdf(doc, cfg, tmp_path / "notes.pdf", tmp_path / "tex")

    assert pdf.read_bytes().startswith(b"%PDF")

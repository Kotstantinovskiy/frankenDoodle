from __future__ import annotations

from pathlib import Path

import pytest

from lecture2pdf.render import latex_out, markdown_out, mathimg
from lecture2pdf.render.pdf_reportlab import render_pdf


def test_math_renders_common_lecture_formulas(tmp_path: Path):
    for latex in (
        r"x^2 + \frac{a}{b}",
        r"\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}",
        r"\mathbb{R}^n",
        r"\text{Ошибка} = \sum_i (y_i - \hat y_i)^2",
        r"\lim_{n \to \infty} \frac{a_{n+1}}{a_n}",
    ):
        image = mathimg.render(latex, tmp_path)
        assert image is not None, latex
        assert image.path.exists() and image.width > 0


def test_unsupported_environment_degrades_instead_of_crashing(tmp_path: Path):
    assert mathimg.render(r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}", tmp_path) is None


def test_aligned_is_split_into_lines(tmp_path: Path):
    images = mathimg.render_display(
        r"\begin{aligned} a &= b + c \\ d &= e \end{aligned}", tmp_path
    )
    assert images is not None and len(images) == 2


def test_sanitize_converts_text_to_mathrm():
    assert r"\mathrm{a\ b}" in mathimg.sanitize(r"\text{a b}")
    assert "\\displaystyle" not in mathimg.sanitize(r"\displaystyle \frac12")


def test_reportlab_pdf_is_built(doc, cfg, tmp_path: Path):
    out = tmp_path / "out.pdf"
    render_pdf(doc, cfg, out, tmp_path / "math")
    assert out.exists()
    data = out.read_bytes()
    assert data.startswith(b"%PDF")
    assert len(data) > 20_000  # титул, содержание, слайд, формулы


def test_markdown_export_keeps_formulas(doc, cfg):
    text = markdown_out.to_markdown(doc, cfg)
    assert doc.title in text
    assert "$$" in text
    assert "Словарь терминов" in text


def test_latex_escaping():
    assert latex_out.esc("100% & далее_1") == r"100\% \& далее\_1"


def test_latex_strips_dangerous_commands():
    cleaned = latex_out.clean_math(r"x \input{/etc/passwd} + \write18{rm -rf /}")
    assert "input" not in cleaned and "write18" not in cleaned


def test_tex_source_is_generated(doc, cfg):
    tex = latex_out.LatexRenderer(doc, cfg).build_tex()
    assert "\\begin{document}" in tex and "\\end{document}" in tex
    # у \section есть вариант для оглавления: в закладки PDF формулы не пускаем
    assert "\\section[" in tex
    assert "pmatrix" in tex  # матрицы доезжают до LaTeX без потерь


def test_section_title_with_a_formula_is_not_escaped(doc, cfg):
    """Заголовок «Алгоритмы и $\\epsilon$-жадный подход» не должен показывать
    доллары как текст."""
    doc.sections[0].title = "Политика и $\\epsilon$-жадный подход"
    tex = latex_out.LatexRenderer(doc, cfg).build_tex()
    assert "$\\epsilon$-жадный" in tex          # в самом заголовке формула живая
    assert "\\section[Политика и epsilon-жадный подход]" in tex  # оглавление без разметки


def test_images_are_staged_under_ascii_names(doc, tmp_path: Path):
    mapping = latex_out.stage_images(doc, tmp_path)
    assert mapping[1] == "img/slide_001.png"
    assert (tmp_path / "img" / "slide_001.png").exists()


@pytest.mark.skipif(not latex_out.available(), reason="нет tectonic/xelatex")
def test_latex_pdf_is_built(doc, cfg, tmp_path: Path):
    out = tmp_path / "latex.pdf"
    pdf, tex = latex_out.render_pdf(doc, cfg, out, tmp_path / "tex")
    assert pdf.exists() and pdf.read_bytes().startswith(b"%PDF")
    assert tex.exists()


@pytest.mark.skipif(not latex_out.available(), reason="нет tectonic/xelatex")
def test_latex_pdf_survives_spaces_and_cyrillic_in_paths(doc, cfg, tmp_path: Path):
    """«Лекция 3.mp4» — совершенно обычное имя файла, а для LaTeX это ловушка."""
    import shutil

    work = tmp_path / "Лекция 3" / "рабочая папка"
    work.mkdir(parents=True)
    slide = work / "слайд 1.png"
    shutil.copyfile(doc.slides[0].image, slide)
    doc.slides[0].image = str(slide)

    pdf, _ = latex_out.render_pdf(doc, cfg, work / "итог.pdf", work / "tex")
    assert pdf.exists() and pdf.read_bytes().startswith(b"%PDF")


def test_slide_captions_carry_no_timecodes(doc, cfg):
    """Интервал раздела есть в заголовке; три момента показа под каждой
    картинкой — шум."""
    doc.slides[0].occurrences = [(2698.0, 2704.0), (2704.0, 2848.0)]
    cfg.include_timecodes = True

    tex = latex_out.LatexRenderer(doc, cfg).build_tex()
    assert "0:44:58" not in tex
    assert "Слайд 1" in tex
    # интервал самого раздела при этом остался
    assert "0:00:00" in tex or "–" in tex

from __future__ import annotations

from pathlib import Path

import pytest

from frankendoodle.render import latex_out, markdown_out, mathimg
from frankendoodle.render.pdf_reportlab import ReportLabRenderer, render_pdf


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


@pytest.mark.parametrize("environment", ["matrix", "pmatrix", "bmatrix", "vmatrix", "Bmatrix"])
def test_matrix_environments_render(tmp_path: Path, environment: str):
    image = mathimg.render(
        rf"A = \begin{{{environment}}} a & b \\ c & d \end{{{environment}}}",
        tmp_path,
    )
    assert image is not None
    assert image.path.exists() and image.width > 0 and image.height > 0


def test_multiple_matrices_render_as_one_formula(tmp_path: Path):
    image = mathimg.render(
        r"\begin{pmatrix} x \\ y \end{pmatrix} = "
        r"\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix} "
        r"\begin{pmatrix} u \\ v \end{pmatrix}",
        tmp_path,
    )
    assert image is not None
    assert image.path.exists() and image.width > image.height


def test_inline_matrix_uses_image_instead_of_literal_latex(tmp_path: Path):
    from frankendoodle.render.pdf_reportlab import _inline_math

    markup = _inline_math(r"v = \begin{pmatrix} x \\ y \end{pmatrix}", tmp_path, 10.5)
    assert markup.startswith("<img ")
    assert "begin" not in markup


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


def test_markdown_keeps_section_formulas_and_glossary_without_formula_index(doc, cfg):
    text = markdown_out.to_markdown(doc, cfg)
    assert doc.title in text
    assert "$$" in text
    assert "Словарь терминов" in text
    assert "Основные формулы" not in text
    # Эта формула есть и в разделе, и в legacy key_formulas: выводится только раздел.
    assert text.count(r"\sum_{n=1}^{\infty} a_n") == 1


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
    assert "Основные формулы" not in tex
    assert "Словарь терминов" in tex
    assert "ASR:" not in tex and "LLM:" not in tex


def test_reportlab_back_matter_ignores_legacy_formula_index(doc, cfg, tmp_path, monkeypatch):
    renderer = ReportLabRenderer(doc, cfg, tmp_path / "math")

    def fail_on_formula(_latex):
        pytest.fail("legacy key_formulas must not be rendered")

    monkeypatch.setattr(renderer, "_display_math", fail_on_formula)
    assert renderer._back_matter()  # словарь терминов по-прежнему добавлен


def test_section_title_with_a_formula_is_not_escaped(doc, cfg):
    """Заголовок «Алгоритмы и $\\epsilon$-жадный подход» не должен показывать
    доллары как текст."""
    doc.sections[0].title = "Политика и $\\epsilon$-жадный подход"
    tex = latex_out.LatexRenderer(doc, cfg).build_tex()
    assert "$\\epsilon$-жадный" in tex          # в самом заголовке формула живая
    assert "\\section[{Политика и epsilon-жадный подход}]" in tex  # оглавление без разметки


def test_images_are_staged_under_ascii_names(doc, tmp_path: Path):
    mapping = latex_out.stage_images(doc, tmp_path)
    assert mapping[1] == "img/slide_001.png"
    assert (tmp_path / "img" / "slide_001.png").exists()


AUDIENCE_QUESTION = (
    "> **Вопрос из зала.** Можно ли добавить байесовский подход?\n"
    ">\n"
    "> **Ответ.** Для метода кросс-энтропии это не имеет смысла."
)


def test_latex_sets_an_audience_question_apart_with_a_bar(doc, cfg):
    doc.sections[0].body_md = f"Текст.\n\n{AUDIENCE_QUESTION}\n\nДальше."

    tex = latex_out.LatexRenderer(doc, cfg).build_tex()

    aside = tex[tex.index("\\begin{aside}") : tex.index("\\end{aside}")]
    assert "Можно ли добавить байесовский подход" in aside
    assert "Для метода кросс-энтропии" in aside


def test_reportlab_pdf_is_built_with_an_aside(doc, cfg, tmp_path: Path):
    doc.sections[0].body_md = f"Текст.\n\n{AUDIENCE_QUESTION}"
    out = tmp_path / "aside.pdf"

    render_pdf(doc, cfg, out, tmp_path / "math")

    assert out.read_bytes().startswith(b"%PDF")


@pytest.mark.skipif(not latex_out.available(), reason="нет tectonic/xelatex")
def test_latex_pdf_is_built_with_an_aside(doc, cfg, tmp_path: Path):
    doc.sections[0].body_md = f"Текст.\n\n{AUDIENCE_QUESTION}"

    pdf, _ = latex_out.render_pdf(doc, cfg, tmp_path / "aside.pdf", tmp_path / "tex")

    assert pdf.read_bytes().startswith(b"%PDF")


def test_restaging_replaces_a_copy_left_from_an_earlier_run(doc, tmp_path: Path):
    """After a rerun slide 1 can be another frame; an older run's copy must not survive."""
    import os

    staged = tmp_path / "img" / "slide_001.png"
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"frame from the previous run")
    source_mtime = Path(doc.slides[0].image).stat().st_mtime
    os.utime(staged, (source_mtime + 3600, source_mtime + 3600))

    latex_out.stage_images(doc, tmp_path)

    assert staged.read_bytes() == Path(doc.slides[0].image).read_bytes()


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


def test_slide_is_placed_between_paragraphs_with_descriptive_caption(doc, cfg):
    doc.slides[0].occurrences = [(2698.0, 2704.0), (2704.0, 2848.0)]
    doc.sections[0].body_md = (
        "Определение сходимости.\n\n"
        "[[SLIDE:1|Критерий сходимости числового ряда]]\n\n"
        "Следствие из критерия."
    )
    cfg.include_timecodes = True

    tex = latex_out.LatexRenderer(doc, cfg).build_tex()
    assert "0:44:58" not in tex
    assert "Критерий сходимости числового ряда" in tex
    assert tex.index("Определение сходимости") < tex.index("includegraphics")
    assert tex.index("includegraphics") < tex.index("Следствие из критерия")
    assert "minipage" not in tex  # один слайд на строку, без парной сетки
    # интервал самого раздела при этом остался
    assert "0:00:00" in tex or "–" in tex


def test_markdown_places_each_unique_slide_only_once(doc, cfg):
    doc.sections[0].body_md = (
        "До изображения.\n\n"
        "[[SLIDE:1|Критерий сходимости числового ряда]]\n\n"
        "После изображения."
    )
    doc.sections[1].body_md += "\n\n[[SLIDE:1|Повтор того же слайда]]"

    text = markdown_out.to_markdown(doc, cfg)
    assert text.count("slide_001.png") == 1
    assert text.index("До изображения") < text.index("slide_001.png")
    assert text.index("slide_001.png") < text.index("После изображения")
    assert "Критерий сходимости числового ряда" in text


def test_reportlab_cover_hides_generation_and_model_metadata(doc, cfg, tmp_path):
    cover = ReportLabRenderer(doc, cfg, tmp_path / "math")._cover()
    text = " ".join(
        item.getPlainText() for item in cover if hasattr(item, "getPlainText")
    )
    assert "Собрано локально" not in text
    assert "ASR:" not in text and "LLM:" not in text


def test_alias_replacement_does_not_eat_prefixes():
    from frankendoodle.render.mathimg import sanitize

    assert "\\left(" in sanitize(r"\displaystyle \left( \frac{a}{b} \right)")
    assert sanitize(r"a \leq b") == r"a \leq b"
    assert sanitize(r"a \le b") == r"a \leq b"
    assert sanitize(r"\lVert x \rVert") == r"\| x \|"


def test_reportlab_falls_back_to_builtin_fonts(doc, cfg, tmp_path: Path, monkeypatch):
    """Без DejaVu запасной движок должен деградировать, а не падать."""
    from frankendoodle.render import pdf_reportlab

    monkeypatch.setattr(pdf_reportlab, "register_fonts", lambda: False)
    out = tmp_path / "plain.pdf"
    render_pdf(doc, cfg, out, tmp_path / "math")
    assert out.exists() and out.stat().st_size > 1000


def test_math_cache_is_per_run_directory(tmp_path: Path):
    import shutil

    from frankendoodle.render import mathimg

    a, b = tmp_path / "a", tmp_path / "b"
    first = mathimg.render(r"x^2 + y^2", a)
    assert first is not None and first.path.exists()
    shutil.rmtree(a)
    second = mathimg.render(r"x^2 + y^2", b)
    assert second is not None and second.path.exists()
    assert second.path.parent == b


def test_bracket_in_section_title_does_not_break_the_section_command(doc, cfg):
    doc.sections[0].title = "Отрезок [a, b] и его свойства"
    tex = latex_out.LatexRenderer(doc, cfg).build_tex()
    assert "\\section[{Отрезок [a, b] и его свойства}]" in tex


def test_xelatex_runs_next_to_the_tex_file(tmp_path: Path, monkeypatch):
    """Относительные пути картинок в .tex xelatex разрешает от cwd, не от файла."""
    calls: list[dict] = []

    def fake_run(cmd, **kwargs):
        calls.append(kwargs)
        (tmp_path / "out" / "document.pdf").write_bytes(b"%PDF-1.4")
        return __import__("subprocess").CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(latex_out, "compiler", lambda: "xelatex")
    monkeypatch.setattr(latex_out.subprocess, "run", fake_run)
    tex = tmp_path / "document.tex"
    tex.write_text("\\documentclass{article}\\begin{document}x\\end{document}")

    pdf = latex_out.compile_pdf(tex, tmp_path / "out")
    assert pdf.exists()
    assert calls and all(call["cwd"] == tmp_path for call in calls)
    assert len(calls) == 2  # xelatex гоняется дважды ради оглавления

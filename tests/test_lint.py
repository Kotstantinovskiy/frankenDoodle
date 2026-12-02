"""Tests for static section Markdown linting and code-block preservation."""

from __future__ import annotations

from pathlib import Path

from frankendoodle.ai.lint import format_lint_report, lint_section_markdown, lint_sections
from frankendoodle.ai.summarize import parse_section_answer
from frankendoodle.core.models import Section


def test_clean_section_with_math_code_and_currency_has_no_issues():
    raw = (
        "TITLE: Корреляции и выбросы в Pandas\n\n"
        "Средняя цена составляет $100, а порог равен 5 $. Формула: $r = \\frac{x}{y}$.\n\n"
        "```python\n"
        "# Комментарий с решёткой и $незакрытым долларом\n"
        "df['price'].corr(df['area'])\n"
        "```\n\n"
        "$$\n"
        "\\rho_{X,Y} = \\frac{\\operatorname{Cov}(X, Y)}{\\sigma_X \\sigma_Y}\n"
        "$$\n\n"
        "#### Матрица корреляций\n\n"
        "[[SLIDE:1|Вычисление корреляции в ноутбуке]]\n"
    )
    issues, placed = lint_section_markdown(1, raw, assigned_slides=[1])
    assert issues == []
    assert placed == [1]


def test_lint_detects_missing_title_and_disallowed_heading():
    raw = "## Подраздел\n\nТекст раздела.\n"
    issues, _ = lint_section_markdown(1, raw, assigned_slides=[])
    codes = {issue.code for issue in issues}
    assert "missing_title" in codes
    assert "disallowed_heading" in codes


def test_lint_detects_unbalanced_inline_and_display_math():
    raw = "TITLE: Формулы\n\nНезакрытая формула $x + y на строке.\n\n$$\na = b + c\n"
    issues, _ = lint_section_markdown(2, raw, assigned_slides=[])
    codes = {issue.code for issue in issues}
    assert "unbalanced_math" in codes
    assert "unclosed_display_math" in codes


def test_lint_detects_unclosed_code_fence():
    raw = "TITLE: Пример кода\n\n```python\nimport pandas as pd\n"
    issues, _ = lint_section_markdown(1, raw, assigned_slides=[])
    assert [issue.code for issue in issues] == ["unclosed_code_fence"]


def test_lint_detects_overlong_code_block_line():
    long_line = "result = " + "a" * 90
    raw = f"TITLE: Длинная строка кода\n\n```python\n{long_line}\n```\n"
    issues, _ = lint_section_markdown(1, raw, assigned_slides=[])
    assert [issue.code for issue in issues] == ["long_code_line"]


def test_lint_detects_forbidden_latex_commands():
    raw = (
        "TITLE: Тест макросов\n\n"
        "Нельзя использовать \\newcommand{\\R}{\\mathbb{R}} и \\label{eq:1}.\n"
    )
    issues, _ = lint_section_markdown(1, raw, assigned_slides=[])
    codes = [issue.code for issue in issues]
    assert codes.count("forbidden_latex") == 2


def test_lint_detects_slide_marker_errors_and_cross_section_duplicates():
    sec1 = (
        "TITLE: Глава 1\n\n"
        "Текст с [[SLIDE:1|внутри строки]].\n\n"
        "[[SLIDE:1|Первый слайд]]\n"
        "[[SLIDE:1|Повтор первого слайда]]\n"
        "[[SLIDE:9|Чужой слайд]]\n"
    )
    sec2 = "TITLE: Глава 2\n\n[[SLIDE:1|Дубликат из первой главы]]\n"
    issues = lint_sections([(1, sec1, [1, 2]), (2, sec2, [3])])
    codes = {issue.code for issue in issues}
    assert "malformed_slide_marker" in codes
    assert "duplicate_slide" in codes
    assert "unknown_slide" in codes
    assert "missing_slide" in codes
    assert "duplicate_slide_across_sections" in codes

    report = format_lint_report(issues)
    assert "AUTOMATED LINT REPORT:" in report
    assert "missing_slide" in report


def test_unplaced_reference_only_slide_is_not_reported_missing():
    section = "TITLE: Доска\n\nТекст про рисунок с доски.\n"

    issues = lint_sections([(1, section, [4])], reference_only_slides={4})

    assert issues == []


def test_figure_marker_without_svg_file_is_reported(tmp_path: Path):
    section = "TITLE: Глава\n\n[[FIGURE:sec001_fig1|Дерево поиска]]\n"

    issues = lint_sections([(1, section, [])], figures_dir=tmp_path)

    assert [issue.code for issue in issues] == ["unknown_figure"]


def test_figure_marker_with_broken_svg_is_reported(tmp_path: Path):
    (tmp_path / "sec001_fig1.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'><g", "utf-8")
    section = "TITLE: Глава\n\n[[FIGURE:sec001_fig1|Дерево поиска]]\n"

    issues = lint_sections([(1, section, [])], figures_dir=tmp_path)

    assert [issue.code for issue in issues] == ["broken_figure"]


def test_figure_marker_inside_a_sentence_is_malformed():
    section = "TITLE: Глава\n\nСм. [[FIGURE:sec001_fig1|дерево]] выше.\n"

    issues = lint_sections([(1, section, [])])

    assert [issue.code for issue in issues] == ["malformed_slide_marker"]


def test_parse_section_answer_preserves_hash_comments_inside_code_blocks():
    raw = (
        "TITLE: Загрузка таблицы\n\n"
        "## Подзаголовок вне кода\n\n"
        "```python\n"
        "# Загрузка CSV\n"
        "df = pd.read_csv('data.csv')\n"
        "```\n"
    )
    section = Section(index=1, start=0.0, end=10.0, slide_indices=[], transcript_text="")
    title, body = parse_section_answer(raw, section)
    assert title == "Загрузка таблицы"
    assert "#### Подзаголовок вне кода" in body
    assert "# Загрузка CSV" in body
    assert "#### Загрузка CSV" not in body

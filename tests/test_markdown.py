from __future__ import annotations

from frankendoodle.render.markdown_ast import (
    CodeBlock,
    Heading,
    ListBlock,
    MathBlock,
    Paragraph,
    QuoteBlock,
    SlideBlock,
    TableBlock,
    parse_inline,
    parse_markdown,
)


def test_inline_math_is_not_mangled_by_emphasis():
    runs = parse_inline(r"при $a_n \le b_n$ и **важно**: $\frac{1}{n^2}$")
    math = [r.text for r in runs if r.math]
    assert math == [r"a_n \le b_n", r"\frac{1}{n^2}"]
    assert any(r.bold and r.text == "важно" for r in runs)


def test_dollar_in_prose_is_not_math():
    runs = parse_inline("цена 5 $ и 10 $ за штуку")
    assert not any(r.math for r in runs)


def test_inline_code_keeps_special_chars():
    runs = parse_inline("вызов `X.T @ X` в коде")
    code = [r.text for r in runs if r.code]
    assert code == ["X.T @ X"]


def test_paren_math_form():
    runs = parse_inline(r"тогда \(x^2\) растёт")
    assert [r.text for r in runs if r.math] == ["x^2"]


def test_display_math_block_multiline():
    blocks = parse_markdown("текст\n\n$$\na = b \\\\\nc = d\n$$\n\nещё")
    kinds = [type(b) for b in blocks]
    assert kinds == [Paragraph, MathBlock, Paragraph]
    assert "a = b" in blocks[1].latex


def test_slide_marker_is_a_standalone_block():
    blocks = parse_markdown(
        "Текст до.\n\n[[SLIDE:12|Схема процесса принятия решений]]\n\nТекст после."
    )
    assert [type(block) for block in blocks] == [Paragraph, SlideBlock, Paragraph]
    assert blocks[1].index == 12
    assert blocks[1].caption == "Схема процесса принятия решений"


def test_display_math_single_line():
    blocks = parse_markdown("$$E = mc^2$$")
    assert isinstance(blocks[0], MathBlock)
    assert blocks[0].latex == "E = mc^2"


def test_display_math_in_the_middle_of_a_line():
    """Модель постоянно пишет «...по формуле: $$x = y$$ где ...» — это не должно
    уезжать в текст сырым LaTeX."""
    blocks = parse_markdown(r"Награда задаётся как: $$[1.5, -1.5] \times [1, -1]$$ и всё")
    assert [type(b) for b in blocks] == [Paragraph, MathBlock, Paragraph]
    assert blocks[1].latex == r"[1.5, -1.5] \times [1, -1]"
    assert blocks[2].runs[0].text == "и всё"


def test_underscores_in_mid_line_formula_survive():
    """Раньше формула посреди строки попадала в разбор выделений и теряла `_`."""
    blocks = parse_markdown(r"Индекс: $$index = \text{argmin}_{j} |w_{norm}|$$")
    math = next(b for b in blocks if isinstance(b, MathBlock))
    assert "_{j}" in math.latex and "w_{norm}" in math.latex


def test_mid_line_formula_without_closing_marker():
    blocks = parse_markdown("Формула: $$\na = b\n$$\n")
    assert [type(b) for b in blocks] == [Paragraph, MathBlock]
    assert blocks[1].latex == "a = b"


def test_bracket_display_math():
    blocks = parse_markdown(r"\[ x = 1 \]")
    assert isinstance(blocks[0], MathBlock)


def test_lists_and_nesting():
    blocks = parse_markdown("- первый\n- второй\n  - вложенный\n")
    assert isinstance(blocks[0], ListBlock)
    assert len(blocks[0].items) == 3
    assert blocks[0].items[2].level == 1


def test_ordered_list():
    blocks = parse_markdown("1. раз\n2. два\n")
    assert isinstance(blocks[0], ListBlock) and blocks[0].ordered


def test_headings_and_code():
    blocks = parse_markdown("#### Заголовок\n\n```python\nx = 1\n```\n")
    assert isinstance(blocks[0], Heading) and blocks[0].level == 4
    assert isinstance(blocks[1], CodeBlock) and blocks[1].lang == "python"
    assert blocks[1].text == "x = 1"


def test_table():
    blocks = parse_markdown("| a | b |\n|---|---|\n| 1 | 2 |\n")
    assert isinstance(blocks[0], TableBlock)
    assert len(blocks[0].header) == 2
    assert len(blocks[0].rows) == 1


def test_paragraph_lines_are_joined():
    blocks = parse_markdown("первая строка\nвторая строка\n\nновый абзац")
    assert len(blocks) == 2
    assert blocks[0].runs[0].text == "первая строка вторая строка"


def test_bold_survives_a_formula_inside_it():
    """Модель постоянно пишет `**Функция ценности $V^\\pi(s)$**` — раньше
    формула разрывала разметку и звёздочки оставались в тексте."""
    runs = parse_inline(r"**Функция ценности $V^\pi(s)$**: определение")
    assert all("*" not in r.text for r in runs)
    assert [(r.text.strip(), r.bold, r.math) for r in runs] == [
        ("Функция ценности", True, False),
        (r"V^\pi(s)", True, True),
        (": определение", False, False),
    ]


def test_bold_survives_code_inside_it():
    runs = parse_inline("**жирный с `кодом` внутри**")
    assert all(r.bold for r in runs)
    assert [r.code for r in runs] == [False, True, False]


def test_italic_is_not_eaten_by_bold_markers():
    runs = parse_inline("**жирный** и *курсив*")
    assert [(r.text, r.bold, r.italic) for r in runs if r.text.strip()] == [
        ("жирный", True, False),
        (" и ", False, False),
        ("курсив", False, True),
    ]


def test_all_bold_paragraph_becomes_a_heading():
    """Иначе такая строка остаётся внизу страницы, а текст к ней уезжает."""
    blocks = parse_markdown("**Функции ценности:**\n\nТекст дальше.")
    assert isinstance(blocks[0], Heading) and blocks[0].level == 5
    assert "".join(r.text for r in blocks[0].runs) == "Функции ценности:"
    assert isinstance(blocks[1], Paragraph)


def test_bold_sentence_stays_a_paragraph():
    blocks = parse_markdown("**Это целое предложение, оно кончается точкой.**")
    assert isinstance(blocks[0], Paragraph)


def test_long_bold_line_stays_a_paragraph():
    blocks = parse_markdown("**" + "очень длинный жирный текст " * 5 + "**")
    assert isinstance(blocks[0], Paragraph)


def test_row_spacing_inside_matrix_is_not_a_display_bracket():
    blocks = parse_markdown("$$\\begin{pmatrix} a \\\\[2pt] b \\end{pmatrix}$$")
    assert blocks == [MathBlock("\\begin{pmatrix} a \\\\[2pt] b \\end{pmatrix}")]


def test_brackets_inside_code_block_are_left_alone():
    blocks = parse_markdown("```python\nre.sub(r'\\[', '', s)\n```")
    assert blocks == [CodeBlock("re.sub(r'\\[', '', s)", "python")]


def test_display_math_at_line_start_with_a_tail():
    blocks = parse_markdown("$$x = 1$$, где $x$ — значение.\n\nДалее текст.")
    assert blocks[0] == MathBlock("x = 1")
    assert isinstance(blocks[1], Paragraph)
    assert "".join(r.text for r in blocks[1].runs).startswith(", где")
    assert isinstance(blocks[2], Paragraph)


def test_text_after_closing_display_marker_is_kept():
    blocks = parse_markdown("$$\nE = mc^2\n$$ — формула Эйнштейна.")
    assert blocks[0] == MathBlock("E = mc^2")
    assert isinstance(blocks[1], Paragraph)
    assert "Эйнштейна" in "".join(r.text for r in blocks[1].runs)


def test_pipe_inside_table_formula_is_not_a_separator():
    blocks = parse_markdown("| $|x|$ | модуль |\n|---|---|\n| $\\|w\\|$ | норма |")
    table = blocks[0]
    assert isinstance(table, TableBlock)
    assert [r.text for r in table.header[0]] == ["|x|"]
    assert [r.text for r in table.header[1]] == ["модуль"]
    assert [r.text for r in table.rows[0][0]] == ["\\|w\\|"]
    assert [r.text for r in table.rows[0][1]] == ["норма"]


def test_two_space_continuation_stays_in_the_list_item():
    blocks = parse_markdown("- пункт первый, который\n  продолжается тут\n- второй")
    assert len(blocks) == 1
    assert isinstance(blocks[0], ListBlock)
    assert len(blocks[0].items) == 2
    assert "продолжается" in "".join(r.text for r in blocks[0].items[0].runs)


AUDIENCE_QUESTION = (
    "Текст до вопроса.\n\n"
    "> **Вопрос из зала.** Зачем дисконтировать награду $r_t$?\n"
    ">\n"
    "> **Ответ.** Чтобы сумма $\\sum_t \\gamma^t r_t$ сходилась.\n\n"
    "Текст после вопроса."
)


def test_quoted_lines_become_one_aside_between_paragraphs():
    blocks = parse_markdown(AUDIENCE_QUESTION)

    assert [type(block) for block in blocks] == [Paragraph, QuoteBlock, Paragraph]


def test_aside_keeps_question_and_answer_as_separate_paragraphs():
    aside = parse_markdown(AUDIENCE_QUESTION)[1]

    assert [type(block) for block in aside.blocks] == [Paragraph, Paragraph]

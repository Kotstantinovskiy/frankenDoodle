"""Static linter for agent-authored section Markdown before editorial review."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from ..render.figures import svg_problem
from ..render.latex_out import FORBIDDEN as FORBIDDEN_LATEX_RE
from ..render.markdown_ast import INLINE_CODE_PATTERN, INLINE_MATH_PATTERN
from ..render.slide_placement import parse_figure_marker, parse_slide_marker
from .summarize import TITLE_RE, toggle_code_fence

_DISALLOWED_HEADING_RE = re.compile(r"^\s*#{1,3}\s+\S")
_MARKER_TOKEN_RE = re.compile(r"\[\[[^\]]*(?:SLIDE|FIGURE)[^\]]*\]\]", re.IGNORECASE)
_INLINE_CODE_RE = re.compile(INLINE_CODE_PATTERN)
_INLINE_MATH_RE = re.compile(INLINE_MATH_PATTERN)
_CURRENCY_RE = re.compile(r"(?<!\w)\$\d+(?:[.,]\d+)?(?![a-zA-Z\\_{}^])|(?<=\d)\s*\$")
_EXTRA_DISALLOWED_LATEX_RE = re.compile(
    r"\\(?:label|ref|eqref|includegraphics)\b"
    r"|\\begin\{(?:equation\*?|tikzpicture|figure|table)\}"
)
MAX_CODE_LINE_LENGTH = 84


@dataclass(frozen=True)
class LintIssue:
    section_index: int
    code: str
    message: str
    line: int | None = None


class RawSection(NamedTuple):
    """One agent-written section file as it is on disk, before parsing."""

    section_index: int
    markdown: str
    slide_indices: list[int]


def _has_title_line(line: str) -> bool:
    match = TITLE_RE.match(line)
    return match is not None and bool(match.group(1).strip())


def _find_disallowed_latex(text: str) -> list[str]:
    hits = [match.group(0) for match in FORBIDDEN_LATEX_RE.finditer(text)]
    hits.extend(match.group(0) for match in _EXTRA_DISALLOWED_LATEX_RE.finditer(text))
    return list(dict.fromkeys(hits))


def _has_unbalanced_inline_dollar(line: str) -> bool:
    without_code = _INLINE_CODE_RE.sub("", line)
    without_escaped = without_code.replace(r"\$", "")
    without_valid_math = _INLINE_MATH_RE.sub("", without_escaped)
    without_currency = _CURRENCY_RE.sub("", without_valid_math)
    return "$" in without_currency


def _lint_figure(
    section_index: int,
    name: str,
    figures_dir: Path | None,
    line_number: int,
) -> LintIssue | None:
    if figures_dir is None:
        return None
    svg_path = figures_dir / f"{name}.svg"
    if not svg_path.is_file():
        return LintIssue(
            section_index,
            "unknown_figure",
            f"Figure `{name}` has no file {svg_path}; write the SVG or remove the marker",
            line=line_number,
        )
    problem = svg_problem(svg_path)
    if problem:
        return LintIssue(section_index, "broken_figure", problem, line=line_number)
    return None


def _lint_text_line(section_index: int, line: str, line_number: int) -> list[LintIssue]:
    """Issues in one prose line outside code fences and display math."""
    issues: list[LintIssue] = []
    if _DISALLOWED_HEADING_RE.match(line):
        message = "Use `####` for subheadings; `#`, `##`, `###` are reserved for chapters"
        issues.append(LintIssue(section_index, "disallowed_heading", message, line=line_number))

    without_code = _INLINE_CODE_RE.sub("", line)
    if _MARKER_TOKEN_RE.search(without_code):
        message = (
            "Markers must stand alone on their own line: `[[SLIDE:ID|short caption]]` "
            "or `[[FIGURE:name|short caption]]`"
        )
        issues.append(LintIssue(section_index, "malformed_slide_marker", message, line=line_number))

    if _has_unbalanced_inline_dollar(line):
        message = "Unclosed or malformed `$` inline math delimiter"
        issues.append(LintIssue(section_index, "unbalanced_math", message, line=line_number))

    for command in _find_disallowed_latex(without_code):
        message = f"Disallowed LaTeX command `{command}`"
        issues.append(LintIssue(section_index, "forbidden_latex", message, line=line_number))
    return issues


def _missing_slide_issues(
    section_index: int,
    assigned_slides: list[int],
    placed_slides: list[int],
    reference_only_slides: set[int],
) -> list[LintIssue]:
    issues: list[LintIssue] = []
    for slide_id in assigned_slides:
        is_required = slide_id not in reference_only_slides
        if is_required and slide_id not in placed_slides:
            message = f"Assigned slide {slide_id} is missing from section {section_index}"
            issues.append(LintIssue(section_index, "missing_slide", message))
    return issues


def _lint_body_lines(
    section_index: int,
    lines: list[str],
    assigned_slides: list[int],
    *,
    reference_only_slides: set[int],
    figures_dir: Path | None,
) -> tuple[list[LintIssue], list[int]]:
    issues: list[LintIssue] = []
    placed_slides: list[int] = []

    def add_issue(code: str, message: str, line_number: int) -> None:
        issues.append(LintIssue(section_index, code, message, line=line_number))

    active_fence = ""
    fence_start_line = 0
    in_display_math = False
    math_start_line = 0

    for line_number, line in enumerate(lines, 1):
        is_fence_line, next_fence = toggle_code_fence(line, active_fence)
        if is_fence_line:
            if not active_fence:
                fence_start_line = line_number
            active_fence = next_fence
            continue
        if active_fence:
            if len(line) > MAX_CODE_LINE_LENGTH:
                message = (
                    f"Code line is {len(line)} chars "
                    f"(max {MAX_CODE_LINE_LENGTH} to avoid clipping in LaTeX)"
                )
                add_issue("long_code_line", message, line_number)
            continue

        stripped = line.strip()
        has_math_delimiter = "$$" in stripped
        if in_display_math or has_math_delimiter:
            for command in _find_disallowed_latex(line):
                message = f"Disallowed LaTeX command `{command}` in display math"
                add_issue("forbidden_latex", message, line_number)
            if in_display_math and has_math_delimiter:
                in_display_math = False
            elif not in_display_math and stripped.count("$$") % 2 == 1:
                in_display_math = True
                math_start_line = line_number
            continue

        slide_hit = parse_slide_marker(line)
        if slide_hit is not None:
            slide_id, _ = slide_hit
            if slide_id not in assigned_slides:
                message = f"Slide {slide_id} is not assigned to section {section_index}"
                add_issue("unknown_slide", message, line_number)
            elif slide_id in placed_slides:
                message = f"Slide {slide_id} is placed more than once in section {section_index}"
                add_issue("duplicate_slide", message, line_number)
            placed_slides.append(slide_id)
            continue

        figure_hit = parse_figure_marker(line)
        if figure_hit is not None:
            figure_issue = _lint_figure(section_index, figure_hit[0], figures_dir, line_number)
            if figure_issue:
                issues.append(figure_issue)
            continue

        issues.extend(_lint_text_line(section_index, line, line_number))

    if active_fence:
        message = f"Code fence opened at line {fence_start_line} is never closed"
        add_issue("unclosed_code_fence", message, fence_start_line)
    if in_display_math:
        message = f"Display math block `$$` opened at line {math_start_line} is never closed"
        add_issue("unclosed_display_math", message, math_start_line)

    issues.extend(
        _missing_slide_issues(section_index, assigned_slides, placed_slides, reference_only_slides)
    )
    return issues, placed_slides


def lint_section_markdown(
    section_index: int,
    raw_markdown: str,
    assigned_slides: list[int],
    *,
    reference_only_slides: set[int] | None = None,
    figures_dir: Path | None = None,
) -> tuple[list[LintIssue], list[int]]:
    """Lint one raw section Markdown file and return `(issues, placed_slide_ids)`."""
    lines = (raw_markdown or "").replace("\r\n", "\n").split("\n")
    issues: list[LintIssue] = []

    first_non_empty = next((line for line in lines if line.strip()), "")
    if not _has_title_line(first_non_empty):
        issues.append(
            LintIssue(
                section_index,
                "missing_title",
                "Section file must start with `TITLE: <section title>`",
                line=1,
            )
        )

    body_issues, placed_slides = _lint_body_lines(
        section_index,
        lines,
        assigned_slides,
        reference_only_slides=reference_only_slides or set(),
        figures_dir=figures_dir,
    )
    issues.extend(body_issues)
    return issues, placed_slides


def lint_sections(
    raw_sections: list[RawSection],
    *,
    reference_only_slides: set[int] | None = None,
    figures_dir: Path | None = None,
) -> list[LintIssue]:
    """Lint every section file, including checks across sections.

    Reference-only slides (board snapshots, poorly captured slides) may stay unplaced;
    figure markers are checked against SVG files in `figures_dir` when it is given.
    """
    all_issues: list[LintIssue] = []
    slide_owner: dict[int, int] = {}

    for section_index, raw_markdown, assigned_slides in raw_sections:
        section_issues, placed_slides = lint_section_markdown(
            section_index,
            raw_markdown,
            assigned_slides,
            reference_only_slides=reference_only_slides,
            figures_dir=figures_dir,
        )
        all_issues.extend(section_issues)
        for slide_id in dict.fromkeys(placed_slides):
            previous = slide_owner.get(slide_id)
            if previous is not None and previous != section_index:
                all_issues.append(
                    LintIssue(
                        section_index,
                        "duplicate_slide_across_sections",
                        f"Slide {slide_id} is already placed in section {previous}",
                    )
                )
            else:
                slide_owner[slide_id] = section_index

    return all_issues


def format_lint_report(issues: list[LintIssue]) -> str:
    """Format lint issues as a concise header for `digest_input.txt`."""
    if not issues:
        return "=== AUTOMATED LINT REPORT: OK (0 issues) ==="

    lines = [f"=== AUTOMATED LINT REPORT: {len(issues)} issue(s) to fix ==="]
    for issue in issues:
        location = f"line {issue.line}" if issue.line is not None else "section-level"
        lines.append(f"- [section {issue.section_index}, {location}, {issue.code}] {issue.message}")
    return "\n".join(lines)

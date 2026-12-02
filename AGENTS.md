# Repository Guidelines

## Project Structure & Module Organization

`frankendoodle/` contains the Python package. Local Parakeet speech recognition,
deterministic slide extraction, contact-sheet deduplication helpers, semantic plan
slicing, and Markdown/LaTeX/PDF rendering live here, driven by the staged CLI in
`frankendoodle/skill_cli.py` and the agent skill in `.agents/skills/lecture-notes/`
(symlinked into `.claude/skills/lecture-notes` for Claude Code). `.claude-plugin/` holds
the Claude Code plugin and marketplace manifests that publish the same skill.

- `core/` holds shared configuration, dataclasses, language metadata, run-library
  helpers, and utilities.
- `ai/` holds Parakeet ASR (`transcribe.py`), contact-sheet/group merge logic
  (`dedup.py`), section splitting, semantic plan slicing, and digest parsing
  (`summarize.py`), and the static linter for agent-written sections (`lint.py`).
- `video/` holds `ffmpeg` wrappers (`media.py`), preview grids and pane geometry
  (`content.py`), and slide detection with border cropping (`slides.py`). Board frames are
  reference material for the note writers, who redraw useful drawings as SVG figures.
- `render/` holds Markdown, LaTeX (`tectonic`), and ReportLab PDF renderers, slide and
  figure markers (`slide_placement.py`), and SVG figure loading via svglib (`figures.py`).
- `pipeline.py` provides `work_dir_for` and `render_document`.
- `tests/` mirrors package behavior.

Do not commit generated media or model artifacts from `data/`, `runs/`,
`pdf_results/`, caches, or `.venv/`.

## Build, Test, and Development Commands

- `uv sync` installs dependencies (`parakeet-mlx` is included automatically on macOS).
- `uv sync --extra cuda` adds PyTorch/Transformers support for Parakeet on NVIDIA GPUs.
- `uv run frankenDoodle --help` (alias `uv run frankenDoodle-skill --help`) shows the
  staged CLI commands (`prepare`, `extract-slides`, `apply-dedup`, `build-sections`,
  `digest-input`, `render`).
- The skill calls the global `frankenDoodle-skill` command; `uv tool install --editable .`
  points it at this working copy.
- `uv run pytest -q` runs the complete test suite.
- `uv run python -m compileall -q frankendoodle scripts tests` provides a quick syntax check.

## Coding Style & Naming Conventions

Target Python 3.11 or newer. Use four-space indentation, type hints for public
interfaces, `snake_case` for functions and modules, and `PascalCase` for classes.
Prefer `pathlib.Path`, small single-purpose functions, and the existing `logging`
and configuration abstractions.

## Testing Guidelines

Tests use pytest and follow `tests/test_<area>.py` with functions named
`test_<behavior>`. Add regression tests for behavioral changes, especially CLI stage
contracts, cache compatibility, slide deduplication, semantic section planning, and
Markdown/PDF rendering. Mock heavyweight models where possible.

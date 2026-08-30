# Repository Guidelines

## Project Structure & Module Organization

`frankendoodle/` contains the Python package. The main workflow is coordinated by
`pipeline.py`. Shared configuration, models, and helpers live in `core/`; model
inference, ASR, prompting, and summarization live in `ai/`; frame extraction, OCR,
cleanup, and slide detection live in `video/`; document output lives in `render/`.
Localized Jinja prompts stay under `frankendoodle/prompts/<language>/`. The
Streamlit entry point is `app.py`, while the CLI is exposed from
`frankendoodle/cli.py`. Tests mirror package behavior in `tests/`. Use the grouped
`scripts/batch/`, `scripts/benchmarks/`, and `scripts/vllm/` directories for
reproducible operations, not reusable application logic.

Do not commit generated media or model artifacts from `data/`, `runs/`,
`pdf_results/`, caches, or `.venv/`.

## Build, Test, and Development Commands

- `uv sync` installs the base application and development dependencies.
- `uv sync --extra cuda` adds NVIDIA inference support; use other optional extras
  only for the backend being tested.
- `uv run streamlit run app.py` starts the local web interface.
- `uv run frankenDoodle path/to/lecture.mp4 --detail detailed --out output/` runs the
  CLI pipeline for one lecture.
- `uv run pytest -q` runs the complete test suite.
- `uv run python -m compileall -q frankendoodle scripts` provides a quick syntax
  check before longer GPU-backed validation.

## Coding Style & Naming Conventions

Target Python 3.11 or newer. Use four-space indentation, type hints for public
interfaces, `snake_case` for functions and modules, and `PascalCase` for classes.
Prefer `pathlib.Path`, small single-purpose functions, and the existing `logging`
and configuration abstractions. Keep prompts in language-specific templates and
avoid embedding prompt text in Python. There is no configured formatter or linter;
match nearby code and keep diffs focused.

## Testing Guidelines

Tests use pytest and follow `tests/test_<area>.py` with functions named
`test_<behavior>`. Add regression tests for every behavioral change, especially
prompt parsing, cache compatibility, backend selection, and Markdown/PDF rendering.
Use fixtures from `tests/conftest.py`. Mock heavyweight models where possible;
reserve real GPU runs for targeted smoke tests.

## Commit & Pull Request Guidelines

Recent commits use short, imperative summaries such as `add render` and
`support Gemma 4 and Parakeet`. Keep each commit scoped to one change. Pull requests
should explain user-visible behavior, list validation commands, note model/hardware
requirements, and link related issues. Include screenshots for Streamlit changes
and sample output paths for rendering changes, but never attach large generated
artifacts or credentials.

## Configuration & Security

Keep Hugging Face tokens and service credentials in environment variables. Do not
hard-code local absolute paths or secrets. Preserve backward compatibility for
cached JSON artifacts unless a migration is included.

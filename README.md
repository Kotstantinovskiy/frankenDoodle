# frankenDoodle

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Turn a lecture recording into study notes: a typeset PDF, Markdown and LaTeX, with the
slides, the formulas from the board, and board drawings redrawn as clean vector figures.

frankenDoodle has two parts:

- **A command-line tool** (`frankenDoodle-skill`) that does the mechanical work on your
  own machine: speech recognition with NVIDIA Parakeet, slide detection with `ffmpeg`,
  and rendering to PDF, Markdown and LaTeX.
- **An agent skill** (`lecture-notes`) for Claude Code, Gemini CLI or Google Antigravity
  that does the parts that need judgment: spotting duplicate slides, splitting the lecture
  into chapters by topic, and writing the notes.

## Features

- Local speech recognition with Parakeet TDT 0.6B v3 (25 European languages) on Apple
  Silicon (MLX) or NVIDIA GPUs. The audio never leaves your computer.
- Slide extraction for slide decks, blackboards and whiteboards, screencasts, and
  split-screen recordings (for example a board on one side and slides on the other).
- Duplicate slides are merged, and dark letterbox borders and player chrome are cropped.
- Chapters follow topic changes, use the same math notation throughout, and leave out
  breaks and course logistics.
- Useful board drawings are redrawn as SVG figures instead of pasted as blurry photos.
- Notes in Russian, English, Ukrainian, German, French, Spanish, Italian, Portuguese,
  Polish, Czech, Dutch or Turkish.
- Transcripts and extracted slides are cached per video, so running a lecture again is fast.

## Requirements

- macOS on Apple Silicon, or Linux with an NVIDIA GPU.
- [uv](https://docs.astral.sh/uv/) (it installs Python 3.11+ for you if needed).
- `ffmpeg`.
- [Tectonic](https://tectonic-typesetting.github.io/) for the LaTeX PDF. Optional: without
  it the PDF is built with ReportLab.
- One of the agents: [Claude Code](https://code.claude.com),
  [Gemini CLI](https://geminicli.com) or [Google Antigravity](https://antigravity.google).

The first run downloads the Parakeet model from Hugging Face.

## Installation

### 1. System tools

macOS:

```bash
brew install uv ffmpeg tectonic
```

Linux: install `ffmpeg` with your package manager, uv with
`curl -LsSf https://astral.sh/uv/install.sh | sh`, and Tectonic as described in
[its docs](https://tectonic-typesetting.github.io/book/latest/installation/).

### 2. The command-line tool

```bash
uv tool install git+https://github.com/Kotstantinovskiy/frankenDoodle
```

On Linux with an NVIDIA GPU, add the `cuda` extra:

```bash
uv tool install "frankenDoodle[cuda] @ git+https://github.com/Kotstantinovskiy/frankenDoodle"
```

Check that it works with `frankenDoodle-skill --help`. To update later, run the same
install command with `--reinstall`; to remove it, run `uv tool uninstall frankendoodle`.

### 3. The skill for your agent

**Claude Code** (2.1.275 or later), inside a session:

```text
/plugin install lecture-notes --marketplace Kotstantinovskiy/frankenDoodle
```

On older versions, add the marketplace first:

```text
/plugin marketplace add Kotstantinovskiy/frankenDoodle
/plugin install lecture-notes@frankendoodle
```

**Gemini CLI:**

```bash
gemini skills install https://github.com/Kotstantinovskiy/frankenDoodle --path .agents/skills/lecture-notes
```

**Antigravity** (app, IDE and CLI read the same global folder):

```bash
git clone https://github.com/Kotstantinovskiy/frankenDoodle ~/.local/share/frankenDoodle
mkdir -p ~/.gemini/config/skills
ln -s ~/.local/share/frankenDoodle/.agents/skills/lecture-notes ~/.gemini/config/skills/lecture-notes
```

Update it with `git -C ~/.local/share/frankenDoodle pull`.

**Any other agent that supports Agent Skills:** copy `.agents/skills/lecture-notes` into
that agent's skills folder.

Inside a clone of this repository nothing needs installing for the skill: Claude Code
finds it through `.claude/skills/` and Antigravity through `.agents/skills/`.

## Usage

Ask your agent in plain words, for example:

> Make detailed study notes in English from `~/Lectures/lecture-05.mp4` and save the PDF to `~/Desktop`.

In Claude Code you can also call the skill directly with `/lecture-notes:lecture-notes`.

The agent then runs the pipeline. Steps marked *local* run on your machine and cost no
tokens; the others are done by the agent, mostly in small subagents so that the main
conversation stays light:

1. *Local:* extract the audio, transcribe it with Parakeet, and make a preview of the
   video frame.
2. The agent looks at the preview and picks the layout: slides, board, screencast,
   speaker only, or several panes.
3. *Local:* detect candidate slides and lay them out on numbered contact sheets.
4. A subagent marks duplicate and badly captured slides on the contact sheets.
5. *Local:* merge the duplicates and build the transcript with slide markers.
6. A subagent splits the lecture into chapters by topic and agrees on shared notation.
7. *Local:* cut the transcript and slides into one packet per chapter.
8. Subagents write the chapters in parallel and redraw board drawings as SVG figures.
9. *Local:* check every chapter for broken math, markers and figures. The agent fixes
   what the check reports, smooths the seams between chapters, and writes the title,
   abstract, outline and glossary.
10. *Local:* render the PDF, Markdown, LaTeX and the plain transcript.

You can ask for a notes language, a detail level (`brief`, `standard` or `detailed`), and
whether the PDF should include slide pictures and timecodes.

### Output

The final files are named after the title of the notes and copied to the folder you named:

- `<title>.pdf` with the notes
- `<title>.md` with the same notes in Markdown, and `document.tex` with the LaTeX source
- `<title>_transcript.txt` with the full transcript

Working files and caches live in `~/.cache/frankenDoodle/<video name>_<hash>/`.

### Privacy

Audio and video are processed only on your computer. The agent's language model sees the
transcript text, downscaled slide images, and the notes it writes.

## Command-line reference

The agent calls these stages for you, but you can run them yourself
(`frankenDoodle` is an alias of `frankenDoodle-skill`):

```bash
frankenDoodle-skill prepare lecture.mp4 --language en
frankenDoodle-skill extract-slides <work_dir> --mode slides
# split-screen recording, board on the left and slides on the right:
frankenDoodle-skill extract-slides <work_dir> --pane board:0,0,475,1000 --pane slides:478,0,1000,1000
frankenDoodle-skill apply-dedup <work_dir> --decisions <work_dir>/agent/dedup_decisions.json
frankenDoodle-skill build-sections <work_dir> --plan <work_dir>/agent/plan.json
frankenDoodle-skill digest-input <work_dir>
frankenDoodle-skill render <work_dir> --doc-language en --detail detailed --out ~/Desktop
```

Each command prints JSON. `frankenDoodle-skill <command> --help` lists all options. The
file formats the agent writes between stages are described in
[`references/formats.md`](.agents/skills/lecture-notes/references/formats.md).

## Development

```bash
git clone https://github.com/Kotstantinovskiy/frankenDoodle
cd frankenDoodle
uv sync                        # on Linux with an NVIDIA GPU: uv sync --extra cuda
uv run pytest -q
uv tool install --editable .   # puts frankenDoodle-skill on PATH, running your working copy
```

Project layout:

```text
frankendoodle/
  core/          settings, data models, languages and helpers
  ai/            Parakeet speech recognition, slide dedup, chapter slicing, section linter
  video/         ffmpeg wrappers, layout previews and slide detection
  render/        Markdown, LaTeX (Tectonic), ReportLab PDF and SVG figures
  pipeline.py    work folder lookup and final rendering
  skill_cli.py   the staged command-line tool the skill drives
.agents/skills/  the lecture-notes skill (symlinked into .claude/skills/)
.claude-plugin/  Claude Code plugin and marketplace manifests
scripts/         benchmarks and one-off helpers
tests/           pytest suite
```

Issues and pull requests are welcome. Please run `uv run pytest -q`, `ruff check` and
`ruff format` before opening a pull request.

## License

frankenDoodle is released under the [MIT License](LICENSE). The Parakeet model weights
it downloads are published by NVIDIA under
[CC BY 4.0](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3).

## Acknowledgements

Built on [NVIDIA Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3),
[parakeet-mlx](https://github.com/senstella/parakeet-mlx), [FFmpeg](https://ffmpeg.org),
[Tectonic](https://tectonic-typesetting.github.io), [ReportLab](https://www.reportlab.com)
and [svglib](https://github.com/deeplook/svglib).

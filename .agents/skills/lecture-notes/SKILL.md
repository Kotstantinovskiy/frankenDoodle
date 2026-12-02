---
name: lecture-notes
description: >-
  Convert a video or audio lecture into structured Markdown, LaTeX, and PDF study notes
  using local Parakeet speech recognition and deterministic slide extraction from
  frankenDoodle, while delegating visual slide deduplication, semantic chapter planning,
  and parallel section writing to isolated subagents. Use when the user asks to transcribe,
  summarize, or make PDF notes from a lecture recording.
---

# Lecture Notes Skill

This workflow runs audio extraction, Parakeet speech-to-text, deterministic slide
extraction, semantic section slicing, and LaTeX/PDF rendering locally via the
`frankenDoodle-skill` command, and uses isolated subagents for visual deduplication,
semantic planning, and note writing.

## Context & Token Budget Rules (Read First)

1. **Never load raw slides or full transcripts into the coordinator's main context.**
   Opening dozens of images in one chat causes quadratic token blowup.
2. **Isolate heavy steps in subagents:**
   - **Visual dedup:** 1 fast/lightweight subagent (`flash` / `haiku`) reads the 3×3
     contact sheets and writes `dedup_decisions.json`.
   - **Semantic chapter planning:** 1 fast text-only subagent (`flash` / `haiku`) reads
     `plan_input.txt` (full transcript with inline `[SLIDE N @ MM:SS]` markers, zero
     images) and writes `plan.json` with logical chapters, shared notation, and `skip`
     flags for breaks, course logistics, and other non-lecture parts.
   - **Section writing:** parallel subagents (1 section per subagent, or batches of 2 if
     more than 12 sections). Each subagent reads ONLY its own `section_NNN_context.md`
     (global chapter map + shared notation), `section_NNN_transcript.txt`, and its
     `slides_view/slide_NNN.jpg` images, writes `section_NNN.md` (plus SVG redraws of
     useful board drawings), and replies in 1 line.
   - **Full-text review & digest:** read `digest_input.txt` (full parsed Markdown, zero
     images) to polish any residual seam overlap or notation drift across sections and
     write `digest.md`.
3. **Never write LaTeX or PDF manually.** Always render via `frankenDoodle-skill render`.
4. Read [references/formats.md](./references/formats.md) before writing subagent prompts.

---

## Step-by-Step Workflow

### Step 0: Check the local tools

Run `frankenDoodle-skill --help` and `ffmpeg -version`.
- If `frankenDoodle-skill` is not found, ask the user whether to install it, then run
  `uv tool install git+https://github.com/Kotstantinovskiy/frankenDoodle`
  (on Linux with an NVIDIA GPU:
  `uv tool install "frankenDoodle[cuda] @ git+https://github.com/Kotstantinovskiy/frankenDoodle"`).
- If `ffmpeg` is missing, stop and ask the user to install it (`brew install ffmpeg` on
  macOS, the system package manager on Linux).
- `tectonic` is optional: without it the PDF is built by the ReportLab fallback.

### Step 1: Prepare audio, transcript, and layout preview (local, 0 tokens)

```bash
frankenDoodle-skill prepare "<path/to/lecture.mp4>" --language ru
```

Optional flags: `--language ""` (auto-detect), `--asr-device cuda:0`, `--asr-batch-size 4`.

Capture `work_dir`, `has_video`, `preview_grid`, and `layout_frame` from the JSON output.
If `has_video` is `false`, skip directly to Step 4 (`apply-dedup` without `--decisions`).

### Step 2: Inspect layout (1 image in coordinator)

Read `preview_grid` (a single 6-frame preview image) and classify the lecture:
- `slides` — presentation deck or PDF pages
- `board` — whiteboard or blackboard
- `screencast` — code editor, terminal, notebook, or desktop demo
- `talking` — speaker only, no visual teaching material

If the frame is clearly **split**, also read `layout_frame` to determine exact coordinates
in `0..1000`:
- **One teaching pane** (e.g. speaker webcam next to slides/code with NO board on the
  webcam side): pass `--mode slides --region "x1,y1,x2,y2"`.
- **Two teaching panes** (e.g. whiteboard with handwritten formulas on the left AND
  presentation slides on the right): extract BOTH panes independently with repeatable
  `--pane <mode>:<x1>,<y1>,<x2>,<y2>` (one pane per mode, and no `--region`). This produces
  sharp, full-width presentation slides AND separate whiteboard snapshots (and builds
  separate dedup contact sheets per pane).

Board snapshots are **reference material**, not PDF pictures: section writers read them,
copy formulas into the text, and redraw useful drawings as SVG figures (Step 6). Slides
and screencasts go into the PDF as pictures unless the dedup reviewer marks a frame as
poorly captured.

### Step 3: Extract slides and build 3×3 contact sheets (local, 0 tokens)

Single pane:

```bash
frankenDoodle-skill extract-slides "<work_dir>" --mode slides
```

Multi-pane composite recording (e.g. whiteboard left + slides right):

```bash
frankenDoodle-skill extract-slides "<work_dir>" \
  --pane slides:478,0,1000,1000 \
  --pane board:0,0,475,1000
```

If `raw_slides == 0`, skip visual dedup and go straight to Step 4 (`apply-dedup` without `--decisions`).

### Step 4: Visual slide deduplication (lightweight subagent)

Launch **one fast subagent** (`flash` / `haiku`) with:
- The contact sheets from Step 3 (`sheet_index`, `pane`, `image`, `count`).
- The deduplication rules and JSON schema from [references/formats.md](./references/formats.md),
  including the `poor` list for slide/screencast frames that are blurry, cut off, or covered
  by the lecturer (those become reference material instead of PDF pictures).
- Instruction to write `<work_dir>/agent/dedup_decisions.json` and reply with 1 line.

Then apply decisions and generate `plan_input.txt` (local):

```bash
frankenDoodle-skill apply-dedup "<work_dir>" \
  --decisions "<work_dir>/agent/dedup_decisions.json"
```

*(For audio-only or `talking` lectures, omit `--decisions`.)*

### Step 5: Semantic chapter planning

Launch **one fast text-only subagent** (`flash` / `haiku`) to read `<work_dir>/agent/plan_input.txt`
and write `<work_dir>/agent/plan.json` following Section 2 of
[references/formats.md](./references/formats.md):
- Split strictly on real topic transitions (typically 5–10 chapters for a 60–120 min
  lecture), never mid-example or mid-proof.
- Assign every unique slide ID to **at most one** chapter where it is substantively used.
- Extract a shared `notation` list so all parallel section writers use identical LaTeX
  symbols.
- Mark everything that is not lecture content with `"skip": true`: breaks, mic checks,
  course organization (grading, homework, deadlines, schedule), seminar announcements, and
  off-topic chatter. Organizational material never goes into the notes (a section marked
  `"kind": "admin"` is dropped as well).

Then slice the lecture and build per-section context files (local):

```bash
frankenDoodle-skill build-sections "<work_dir>" \
  --plan "<work_dir>/agent/plan.json"
```

### Step 6: Summarize sections in parallel (parallel subagents)

Fan out across all sections in `sections_manifest.json` in parallel (1 section per
subagent; if more than 12 sections, group 2 adjacent sections per subagent).

Give each subagent:
- Target language (`ru` or `en`) and detail level (`brief`, `standard`, or `detailed`).
- Its exact `context_path` (global chapter map + boundary rules + shared notation),
  `transcript_path`, `{index, pane, reference_only, view_image, full_image}` slides,
  `output_path`, `figures_dir`, and `figure_prefix`.
- Section formatting rules (no organizational remarks; on-topic audience questions as a
  `> **Вопрос из зала.** … > **Ответ.** …` aside), allowed LaTeX subset,
  `[[SLIDE:ID|caption]]` marker rules, and the board/figure rules (`[[FIGURE:name|caption]]`, SVG subset) from
  [references/formats.md](./references/formats.md). In short: place every regular slide;
  for `reference_only` frames copy formulas into the text, redraw useful diagrams, graphs,
  and schemes as SVG files `<figures_dir>/<figure_prefix>figN.svg`, and place a reference
  frame itself with `[[SLIDE:ID|caption]]` only when its drawing is too complex to redraw.
- Instruction to read its files, write Markdown directly to `output_path`, and reply ONLY
  with: `Section N done: <TITLE>`.

### Step 7: Full-text consistency review and document header (digest)

Run:

```bash
frankenDoodle-skill digest-input "<work_dir>"
```

If any sections are missing or empty, re-run only those sections and repeat.

`digest-input` automatically runs a static linter across all raw section files (checking
`TITLE:` headers, unclosed code fences or `$$` blocks, unbalanced `$` math, disallowed
LaTeX commands, heading levels, missing/unknown/duplicate `[[SLIDE:ID]]` markers, and
`[[FIGURE:name]]` markers whose SVG is missing or broken) and
prepends `=== AUTOMATED LINT REPORT ===` to `digest_input.txt` (and returns `lint_issues`
in JSON).

Read `<work_dir>/agent/digest_input.txt` (full text of all sections, zero images) — either
directly in the coordinator or via one editor subagent — and:
1. Fix **every** issue listed in `AUTOMATED LINT REPORT`, and check section seams for
   residual repetition, inconsistent notation, or factual contradictions. Edit affected
   `agent/sections/output/section_NNN.md` files directly.
2. Write `<work_dir>/agent/digest.md` (`### TITLE`, `### ABSTRACT`, `### OUTLINE`,
   `### GLOSSARY`) covering the entire lecture per Section 4 of
   [references/formats.md](./references/formats.md).

### Step 8: Render final PDF, Markdown, LaTeX, and transcript (local, 0 tokens)

```bash
frankenDoodle-skill render "<work_dir>" \
  --doc-language ru \
  --detail detailed \
  --out "<output_dir>"
```

Verify the JSON output lists `pdf`, `markdown`, `tex`, and `transcript` (check `warnings`
for any LaTeX fallback). Share the output paths and a brief summary with the user.

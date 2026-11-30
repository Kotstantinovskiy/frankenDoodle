---
name: lecture-notes
description: >-
  Convert a video or audio lecture into structured Markdown, LaTeX, and PDF study notes
  using local Parakeet speech recognition and deterministic slide extraction from
  frankenDoodle, while delegating visual slide deduplication, semantic chapter planning,
  and parallel section writing to isolated subagents. Use when the user asks to transcribe,
  summarize, or make PDF notes from a lecture recording.
---

# Lecture Notes Skill (Claude Code / Antigravity)

This workflow runs audio extraction, Parakeet speech-to-text, deterministic slide
extraction, semantic section slicing, and LaTeX/PDF rendering locally via
`uv run frankenDoodle-skill`, and uses isolated subagents for visual deduplication,
semantic planning, and note writing.

## Context & Token Budget Rules (Read First)

1. **Never load raw slides or full transcripts into the coordinator's main context.**
   Opening dozens of images in one chat causes quadratic token blowup.
2. **Isolate heavy steps in subagents:**
   - **Visual dedup:** 1 fast/lightweight subagent (`flash` / `haiku`) reads the 3×3
     contact sheets and writes `dedup_decisions.json`.
   - **Semantic chapter planning:** 1 fast text-only subagent (`flash` / `haiku`) reads
     `plan_input.txt` (full transcript with inline `[SLIDE N @ MM:SS]` markers, zero
     images) and writes `plan.json` with logical chapters, shared notation, and optional
     `skip`/`admin` flags for breaks or logistics.
   - **Section writing:** parallel subagents (1 section per subagent, or batches of 2 if
     more than 12 sections). Each subagent reads ONLY its own `section_NNN_context.md`
     (global chapter map + shared notation), `section_NNN_transcript.txt`, and its
     `slides_view/slide_NNN.jpg` images, writes `section_NNN.md`, and replies in 1 line.
   - **Full-text review & digest:** read `digest_input.txt` (full parsed Markdown, zero
     images) to polish any residual seam overlap or notation drift across sections and
     write `digest.md`.
3. **Never write LaTeX or PDF manually.** Always render via `frankenDoodle-skill render`.
4. Read [references/formats.md](./references/formats.md) before writing subagent prompts.

---

## Step-by-Step Workflow

### Step 1: Prepare audio, transcript, and layout preview (local, 0 tokens)

```bash
uv run frankenDoodle-skill prepare "<path/to/lecture.mp4>" --language ru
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

If the frame is clearly **split** (e.g. webcam next to slides/code, and the webcam side
has NO board or handwritten formulas), also read `layout_frame` and pass
`--region "x1,y1,x2,y2"` (in `0..1000`). If BOTH halves contain teaching material (e.g.
whiteboard on the left and slides on the right), do NOT pass `--region`.

### Step 3: Extract slides and build 3×3 contact sheets (local, 0 tokens)

```bash
uv run frankenDoodle-skill extract-slides "<work_dir>" --mode slides
```

If `raw_slides == 0`, skip visual dedup and go straight to Step 4 without `--decisions`.

#### Optional Step 3b (whiteboard lectures): Remove lecturer & crop board with SAM 2

For `board` recordings where the lecturer stands in front of the board or the frame has
walls/desks around the board, have a lightweight vision subagent inspect the frames (or
contact sheets) and write `<work_dir>/agent/regions.json` with rough `[x1, y1, x2, y2]`
boxes for `board` and `person` (see [references/formats.md](./references/formats.md)),
then run:

```bash
uv run frankenDoodle-skill clean-slides "<work_dir>" --regions "<work_dir>/agent/regions.json"
```

SAM 2 replaces the lecturer silhouette with real board pixels via masked temporal median,
crops tightly to the board, records any unresolved `occluded` frames (so dedup never picks
them over clean frames), and rebuilds the 3×3 contact sheets. You can also pass
`--target final` after Step 4 to clean only the kept unique slides.

### Step 4: Visual slide deduplication (lightweight subagent)

Launch **one fast subagent** (`flash` / `haiku`) with:
- The contact sheets from Step 3 (`sheet_index`, `image`, `count`).
- The deduplication rules and JSON schema from [references/formats.md](./references/formats.md).
- Instruction to write `<work_dir>/agent/dedup_decisions.json` and reply with 1 line.

Then apply decisions and generate `plan_input.txt` (local):

```bash
uv run frankenDoodle-skill apply-dedup "<work_dir>" \
  --decisions "<work_dir>/agent/dedup_decisions.json"
```

*(For audio-only or `talking` lectures, omit `--decisions`.)*

### Step 5: Semantic chapter planning (1 fast text-only subagent, 0 images)

Launch **one fast subagent** (`flash` / `haiku`) to read `<work_dir>/agent/plan_input.txt`
and write `<work_dir>/agent/plan.json` following Section 2 of
[references/formats.md](./references/formats.md):
- Split strictly on real topic transitions (typically 5–10 chapters for a 60–120 min
  lecture), never mid-example or mid-proof.
- Assign every unique slide ID to **at most one** chapter where it is substantively used.
- Extract a shared `notation` list so all parallel section writers use identical LaTeX
  symbols.
- Mark pure breaks, mic checks, or off-topic chatter with `"skip": true`, and short course
  logistics/grading intros with `"kind": "admin"` (or `"skip": true` if the user wants
  pure theory).

Then slice the lecture and build per-section context files (local):

```bash
uv run frankenDoodle-skill build-sections "<work_dir>" \
  --plan "<work_dir>/agent/plan.json"
```

### Step 6: Summarize sections in parallel (parallel subagents)

Fan out across all sections in `sections_manifest.json` in parallel (1 section per
subagent; if more than 12 sections, group 2 adjacent sections per subagent).

Give each subagent:
- Target language (`ru` or `en`) and detail level (`brief`, `standard`, or `detailed`).
- Its exact `context_path` (global chapter map + boundary rules + shared notation),
  `transcript_path`, `{index, view_image}` slides, and `output_path`.
- Section formatting rules, allowed LaTeX subset, and `[[SLIDE:ID|caption]]` marker rules
  from [references/formats.md](./references/formats.md).
- Instruction to read its files, write Markdown directly to `output_path`, and reply ONLY
  with: `Section N done: <TITLE>`.

### Step 7: Full-text consistency review and document header (digest)

Run:

```bash
uv run frankenDoodle-skill digest-input "<work_dir>"
```

If any sections are missing or empty, re-run only those sections and repeat.

Otherwise, read `<work_dir>/agent/digest_input.txt` (full text of all sections, zero
images) — either directly in the coordinator or via one editor subagent — and:
1. Check section seams for residual repetition, inconsistent notation, or disallowed LaTeX
   commands. If any section needs cleanup, edit its `agent/sections/output/section_NNN.md`
   file directly.
2. Write `<work_dir>/agent/digest.md` (`### TITLE`, `### ABSTRACT`, `### OUTLINE`,
   `### GLOSSARY`) covering the entire lecture per Section 4 of
   [references/formats.md](./references/formats.md).

### Step 8: Render final PDF, Markdown, LaTeX, and transcript (local, 0 tokens)

```bash
uv run frankenDoodle-skill render "<work_dir>" \
  --doc-language ru \
  --detail detailed \
  --out "<output_dir>"
```

Verify the JSON output lists `pdf`, `markdown`, `tex`, and `transcript` (check `warnings`
for any LaTeX fallback). Share the output paths and a brief summary with the user.

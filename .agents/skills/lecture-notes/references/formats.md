# Formats and Rules for Subagents

Exact formats expected by `frankenDoodle-skill` and the PDF/LaTeX renderer. Include the
relevant section below in subagent prompts.

---

## 1. Visual Slide Deduplication (`dedup_decisions.json`)

Each contact sheet shows `count` lecture frames in chronological order with a red badge
numbered `1..count` in the top-left corner of each frame.

### Rules
- Put frames with **no teaching material** in `discard`: speaker-only talking head, empty
  splash, loading screen, empty room, OS notification. Keep diagrams, plots, formulas,
  boards, and code/IDE screens even with little text. Keep one representative frame if a
  demo video illustrates a concept; discard redundant consecutive frames of the same clip.
- Group frames showing the **same** content into one group:
  - Same content if only webcam overlay, lecturer pose/position, cursor/highlight, noise,
    minor camera jitter, or clock/timer changed.
  - Different content if the slide title, text, formulas, diagrams, or code changed, or if
    a whiteboard was erased and rewritten.
  - Progressive builds or incremental board writing on the same topic: group together and
    pick the cleanest, most complete unobstructed frame as `keep`.
- Every badge `1..count` must appear in either `discard` or exactly one group.

### JSON Schema (`<work_dir>/agent/dedup_decisions.json`)

```json
{
  "sheets": [
    {
      "sheet_index": 1,
      "discard": [1],
      "groups": [
        {"same": [2, 3], "keep": 3},
        {"same": [4], "keep": 4}
      ]
    }
  ]
}
```

---

## 1b. Optional SAM 2 Board Cleanup Regions (`regions.json`)

Used by `frankenDoodle-skill clean-slides <work_dir> --regions <work_dir>/agent/regions.json`
on whiteboard lectures to remove the lecturer via masked temporal median and crop tightly
to the board. Coordinates are `[x1, y1, x2, y2]` in `0..1000` (or `0..1`).

```json
{
  "default": {"board": [40, 30, 960, 920], "person": null},
  "slides": {
    "1": {"person": [340, 210, 560, 920]},
    "2": {"board": [40, 30, 960, 920], "person": [120, 220, 310, 920]}
  }
}
```

- `board`: rough rectangle covering all teaching material (if the frame shows two boards
  or a board plus slides, cover all of them with one box; set `null` to skip cropping).
- `person`: rough rectangle around the lecturer whenever they overlap the board (`null`
  when the board is unobstructed).

---

## 2. Semantic Chapter Plan (`plan.json`)

Read `<work_dir>/agent/plan_input.txt` (full lecture transcript with inline
`[SLIDE N @ MM:SS (Ns)]` markers and periodic timestamps).

### Rules
- Partition the lecture into coherent, non-overlapping semantic chapters strictly at topic
  transitions (typically 5–10 chapters for a 60–120 min lecture; 8–20 min each). Never cut
  in the middle of an example, derivation, or proof.
- Timestamps `start` and `end` are in seconds (floats/ints) matching the transcript anchors.
- Assign each unique slide ID (`1..M`) to **at most one** chapter where that slide is
  substantively discussed. Do not assign the same slide ID to two chapters.
- Mark pure breaks, mic/tech checks, or off-topic Q&A pauses with `"skip": true`.
- Mark short course logistics/grading announcements with `"kind": "admin"` (or `"skip": true`
  if the user requested pure theory only); normal lecture chapters use `"kind": "content"`.
- Extract a concise `notation` list (4–10 items) of canonical math symbols used in the
  lecture so all parallel section writers use identical LaTeX notation.

### JSON Schema (`<work_dir>/agent/plan.json`)

```json
{
  "lecture_topic": "Concise lecture topic",
  "notation": [
    "s_t \\in \\mathcal{S} — state, a_t \\in \\mathcal{A} — action",
    "\\pi(a_t \\mid s_t) — agent policy"
  ],
  "sections": [
    {
      "index": 1,
      "title": "Course logistics",
      "start": 0.0,
      "end": 260.0,
      "slide_indices": [1],
      "summary": "Grading structure and homework format",
      "kind": "admin",
      "skip": false
    },
    {
      "index": 2,
      "title": "Decision processes and behavior cloning",
      "start": 260.0,
      "end": 1370.0,
      "slide_indices": [2, 3, 4, 5],
      "summary": "RL vs supervised learning, behavior cloning, distribution shift, DAgger",
      "kind": "content",
      "skip": false
    }
  ]
}
```

---

## 3. Section Markdown (`agent/sections/output/section_NNN.md`)

Each writer subagent reads its `section_NNN_context.md`, `section_NNN_transcript.txt`, and
assigned `slides_view/slide_NNN.jpg` images.

### Writing Rules
- Rely ONLY on the section transcript and attached slide images (inspect BOTH slides and
  any handwritten whiteboard formulas). Do not invent outside facts. Silently omit
  unintelligible fragments.
- Follow `section_NNN_context.md`: use the shared notation consistently, do NOT repeat
  topics already covered in earlier chapters, and do NOT spill into the next chapter.
- If `kind=admin`, write only a brief 3–5 bullet summary of concrete course logistics.
- Fix obvious automatic speech recognition mistakes using context and visible slide text.
- Copy formulas shown on slides/boards accurately, symbol for symbol.
- Write cleanly as study notes: do NOT write meta-phrases like "the lecturer says", "on
  this slide we see", or "in this fragment".
- Detail level (for `kind=content`):
  - `brief`: concise — 5–8 sentences plus a short bullet list of key facts.
  - `standard`: thorough core coverage — roughly 400–650 words plus formulas and lists.
  - `detailed`: comprehensive — full derivations, intermediate steps, formula explanations,
    and examples from speech and slides.

### Allowed LaTeX Subset (strictly required for PDF compilation)
- Inline math: `$...$`; display math: `$$...$$` on its own block.
- Allowed commands/environments only:
  `\frac`, `\sum`, `\int`, `\prod`, `\sqrt`, `\lim`, `\partial`, `\nabla`, `\mathbb`,
  `\mathcal`, `\mathrm`, `\operatorname`, `\left`, `\right`, `\cdot`, `\times`, `\leq`,
  `\geq`, `\approx`, `\infty`, and environments `aligned`, `cases`, `pmatrix`, `bmatrix`.
- Do NOT use `\begin{equation}`, `\label`, `\ref`, `\newcommand`, `tikz`, or raw LaTeX
  image includes.

### Slide Placement Markers
- Place every slide assigned to the section **exactly once**, on its own standalone line,
  right after the paragraph or list it illustrates:
  `[[SLIDE:<ID>|<short caption>]]`
- Replace `<ID>` with the slide's numeric `index`.
- Caption: 3–8 words describing the slide content, no "Slide N", no timecode, no trailing
  period, no Markdown formatting inside the caption.
- Never place two markers on the same line.
- Do not use `#`, `##`, or `###` headings inside the body; use `####` only for distinct
  subtopics.

### Exact Output Format

```markdown
TITLE: <section title, 3-7 words, no trailing period>

<body in Markdown with paragraphs, `-` lists, `$...$` / `$$...$$` formulas, and
`[[SLIDE:<ID>|<caption text>]]` lines>
```

---

## 4. Full-Text Consistency Review & Digest (`<work_dir>/agent/digest.md`)

Read `<work_dir>/agent/digest_input.txt` (full text of all sections):
1. Check every chapter boundary for duplicated explanations, notation mismatches, or
   disallowed LaTeX macros; edit affected `agent/sections/output/section_NNN.md` files if
   needed.
2. Write `<work_dir>/agent/digest.md` in the target document language (`ru` or `en`),
   keeping the exact `###` marker lines verbatim:

```markdown
### TITLE
<lecture title, 3-9 words, no quotes>

### ABSTRACT
<4-7 sentences summarizing what the lecture covers and what it leads to>

### OUTLINE
- <outline item 1>
- <outline item 2>

### GLOSSARY
- **term** — concise definition
- **term** — concise definition
```

Include 5–12 outline items and 6–15 glossary terms that actually appeared in the lecture.
Use LaTeX `$...$` inside the abstract or glossary definitions where helpful.

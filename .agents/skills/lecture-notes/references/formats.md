# Formats and Rules for Subagents

Exact formats expected by `frankenDoodle-skill` and the PDF/LaTeX renderer. Include the
relevant section below in subagent prompts.

---

## 1. Visual Slide Deduplication (`dedup_decisions.json`)

Each contact sheet shows `count` lecture frames of one `pane` (`slides`, `board`, or
`screencast`) in chronological order with a red badge numbered `1..count` in the top-left
corner of each frame.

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
- On `slides` and `screencast` sheets, list in `poor` every kept frame that would look bad
  as a picture in the PDF: blurry, cut off at an edge, or partly covered by the lecturer or
  a window. Such a frame stays available to the note writer but is not printed; a clean
  duplicate in the same group always wins over a poor one. Leave `poor` empty on `board`
  sheets: board frames are never printed automatically anyway.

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
      ],
      "poor": [4]
    }
  ]
}
```

---

## 2. Semantic Chapter Plan (`plan.json`)

Read `<work_dir>/agent/plan_input.txt` (full lecture transcript with inline
`[SLIDE N (pane) @ MM:SS (Ns)]` markers and periodic timestamps; `pane` is `slides`,
`board`, or `screencast`).

### Rules
- Partition the lecture into coherent, non-overlapping semantic chapters strictly at topic
  transitions (typically 5–10 chapters for a 60–120 min lecture; 8–20 min each). Never cut
  in the middle of an example, derivation, or proof.
- Timestamps `start` and `end` are in seconds (floats/ints) matching the transcript anchors.
- Assign each unique slide ID (`1..M`) to **at most one** chapter where that slide is
  substantively discussed. Do not assign the same slide ID to two chapters.
- Mark with `"skip": true` everything that is not lecture content: breaks, mic/tech checks,
  course organization (grading, homework rules, deadlines, chat links, schedule), seminar
  announcements, and off-topic Q&A. These parts never appear in the notes. Lecture chapters
  use `"kind": "content"`.
- On-topic audience questions stay inside the chapter where they are asked.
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
      "slide_indices": [],
      "summary": "Grading structure and homework format",
      "kind": "content",
      "skip": true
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
assigned `slides_view/slide_NNN.jpg` images. A slide with `reference_only: true` (every
`board` frame, and slides the dedup reviewer marked `poor`) is material to read, not a
picture to print; open its `full_image` when handwriting is hard to read in `view_image`.

### Writing Rules
- Rely ONLY on the section transcript and attached slide images (inspect BOTH slides and
  any handwritten whiteboard formulas). Do not invent outside facts. Silently omit
  unintelligible fragments.
- Follow `section_NNN_context.md`: use the shared notation consistently, do NOT repeat
  topics already covered in earlier chapters, and do NOT spill into the next chapter.
- Leave out everything organizational even inside a content chapter: grading, homework
  and deadlines, chat links, seminar plans, breaks, "next time we will…", greetings.
- Fix obvious automatic speech recognition mistakes using context and visible slide text.
- Copy formulas and key code snippets shown on slides/boards/notebooks accurately. Keep
  lines inside fenced code blocks under ~78 characters so they do not clip in LaTeX PDF.
- Write cleanly as study notes: do NOT write meta-phrases like "the lecturer says", "on
  this slide we see", or "in this fragment".
- Detail level:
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

### Audience Questions
- An on-topic question from the audience and the lecturer's answer go into a separate aside
  right after the paragraph about that topic (not collected at the end of the section).
  Write it as a Markdown blockquote: the question, an empty `>` line, then the answer. The
  PDF shows it as a sidebar with a vertical bar on the left:

  ```markdown
  > **Вопрос из зала.** <the question, rephrased as a clear self-contained question>
  >
  > **Ответ.** <the lecturer's answer, condensed; formulas allowed>
  ```
- Use `**Question.**` / `**Answer.**` in English notes. Every line of the aside starts
  with `>`; no slide/figure markers, headings, or code fences inside it.
- Leave out off-topic questions, organizational ones (deadlines, grading, recordings), and
  questions whose answer adds nothing beyond the main text.

### Slide Placement Markers
- Place every regular slide (`reference_only: false`) assigned to the section **exactly
  once**, on its own standalone line, right after the paragraph or list it illustrates:
  `[[SLIDE:<ID>|<short caption>]]`
- Place a `reference_only` frame only as a last resort, when its drawing is too complex to
  redraw faithfully (see below); otherwise leave it out.
- Replace `<ID>` with the slide's numeric `index`.
- Caption: 3–8 words describing the slide content, no "Slide N", no timecode, no trailing
  period, no Markdown formatting inside the caption.
- Never place two markers on the same line.
- Do not use `#`, `##`, or `###` headings inside the body; use `####` only for distinct
  subtopics.

### Board Frames and Redrawn Figures
- Copy every formula from a board frame into the text as LaTeX; never redraw formulas.
- Redraw a drawing that helps understanding (graph, diagram, tree, automaton, scheme,
  geometric construction, table sketch) as an SVG file and place it with a standalone line
  `[[FIGURE:<name>|<short caption>]]` right after the paragraph it illustrates. Same caption
  rules as for slides.
- Save it as `<figures_dir>/<figure_prefix>fig<N>.svg` (N = 1, 2, … within the section) and
  use the file name without `.svg` as `<name>`, e.g. `[[FIGURE:sec003_fig1|Дерево поиска]]`.
- Draw only what the board and the transcript confirm; do not add details, labels, or
  values that are not there. If several frames show the same drawing at different stages
  or with the lecturer in the way, combine them into the complete final state.
- Skip sketches with no teaching value (doodles, crossed-out attempts, seating plans).
- If the drawing is too complex to redraw faithfully (dense freehand sketch, anatomy, a
  photo-like picture), place the frame itself with `[[SLIDE:<ID>|<caption>]]` instead.

SVG subset (the renderer is svglib, which ignores anything else):
- Root: `<svg xmlns="http://www.w3.org/2000/svg" width="W" height="H" viewBox="0 0 W H"
  font-family="DejaVu Sans">` with W ≤ 800 and H ≤ 500.
- Elements: `line`, `polyline`, `polygon`, `rect`, `circle`, `ellipse`, `path`, `text`,
  `tspan`, `g`. Style with attributes (`stroke`, `fill`, `stroke-width`,
  `stroke-dasharray`, `font-size`, `font-weight`, `text-anchor`), not CSS `<style>` blocks.
- No `marker-end` / `<marker>` (draw arrowheads as small `polygon`s), no `<image>`,
  `<foreignObject>`, filters, masks, gradients, or external references.
- Text: `font-size` 12–16, black or dark colours on a white background; use Unicode for
  math in labels (α, β, ∑, ∫, √, ≤, →, x², xᵢ); keep labels short.
- Keep it clean: straight axes, aligned nodes, consistent spacing; at most 2–3 colours.

### Exact Output Format

```markdown
TITLE: <section title, 3-7 words, no trailing period>

<body in Markdown with paragraphs, `-` lists, `$...$` / `$$...$$` formulas,
`[[SLIDE:<ID>|<caption text>]]` and `[[FIGURE:<name>|<caption text>]]` lines>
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

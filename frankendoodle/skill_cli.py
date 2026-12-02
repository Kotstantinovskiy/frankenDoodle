"""Staged CLI for running frankenDoodle with an external agent (Claude Code / Antigravity).

Runs audio extraction, local Parakeet speech recognition, deterministic slide detection,
contact-sheet stitching, semantic section slicing, and Markdown/LaTeX/PDF rendering locally,
while delegating visual review, semantic chapter planning, and note writing to the agent.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import shutil
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from .ai import dedup, lint, summarize
from .ai import transcribe as asr
from .core import languages
from .core.config import DEFAULT_LLM_LABEL, Settings
from .core.models import MediaInfo, Section, Slide, Transcript
from .core.utils import (
    ensure_dir,
    fmt_ts,
    read_json,
    text_key,
    write_json,
)
from .pipeline import render_document, work_dir_for
from .render.slide_placement import normalize_slide_markers
from .video import content as content_mod
from .video import media
from .video import slides as slides_mod

log = logging.getLogger("frankenDoodle.skill_cli")

AGENT_DIR_NAME = "agent"
DEFAULT_SHEET_SIZE = 9
DEFAULT_SHEET_COLS = 3
DEFAULT_SHEET_CELL_WIDTH = 720
DEFAULT_SECTION_CHARS = 12000
DEFAULT_MAX_SLIDES_PER_SECTION = 6
DEFAULT_VIEW_WIDTH = 1100
# a narrower pane would ask for a frame grab more than five times wider than the default
MIN_PANE_WIDTH_FRACTION = 0.2
FIGURES_DIR_NAME = "figures"


def _agent_dir(work_dir: Path) -> Path:
    return ensure_dir(work_dir / AGENT_DIR_NAME)


def _figures_dir(work_dir: Path) -> Path:
    """Folder with the SVG figures the note writers draw, shared by every section."""
    return ensure_dir(_agent_dir(work_dir) / FIGURES_DIR_NAME)


def _load_meta(work_dir: Path) -> dict:
    meta_path = work_dir / AGENT_DIR_NAME / "meta.json"
    meta = read_json(meta_path)
    if not isinstance(meta, dict):
        raise FileNotFoundError(
            f"{meta_path}: missing stage metadata, run `frankenDoodle-skill prepare <video>` first"
        )
    return meta


def _info_from_meta(meta: dict) -> MediaInfo:
    raw = meta["info"]
    return MediaInfo(
        path=str(raw["path"]),
        duration=float(raw["duration"]),
        width=int(raw["width"]),
        height=int(raw["height"]),
        fps=float(raw["fps"]),
        has_audio=bool(raw["has_audio"]),
        has_video=bool(raw["has_video"]),
    )


def _load_transcript(meta: dict) -> Transcript:
    transcript_path = Path(meta["transcript_cache"])
    cached = read_json(transcript_path)
    if not cached:
        raise FileNotFoundError(
            f"{transcript_path}: missing transcript cache, re-run `frankenDoodle-skill prepare`"
        )
    return Transcript.from_dict(cached)


def parse_region_arg(raw: str | None) -> media.Region | None:
    """Parse `x1,y1,x2,y2` (0..1000 or 0..1) into a normalized pane tuple."""
    if not raw or not raw.strip():
        return None
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("region must have 4 comma-separated numbers: x1,y1,x2,y2")
    values = [float(part) for part in parts]
    scaled = [value * 1000.0 for value in values] if max(values) <= 1.0 else values
    parsed = content_mod.parse_box(scaled)
    if parsed is None:
        raise ValueError(f"region `{raw}` is invalid or too small")
    region = content_mod.normalize_pane(parsed)
    area = (region[2] - region[0]) * (region[3] - region[1])
    if not content_mod.MIN_PANE_AREA <= area <= content_mod.MAX_PANE_AREA:
        raise ValueError(
            f"region area {area:.2f} is outside [{content_mod.MIN_PANE_AREA}, {content_mod.MAX_PANE_AREA}]"
        )
    return region


def parse_pane_arg(raw: str) -> tuple[str, media.Region]:
    """Parse `<mode>:<x1>,<y1>,<x2>,<y2>` into `(capture_mode, normalized_region)`."""
    if ":" not in raw:
        raise ValueError(f"pane `{raw}` must have format `mode:x1,y1,x2,y2`")
    raw_mode, raw_coords = raw.split(":", 1)
    mode = raw_mode.strip().lower()
    pane_modes = set(content_mod.MODE_FOR_KIND.values())
    if mode not in pane_modes:
        raise ValueError(f"pane mode `{mode}` must be one of: {', '.join(sorted(pane_modes))}")
    region = parse_region_arg(raw_coords)
    if region is None:
        raise ValueError(f"pane `{raw}` is missing coordinates")
    return mode, region


def prepare_media(video: Path, cfg: Settings) -> dict:
    """Probe video, extract audio, run cached Parakeet ASR, and build layout preview images."""
    resolved_video = video.expanduser().resolve()
    if not resolved_video.exists():
        raise FileNotFoundError(f"Video file not found: {resolved_video}")

    work_dir = ensure_dir(work_dir_for(resolved_video, cfg))
    agent_dir = _agent_dir(work_dir)

    info = media.probe(resolved_video)
    if not info.has_audio:
        raise RuntimeError(f"{resolved_video.name}: no audio stream found to transcribe")

    wav_path = work_dir / "audio.wav"
    if not (wav_path.exists() and wav_path.stat().st_size > 1000):
        media.extract_audio(resolved_video, wav_path, info.duration)

    transcript_cache = work_dir / f"transcript_{cfg.asr_key()}.json"
    cached = read_json(transcript_cache)
    if cached:
        transcript = Transcript.from_dict(cached)
        asr_from_cache = True
    else:
        transcript = asr.transcribe(wav_path, info.duration, cfg, work_dir / "asr")
        write_json(transcript_cache, transcript.to_dict())
        asr_from_cache = False

    if not transcript.segments:
        raise RuntimeError("Parakeet recognized zero segments; check the input audio")

    preview_grid: Path | None = None
    layout_frame: Path | None = None
    if info.has_video:
        preview_grid = content_mod.sample_grid(resolved_video, info, agent_dir / "preview_grid.jpg")
        frame_path = agent_dir / "layout_frame.png"
        try:
            media.grab_frame(resolved_video, info.duration * 0.5, frame_path, cfg.vision_max_width)
            layout_frame = frame_path
        except RuntimeError as exc:
            log.warning("failed to grab layout frame: %s", exc)

    meta = {
        "video": str(resolved_video),
        "work_dir": str(work_dir),
        "info": info.to_dict(),
        "transcript_cache": str(transcript_cache),
        "asr_model_id": cfg.asr_model_id,
    }
    write_json(agent_dir / "meta.json", meta)

    transcript_chars = sum(len(segment.text) for segment in transcript.segments)
    return {
        "work_dir": str(work_dir),
        "video": str(resolved_video),
        "duration": round(info.duration, 1),
        "has_video": info.has_video,
        "segments": len(transcript.segments),
        "transcript_chars": transcript_chars,
        "asr_from_cache": asr_from_cache,
        "preview_grid": str(preview_grid) if preview_grid else None,
        "layout_frame": str(layout_frame) if layout_frame else None,
    }


def _count_panes(slides: list[Slide]) -> dict[str, int]:
    """Slide count per pane (capture mode)."""
    return dict(Counter(slide.pane for slide in slides))


def _extract_single_pane(
    video: Path,
    info: MediaInfo,
    work_dir: Path,
    cfg: Settings,
    *,
    mode: str,
    region: media.Region | None,
) -> list[Slide]:
    """Extract one pane; board snapshots come back marked as reference-only material."""
    pane_cfg = dataclasses.replace(cfg, capture_mode=mode)
    if region is not None and info.width > 0:
        pane_width_fraction = max(MIN_PANE_WIDTH_FRACTION, region[2] - region[0])
        pane_cfg.slide_max_width = min(
            info.width,
            round(cfg.slide_max_width / pane_width_fraction),
        )

    layout_tag = mode + (f"_r{text_key(region)[:8]}" if region else "")
    slides_dir = work_dir / f"slides_{pane_cfg.slides_key()}_{layout_tag}"
    slides_cache = slides_dir.with_suffix(".json")

    slides: list[Slide] = []
    cached = read_json(slides_cache)
    if cached:
        loaded = [Slide.from_dict(item) for item in cached]
        if all(Path(slide.image).exists() for slide in loaded):
            slides = loaded

    if not slides:
        slides = slides_mod.extract_slides(
            video,
            info,
            pane_cfg,
            slides_dir,
            mode=mode,
            region=region,
        )
        write_json(slides_cache, [slide.to_dict() for slide in slides])

    for slide in slides:
        slide.pane = mode
        slide.is_reference_only = mode == "board"
    return slides


def panes_for_mode(mode: str, region: media.Region | None) -> list[tuple[str, media.Region | None]]:
    """The one pane that `--mode` and `--region` describe; a talking-head lecture has none."""
    if mode == "talking":
        return []
    return [(content_mod.MODE_FOR_KIND[mode], region)]


def extract_candidate_slides(
    work_dir: Path,
    cfg: Settings,
    *,
    panes: Sequence[tuple[str, media.Region | None]],
    sheet_size: int = DEFAULT_SHEET_SIZE,
    sheet_cols: int = DEFAULT_SHEET_COLS,
    cell_width: int = DEFAULT_SHEET_CELL_WIDTH,
) -> dict:
    """Extract candidate slides for each `(capture_mode, region)` pane and stitch contact sheets."""
    meta = _load_meta(work_dir)
    info = _info_from_meta(meta)
    video = Path(meta["video"])
    agent_dir = _agent_dir(work_dir)

    pane_modes = [pane_mode for pane_mode, _ in panes]
    if len(set(pane_modes)) < len(pane_modes):
        raise ValueError("each `--pane` needs its own mode; merge panes of the same mode into one")
    reported_panes = [
        {"mode": pane_mode, "region": pane_region} for pane_mode, pane_region in panes
    ]

    if not panes or not info.has_video:
        write_json(agent_dir / "raw_slides.json", [])
        write_json(agent_dir / "dedup_sheets.json", [])
        return {
            "work_dir": str(work_dir),
            "panes": reported_panes,
            "raw_slides": 0,
            "sheets": [],
        }

    all_slides: list[Slide] = []
    for pane_mode, pane_region in panes:
        pane_slides = _extract_single_pane(
            video,
            info,
            work_dir,
            cfg,
            mode=pane_mode,
            region=pane_region,
        )
        all_slides.extend(pane_slides)
    for position, slide in enumerate(all_slides, 1):
        slide.index = position

    write_json(agent_dir / "raw_slides.json", [slide.to_dict() for slide in all_slides])
    sheets_meta = _build_contact_sheets_by_pane(
        all_slides,
        agent_dir / "dedup_sheets",
        sheet_size=sheet_size,
        sheet_cols=sheet_cols,
        cell_width=cell_width,
    )
    write_json(agent_dir / "dedup_sheets.json", sheets_meta)
    return {
        "work_dir": str(work_dir),
        "panes": reported_panes,
        "raw_slides": len(all_slides),
        "pane_counts": _count_panes(all_slides),
        "sheets": sheets_meta,
        "decisions_output": str(agent_dir / "dedup_decisions.json"),
    }


def _build_contact_sheets_by_pane(
    slides: list[Slide],
    sheets_dir: Path,
    *,
    sheet_size: int,
    sheet_cols: int,
    cell_width: int,
) -> list[dict]:
    """Build contact sheets within each pane separately so boards and slides never mix."""
    ensure_dir(sheets_dir)
    for stale in sheets_dir.glob("sheet_*.jpg"):
        stale.unlink(missing_ok=True)

    grouped: dict[str, list[Slide]] = {}
    for slide in slides:
        grouped.setdefault(slide.pane, []).append(slide)

    sheets_meta: list[dict] = []
    sheet_index = 0
    for pane_name, pane_slides in grouped.items():
        for batch in dedup.chain_windows(pane_slides, sheet_size):
            sheet_index += 1
            sheet_path = dedup.compose_sheet(
                [Path(slide.image) for slide in batch],
                sheets_dir / f"sheet_{sheet_index:03d}.jpg",
                cell_width=cell_width,
                cols=sheet_cols,
            )
            entry = {
                "sheet_index": sheet_index,
                "pane": pane_name,
                "image": str(sheet_path),
                "slide_indices": [slide.index for slide in batch],
                "count": len(batch),
            }
            sheets_meta.append(entry)
    return sheets_meta


def _normalize_sheet_decisions(raw_decisions: object) -> dict[int, dict]:
    if isinstance(raw_decisions, dict):
        items = raw_decisions.get("sheets") or []
    elif isinstance(raw_decisions, list):
        items = raw_decisions
    else:
        raise ValueError("dedup decisions JSON must be a list or an object with a `sheets` list")

    by_index: dict[int, dict] = {}
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("sheet_index"), int):
            by_index[item["sheet_index"]] = item
    return by_index


def _parse_local_numbers(raw_numbers: object, count: int) -> set[int]:
    """Valid 1-based contact-sheet cell numbers from a decisions list; anything else is ignored."""
    if not isinstance(raw_numbers, list):
        return set()
    return {num for num in raw_numbers if isinstance(num, int) and 1 <= num <= count}


def _parse_sheet_groups(entry: dict, count: int) -> tuple[list[tuple[list[int], int]], set[int]]:
    discarded = _parse_local_numbers(entry.get("discard") or entry.get("drop"), count)

    seen = set(discarded)
    groups: list[tuple[list[int], int]] = []
    for raw_group in entry.get("groups") or []:
        if isinstance(raw_group, list):
            members, keep = raw_group, None
        elif isinstance(raw_group, dict):
            members = raw_group.get("same") or raw_group.get("frames") or []
            keep = raw_group.get("keep")
        else:
            continue
        valid = sorted(_parse_local_numbers(members, count) - seen)
        if not valid:
            continue
        seen.update(valid)
        groups.append((valid, keep if keep in valid else valid[-1]))

    for num in range(1, count + 1):
        if num not in seen:
            groups.append(([num], num))
    return sorted(groups, key=lambda pair: pair[0][0]), discarded


def _merge_from_decisions(
    slides: list[Slide],
    sheets_meta: list[dict],
    raw_decisions: object,
    drift_limit: float,
) -> list[Slide]:
    by_sheet = _normalize_sheet_decisions(raw_decisions)
    same: set[tuple[int, int]] = set()
    preferred: set[int] = set()
    poor: set[int] = set()
    reviewed: dict[int, int] = {}
    discard_votes: dict[int, int] = {}

    for sheet in sheets_meta:
        slide_indices: list[int] = list(sheet["slide_indices"])
        entry = by_sheet.get(sheet["sheet_index"])
        if entry is None:
            continue
        groups, local_discarded = _parse_sheet_groups(entry, len(slide_indices))
        local_poor = _parse_local_numbers(entry.get("poor"), len(slide_indices))
        for local_number, global_index in enumerate(slide_indices, 1):
            reviewed[global_index] = reviewed.get(global_index, 0) + 1
            if local_number in local_discarded:
                discard_votes[global_index] = discard_votes.get(global_index, 0) + 1
            if local_number in local_poor:
                poor.add(global_index)
        for members, keep in groups:
            first = slide_indices[members[0] - 1]
            for local_number in members[1:]:
                same.add((first, slide_indices[local_number - 1]))
            if len(members) > 1:
                preferred.add(slide_indices[keep - 1])

    discarded = {index for index, votes in discard_votes.items() if votes == reviewed.get(index, 0)}
    useful = [slide for slide in slides if slide.index not in discarded]
    for slide in useful:
        if slide.index in poor:
            slide.is_reference_only = True
    return dedup.merge_slides(useful, same, preferred, drift_limit=drift_limit)


def _make_slide_view(source: Path, target: Path, max_width: int) -> Path:
    """Save a lightweight JPEG copy for agent vision while keeping full PNGs for PDF rendering."""
    ensure_dir(target.parent)
    with Image.open(source) as img:
        rgb = img.convert("RGB")
        if rgb.width > max_width:
            height = max(1, round(rgb.height * max_width / rgb.width))
            rgb = rgb.resize((max_width, height), Image.LANCZOS)
        rgb.save(target, format="JPEG", quality=85, optimize=True)
    return target


def apply_dedup(
    work_dir: Path,
    cfg: Settings,
    *,
    decisions_path: Path | None = None,
    view_width: int = DEFAULT_VIEW_WIDTH,
) -> dict:
    """Apply optional dedup decisions, create lightweight slide views, and build `plan_input.txt`."""
    meta = _load_meta(work_dir)
    transcript = _load_transcript(meta)
    agent_dir = _agent_dir(work_dir)

    raw_slides_data = read_json(agent_dir / "raw_slides.json") or []
    slides = [Slide.from_dict(item) for item in raw_slides_data]
    raw_count = len(slides)

    if slides and decisions_path is not None:
        raw_decisions = read_json(decisions_path)
        if raw_decisions is None:
            raise FileNotFoundError(
                f"{decisions_path}: dedup decisions file not found or invalid JSON"
            )
        sheets_meta = read_json(agent_dir / "dedup_sheets.json") or []
        slides = _merge_from_decisions(slides, sheets_meta, raw_decisions, cfg.dedup_drift)

    distinct_panes = {slide.pane for slide in slides if slide.pane}
    if len(distinct_panes) > 1:
        slides.sort(key=lambda slide: (slide.start, slide.frame_time))
        for position, slide in enumerate(slides, 1):
            slide.index = position

    write_json(agent_dir / "slides.json", [slide.to_dict() for slide in slides])

    views_dir = ensure_dir(agent_dir / "slides_view")
    for stale_view in views_dir.glob("slide_*.jpg"):
        stale_view.unlink(missing_ok=True)
    for slide in slides:
        source = Path(slide.image)
        if source.exists():
            _make_slide_view(source, views_dir / f"slide_{slide.index:03d}.jpg", view_width)

    plan_text = summarize.build_plan_transcript(transcript, slides)
    plan_input = agent_dir / "plan_input.txt"
    plan_input.write_text(plan_text, "utf-8")

    return {
        "work_dir": str(work_dir),
        "raw_slides": raw_count,
        "final_slides": len(slides),
        "pane_counts": _count_panes(slides),
        "reference_only_slides": [slide.index for slide in slides if slide.is_reference_only],
        "plan_input": str(plan_input),
        "plan_output": str(agent_dir / "plan.json"),
        "plan_chars": len(plan_text),
    }


def _render_section_context(
    section_index: int,
    sections_meta: list[dict],
    lecture_topic: str,
    notation: list[str],
) -> str:
    """Format neighbor-chapter boundaries and shared math notation for one section subagent."""
    lines: list[str] = []
    if lecture_topic:
        lines.append(f"# Lecture Topic\n{lecture_topic}\n")

    lines.append("# Global Chapter Map")
    for entry in sections_meta:
        marker = " [CURRENT SECTION - WRITE ONLY THIS]" if entry["index"] == section_index else ""
        summary = f" — {entry['summary']}" if entry.get("summary") else ""
        lines.append(
            f"{entry['index']}. {entry.get('planned_title') or 'Untitled'}{marker}{summary}"
        )

    lines.append("")
    lines.append(
        "# Boundary Guidance\n"
        "Do NOT repeat definitions or examples already covered in earlier chapters, "
        "and do NOT spill into topics belonging to the next chapter."
    )
    lines.append("")

    if notation:
        lines.append("# Shared Notation (use consistently)")
        for item in notation:
            lines.append(f"- {item}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def build_section_packets(
    work_dir: Path,
    cfg: Settings,
    *,
    plan_path: Path | None = None,
) -> dict:
    """Slice transcript and slides into section packets using `plan.json` (or mechanical fallback)."""
    meta = _load_meta(work_dir)
    transcript = _load_transcript(meta)
    agent_dir = _agent_dir(work_dir)

    slides = [Slide.from_dict(item) for item in (read_json(agent_dir / "slides.json") or [])]
    slide_by_index = {slide.index: slide for slide in slides}
    views_dir = agent_dir / "slides_view"

    plan_data: dict | None = None
    if plan_path is not None:
        plan_data = read_json(plan_path)
        if not isinstance(plan_data, dict):
            raise FileNotFoundError(f"{plan_path}: plan JSON not found or invalid")

    if plan_data is not None:
        sections, sections_meta = summarize.build_sections_from_plan(transcript, slides, plan_data)
        lecture_topic = str(plan_data.get("lecture_topic") or "").strip()
        notation = [
            str(item).strip() for item in (plan_data.get("notation") or []) if str(item).strip()
        ]
        planning_mode = "semantic"
    else:
        sections = summarize.build_sections(transcript, slides, cfg)
        if not sections:
            raise RuntimeError("Failed to split lecture into sections; transcript appears empty")
        sections_meta = [
            {"index": sec.index, "planned_title": "", "summary": ""} for sec in sections
        ]
        lecture_topic = ""
        notation = []
        planning_mode = "mechanical"

    input_dir = ensure_dir(agent_dir / "sections" / "input")
    output_dir = ensure_dir(agent_dir / "sections" / "output")
    figures_dir = _figures_dir(work_dir)
    stale_files = [
        *input_dir.glob("section_*"),
        *output_dir.glob("section_*.md"),
        *figures_dir.glob("*.svg"),
    ]
    for stale in stale_files:
        stale.unlink(missing_ok=True)

    meta_by_index = {entry["index"]: entry for entry in sections_meta}
    manifest_sections: list[dict] = []
    for section in sections:
        entry_meta = meta_by_index[section.index]
        transcript_file = input_dir / f"section_{section.index:03d}_transcript.txt"
        transcript_file.write_text(section.transcript_text, "utf-8")

        context_file = input_dir / f"section_{section.index:03d}_context.md"
        context_file.write_text(
            _render_section_context(section.index, sections_meta, lecture_topic, notation),
            "utf-8",
        )

        output_file = output_dir / f"section_{section.index:03d}.md"
        section_slides = []
        for slide_index in section.slide_indices:
            slide = slide_by_index.get(slide_index)
            if slide is None:
                continue
            view_path = views_dir / f"slide_{slide_index:03d}.jpg"
            image_for_agent = view_path if view_path.is_file() else Path(slide.image)
            section_slides.append(
                {
                    "index": slide_index,
                    "pane": slide.pane,
                    "reference_only": slide.is_reference_only,
                    "view_image": str(image_for_agent),
                    "full_image": slide.image,
                }
            )

        manifest_sections.append(
            {
                "index": section.index,
                "planned_title": entry_meta["planned_title"],
                "start": section.start,
                "end": section.end,
                "timecode": f"{fmt_ts(section.start, True)} - {fmt_ts(section.end, True)}",
                "chars": len(section.transcript_text),
                "slide_indices": section.slide_indices,
                "slides": section_slides,
                "transcript_path": str(transcript_file),
                "context_path": str(context_file),
                "output_path": str(output_file),
                "figures_dir": str(figures_dir),
                "figure_prefix": f"sec{section.index:03d}_",
            }
        )

    manifest = {
        "work_dir": str(work_dir),
        "planning_mode": planning_mode,
        "final_slides": len(slides),
        "section_count": len(sections),
        "sections": manifest_sections,
    }
    write_json(agent_dir / "sections_manifest.json", manifest)
    return manifest


def _load_parsed_sections(
    work_dir: Path,
) -> tuple[list[Section], list[Slide], list[lint.RawSection]]:
    agent_dir = work_dir / AGENT_DIR_NAME
    manifest = read_json(agent_dir / "sections_manifest.json")
    if not isinstance(manifest, dict):
        raise FileNotFoundError(
            f"{agent_dir / 'sections_manifest.json'}: missing manifest, run `build-sections` first"
        )
    slides = [Slide.from_dict(item) for item in (read_json(agent_dir / "slides.json") or [])]
    slide_by_index = {slide.index: slide for slide in slides}

    missing: list[int] = []
    sections: list[Section] = []
    raw_sections: list[lint.RawSection] = []
    for entry in manifest["sections"]:
        output_path = Path(entry["output_path"])
        raw_md = output_path.read_text("utf-8") if output_path.is_file() else ""
        if not raw_md.strip():
            missing.append(int(entry["index"]))
            continue
        transcript_text = Path(entry["transcript_path"]).read_text("utf-8")
        section = Section(
            index=int(entry["index"]),
            start=float(entry["start"]),
            end=float(entry["end"]),
            slide_indices=list(entry["slide_indices"]),
            transcript_text=transcript_text,
        )
        raw_sections.append(lint.RawSection(section.index, raw_md, section.slide_indices))
        section.title, section.body_md = summarize.parse_section_answer(raw_md, section)
        section_slides = [
            slide_by_index[idx] for idx in section.slide_indices if idx in slide_by_index
        ]
        section.body_md = normalize_slide_markers(section.body_md, section_slides, section.title)
        sections.append(section)

    if missing:
        missing_str = ", ".join(str(idx) for idx in missing)
        raise RuntimeError(f"Missing or empty section markdown outputs for sections: {missing_str}")
    return sections, slides, raw_sections


def prepare_digest_input(work_dir: Path) -> dict:
    """Validate and lint section outputs, then build a full-text compilation for review and digest."""
    sections, slides, raw_sections = _load_parsed_sections(work_dir)
    agent_dir = _agent_dir(work_dir)
    issues = lint.lint_sections(
        raw_sections,
        reference_only_slides={slide.index for slide in slides if slide.is_reference_only},
        figures_dir=_figures_dir(work_dir),
    )
    lint_header = lint.format_lint_report(issues)
    digest_body = summarize.build_full_digest(sections)
    digest_text = f"{lint_header}\n\n{digest_body}"
    input_path = agent_dir / "digest_input.txt"
    input_path.write_text(digest_text, "utf-8")
    return {
        "work_dir": str(work_dir),
        "sections": len(sections),
        "chars": len(digest_text),
        "digest_input": str(input_path),
        "digest_output": str(agent_dir / "digest.md"),
        "titles": [section.title for section in sections],
        "lint_issue_count": len(issues),
        "lint_issues": [dataclasses.asdict(issue) for issue in issues],
    }


def _load_digest(work_dir: Path, digest_path: Path | None) -> dict:
    agent_dir = work_dir / AGENT_DIR_NAME
    if digest_path is None:
        md_candidate = agent_dir / "digest.md"
        json_candidate = agent_dir / "digest.json"
        if md_candidate.is_file():
            digest_path = md_candidate
        elif json_candidate.is_file():
            digest_path = json_candidate
        else:
            raise FileNotFoundError(
                f"No digest found in {agent_dir}; write digest.md or pass --digest <path>"
            )

    if not digest_path.is_file():
        raise FileNotFoundError(f"Digest file not found: {digest_path}")

    if digest_path.suffix.lower() == ".json":
        parsed = read_json(digest_path)
        if not isinstance(parsed, dict):
            raise ValueError(f"{digest_path}: digest JSON must be an object")
        return {
            "title": str(parsed.get("title") or ""),
            "abstract": str(parsed.get("abstract") or ""),
            "outline": list(parsed.get("outline") or []),
            "glossary": [tuple(pair) for pair in (parsed.get("glossary") or [])],
        }
    return summarize.parse_digest(digest_path.read_text("utf-8"))


def render_from_agent(
    work_dir: Path,
    cfg: Settings,
    *,
    out_dir: Path | None = None,
    digest_path: Path | None = None,
) -> dict:
    """Assemble LectureDoc from agent-written sections and digest, then render PDF/MD/LaTeX."""
    meta = _load_meta(work_dir)
    info = _info_from_meta(meta)
    video = Path(meta["video"])
    transcript = _load_transcript(meta)
    sections, slides, _ = _load_parsed_sections(work_dir)
    digest = _load_digest(work_dir, digest_path)

    doc = summarize.assemble_document(sections, slides, digest, video.name, info.duration)
    doc.figures_dir = str(_figures_dir(work_dir))
    result = render_document(
        doc=doc,
        transcript=transcript,
        info=info,
        video=video,
        cfg=cfg,
        work=work_dir,
    )

    copied: list[str] = []
    if out_dir is not None:
        target_dir = ensure_dir(out_dir.expanduser())
        for artifact in (result.pdf_path, result.md_path, result.tex_path, result.transcript_path):
            if artifact and artifact.exists():
                destination = target_dir / artifact.name
                shutil.copy2(artifact, destination)
                copied.append(str(destination))

    return {
        "work_dir": str(work_dir),
        "title": doc.title,
        "engine": result.engine,
        "sections": len(doc.sections),
        "slides": len(doc.slides),
        "pdf": str(result.pdf_path) if result.pdf_path else None,
        "markdown": str(result.md_path) if result.md_path else None,
        "tex": str(result.tex_path) if result.tex_path else None,
        "transcript": str(result.transcript_path) if result.transcript_path else None,
        "copied_to_out": copied,
        "warnings": result.warnings,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frankenDoodle-skill",
        description="Staged local CLI for agent-driven lecture notes (Parakeet ASR + Claude Code / AGY)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Probe video, run Parakeet ASR, save layout preview")
    p_prep.add_argument("video", type=Path)
    p_prep.add_argument(
        "--language",
        default="ru",
        choices=[lang.code for lang in languages.PARAKEET_LANGUAGES] + [""],
    )
    p_prep.add_argument("--asr-device", default="auto")
    p_prep.add_argument("--asr-batch-size", type=int, default=1)
    p_prep.add_argument("--work-root", type=Path, default=None)

    p_ext = sub.add_parser("extract-slides", help="Extract slides and build numbered dedup sheets")
    p_ext.add_argument("work_dir", type=Path)
    p_ext.add_argument("--mode", choices=list(content_mod.KINDS), default="slides")
    pane_group = p_ext.add_mutually_exclusive_group()
    pane_group.add_argument(
        "--region", default=None, help="Material pane x1,y1,x2,y2 (0..1000 or 0..1)"
    )
    pane_group.add_argument(
        "--pane",
        action="append",
        default=None,
        help="Repeatable multi-pane spec: mode:x1,y1,x2,y2 (e.g. slides:480,0,1000,1000)",
    )
    p_ext.add_argument("--sheet-size", type=int, default=DEFAULT_SHEET_SIZE)
    p_ext.add_argument("--sheet-cols", type=int, default=DEFAULT_SHEET_COLS)
    p_ext.add_argument("--sheet-cell-width", type=int, default=DEFAULT_SHEET_CELL_WIDTH)
    p_ext.add_argument("--no-live-mask", action="store_true")

    p_dedup = sub.add_parser("apply-dedup", help="Apply dedup decisions and write plan_input.txt")
    p_dedup.add_argument("work_dir", type=Path)
    p_dedup.add_argument("--decisions", type=Path, default=None)
    p_dedup.add_argument("--dedup-drift", type=float, default=0.0)
    p_dedup.add_argument("--view-width", type=int, default=DEFAULT_VIEW_WIDTH)

    p_sec = sub.add_parser(
        "build-sections",
        help="Slice lecture into section packets from semantic plan.json (or mechanical fallback)",
    )
    p_sec.add_argument("work_dir", type=Path)
    p_sec.add_argument("--plan", type=Path, default=None)
    p_sec.add_argument("--section-chars", type=int, default=DEFAULT_SECTION_CHARS)
    p_sec.add_argument("--max-slides-per-section", type=int, default=DEFAULT_MAX_SLIDES_PER_SECTION)

    p_dig = sub.add_parser(
        "digest-input", help="Validate section outputs and build full digest input"
    )
    p_dig.add_argument("work_dir", type=Path)

    p_ren = sub.add_parser("render", help="Render final Markdown, LaTeX, PDF, and transcript")
    p_ren.add_argument("work_dir", type=Path)
    p_ren.add_argument("--out", type=Path, default=None)
    p_ren.add_argument("--digest", type=Path, default=None)
    p_ren.add_argument(
        "--doc-language",
        default="ru",
        choices=[lang.code for lang in languages.DOCUMENT_LANGUAGES],
    )
    p_ren.add_argument("--detail", choices=["brief", "standard", "detailed"], default="standard")
    p_ren.add_argument("--pdf-engine", choices=["auto", "latex", "reportlab"], default="auto")
    p_ren.add_argument("--no-slides-in-pdf", action="store_true")
    p_ren.add_argument("--no-timecodes", action="store_true")
    p_ren.add_argument("--llm-label", default=DEFAULT_LLM_LABEL)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; emits compact JSON to stdout and exits non-zero on error."""
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        if args.command == "prepare":
            cfg = Settings(
                language=args.language or None,
                asr_device=args.asr_device,
                asr_batch_size=max(1, args.asr_batch_size),
            )
            if args.work_root is not None:
                cfg.work_root = args.work_root.expanduser()
            payload = prepare_media(args.video, cfg)
        elif args.command == "extract-slides":
            cfg = Settings(mask_live_video=not args.no_live_mask)
            if args.pane:
                panes = [parse_pane_arg(spec) for spec in args.pane]
            else:
                panes = panes_for_mode(args.mode, parse_region_arg(args.region))
            payload = extract_candidate_slides(
                args.work_dir.expanduser().resolve(),
                cfg,
                panes=panes,
                sheet_size=max(2, args.sheet_size),
                sheet_cols=max(1, args.sheet_cols),
                cell_width=max(240, args.sheet_cell_width),
            )
        elif args.command == "apply-dedup":
            cfg = Settings(dedup_drift=args.dedup_drift)
            payload = apply_dedup(
                args.work_dir.expanduser().resolve(),
                cfg,
                decisions_path=args.decisions.expanduser() if args.decisions else None,
                view_width=max(320, args.view_width),
            )
        elif args.command == "build-sections":
            cfg = Settings(max_slides_per_section=max(1, args.max_slides_per_section))
            cfg.apply_section_chars(args.section_chars)
            payload = build_section_packets(
                args.work_dir.expanduser().resolve(),
                cfg,
                plan_path=args.plan.expanduser() if args.plan else None,
            )
        elif args.command == "digest-input":
            payload = prepare_digest_input(args.work_dir.expanduser().resolve())
        elif args.command == "render":
            cfg = Settings(
                llm_label=args.llm_label,
                doc_language=args.doc_language,
                detail=args.detail,
                pdf_engine=args.pdf_engine,
                include_slides_in_pdf=not args.no_slides_in_pdf,
                include_timecodes=not args.no_timecodes,
            )
            payload = render_from_agent(
                args.work_dir.expanduser().resolve(),
                cfg,
                out_dir=args.out,
                digest_path=args.digest.expanduser() if args.digest else None,
            )
        else:
            raise ValueError(f"Unknown command: {args.command}")
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

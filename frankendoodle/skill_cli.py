"""Staged CLI for running frankenDoodle with an external agent (Claude Code / Antigravity).

Runs audio extraction, local Parakeet speech recognition, deterministic slide detection,
contact-sheet stitching, semantic section slicing, and Markdown/LaTeX/PDF rendering locally,
while delegating visual review, semantic chapter planning, and note writing to the agent.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

from PIL import Image

from .ai import dedup, summarize, transcribe as asr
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
from .video import cleanup as cleanup_mod
from .video import content as content_mod
from .video import media, slides as slides_mod

log = logging.getLogger("frankenDoodle.skill_cli")

AGENT_DIR_NAME = "agent"
DEFAULT_SHEET_SIZE = 9
DEFAULT_SHEET_COLS = 3
DEFAULT_SHEET_CELL_WIDTH = 720
DEFAULT_SECTION_CHARS = 12000
DEFAULT_MAX_SLIDES_PER_SECTION = 6
DEFAULT_VIEW_WIDTH = 1100


def _agent_dir(work_dir: Path) -> Path:
    return ensure_dir(work_dir / AGENT_DIR_NAME)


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


def parse_region_arg(raw: str | None) -> tuple[float, float, float, float] | None:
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


def extract_candidate_slides(
    work_dir: Path,
    cfg: Settings,
    *,
    mode: str,
    region: tuple[float, float, float, float] | None = None,
    sheet_size: int = DEFAULT_SHEET_SIZE,
    sheet_cols: int = DEFAULT_SHEET_COLS,
    cell_width: int = DEFAULT_SHEET_CELL_WIDTH,
) -> dict:
    """Extract candidate slides deterministically and stitch numbered contact sheets for review."""
    meta = _load_meta(work_dir)
    info = _info_from_meta(meta)
    video = Path(meta["video"])
    agent_dir = _agent_dir(work_dir)

    if mode not in content_mod.MODE_FOR_KIND:
        raise ValueError(f"Unsupported capture mode `{mode}`; choose from {content_mod.KINDS}")

    if mode == "talking" or not info.has_video:
        write_json(agent_dir / "raw_slides.json", [])
        write_json(agent_dir / "dedup_sheets.json", [])
        return {
            "work_dir": str(work_dir),
            "mode": mode,
            "raw_slides": 0,
            "sheets": [],
        }

    capture_mode = content_mod.MODE_FOR_KIND[mode]
    cfg.capture_mode = capture_mode
    layout_tag = capture_mode + (f"_r{text_key(region)[:8]}" if region else "")
    slides_cache = work_dir / f"slides_{cfg.slides_key()}_{layout_tag}.json"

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
            cfg,
            work_dir / f"slides_{cfg.slides_key()}_{layout_tag}",
            mode=capture_mode,
            region=region,
        )
        write_json(slides_cache, [slide.to_dict() for slide in slides])

    write_json(agent_dir / "raw_slides.json", [slide.to_dict() for slide in slides])
    (agent_dir / "occluded.json").unlink(missing_ok=True)
    sheets_meta = _build_contact_sheets(
        slides,
        agent_dir / "dedup_sheets",
        sheet_size=sheet_size,
        sheet_cols=sheet_cols,
        cell_width=cell_width,
    )
    write_json(agent_dir / "dedup_sheets.json", sheets_meta)
    return {
        "work_dir": str(work_dir),
        "mode": capture_mode,
        "region": list(region) if region else None,
        "raw_slides": len(slides),
        "sheets": sheets_meta,
        "decisions_output": str(agent_dir / "dedup_decisions.json"),
    }


def _build_contact_sheets(
    slides: list[Slide],
    sheets_dir: Path,
    *,
    sheet_size: int,
    sheet_cols: int,
    cell_width: int,
) -> list[dict]:
    ensure_dir(sheets_dir)
    for stale in sheets_dir.glob("sheet_*.jpg"):
        stale.unlink(missing_ok=True)
    windows = dedup.chain_windows(slides, sheet_size) if slides else []
    sheets_meta: list[dict] = []
    for i, batch in enumerate(windows, 1):
        sheet_path = dedup.compose_sheet(
            [Path(slide.image) for slide in batch],
            sheets_dir / f"sheet_{i:03d}.jpg",
            cell_width=cell_width,
            cols=sheet_cols,
        )
        sheets_meta.append(
            {
                "sheet_index": i,
                "image": str(sheet_path),
                "slide_indices": [slide.index for slide in batch],
                "count": len(batch),
            }
        )
    return sheets_meta


def clean_candidate_slides(
    work_dir: Path,
    cfg: Settings,
    *,
    regions_path: Path,
    target: str = "raw",
    remove_person: bool = True,
    crop_material: bool = True,
    sheet_size: int = DEFAULT_SHEET_SIZE,
    sheet_cols: int = DEFAULT_SHEET_COLS,
    cell_width: int = DEFAULT_SHEET_CELL_WIDTH,
    view_width: int = DEFAULT_VIEW_WIDTH,
) -> dict:
    """Remove lecturer with SAM 2 temporal median and crop slides tightly using agent regions JSON."""
    if target not in ("raw", "final"):
        raise ValueError("target must be `raw` or `final`")
    meta = _load_meta(work_dir)
    video = Path(meta["video"])
    agent_dir = _agent_dir(work_dir)

    slides_file = agent_dir / ("raw_slides.json" if target == "raw" else "slides.json")
    raw_slides_data = read_json(slides_file)
    if not isinstance(raw_slides_data, list):
        raise FileNotFoundError(
            f"{slides_file}: missing slide list for target `{target}`, run prior stage first"
        )
    slides = [Slide.from_dict(item) for item in raw_slides_data]
    if not slides:
        return {
            "work_dir": str(work_dir),
            "target": target,
            "slides": 0,
            "occluded": [],
            "warnings": [],
        }

    raw_regions = read_json(regions_path)
    if raw_regions is None:
        raise FileNotFoundError(f"{regions_path}: regions JSON file not found or invalid")
    regions_map = cleanup_mod.load_regions_map(raw_regions, [slide.index for slide in slides])

    cleanup_mod.stage_copies(slides, work_dir / f"clean_agent_{target}")
    warnings, occluded = cleanup_mod.clean_slides(
        slides,
        video,
        regions_map,
        cfg,
        agent_dir / f"clean_cache_{target}",
        remove_person=remove_person,
        crop_material=crop_material,
    )
    write_json(slides_file, [slide.to_dict() for slide in slides])

    payload: dict = {
        "work_dir": str(work_dir),
        "target": target,
        "slides": len(slides),
        "occluded": sorted(occluded),
        "warnings": warnings,
    }
    if target == "raw":
        write_json(agent_dir / "occluded.json", sorted(occluded))
        sheets_meta = _build_contact_sheets(
            slides,
            agent_dir / "dedup_sheets",
            sheet_size=sheet_size,
            sheet_cols=sheet_cols,
            cell_width=cell_width,
        )
        write_json(agent_dir / "dedup_sheets.json", sheets_meta)
        payload["sheets"] = sheets_meta
    else:
        views_dir = ensure_dir(agent_dir / "slides_view")
        for slide in slides:
            source = Path(slide.image)
            if source.exists():
                _make_slide_view(source, views_dir / f"slide_{slide.index:03d}.jpg", view_width)
    return payload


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


def _parse_sheet_groups(entry: dict, count: int) -> tuple[list[tuple[list[int], int]], set[int]]:
    discarded: set[int] = set()
    raw_discard = entry.get("discard") or entry.get("drop") or []
    if isinstance(raw_discard, list):
        discarded = {num for num in raw_discard if isinstance(num, int) and 1 <= num <= count}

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
        valid = sorted(
            {num for num in members if isinstance(num, int) and 1 <= num <= count and num not in seen}
        )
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
    occluded: set[int] | None = None,
) -> list[Slide]:
    by_sheet = _normalize_sheet_decisions(raw_decisions)
    same: set[tuple[int, int]] = set()
    preferred: set[int] = set()
    reviewed: dict[int, int] = {}
    discard_votes: dict[int, int] = {}

    for sheet in sheets_meta:
        slide_indices: list[int] = list(sheet["slide_indices"])
        entry = by_sheet.get(sheet["sheet_index"])
        if entry is None:
            continue
        groups, local_discarded = _parse_sheet_groups(entry, len(slide_indices))
        for local_number, global_index in enumerate(slide_indices, 1):
            reviewed[global_index] = reviewed.get(global_index, 0) + 1
            if local_number in local_discarded:
                discard_votes[global_index] = discard_votes.get(global_index, 0) + 1
        for members, keep in groups:
            first = slide_indices[members[0] - 1]
            for local_number in members[1:]:
                same.add((first, slide_indices[local_number - 1]))
            if len(members) > 1:
                preferred.add(slide_indices[keep - 1])

    discarded = {
        index
        for index, votes in discard_votes.items()
        if votes == reviewed.get(index, 0)
    }
    useful = [slide for slide in slides if slide.index not in discarded]
    return dedup.merge_slides(useful, same, preferred, occluded=occluded, drift_limit=drift_limit)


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
            raise FileNotFoundError(f"{decisions_path}: dedup decisions file not found or invalid JSON")
        sheets_meta = read_json(agent_dir / "dedup_sheets.json") or []
        raw_occluded = read_json(agent_dir / "occluded.json") or []
        occluded = {int(idx) for idx in raw_occluded if isinstance(idx, int)}
        slides = _merge_from_decisions(
            slides, sheets_meta, raw_decisions, cfg.dedup_drift, occluded=occluded
        )

    write_json(agent_dir / "slides.json", [slide.to_dict() for slide in slides])

    views_dir = ensure_dir(agent_dir / "slides_view")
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
    current_meta: dict | None = None
    for entry in sections_meta:
        marker = " [CURRENT SECTION - WRITE ONLY THIS]" if entry["index"] == section_index else ""
        summary = f" — {entry['summary']}" if entry.get("summary") else ""
        lines.append(f"{entry['index']}. {entry.get('planned_title') or 'Untitled'}{marker}{summary}")
        if entry["index"] == section_index:
            current_meta = entry

    lines.append("")
    if current_meta is not None:
        if current_meta.get("kind") == "admin":
            lines.append(
                "# Section Style\n"
                "This is an organizational/logistics section (kind=admin). "
                "Keep it very concise: 3-5 bullet points with only concrete course details."
            )
        else:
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
        notation = [str(item).strip() for item in (plan_data.get("notation") or []) if str(item).strip()]
        planning_mode = "semantic"
    else:
        sections = summarize.build_sections(transcript, slides, cfg)
        if not sections:
            raise RuntimeError("Failed to split lecture into sections; transcript appears empty")
        sections_meta = [
            {"index": sec.index, "planned_title": "", "summary": "", "kind": "content"}
            for sec in sections
        ]
        lecture_topic = ""
        notation = []
        planning_mode = "mechanical"

    input_dir = ensure_dir(agent_dir / "sections" / "input")
    output_dir = ensure_dir(agent_dir / "sections" / "output")
    for stale in list(input_dir.glob("section_*")) + list(output_dir.glob("section_*.md")):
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
            if slide_index not in slide_by_index:
                continue
            view_path = views_dir / f"slide_{slide_index:03d}.jpg"
            image_for_agent = view_path if view_path.is_file() else Path(slide_by_index[slide_index].image)
            section_slides.append(
                {
                    "index": slide_index,
                    "view_image": str(image_for_agent),
                    "full_image": slide_by_index[slide_index].image,
                }
            )

        manifest_sections.append(
            {
                "index": section.index,
                "planned_title": entry_meta["planned_title"],
                "kind": entry_meta["kind"],
                "start": section.start,
                "end": section.end,
                "timecode": f"{fmt_ts(section.start, True)} - {fmt_ts(section.end, True)}",
                "chars": len(section.transcript_text),
                "slide_indices": section.slide_indices,
                "slides": section_slides,
                "transcript_path": str(transcript_file),
                "context_path": str(context_file),
                "output_path": str(output_file),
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


def _load_parsed_sections(work_dir: Path) -> tuple[list[Section], list[Slide]]:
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
    for entry in manifest["sections"]:
        output_path = Path(entry["output_path"])
        if not output_path.is_file() or not output_path.read_text("utf-8").strip():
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
        raw_md = output_path.read_text("utf-8")
        section.title, section.body_md = summarize.parse_section_answer(raw_md, section)
        section_slides = [
            slide_by_index[idx] for idx in section.slide_indices if idx in slide_by_index
        ]
        section.body_md = normalize_slide_markers(section.body_md, section_slides, section.title)
        sections.append(section)

    if missing:
        missing_str = ", ".join(str(idx) for idx in missing)
        raise RuntimeError(
            f"Missing or empty section markdown outputs for sections: {missing_str}"
        )
    return sections, slides


def prepare_digest_input(work_dir: Path) -> dict:
    """Validate section outputs and build a full-text compilation for review and digest writing."""
    sections, _ = _load_parsed_sections(work_dir)
    agent_dir = _agent_dir(work_dir)
    digest_text = summarize.build_full_digest(sections)
    input_path = agent_dir / "digest_input.txt"
    input_path.write_text(digest_text, "utf-8")
    return {
        "work_dir": str(work_dir),
        "sections": len(sections),
        "chars": len(digest_text),
        "digest_input": str(input_path),
        "digest_output": str(agent_dir / "digest.md"),
        "titles": [section.title for section in sections],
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
    sections, slides = _load_parsed_sections(work_dir)
    digest = _load_digest(work_dir, digest_path)

    doc = summarize.assemble_document(sections, slides, digest, video.name, info.duration)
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
    p_ext.add_argument("--region", default=None, help="Material pane x1,y1,x2,y2 (0..1000 or 0..1)")
    p_ext.add_argument("--sheet-size", type=int, default=DEFAULT_SHEET_SIZE)
    p_ext.add_argument("--sheet-cols", type=int, default=DEFAULT_SHEET_COLS)
    p_ext.add_argument("--sheet-cell-width", type=int, default=DEFAULT_SHEET_CELL_WIDTH)
    p_ext.add_argument("--no-live-mask", action="store_true")

    p_clean = sub.add_parser(
        "clean-slides",
        help="Remove lecturer via SAM 2 temporal median and crop board frames using regions JSON",
    )
    p_clean.add_argument("work_dir", type=Path)
    p_clean.add_argument("--regions", type=Path, required=True)
    p_clean.add_argument("--target", choices=["raw", "final"], default="raw")
    p_clean.add_argument("--no-person", action="store_true")
    p_clean.add_argument("--no-crop", action="store_true")
    p_clean.add_argument("--sam-device", default="auto")
    p_clean.add_argument("--clean-window", type=float, default=150.0)
    p_clean.add_argument("--clean-samples", type=int, default=15)
    p_clean.add_argument("--sheet-size", type=int, default=DEFAULT_SHEET_SIZE)
    p_clean.add_argument("--sheet-cols", type=int, default=DEFAULT_SHEET_COLS)
    p_clean.add_argument("--sheet-cell-width", type=int, default=DEFAULT_SHEET_CELL_WIDTH)
    p_clean.add_argument("--view-width", type=int, default=DEFAULT_VIEW_WIDTH)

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

    p_dig = sub.add_parser("digest-input", help="Validate section outputs and build full digest input")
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
            region = parse_region_arg(args.region)
            payload = extract_candidate_slides(
                args.work_dir.expanduser().resolve(),
                cfg,
                mode=args.mode,
                region=region,
                sheet_size=max(2, args.sheet_size),
                sheet_cols=max(1, args.sheet_cols),
                cell_width=max(240, args.sheet_cell_width),
            )
        elif args.command == "clean-slides":
            cfg = Settings(
                clean_slides=True,
                clean_person=not args.no_person,
                clean_crop=not args.no_crop,
                sam_device=args.sam_device,
                clean_window=args.clean_window,
                clean_samples=max(3, args.clean_samples),
            )
            payload = clean_candidate_slides(
                args.work_dir.expanduser().resolve(),
                cfg,
                regions_path=args.regions.expanduser(),
                target=args.target,
                remove_person=not args.no_person,
                crop_material=not args.no_crop,
                sheet_size=max(2, args.sheet_size),
                sheet_cols=max(1, args.sheet_cols),
                cell_width=max(240, args.sheet_cell_width),
                view_width=max(320, args.view_width),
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

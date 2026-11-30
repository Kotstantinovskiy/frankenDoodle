"""Tests for the staged agent-skill CLI (Claude Code / Antigravity workflow)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from frankendoodle import skill_cli
from frankendoodle.core.models import MediaInfo, Segment, Slide, Transcript


def _make_slide_image(path: Path, label: str, fill: str = "white") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1400, 788), fill)
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 1360, 140], fill="#1F4E79")
    draw.text((80, 75), label, fill="white")
    draw.text((80, 260), f"Formula for {label}", fill="black")
    img.save(path)
    return path


def _sample_transcript() -> Transcript:
    segments = [
        Segment(start=0.0, end=15.0, text="Проверка микрофона и организационные вопросы без экзамена."),
        Segment(start=15.0, end=55.0, text="Рассмотрим определение сходимости числового ряда и частичные суммы."),
        Segment(start=55.0, end=70.0, text="Небольшой технический перерыв пять секунд."),
        Segment(start=70.0, end=120.0, text="Перейдём к методу наименьших квадратов и нормальному уравнению."),
    ]
    return Transcript(segments=segments, language="ru")


def _seed_prepared_work_dir(tmp_path: Path, *, has_video: bool = True) -> tuple[Path, Path]:
    video = tmp_path / "lecture.mp4"
    video.write_bytes(b"fake-video-content")
    work_dir = tmp_path / "work" / "lecture_abc123"
    agent_dir = work_dir / "agent"
    agent_dir.mkdir(parents=True)

    transcript = _sample_transcript()
    transcript_cache = work_dir / "transcript_test.json"
    transcript_cache.write_text(json.dumps(transcript.to_dict(), ensure_ascii=False), "utf-8")

    info = MediaInfo(
        path=str(video),
        duration=120.0,
        width=1920 if has_video else 0,
        height=1080 if has_video else 0,
        fps=30.0 if has_video else 0.0,
        has_audio=True,
        has_video=has_video,
    )
    meta = {
        "video": str(video),
        "work_dir": str(work_dir),
        "info": info.to_dict(),
        "transcript_cache": str(transcript_cache),
        "asr_model_id": "mlx-community/parakeet-tdt-0.6b-v3",
    }
    (agent_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
    return video, work_dir


def test_parse_region_arg_accepts_thousandths_and_unit_fractions():
    from_thousandths = skill_cli.parse_region_arg("300,0,1000,1000")
    from_fractions = skill_cli.parse_region_arg("0.3,0.0,1.0,1.0")
    assert from_thousandths == pytest.approx((0.3, 0.0, 1.0, 1.0))
    assert from_fractions == pytest.approx((0.3, 0.0, 1.0, 1.0))


def test_parse_region_arg_rejects_malformed_or_tiny_boxes():
    with pytest.raises(ValueError, match="4 comma-separated"):
        skill_cli.parse_region_arg("100,200,300")
    with pytest.raises(ValueError, match="outside"):
        skill_cli.parse_region_arg("0,0,100,100")


def test_prepare_command_runs_asr_and_saves_preview(monkeypatch, tmp_path, capsys):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"video-bytes")
    work_root = tmp_path / "cache"

    fake_info = MediaInfo(
        path=str(video),
        duration=120.0,
        width=1280,
        height=720,
        fps=25.0,
        has_audio=True,
        has_video=True,
    )
    monkeypatch.setattr(skill_cli.media, "probe", lambda path: fake_info)
    monkeypatch.setattr(
        skill_cli.media,
        "extract_audio",
        lambda src, wav, dur: wav.write_bytes(b"0" * 2048),
    )
    monkeypatch.setattr(
        skill_cli.asr,
        "transcribe",
        lambda wav, dur, cfg, out_dir: _sample_transcript(),
    )
    monkeypatch.setattr(
        skill_cli.content_mod,
        "sample_grid",
        lambda vid, info, out: _make_slide_image(out, "grid"),
    )
    monkeypatch.setattr(
        skill_cli.media,
        "grab_frame",
        lambda vid, moment, out, width: _make_slide_image(out, "layout"),
    )

    rc = skill_cli.main(["prepare", str(video), "--work-root", str(work_root)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["has_video"] is True
    assert payload["segments"] == 4
    assert payload["asr_from_cache"] is False
    assert Path(payload["preview_grid"]).is_file()
    assert Path(payload["layout_frame"]).is_file()

    monkeypatch.setattr(
        skill_cli.asr,
        "transcribe",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("ASR should be cached")),
    )
    rc_cached = skill_cli.main(["prepare", str(video), "--work-root", str(work_root)])
    assert rc_cached == 0
    payload_cached = json.loads(capsys.readouterr().out)
    assert payload_cached["asr_from_cache"] is True


def test_extract_slides_builds_numbered_contact_sheets(monkeypatch, tmp_path, capsys):
    _, work_dir = _seed_prepared_work_dir(tmp_path)
    img1 = _make_slide_image(work_dir / "raw" / "s1.png", "Slide 1", fill="#FFFFFF")
    img2 = _make_slide_image(work_dir / "raw" / "s2.png", "Slide 2", fill="#F2F2F2")
    img3 = _make_slide_image(work_dir / "raw" / "s3.png", "Slide 3", fill="#E8F0FF")
    img4 = _make_slide_image(work_dir / "raw" / "s4.png", "Slide 4", fill="#FFF4E5")

    fake_slides = [
        Slide(index=1, image=str(img1), occurrences=[(0.0, 25.0)], phash="a1"),
        Slide(index=2, image=str(img2), occurrences=[(25.0, 50.0)], phash="a2"),
        Slide(index=3, image=str(img3), occurrences=[(50.0, 85.0)], phash="a3"),
        Slide(index=4, image=str(img4), occurrences=[(85.0, 120.0)], phash="a4"),
    ]
    monkeypatch.setattr(skill_cli.slides_mod, "extract_slides", lambda *args, **kwargs: fake_slides)

    rc = skill_cli.main(
        [
            "extract-slides",
            str(work_dir),
            "--mode",
            "slides",
            "--sheet-size",
            "3",
            "--sheet-cols",
            "2",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["raw_slides"] == 4
    assert len(payload["sheets"]) == 2
    assert payload["sheets"][0]["slide_indices"] == [1, 2, 3]
    assert payload["sheets"][1]["slide_indices"] == [3, 4]
    assert Path(payload["sheets"][0]["image"]).is_file()


def test_extract_slides_talking_mode_returns_zero_slides(tmp_path, capsys):
    _, work_dir = _seed_prepared_work_dir(tmp_path)
    rc = skill_cli.main(["extract-slides", str(work_dir), "--mode", "talking"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["raw_slides"] == 0
    assert payload["sheets"] == []


def test_apply_dedup_builds_plan_input_and_semantic_sections(tmp_path, capsys):
    _, work_dir = _seed_prepared_work_dir(tmp_path)
    agent_dir = work_dir / "agent"
    img1 = _make_slide_image(work_dir / "raw" / "s1.png", "Talking", fill="#FFFFFF")
    img2 = _make_slide_image(work_dir / "raw" / "s2.png", "Series part 1", fill="#FAFAFA")
    img3 = _make_slide_image(work_dir / "raw" / "s3.png", "Series part 2", fill="#F8F8F8")
    img4 = _make_slide_image(work_dir / "raw" / "s4.png", "Least squares", fill="#E8F0FF")

    raw_slides = [
        Slide(index=1, image=str(img1), occurrences=[(0.0, 15.0)], phash="1"),
        Slide(index=2, image=str(img2), occurrences=[(15.0, 40.0)], phash="2"),
        Slide(index=3, image=str(img3), occurrences=[(40.0, 75.0)], phash="3"),
        Slide(index=4, image=str(img4), occurrences=[(75.0, 120.0)], phash="4"),
    ]
    (agent_dir / "raw_slides.json").write_text(
        json.dumps([s.to_dict() for s in raw_slides]), "utf-8"
    )
    sheets_meta = [
        {"sheet_index": 1, "image": "sheet1.jpg", "slide_indices": [1, 2, 3], "count": 3},
        {"sheet_index": 2, "image": "sheet2.jpg", "slide_indices": [3, 4], "count": 2},
    ]
    (agent_dir / "dedup_sheets.json").write_text(json.dumps(sheets_meta), "utf-8")

    decisions_path = agent_dir / "dedup_decisions.json"
    decisions_path.write_text(
        json.dumps(
            {
                "sheets": [
                    {
                        "sheet_index": 1,
                        "discard": [1],
                        "groups": [{"same": [2, 3], "keep": 3}],
                    },
                    {
                        "sheet_index": 2,
                        "discard": [],
                        "groups": [{"same": [1], "keep": 1}, {"same": [2], "keep": 2}],
                    },
                ]
            }
        ),
        "utf-8",
    )

    rc = skill_cli.main(
        [
            "apply-dedup",
            str(work_dir),
            "--decisions",
            str(decisions_path),
            "--view-width",
            "900",
        ]
    )
    assert rc == 0
    dedup_payload = json.loads(capsys.readouterr().out)
    assert dedup_payload["raw_slides"] == 4
    assert dedup_payload["final_slides"] == 2
    plan_input_text = Path(dedup_payload["plan_input"]).read_text("utf-8")
    assert "[SLIDE 1 @" in plan_input_text
    assert "[SLIDE 2 @" in plan_input_text

    # Semantic plan skips the break, marks logistics as admin, and tests slide deduplication.
    plan_path = Path(dedup_payload["plan_output"])
    plan_path.write_text(
        json.dumps(
            {
                "lecture_topic": "Ряды и метод наименьших квадратов",
                "notation": ["S_N — частичная сумма", "X^\\top X \\beta = X^\\top y"],
                "sections": [
                    {
                        "index": 1,
                        "title": "Организационные вопросы",
                        "start": 0.0,
                        "end": 15.0,
                        "slide_indices": [],
                        "summary": "Оценивание без экзамена",
                        "kind": "admin",
                        "skip": False,
                    },
                    {
                        "index": 2,
                        "title": "Сходимость числовых рядов",
                        "start": 15.0,
                        "end": 55.0,
                        "slide_indices": [1],
                        "summary": "Частичные суммы и предел",
                        "kind": "content",
                        "skip": False,
                    },
                    {
                        "index": 3,
                        "title": "Перерыв",
                        "start": 55.0,
                        "end": 70.0,
                        "slide_indices": [],
                        "summary": "Пауза",
                        "kind": "content",
                        "skip": True,
                    },
                    {
                        "index": 4,
                        "title": "Метод наименьших квадратов",
                        "start": 70.0,
                        "end": 120.0,
                        "slide_indices": [1, 2],
                        "summary": "Нормальное уравнение",
                        "kind": "content",
                        "skip": False,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        "utf-8",
    )

    rc_sec = skill_cli.main(["build-sections", str(work_dir), "--plan", str(plan_path)])
    assert rc_sec == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["planning_mode"] == "semantic"
    assert manifest["section_count"] == 3  # skipped break excluded
    assert manifest["sections"][0]["kind"] == "admin"
    # Slide 1 is already owned by section 2, so section 3 only keeps slide 2.
    assert manifest["sections"][1]["slide_indices"] == [1]
    assert manifest["sections"][2]["slide_indices"] == [2]

    ctx_admin = Path(manifest["sections"][0]["context_path"]).read_text("utf-8")
    assert "kind=admin" in ctx_admin
    ctx_content = Path(manifest["sections"][1]["context_path"]).read_text("utf-8")
    assert "[CURRENT SECTION - WRITE ONLY THIS]" in ctx_content
    assert "S_N — частичная сумма" in ctx_content

    view_img_path = Path(manifest["sections"][1]["slides"][0]["view_image"])
    with Image.open(view_img_path) as view_img:
        assert view_img.width == 900


def test_digest_input_preserves_full_text_and_renders(tmp_path, capsys):
    _, work_dir = _seed_prepared_work_dir(tmp_path, has_video=False)
    agent_dir = work_dir / "agent"
    (agent_dir / "raw_slides.json").write_text("[]", "utf-8")

    assert skill_cli.main(["apply-dedup", str(work_dir)]) == 0
    capsys.readouterr()

    assert skill_cli.main(["build-sections", str(work_dir)]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["planning_mode"] == "mechanical"
    assert manifest["section_count"] == 1

    rc_missing = skill_cli.main(["digest-input", str(work_dir)])
    assert rc_missing == 1
    assert "Missing or empty section" in capsys.readouterr().err

    tail_marker = "КЛЮЧЕВОЙ_ТЕРМИН_В_КОНЦЕ_РАЗДЕЛА"
    out_md = Path(manifest["sections"][0]["output_path"])
    out_md.write_text(
        "TITLE: Сходимость рядов и МНК\n\n"
        + ("Подробное объяснение частичных сумм и нормального уравнения. " * 25)
        + f"\n\n{tail_marker}.\n",
        "utf-8",
    )

    rc_digest = skill_cli.main(["digest-input", str(work_dir)])
    assert rc_digest == 0
    digest_payload = json.loads(capsys.readouterr().out)
    full_digest_text = Path(digest_payload["digest_input"]).read_text("utf-8")
    assert tail_marker in full_digest_text  # not truncated at 700 chars

    Path(digest_payload["digest_output"]).write_text(
        "### TITLE\nРяды и метод наименьших квадратов\n\n"
        "### ABSTRACT\nКраткое введение в сходимость числовых рядов и матричную запись МНК.\n\n"
        "### OUTLINE\n- Частичные суммы\n- Нормальное уравнение\n\n"
        "### GLOSSARY\n- **Частичная сумма** — сумма первых $N$ членов ряда\n",
        "utf-8",
    )

    export_dir = tmp_path / "exported"
    rc_render = skill_cli.main(
        [
            "render",
            str(work_dir),
            "--pdf-engine",
            "reportlab",
            "--out",
            str(export_dir),
            "--llm-label",
            "claude-code-skill",
        ]
    )
    assert rc_render == 0
    render_payload = json.loads(capsys.readouterr().out)
    assert render_payload["engine"] == "reportlab"
    assert render_payload["title"] == "Ряды и метод наименьших квадратов"
    assert Path(render_payload["pdf"]).is_file()
    assert Path(render_payload["markdown"]).is_file()
    assert Path(render_payload["transcript"]).is_file()
    assert (work_dir / "document.json").is_file()
    run_meta = json.loads((work_dir / "run.json").read_text("utf-8"))
    assert run_meta["llm"] == "claude-code-skill"
    assert len(render_payload["copied_to_out"]) >= 3
    assert all(Path(path).is_file() for path in render_payload["copied_to_out"])


def test_clean_slides_crops_board_tracks_occluded_and_rebuilds_sheets(
    monkeypatch, tmp_path, capsys
):
    _, work_dir = _seed_prepared_work_dir(tmp_path)
    agent_dir = work_dir / "agent"
    img1 = _make_slide_image(work_dir / "raw" / "s1.png", "Board 1")
    img2 = _make_slide_image(work_dir / "raw" / "s2.png", "Board 2")

    raw_slides = [
        Slide(index=1, image=str(img1), occurrences=[(0.0, 50.0)], phash="a"),
        Slide(index=2, image=str(img2), occurrences=[(50.0, 100.0)], phash="b"),
    ]
    (agent_dir / "raw_slides.json").write_text(
        json.dumps([slide.to_dict() for slide in raw_slides]), "utf-8"
    )
    regions_path = agent_dir / "regions.json"
    regions_path.write_text(
        json.dumps(
            {
                "default": {"board": [100, 100, 900, 900], "person": None},
                "slides": {"2": {"person": [300, 200, 600, 900]}},
            }
        ),
        "utf-8",
    )

    # Simulate SAM unavailable on slide 2 so it gets recorded as occluded, while board crop runs.
    monkeypatch.setattr(skill_cli.cleanup_mod.sam2_mask, "available", lambda: False)
    monkeypatch.setattr(skill_cli.cleanup_mod, "crop_to_sam_box", lambda *_a, **_k: False)

    rc = skill_cli.main(["clean-slides", str(work_dir), "--regions", str(regions_path)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["slides"] == 2
    assert payload["occluded"] == [2]
    assert len(payload["sheets"]) == 1
    assert Path(payload["sheets"][0]["image"]).is_file()

    # Original raw PNG must remain untouched while cleaned copy is cropped.
    with Image.open(img1) as orig:
        assert orig.size == (1400, 788)
    cleaned_raw = json.loads((agent_dir / "raw_slides.json").read_text("utf-8"))
    with Image.open(cleaned_raw[0]["image"]) as cleaned:
        assert cleaned.width == 1120

    # When apply-dedup merges slides 1 and 2, occluded slide 2 must NOT be picked over open slide 1.
    decisions_path = agent_dir / "dedup_decisions.json"
    decisions_path.write_text(
        json.dumps({"sheets": [{"sheet_index": 1, "discard": [], "groups": [{"same": [1, 2], "keep": 2}]}]}),
        "utf-8",
    )
    assert skill_cli.main(["apply-dedup", str(work_dir), "--decisions", str(decisions_path)]) == 0
    capsys.readouterr()
    merged_slides = json.loads((agent_dir / "slides.json").read_text("utf-8"))
    assert len(merged_slides) == 1
    assert merged_slides[0]["image"] == cleaned_raw[0]["image"]


def test_skill_files_exist_for_antigravity_and_claude_code():
    repo_root = Path(__file__).resolve().parent.parent
    agy_skill = repo_root / ".agents" / "skills" / "lecture-notes" / "SKILL.md"
    claude_skill = repo_root / ".claude" / "skills" / "lecture-notes" / "SKILL.md"
    formats_ref = repo_root / ".agents" / "skills" / "lecture-notes" / "references" / "formats.md"

    assert agy_skill.is_file()
    assert claude_skill.is_file()
    assert claude_skill.resolve() == agy_skill.resolve()
    assert formats_ref.is_file()
    text = agy_skill.read_text("utf-8")
    assert text.startswith("---\nname: lecture-notes\n")
    assert "frankenDoodle-skill prepare" in text
    assert "frankenDoodle-skill build-sections" in text
    assert "frankenDoodle-skill render" in text

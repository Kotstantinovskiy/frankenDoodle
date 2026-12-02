"""Tests for the staged agent-skill CLI (Claude Code / Antigravity workflow)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from frankendoodle import skill_cli
from frankendoodle.core.config import Settings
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
        Segment(
            start=0.0, end=15.0, text="Проверка микрофона и организационные вопросы без экзамена."
        ),
        Segment(
            start=15.0,
            end=55.0,
            text="Рассмотрим определение сходимости числового ряда и частичные суммы.",
        ),
        Segment(start=55.0, end=70.0, text="Небольшой технический перерыв пять секунд."),
        Segment(
            start=70.0,
            end=120.0,
            text="Перейдём к методу наименьших квадратов и нормальному уравнению.",
        ),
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

    # Semantic plan drops the break and the logistics, and tests slide deduplication.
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
    assert manifest["section_count"] == 2  # break and logistics excluded
    # Slide 1 is already owned by the first section, so the second only keeps slide 2.
    assert manifest["sections"][0]["slide_indices"] == [1]
    assert manifest["sections"][1]["slide_indices"] == [2]
    assert manifest["sections"][1]["figure_prefix"] == "sec002_"
    assert Path(manifest["sections"][1]["figures_dir"]).is_dir()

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


def _seed_two_raw_slides(work_dir: Path) -> tuple[Path, Path]:
    agent_dir = work_dir / "agent"
    img1 = _make_slide_image(work_dir / "raw" / "s1.png", "Slide 1")
    img2 = _make_slide_image(work_dir / "raw" / "s2.png", "Slide 2")
    raw_slides = [
        Slide(index=1, image=str(img1), occurrences=[(0.0, 50.0)], phash="a", pane="slides"),
        Slide(index=2, image=str(img2), occurrences=[(50.0, 100.0)], phash="b", pane="slides"),
    ]
    (agent_dir / "raw_slides.json").write_text(
        json.dumps([slide.to_dict() for slide in raw_slides]), "utf-8"
    )
    sheets = [{"sheet_index": 1, "pane": "slides", "slide_indices": [1, 2], "count": 2}]
    (agent_dir / "dedup_sheets.json").write_text(json.dumps(sheets), "utf-8")
    return img1, img2


def _apply_decisions(work_dir: Path, sheet_decision: dict, capsys) -> list[dict]:
    decisions_path = work_dir / "agent" / "dedup_decisions.json"
    decisions_path.write_text(json.dumps({"sheets": [sheet_decision]}), "utf-8")
    assert skill_cli.main(["apply-dedup", str(work_dir), "--decisions", str(decisions_path)]) == 0
    capsys.readouterr()
    return json.loads((work_dir / "agent" / "slides.json").read_text("utf-8"))


def test_poor_duplicate_never_replaces_a_clean_frame(tmp_path, capsys):
    _, work_dir = _seed_prepared_work_dir(tmp_path)
    img1, _ = _seed_two_raw_slides(work_dir)

    merged = _apply_decisions(
        work_dir,
        {"sheet_index": 1, "groups": [{"same": [1, 2], "keep": 2}], "poor": [2]},
        capsys,
    )

    assert len(merged) == 1
    assert merged[0]["image"] == str(img1)
    assert merged[0]["is_reference_only"] is False


def test_poor_slide_without_clean_duplicate_becomes_reference_only(tmp_path, capsys):
    _, work_dir = _seed_prepared_work_dir(tmp_path)
    _seed_two_raw_slides(work_dir)

    merged = _apply_decisions(work_dir, {"sheet_index": 1, "poor": [2]}, capsys)

    assert [slide["is_reference_only"] for slide in merged] == [False, True]


def test_parse_pane_arg_parses_mode_and_region():
    mode, region = skill_cli.parse_pane_arg("slides:480,0,1000,1000")
    assert mode == "slides"
    assert region == pytest.approx((0.48, 0.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="mode:x1,y1,x2,y2"):
        skill_cli.parse_pane_arg("slides")
    with pytest.raises(ValueError, match="must be one of"):
        skill_cli.parse_pane_arg("talking:0,0,500,1000")


def test_multi_pane_extract_keeps_panes_apart_and_merges_chronologically(
    monkeypatch, tmp_path, capsys
):
    _, work_dir = _seed_prepared_work_dir(tmp_path)
    agent_dir = work_dir / "agent"
    slide_img1 = _make_slide_image(work_dir / "raw" / "slide_1.png", "Deck 1")
    slide_img2 = _make_slide_image(work_dir / "raw" / "slide_2.png", "Deck 2")
    board_img1 = _make_slide_image(work_dir / "raw" / "board_1.png", "Board 1")
    board_img2 = _make_slide_image(work_dir / "raw" / "board_2.png", "Board 2")

    def fake_extract(_video, _info, _cfg, _out_dir, *, mode="slides", region=None, **_kwargs):
        if mode == "slides":
            return [
                Slide(index=1, image=str(slide_img1), occurrences=[(0.0, 40.0)], phash="s1"),
                Slide(index=2, image=str(slide_img2), occurrences=[(80.0, 120.0)], phash="s2"),
            ]
        return [
            Slide(index=1, image=str(board_img1), occurrences=[(10.0, 20.0)], phash="b1"),
            Slide(index=2, image=str(board_img2), occurrences=[(45.0, 75.0)], phash="b2"),
        ]

    monkeypatch.setattr(skill_cli.slides_mod, "extract_slides", fake_extract)

    rc = skill_cli.main(
        [
            "extract-slides",
            str(work_dir),
            "--pane",
            "slides:480,0,1000,1000",
            "--pane",
            "board:0,0,475,1000",
        ]
    )
    assert rc == 0
    ext = json.loads(capsys.readouterr().out)
    assert [pane["mode"] for pane in ext["panes"]] == ["slides", "board"]
    assert ext["raw_slides"] == 4
    assert ext["pane_counts"] == {"slides": 2, "board": 2}
    # Separate contact sheets per pane so slides and boards never mix!
    assert len(ext["sheets"]) == 2
    assert ext["sheets"][0]["pane"] == "slides"
    assert ext["sheets"][0]["slide_indices"] == [1, 2]
    assert ext["sheets"][1]["pane"] == "board"
    assert ext["sheets"][1]["slide_indices"] == [3, 4]

    # Discard blank board 1 (local index 1 on sheet 2), keep slides 1, 2 and board 2.
    decisions_path = agent_dir / "dedup_decisions.json"
    decisions_path.write_text(
        json.dumps(
            {
                "sheets": [
                    {
                        "sheet_index": 1,
                        "discard": [],
                        "groups": [{"same": [1], "keep": 1}, {"same": [2], "keep": 2}],
                    },
                    {
                        "sheet_index": 2,
                        "discard": [1],
                        "groups": [{"same": [2], "keep": 2}],
                    },
                ]
            }
        ),
        "utf-8",
    )
    assert skill_cli.main(["apply-dedup", str(work_dir), "--decisions", str(decisions_path)]) == 0
    dedup_out = json.loads(capsys.readouterr().out)
    assert dedup_out["final_slides"] == 3
    assert dedup_out["pane_counts"] == {"slides": 2, "board": 1}

    # Final slides must be chronologically sorted: slide(0s) -> board(45s) -> slide(80s).
    final_slides = json.loads((agent_dir / "slides.json").read_text("utf-8"))
    assert [item["pane"] for item in final_slides] == ["slides", "board", "slides"]
    assert [item["is_reference_only"] for item in final_slides] == [False, True, False]
    plan_text = Path(dedup_out["plan_input"]).read_text("utf-8")
    assert "[SLIDE 1 (slides) @" in plan_text
    assert "[SLIDE 2 (board) @" in plan_text
    assert "[SLIDE 3 (slides) @" in plan_text


def test_extract_rejects_two_panes_of_the_same_mode(tmp_path):
    _, work_dir = _seed_prepared_work_dir(tmp_path)
    panes = [("board", (0.0, 0.0, 0.5, 1.0)), ("board", (0.5, 0.0, 1.0, 1.0))]

    with pytest.raises(ValueError, match="its own mode"):
        skill_cli.extract_candidate_slides(work_dir, Settings(), panes=panes)


def test_extract_rejects_region_together_with_panes(tmp_path):
    _, work_dir = _seed_prepared_work_dir(tmp_path)
    argv = [
        "extract-slides",
        str(work_dir),
        "--region",
        "500,0,1000,1000",
        "--pane",
        "slides:500,0,1000,1000",
    ]

    with pytest.raises(SystemExit):
        skill_cli.main(argv)


def test_digest_input_reports_lint_issues_in_json_and_text(tmp_path, capsys):
    _, work_dir = _seed_prepared_work_dir(tmp_path, has_video=False)
    (work_dir / "agent" / "raw_slides.json").write_text("[]", "utf-8")
    assert skill_cli.main(["apply-dedup", str(work_dir)]) == 0
    capsys.readouterr()
    assert skill_cli.main(["build-sections", str(work_dir)]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["section_count"] == 1
    Path(manifest["sections"][0]["output_path"]).write_text(
        "TITLE: Корреляции\n\nСломанная формула $r_xy без закрытия.\n",
        "utf-8",
    )

    assert skill_cli.main(["digest-input", str(work_dir)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["lint_issue_count"] == 1
    assert payload["lint_issues"][0]["code"] == "unbalanced_math"

    digest_text = Path(payload["digest_input"]).read_text("utf-8")
    assert "AUTOMATED LINT REPORT: 1 issue(s) to fix" in digest_text
    assert "unbalanced_math" in digest_text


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

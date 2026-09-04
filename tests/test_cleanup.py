from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from frankendoodle.video import cleanup, media
from frankendoodle.core.config import Settings
from frankendoodle.core.models import Slide

BOARD = (245, 245, 240)
INK = (20, 20, 20)


def board_image(path: Path, person_x: int | None = None, size=(400, 240)) -> Path:
    """Доска с надписью и, возможно, с лектором, закрывающим её кусок."""
    canvas = Image.new("RGB", size, BOARD)
    pixels = np.asarray(canvas).copy()
    pixels[100:110, 20:380] = INK  # «написанное» через всю доску
    if person_x is not None:
        pixels[60:200, person_x : person_x + 60] = (40, 60, 90)
    Image.fromarray(pixels).save(path)
    return path


def fake_grabber(positions: list[int]):
    """Подменяет чтение кадров: лектор стоит в разных местах в разные моменты."""
    calls = {"n": 0}

    def grab(video, t, out_png, max_width=1600):
        out_png.parent.mkdir(parents=True, exist_ok=True)
        board_image(out_png, positions[calls["n"] % len(positions)])
        calls["n"] += 1
        return out_png

    return grab


def fixed_person_masks(frames, _anchor_index, _box, **_kwargs):
    """Точная маска синего прямоугольника лектора в синтетических кадрах."""
    return [np.all(frame == (40, 60, 90), axis=2) for frame in frames]


@pytest.fixture(autouse=True)
def sam_is_installed(monkeypatch):
    """На машине разработки torch нет; маски всё равно подменяются в тестах."""
    monkeypatch.setattr(cleanup.sam2_mask, "available", lambda: True)


# --------------------------------------------------------------------------- #
# Разбор ответа модели
# --------------------------------------------------------------------------- #
def test_parse_regions_reads_both_boxes():
    regions = cleanup.parse_regions('{"board": [40, 60, 980, 900], "person": [300, 400, 520, 900]}')
    assert regions.board == pytest.approx((0.04, 0.06, 0.98, 0.9))
    assert regions.person == pytest.approx((0.3, 0.4, 0.52, 0.9))


def test_parse_regions_accepts_null_person():
    regions = cleanup.parse_regions('{"board": [0, 0, 1000, 1000], "person": null}')
    assert regions.board is not None and regions.person is None


def test_parse_regions_survives_markdown():
    raw = 'Вот:\n```json\n{"board": [10, 10, 990, 990]}\n```'
    assert cleanup.parse_regions(raw).board is not None


def test_parse_regions_survives_garbage():
    assert cleanup.parse_regions("не вижу доски").board is None
    assert cleanup.parse_regions("").person is None


def test_swapped_corners_are_straightened():
    assert cleanup.parse_regions('{"board": [980, 900, 40, 60]}').board == pytest.approx(
        (0.04, 0.06, 0.98, 0.9)
    )


def test_degenerate_box_is_rejected():
    assert cleanup.parse_regions('{"board": [500, 500, 505, 505]}').board is None
    assert cleanup.parse_regions('{"board": [1, 2, 3]}').board is None


def test_tiny_frame_is_not_worth_cropping_by():
    """Рамка в четверть кадра — модель показала на кусок доски, а не на доску."""
    cfg = Settings()
    assert not cleanup.crop_is_sane((0.4, 0.4, 0.6, 0.6), cfg)
    assert cleanup.crop_is_sane((0.05, 0.05, 0.95, 0.9), cfg)


# --------------------------------------------------------------------------- #
# Обрезка
# --------------------------------------------------------------------------- #
def test_crop_keeps_only_the_box(tmp_path: Path):
    image = board_image(tmp_path / "slide.png")
    assert cleanup.crop_to_box(image, (0.25, 0.0, 0.75, 1.0))
    with Image.open(image) as img:
        assert img.width == 200 and img.height == 240


def test_crop_of_the_whole_frame_changes_nothing(tmp_path: Path):
    image = board_image(tmp_path / "slide.png")
    before = image.read_bytes()
    assert not cleanup.crop_to_box(image, (0.0, 0.0, 1.0, 1.0))
    assert image.read_bytes() == before


def test_sam_crop_uses_the_exact_mask_bounds(tmp_path: Path, monkeypatch):
    image = board_image(tmp_path / "slide.png")
    mask = np.zeros((240, 400), dtype=bool)
    mask[20:211, 30:371] = True

    def segment(frame, box, **_kwargs):
        assert frame.shape == (240, 400, 3)
        assert box == (15, 10, 385, 225)
        return mask

    monkeypatch.setattr(cleanup.sam2_mask, "segment_object", segment)
    assert cleanup.crop_to_sam_box(
        image, (15, 10, 385, 225), Settings(clean_min_area=0.25)
    )
    with Image.open(image) as img:
        # SAM edge plus the intentional two-pixel antialiasing margin.
        assert img.size == (345, 195)


def test_sam_crop_rejects_a_mask_that_loses_one_material_piece(
    tmp_path: Path, monkeypatch
):
    image = board_image(tmp_path / "slide.png")
    before = image.read_bytes()
    # Грубая рамка накрывает две доски, а SAM выбрал только левую. Маска сама
    # по себе большая и плотная, поэтому нужен отдельный контроль охвата рамки.
    mask = np.zeros((240, 400), dtype=bool)
    mask[20:220, 20:180] = True
    monkeypatch.setattr(
        cleanup.sam2_mask, "segment_object", lambda *_a, **_k: mask
    )

    assert not cleanup.crop_to_sam_box(
        image, (10, 10, 390, 230), Settings(clean_min_area=0.25)
    )
    assert image.read_bytes() == before


# --------------------------------------------------------------------------- #
# Удаление лектора настоящими пикселями
# --------------------------------------------------------------------------- #
def test_moving_lecturer_is_replaced_by_the_real_board(tmp_path: Path, monkeypatch):
    # При девяти сэмплах пятый кадр — опорный и совпадает с сохранённым PNG.
    monkeypatch.setattr(cleanup, "grab_frame", fake_grabber([20, 90, 230, 300, 160]))
    monkeypatch.setattr(cleanup.sam2_mask, "lecturer_masks", fixed_person_masks)
    image = board_image(tmp_path / "slide.png", person_x=160)

    moved = cleanup.median_patch(
        Path("video.mp4"), 100.0, image, (150, 50, 230, 210), tmp_path / "frames",
        sam_model="fake/sam",
    )
    assert moved > cleanup.MOVED_ENOUGH

    pixels = np.asarray(Image.open(image))
    # там, где стоял лектор, снова видна написанная строка
    assert pixels[105, 190].tolist() == pytest.approx(list(INK), abs=12)
    # а куртка исчезла
    assert pixels[70, 190].tolist() == pytest.approx(list(BOARD), abs=12)


def test_static_lecturer_is_reported_as_unresolved(tmp_path: Path, monkeypatch):
    """Простоял на месте всё окно — правды в записи нет, и это должно быть видно."""
    monkeypatch.setattr(cleanup, "grab_frame", fake_grabber([160]))
    monkeypatch.setattr(cleanup.sam2_mask, "lecturer_masks", fixed_person_masks)
    image = board_image(tmp_path / "slide.png", person_x=160)

    moved = cleanup.median_patch(
        Path("video.mp4"), 100.0, image, (150, 50, 230, 210), tmp_path / "frames",
        sam_model="fake/sam",
    )
    assert moved < cleanup.MOVED_ENOUGH


def test_patch_leaves_the_rest_of_the_board_alone(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(cleanup, "grab_frame", fake_grabber([20, 90, 230, 300, 160]))
    monkeypatch.setattr(cleanup.sam2_mask, "lecturer_masks", fixed_person_masks)
    image = board_image(tmp_path / "slide.png", person_x=160)
    before = np.asarray(Image.open(image)).copy()

    cleanup.median_patch(
        Path("video.mp4"), 100.0, image, (150, 50, 230, 210), tmp_path / "frames",
        sam_model="fake/sam",
    )
    after = np.asarray(Image.open(image))
    outside = np.s_[:, 250:]
    assert np.array_equal(before[outside], after[outside])
    # Даже внутри грубой VLM-рамки пиксели вне SAM-силуэта не трогаются.
    assert np.array_equal(before[70, 155], after[70, 155])


# --------------------------------------------------------------------------- #
# Слайд целиком
# --------------------------------------------------------------------------- #
class FakeClient:
    def __init__(self, answer: str):
        self.answer = answer
        self.calls = 0

    def chat(self, messages, images=None, max_tokens=None, on_token=None) -> str:
        self.calls += 1
        return self.answer

    def check(self) -> str:
        return "OK"


def test_clean_slide_crops_and_removes(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(cleanup, "grab_frame", fake_grabber([20, 90, 160, 230, 300]))
    monkeypatch.setattr(cleanup.sam2_mask, "lecturer_masks", fixed_person_masks)
    monkeypatch.setattr(cleanup, "crop_to_sam_box", lambda *_a, **_k: False)
    image = board_image(tmp_path / "slide.png", person_x=160)
    slide = Slide(index=1, image=str(image), occurrences=[(0.0, 60.0)])
    cfg = Settings(clean_slides=True)
    client = FakeClient('{"board": [0, 0, 1000, 850], "person": [375, 250, 550, 830]}')

    report = cleanup.clean_slide(slide, Path("v.mp4"), client, cfg, tmp_path / "cache")
    assert report["cropped"]
    assert report["person"] == "медиана"
    with Image.open(image) as img:
        assert img.height == 204  # 240 * 0.85


def test_clean_slide_removes_lecturer_before_sam_crop(tmp_path: Path, monkeypatch):
    image = board_image(tmp_path / "slide.png", person_x=160)
    slide = Slide(index=1, image=str(image), occurrences=[(0.0, 60.0)])
    cfg = Settings(clean_slides=True)
    client = FakeClient(
        '{"board": [20, 20, 980, 900], "person": [375, 250, 550, 830]}'
    )
    events: list[str] = []

    def remove(*_args, **_kwargs):
        events.append("remove")
        return 0.5

    def crop(*_args, **_kwargs):
        events.append("crop")
        return True

    monkeypatch.setattr(cleanup, "median_patch", remove)
    monkeypatch.setattr(cleanup, "crop_to_sam_box", crop)

    report = cleanup.clean_slide(
        slide, Path("v.mp4"), client, cfg, tmp_path / "cache"
    )

    assert events == ["remove", "crop"]
    assert report == {"cropped": True, "person": "медиана", "moved": 0.5}


def test_regions_are_asked_once_per_image(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(cleanup, "grab_frame", fake_grabber([20, 300]))
    image = board_image(tmp_path / "slide.png")
    slide = Slide(index=1, image=str(image), occurrences=[(0.0, 60.0)])
    cfg = Settings(clean_slides=True, clean_crop=False, clean_person=False)
    client = FakeClient('{"board": [0, 0, 1000, 1000], "person": null}')

    cleanup.clean_slide(slide, Path("v.mp4"), client, cfg, tmp_path / "cache")
    cleanup.clean_slide(slide, Path("v.mp4"), client, cfg, tmp_path / "cache")
    assert client.calls == 1


def test_no_person_means_no_frame_reading(tmp_path: Path, monkeypatch):
    def explode(*a, **k):
        raise AssertionError("кадры читать незачем: лектора в кадре нет")

    monkeypatch.setattr(cleanup, "grab_frame", explode)
    monkeypatch.setattr(cleanup, "crop_to_sam_box", lambda *_a, **_k: False)
    image = board_image(tmp_path / "slide.png")
    slide = Slide(index=1, image=str(image), occurrences=[(0.0, 60.0)])
    cfg = Settings(clean_slides=True)
    client = FakeClient('{"board": [0, 0, 1000, 1000], "person": null}')

    report = cleanup.clean_slide(slide, Path("v.mp4"), client, cfg, tmp_path / "cache")
    assert report["person"] == ""


def test_broken_answer_leaves_the_image_untouched(tmp_path: Path):
    image = board_image(tmp_path / "slide.png")
    before = image.read_bytes()
    slide = Slide(index=1, image=str(image), occurrences=[(0.0, 60.0)])
    cfg = Settings(clean_slides=True)

    report = cleanup.clean_slide(
        slide, Path("v.mp4"), FakeClient("не знаю"), cfg, tmp_path / "cache"
    )
    assert report == {"cropped": False, "person": "", "moved": 0.0}
    assert image.read_bytes() == before


def test_originals_are_copied_before_cleaning(tmp_path: Path):
    """Чистка не должна портить кэш этапа слайдов: выключить её станет нельзя."""
    (tmp_path / "raw").mkdir()
    source = board_image(tmp_path / "raw" / "slide_001.png")
    slide = Slide(index=1, image=str(source), occurrences=[(0.0, 1.0)])
    cleanup.stage_copies([slide], tmp_path / "clean")

    assert Path(slide.image).parent == tmp_path / "clean"
    assert source.exists()
    cleanup.crop_to_box(Path(slide.image), (0.0, 0.0, 0.5, 0.5))
    with Image.open(source) as img:
        assert img.width == 400  # оригинал не тронут


def test_grab_frame_signature_matches_the_fake():
    """Подмена в тестах должна ломаться, если у настоящей функции сменились аргументы."""
    import inspect

    names = list(inspect.signature(media.grab_frame).parameters)
    assert names == ["video", "t", "out_png", "max_width"]


def test_cleaning_settings_have_their_own_cache_key():
    plain = Settings()
    assert plain.clean_key() != Settings(clean_slides=True).clean_key()
    # чистка не должна сбрасывать расшифровку и конспекты
    assert plain.asr_key() == Settings(clean_slides=True).asr_key()
    assert plain.llm_key() == Settings(clean_slides=True).llm_key()
    assert plain.clean_key() != Settings(sam_mask_dilation=15).clean_key()
    # SAM и окно медианы работают только в чистке — съёмку слайдов не сбрасывают
    assert plain.slides_key() == Settings(sam_model="other/sam").slides_key()
    assert plain.slides_key() == Settings(clean_window=240.0).slides_key()


def test_defaults_match_the_measured_window():
    """150 с × 15 кадров — точка, после которой замеры перестают улучшаться."""
    cfg = Settings()
    assert (cfg.clean_window, cfg.clean_samples) == (150.0, 15)
    assert not cfg.clean_slides  # включается вручную: этап не бесплатный


def test_occluded_frames_are_reported_for_dedup(tmp_path: Path, monkeypatch):
    """Кадры с неубранным лектором нужны сверке: она не должна их выбирать."""
    monkeypatch.setattr(cleanup, "grab_frame", fake_grabber([160]))
    monkeypatch.setattr(cleanup.sam2_mask, "lecturer_masks", fixed_person_masks)
    image = board_image(tmp_path / "slide.png", person_x=160)
    slide = Slide(index=7, image=str(image), occurrences=[(0.0, 60.0)])
    cfg = Settings(clean_slides=True)
    client = FakeClient('{"board": [0, 0, 1000, 1000], "person": [350, 200, 570, 850]}')

    warnings, occluded = cleanup.clean_slides([slide], Path("v.mp4"), client, cfg, tmp_path / "c")
    assert occluded == {7}
    assert warnings and "лектор закрывает доску" in warnings[0]


def test_grab_frame_complains_when_ffmpeg_makes_no_file(tmp_path, monkeypatch):
    """За концом потока ffmpeg выходит с нулём, не создав файла."""
    from frankendoodle.video import media

    monkeypatch.setattr(media, "require_ffmpeg", lambda: None)
    monkeypatch.setattr(media, "run", lambda cmd, **kw: None)
    with pytest.raises(RuntimeError):
        media.grab_frame(tmp_path / "v.mp4", 9999.0, tmp_path / "out.png")


def test_neighbour_frames_are_cropped_like_the_stored_one(tmp_path: Path, monkeypatch):
    """После crop_borders соседние кадры режутся той же рамкой, а не сплющиваются."""
    seen: list[tuple[int, int]] = []

    def masks(frames, anchor_index, box, **_kwargs):
        seen.extend(frame.shape[:2] for frame in frames)
        return [np.zeros(frame.shape[:2], dtype=bool) for frame in frames]

    def grab(video, t, out_png, max_width=1600):
        out_png.parent.mkdir(parents=True, exist_ok=True)
        board_image(out_png, 160, size=(1280, 720))  # полный кадр
        return out_png

    monkeypatch.setattr(cleanup, "grab_frame", grab)
    monkeypatch.setattr(cleanup.sam2_mask, "lecturer_masks", masks)
    image = board_image(tmp_path / "slide.png", size=(800, 600))  # уже обрезанный

    cleanup.median_patch(
        Path("v.mp4"), 100.0, image, (150, 50, 230, 210), tmp_path / "frames",
        sam_model="fake/sam", crop=(240, 60, 1040, 660),
    )
    assert seen and all(shape == (600, 800) for shape in seen)


def test_missing_sam_is_reported_honestly(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(cleanup.sam2_mask, "available", lambda: False)

    def explode(*a, **k):
        raise AssertionError("без SAM кадры читать незачем")

    monkeypatch.setattr(cleanup, "grab_frame", explode)
    monkeypatch.setattr(cleanup, "crop_to_sam_box", lambda *_a, **_k: False)
    image = board_image(tmp_path / "slide.png", person_x=160)
    slide = Slide(index=1, image=str(image), occurrences=[(0.0, 60.0)])
    cfg = Settings(clean_slides=True, clean_crop=False)
    client = FakeClient('{"board": null, "person": [375, 250, 550, 830]}')

    warnings, occluded = cleanup.clean_slides([slide], Path("v.mp4"), client, cfg, tmp_path / "c")
    assert occluded == {1}
    assert len(warnings) == 1 and "SAM 2" in warnings[0] and "--extra sam" in warnings[0]


def test_crop_box_survives_the_slide_cache_roundtrip():
    slide = Slide(index=1, image="x.png", crop=(1, 2, 3, 4))
    assert Slide.from_dict(slide.to_dict()).crop == (1, 2, 3, 4)
    assert Slide.from_dict({"index": 1, "image": "x.png"}).crop is None

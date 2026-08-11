from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lecture2pdf import cleanup, media
from lecture2pdf.config import Settings
from lecture2pdf.models import Slide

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


# --------------------------------------------------------------------------- #
# Удаление лектора настоящими пикселями
# --------------------------------------------------------------------------- #
def test_moving_lecturer_is_replaced_by_the_real_board(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(cleanup, "grab_frame", fake_grabber([20, 90, 160, 230, 300]))
    image = board_image(tmp_path / "slide.png", person_x=160)

    moved = cleanup.median_patch(
        Path("video.mp4"), 100.0, image, (150, 50, 230, 210), tmp_path / "frames"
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
    image = board_image(tmp_path / "slide.png", person_x=160)

    moved = cleanup.median_patch(
        Path("video.mp4"), 100.0, image, (150, 50, 230, 210), tmp_path / "frames"
    )
    assert moved < cleanup.MOVED_ENOUGH


def test_patch_leaves_the_rest_of_the_board_alone(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(cleanup, "grab_frame", fake_grabber([20, 90, 300]))
    image = board_image(tmp_path / "slide.png", person_x=160)
    before = np.asarray(Image.open(image)).copy()

    cleanup.median_patch(
        Path("video.mp4"), 100.0, image, (150, 50, 230, 210), tmp_path / "frames"
    )
    after = np.asarray(Image.open(image))
    outside = np.s_[:, 250:]
    assert np.array_equal(before[outside], after[outside])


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
    image = board_image(tmp_path / "slide.png", person_x=160)
    slide = Slide(index=1, image=str(image), occurrences=[(0.0, 60.0)])
    cfg = Settings(clean_slides=True, use_ocr=False)
    client = FakeClient('{"board": [0, 0, 1000, 850], "person": [375, 250, 550, 830]}')

    report = cleanup.clean_slide(slide, Path("v.mp4"), client, cfg, tmp_path / "cache")
    assert report["cropped"]
    assert report["person"] == "медиана"
    with Image.open(image) as img:
        assert img.height == 204  # 240 * 0.85


def test_regions_are_asked_once_per_image(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(cleanup, "grab_frame", fake_grabber([20, 300]))
    image = board_image(tmp_path / "slide.png")
    slide = Slide(index=1, image=str(image), occurrences=[(0.0, 60.0)])
    cfg = Settings(clean_slides=True, use_ocr=False, clean_crop=False, clean_person=False)
    client = FakeClient('{"board": [0, 0, 1000, 1000], "person": null}')

    cleanup.clean_slide(slide, Path("v.mp4"), client, cfg, tmp_path / "cache")
    cleanup.clean_slide(slide, Path("v.mp4"), client, cfg, tmp_path / "cache")
    assert client.calls == 1


def test_no_person_means_no_frame_reading(tmp_path: Path, monkeypatch):
    def explode(*a, **k):
        raise AssertionError("кадры читать незачем: лектора в кадре нет")

    monkeypatch.setattr(cleanup, "grab_frame", explode)
    image = board_image(tmp_path / "slide.png")
    slide = Slide(index=1, image=str(image), occurrences=[(0.0, 60.0)])
    cfg = Settings(clean_slides=True, use_ocr=False)
    client = FakeClient('{"board": [0, 0, 1000, 1000], "person": null}')

    report = cleanup.clean_slide(slide, Path("v.mp4"), client, cfg, tmp_path / "cache")
    assert report["person"] == ""


def test_broken_answer_leaves_the_image_untouched(tmp_path: Path):
    image = board_image(tmp_path / "slide.png")
    before = image.read_bytes()
    slide = Slide(index=1, image=str(image), occurrences=[(0.0, 60.0)])
    cfg = Settings(clean_slides=True, use_ocr=False)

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


def test_defaults_match_the_measured_window():
    """150 с × 15 кадров — точка, после которой замеры перестают улучшаться."""
    cfg = Settings()
    assert (cfg.clean_window, cfg.clean_samples) == (150.0, 15)
    assert not cfg.clean_slides  # включается вручную: этап не бесплатный


# --------------------------------------------------------------------------- #
# Маска лектора
# --------------------------------------------------------------------------- #
def chalkboard(path: Path, size=(400, 240)) -> Path:
    """Зелёная доска, белый мел, лектор в синей рубашке и с лицом."""
    pixels = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    pixels[:, :] = (30, 90, 60)          # доска: зелёная, насыщенная
    pixels[100:112, 20:380] = (240, 240, 235)  # мел: почти нейтральный
    pixels[110:190, 160:200] = (90, 100, 190)  # рубашка: синяя
    pixels[80:110, 165:195] = (200, 150, 120)  # лицо: оранжевое
    Image.fromarray(pixels).save(path)
    return path
def test_mask_no_longer_depends_on_colour():
    """Правило «лектор насыщенный и не в тон доски» было выведено на одной
    зелёной доске и на белую не переносилось. Настроек цвета больше нет."""
    fields = {f for f in vars(Settings()).keys()}
    assert not {"person_saturation", "person_hue_shift"} & fields
# --------------------------------------------------------------------------- #
# Маска следа: из времени, а не из цвета
# --------------------------------------------------------------------------- #
def moving_grabber(positions, writing_from: int | None = None):
    """Кадры окна.

    `positions[i]` — где стоит лектор (None — его нет). Оттенок одежды на
    каждом кадре свой: в записи он и не бывает постоянным, и именно из-за
    этого медиана по пикселю, закрытому человеком большую часть окна, ложится
    на случайный оттенок, ни с чем не совпадающий, — это и есть след.
    """
    calls = {"n": 0}

    def grab(video, t, out_png, max_width=1600):
        i = calls["n"]
        calls["n"] += 1
        out_png.parent.mkdir(parents=True, exist_ok=True)
        pixels = np.zeros((240, 400, 3), dtype=np.uint8)
        pixels[:, :] = BOARD
        pixels[100:110, 20:380] = INK
        if writing_from is not None and i >= writing_from:
            pixels[140:150, 150:340] = INK  # дописали строку и не стёрли
        x = positions[i % len(positions)]
        if x is not None:
            pixels[60:200, x : x + 60] = (60 + 12 * i, 90, 170 - 9 * i)
        Image.fromarray(pixels).save(out_png)
        return out_png

    return grab


def ghost_of(tmp_path: Path, monkeypatch, positions, writing_from=None, count=9):
    monkeypatch.setattr(cleanup, "grab_frame", moving_grabber(positions, writing_from))
    image = board_image(tmp_path / "slide.png", person_x=positions[0] or 160)
    ghost = tmp_path / "ghost.png"
    cleanup.median_patch(
        Path("v.mp4"), 100.0, image, (0, 0, 400, 240), tmp_path / "frames",
        count=count, ghost_out=ghost,
    )
    return np.asarray(Image.open(ghost)) > 127


# лектор прошёл через кадр: каждый пиксель закрыт максимум в двух кадрах из девяти
WALKING = [20, 90, 160, 230, 300, 20, 90, 230, 300]
# простоял на месте большую часть окна: медиана ложится на оттенок одежды
STANDING = [160, 160, 160, 160, 160, 160, 20, 300, 90]


def test_walking_lecturer_leaves_almost_no_ghost(tmp_path: Path, monkeypatch):
    """Прошёл через кадр — медиана взяла настоящую доску, верить ей можно."""
    ghost = ghost_of(tmp_path, monkeypatch, WALKING)
    assert ghost.mean() < 0.02


def test_standing_lecturer_leaves_a_ghost(tmp_path: Path, monkeypatch):
    """Закрывал пиксель большую часть окна — медиане там верить нельзя."""
    ghost = ghost_of(tmp_path, monkeypatch, STANDING)
    assert ghost[130, 190]        # там, где он стоял
    assert not ghost[130, 20]     # свободная доска в маску не попала
    assert not ghost[105, 60]     # и написанное тоже


def test_writing_is_not_mistaken_for_a_ghost(tmp_path: Path, monkeypatch):
    """Главная проверка переносимости: правило не знает ни про мел, ни про
    маркер. Строка, дописанная посреди окна, — не след, её трогать нельзя."""
    ghost = ghost_of(tmp_path, monkeypatch, STANDING, writing_from=4)
    # столбцы 220–300 лектор не закрывал ни в одном кадре окна
    assert not ghost[145, 250]
    assert not ghost[145, 230]
    assert ghost[130, 190]        # а лектор — след


def test_occluded_frames_are_reported_for_dedup(tmp_path: Path, monkeypatch):
    """Кадры с неубранным лектором нужны сверке: она не должна их выбирать."""
    monkeypatch.setattr(cleanup, "grab_frame", fake_grabber([160]))
    image = board_image(tmp_path / "slide.png", person_x=160)
    slide = Slide(index=7, image=str(image), occurrences=[(0.0, 60.0)])
    cfg = Settings(clean_slides=True, use_ocr=False)
    client = FakeClient('{"board": [0, 0, 1000, 1000], "person": [350, 200, 570, 850]}')

    warnings, occluded = cleanup.clean_slides([slide], Path("v.mp4"), client, cfg, tmp_path / "c")
    assert occluded == {7}
    assert warnings and "лектор закрывает доску" in warnings[0]

"""Съёмка доски и экрана: там нет дискретных смен, есть растущий холст."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from frankendoodle.video import content, slides
from frankendoodle.core.config import Settings
from frankendoodle.core.models import MediaInfo
from frankendoodle.video.slides import find_erasures, ink, periodic_runs, rolling_median


def board_small(lines: int, person_at: int | None = None) -> np.ndarray:
    """Карта яркости доски: `lines` строк написанного и, может быть, лектор."""
    board = np.full((64, 64), 245.0, dtype=np.float32)
    for i in range(lines):
        board[6 + i * 5 : 8 + i * 5, 6:58] = 40.0
    if person_at is not None:
        board[20:64, person_at : person_at + 10] = 60.0
    return board


def test_ink_grows_with_writing():
    assert ink(board_small(1)) < ink(board_small(5)) < ink(board_small(9))


def test_erasure_is_found_where_writing_disappears():
    smalls = [board_small(n) for n in (2, 4, 6, 8, 0, 2, 4)]
    assert find_erasures(smalls) == [3]  # последний кадр перед стиранием


def test_no_erasure_while_the_board_only_fills_up():
    assert find_erasures([board_small(n) for n in (1, 3, 5, 7, 9)]) == []


def test_rolling_median_removes_a_moving_person():
    """Лектор ходит вдоль доски — в медиане по времени его быть не должно."""
    frames = [board_small(6, person_at=p) for p in range(0, 50, 5)]
    median = rolling_median(frames, window=9)

    clean = board_small(6)
    middle = median[len(median) // 2]
    # медиана ближе к чистой доске, чем любой исходный кадр
    assert np.abs(middle - clean).mean() < np.abs(frames[len(frames) // 2] - clean).mean()
    assert np.abs(middle - clean).mean() < 6.0


def test_periodic_runs_cover_the_whole_recording():
    cfg = Settings(sample_fps=0.5)
    times = [i * 2.0 for i in range(100)]  # 200 секунд
    smalls = [board_small(min(9, i // 10)) for i in range(100)]

    runs = periodic_runs(times, smalls, cfg, interval=20.0)

    assert runs, "регулярная съёмка не должна давать пусто"
    assert runs[-1].rep_time == pytest.approx(times[-1])
    # кадров заметно меньше, чем сэмплов, но покрывают всю запись
    assert len(runs) < len(times) / 4
    assert runs[0].start == pytest.approx(0.0)


def test_periodic_runs_include_the_frame_before_an_erasure():
    cfg = Settings(sample_fps=0.5, person_removal=False)
    times = [i * 2.0 for i in range(60)]
    smalls = [board_small(9 if i < 30 else 1) for i in range(60)]

    runs = periodic_runs(times, smalls, cfg, interval=30.0)
    moments = [r.rep_time for r in runs]

    assert times[29] in moments, "кадр перед стиранием обязан попасть в выборку"


def test_board_mode_survives_a_recording_without_erasures():
    cfg = Settings(sample_fps=0.5)
    times = [i * 2.0 for i in range(40)]
    smalls = [board_small(3) for _ in range(40)]
    assert periodic_runs(times, smalls, cfg, interval=20.0)


def test_board_capture_keeps_the_raw_anchor_for_one_cleanup_pass(tmp_path: Path, monkeypatch):
    """Извлечение сохраняет опорный кадр; SAM и медиана работают только в clean."""
    small = board_small(4)
    run = slides.Run(0.0, 10.0, 0, small, 5.0, [(0.0, 10.0)])
    events: list[str] = []

    monkeypatch.setattr(
        slides,
        "sample_video",
        lambda *_a, **_k: ([0.0, 2.0], [0, 0], [small, small], [small, small]),
    )
    monkeypatch.setattr(slides, "live_video_mask", lambda *_a, **_k: None)
    monkeypatch.setattr(slides, "periodic_runs", lambda *_a, **_k: [run])
    monkeypatch.setattr(slides, "filter_and_merge", lambda runs, *_a, **_k: runs)
    monkeypatch.setattr(slides, "deduplicate", lambda runs, *_a, **_k: runs)
    monkeypatch.setattr(
        slides,
        "crop_borders",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("после SAM/для доски старая обрезка не вызывается")
        ),
    )

    def save_frame(_video, _time, output, _max_width=1600):
        events.append("anchor")
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (200, 120), (240, 240, 235)).save(output)
        return output

    monkeypatch.setattr(slides, "grab_frame", save_frame)

    cfg = Settings(
        person_removal=True,
        crop_borders=True,
        stabilise_camera=False,
    )
    info = MediaInfo("v.mp4", 10.0, 200, 120, 25.0, False, True)
    result = slides.extract_slides(
        Path("v.mp4"), info, cfg, tmp_path / "slides", mode="board"
    )

    assert len(result) == 1
    assert events == ["anchor"]
    assert result[0].captured_at == 5.0


# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "answer, expected",
    [
        ("SLIDES", "slides"),
        ("BOARD", "board"),
        ("screencast", "screencast"),
        ("TALKING", "talking"),
        ("Это BOARD, доска", "board"),
        ("непонятно", "slides"),
        ("", "slides"),
    ],
)
def test_content_kind_parsing(answer: str, expected: str):
    assert content.parse_kind(answer) == expected


def test_every_kind_maps_to_a_capture_mode():
    assert set(content.MODE_FOR_KIND) == set(content.KINDS)
    # говорящая голова снимается как слайды: там просто нечего снимать
    assert content.MODE_FOR_KIND["talking"] == "slides"


def test_capture_mode_is_part_of_the_slides_cache_key():
    """Доска и слайды дают разные кадры — переиспользовать чужой кэш нельзя."""
    assert Settings(capture_mode="board").slides_key() != Settings(
        capture_mode="slides"
    ).slides_key()


# --------------------------------------------------------------------------- #
# Движущаяся камера
# --------------------------------------------------------------------------- #
def panned(small: np.ndarray, shift: int) -> np.ndarray:
    return np.roll(small, shift, axis=1)


def test_column_profile_ignores_the_lecturer():
    """Профиль по всему кадру меряет перемещение человека, а не камеры."""
    from frankendoodle.video.slides import column_profile, horizontal_shift

    board = np.full((180, 320), 240.0, dtype=np.float32)
    board[10:40, 30:300] = 40.0  # написанное вверху

    left, right = board.copy(), board.copy()
    left[90:180, 40:90] = 60.0  # лектор слева
    right[90:180, 200:250] = 60.0  # он же справа, камера не двигалась

    assert horizontal_shift(column_profile(left), column_profile(right)) == 0


def test_static_flags_mark_the_pan():
    from frankendoodle.video.slides import static_flags

    base = np.linspace(0, 255, 64, dtype=np.float32)
    profiles = [base, base, base, np.roll(base, 12), np.roll(base, 12)]
    flags = static_flags(profiles, tolerance=2)
    assert flags == [True, True, True, False, True]


def test_snap_moves_a_pick_to_a_still_moment():
    from frankendoodle.video.slides import snap_to_static

    flags = [True, False, False, False, True, True]
    assert snap_to_static(2, flags, radius=2) == 0 or snap_to_static(2, flags, radius=2) == 4
    assert snap_to_static(3, flags, radius=2) == 4
    assert snap_to_static(0, flags, radius=2) == 0


def test_snap_gives_up_gracefully():
    from frankendoodle.video.slides import snap_to_static

    assert snap_to_static(1, [False, False, False], radius=1) == 1


def test_grid_size_does_not_depend_on_camera_behaviour():
    """Раньше группировка по участкам неподвижности давала сотни огрызков."""
    from frankendoodle.video.slides import periodic_runs

    cfg = Settings(sample_fps=0.5, person_removal=False)
    times = [i * 2.0 for i in range(300)]  # 10 минут
    smalls = [board_small(min(9, i // 30)) for i in range(300)]
    base = np.linspace(0, 255, 64, dtype=np.float32)
    # камера дёргается каждые несколько сэмплов
    profiles = [np.roll(base, (i // 3) * 5 % 40) for i in range(300)]

    runs = periodic_runs(times, smalls, cfg, interval=60.0, profiles=profiles)
    assert 8 <= len(runs) <= 14, len(runs)


# --------------------------------------------------------------------------- #
# Составной кадр: камера с лектором рядом со слайдами
# --------------------------------------------------------------------------- #
class LayoutClient:
    def __init__(self, answers: list[str]):
        self.answers = list(answers)
        self.calls: list[list] = []

    def chat(self, messages, images=None, max_tokens=None, on_token=None) -> str:
        self.calls.append(list(images or []))
        return self.answers.pop(0)

    def check(self) -> str:
        return "OK"


def test_material_region_parsing_rejects_whole_frame_and_badges():
    region, kind = content.parse_material('{"material": [340, 0, 1000, 1000], "content": "SLIDES"}')
    assert region == (pytest.approx(0.34), 0.0, 1.0, 1.0) and kind == "slides"
    assert content.parse_material('{"material": null}') == (None, None)
    assert content.parse_material('{"material": [0, 0, 1000, 1000]}') == (None, None)  # весь кадр
    assert content.parse_material('{"material": [0, 0, 200, 100]}') == (None, None)  # плашка
    assert content.parse_material("не вижу") == (None, None)
    assert content.parse_material('{"material": [500, 0, 1000, 1000], "content": "cat"}')[1] is None
    assert content.parse_material('{"material": [0, 0, 500, 1000], "content": "CODE"}')[1] == "screencast"


def test_side_pane_is_stretched_to_full_height_and_snapped_to_edges():
    # модель обвела только текст на экране справа — панель тянется на всю высоту
    assert content.normalize_pane((0.215, 0.115, 0.98, 0.745)) == (0.215, 0.0, 1.0, 1.0)
    # окно в середине кадра не трогаем
    assert content.normalize_pane((0.2, 0.2, 0.8, 0.8)) == (0.2, 0.2, 0.8, 0.8)


def test_split_flag_and_kind_come_from_one_json_answer():
    answer = '{"kind": "SLIDES", "layout": "SPLIT"}'
    assert content.parse_kind(answer) == "slides"
    assert content.is_split(answer)
    assert not content.is_split('{"kind": "BOARD", "layout": "SINGLE"}')


def test_layout_detection_asks_for_the_pane_only_on_split_frames(tmp_path, monkeypatch):
    grid = tmp_path / "grid.jpg"
    Image.new("RGB", (64, 64)).save(grid)
    monkeypatch.setattr(content, "sample_grid", lambda *a, **k: grid)

    def grab(video, t, out_png, max_width=1600):
        out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64)).save(out_png)
        return out_png

    monkeypatch.setattr(content, "grab_frame", grab)
    info = MediaInfo("v.mp4", 100.0, 1920, 1080, 25.0, True, True)

    client = LayoutClient(
        [
            '{"kind": "BOARD", "layout": "SPLIT"}',
            '{"material": [400, 0, 1000, 1000], "content": "SLIDES"}',
            "DROP",  # в отрезаемой части материала нет — резать можно
        ]
    )
    layout = content.detect_layout(Path("v.mp4"), info, Settings(), client, tmp_path / "kind")
    # по сетке доминирует камера с доской, но снимать будем панель со слайдами
    assert layout.kind == "slides" and layout.mode == "slides"
    assert layout.region == (0.4, 0.0, 1.0, 1.0)
    assert len(client.calls) == 3

    # второй раз — из кэша, без вызовов модели
    again = content.detect_layout(Path("v.mp4"), info, Settings(), LayoutClient([]), tmp_path / "kind")
    assert again.region == layout.region

    # одиночный кадр — одного вызова достаточно
    client = LayoutClient(['{"kind": "BOARD", "layout": "SINGLE"}'])
    layout = content.detect_layout(Path("v.mp4"), info, Settings(), client, tmp_path / "kind2")
    assert layout.kind == "board" and layout.region is None
    assert len(client.calls) == 1

    # выключенная настройка: панель не спрашивается даже для составного кадра
    client = LayoutClient(['{"kind": "SLIDES", "layout": "SPLIT"}'])
    layout = content.detect_layout(
        Path("v.mp4"), info, Settings(split_layout=False), client, tmp_path / "kind3"
    )
    assert layout.region is None and len(client.calls) == 1


def test_sampled_region_accounts_for_letterboxing():
    from frankendoodle.video.media import sampled_region_box

    # 16:9 вписывается в 320×180 без полей
    assert sampled_region_box((0.5, 0.0, 1.0, 1.0), 1920, 1080) == (160, 0, 320, 180)
    # 4:3 вписывается по высоте: ширина 240, поля по 40 слева и справа
    assert sampled_region_box((0.0, 0.0, 0.5, 1.0), 1024, 768) == (40, 0, 160, 180)


def test_extract_slides_keeps_only_the_material_pane(tmp_path, monkeypatch):
    small = np.zeros((64, 64), dtype=np.float32)
    run = slides.Run(
        start=0.0, end=10.0, rep_hash=0, rep_small=small, rep_time=5.0, occurrences=[(0.0, 10.0)]
    )
    monkeypatch.setattr(slides, "sample_video", lambda *a, **k: ([5.0], [0], [small], [None]))
    monkeypatch.setattr(slides, "live_video_mask", lambda *_a, **_k: None)
    monkeypatch.setattr(slides, "detect_runs", lambda *_a, **_k: [run])
    monkeypatch.setattr(slides, "filter_and_merge", lambda runs, *_a, **_k: runs)
    monkeypatch.setattr(slides, "deduplicate", lambda runs, *_a, **_k: runs)

    def save_frame(_video, _time, output, _max_width=1600):
        output.parent.mkdir(parents=True, exist_ok=True)
        frame = Image.new("RGB", (400, 200), (30, 30, 30))  # слева «камера»
        frame.paste(Image.new("RGB", (200, 200), (250, 250, 250)), (200, 0))  # справа слайд
        frame.save(output)
        return output

    monkeypatch.setattr(slides, "grab_frame", save_frame)
    cfg = Settings(crop_borders=False)
    info = MediaInfo("v.mp4", 10.0, 400, 200, 25.0, False, True)
    result = slides.extract_slides(
        Path("v.mp4"), info, cfg, tmp_path / "slides", mode="slides", region=(0.5, 0.0, 1.0, 1.0)
    )
    assert len(result) == 1
    with Image.open(result[0].image) as img:
        assert img.size == (200, 200)
        assert img.getpixel((10, 10)) == (250, 250, 250)  # камеры слева больше нет
    assert result[0].crop == (200, 0, 400, 200)


def test_pane_is_kept_whole_when_the_dropped_part_has_material(tmp_path, monkeypatch):
    """Замер на настоящей записи: модель уверенно отдавала правую половину и
    content SLIDES, отрезая доску с написанным от руки. Правка промпта её не
    переубедила, поэтому спрашиваем отдельно про то, что выбрасывается."""
    grid = tmp_path / "grid.jpg"
    Image.new("RGB", (64, 64)).save(grid)
    monkeypatch.setattr(content, "sample_grid", lambda *a, **k: grid)

    def grab(video, t, out_png, max_width=1600):
        out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64)).save(out_png)
        return out_png

    monkeypatch.setattr(content, "grab_frame", grab)
    info = MediaInfo("v.mp4", 100.0, 1920, 1080, 25.0, True, True)
    client = LayoutClient(
        [
            '{"kind": "BOARD", "layout": "SPLIT"}',
            '{"material": [480, 0, 1000, 1000], "content": "SLIDES"}',
            "KEEP",  # слева доска с формулами — резать нельзя
        ]
    )

    layout = content.detect_layout(Path("v.mp4"), info, Settings(), client, tmp_path / "kind")
    assert layout.region is None  # кадр берём целиком
    assert len(client.calls) == 3

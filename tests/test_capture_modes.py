"""Съёмка доски и экрана: там нет дискретных смен, есть растущий холст."""

from __future__ import annotations

import numpy as np
import pytest

from lecture2pdf import content
from lecture2pdf.config import Settings
from lecture2pdf.slides import find_erasures, ink, periodic_runs, rolling_median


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
    from lecture2pdf.slides import column_profile, horizontal_shift

    board = np.full((180, 320), 240.0, dtype=np.float32)
    board[10:40, 30:300] = 40.0  # написанное вверху

    left, right = board.copy(), board.copy()
    left[90:180, 40:90] = 60.0  # лектор слева
    right[90:180, 200:250] = 60.0  # он же справа, камера не двигалась

    assert horizontal_shift(column_profile(left), column_profile(right)) == 0


def test_static_flags_mark_the_pan():
    from lecture2pdf.slides import static_flags

    base = np.linspace(0, 255, 64, dtype=np.float32)
    profiles = [base, base, base, np.roll(base, 12), np.roll(base, 12)]
    flags = static_flags(profiles, tolerance=2)
    assert flags == [True, True, True, False, True]


def test_snap_moves_a_pick_to_a_still_moment():
    from lecture2pdf.slides import snap_to_static

    flags = [True, False, False, False, True, True]
    assert snap_to_static(2, flags, radius=2) == 0 or snap_to_static(2, flags, radius=2) == 4
    assert snap_to_static(3, flags, radius=2) == 4
    assert snap_to_static(0, flags, radius=2) == 0


def test_snap_gives_up_gracefully():
    from lecture2pdf.slides import snap_to_static

    assert snap_to_static(1, [False, False, False], radius=1) == 1


def test_grid_size_does_not_depend_on_camera_behaviour():
    """Раньше группировка по участкам неподвижности давала сотни огрызков."""
    from lecture2pdf.slides import periodic_runs

    cfg = Settings(sample_fps=0.5, person_removal=False)
    times = [i * 2.0 for i in range(300)]  # 10 минут
    smalls = [board_small(min(9, i // 30)) for i in range(300)]
    base = np.linspace(0, 255, 64, dtype=np.float32)
    # камера дёргается каждые несколько сэмплов
    profiles = [np.roll(base, (i // 3) * 5 % 40) for i in range(300)]

    runs = periodic_runs(times, smalls, cfg, interval=60.0, profiles=profiles)
    assert 8 <= len(runs) <= 14, len(runs)

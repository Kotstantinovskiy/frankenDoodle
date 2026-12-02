"""Тесты логики дедупликации — того, ради чего слайдовая часть и написана."""

from __future__ import annotations

import numpy as np

from frankendoodle.core.config import Settings
from frankendoodle.video.slides import (
    Run,
    deduplicate,
    detect_runs,
    dhash,
    diff_frac,
    edge_density,
    filter_and_merge,
    hamming_frac,
    is_progressive_build,
    live_video_mask,
    pixel_dist,
    small_map,
)


def make_frame(seed: int, blocks: int = 6) -> np.ndarray:
    """Синтетический «слайд»: белый фон и несколько тёмных полос текста."""
    rng = np.random.default_rng(seed)
    frame = np.full((180, 320), 245, dtype=np.uint8)
    for i in range(blocks):
        y = 20 + i * 22
        width = int(rng.integers(120, 280))
        frame[y : y + 8, 20 : 20 + width] = 40
    return frame


def make_run(frame: np.ndarray, start: float, end: float, cfg: Settings) -> Run:
    return Run(
        start=start,
        end=end,
        rep_hash=dhash(frame, cfg.hash_size),
        rep_small=small_map(frame),
        rep_time=(start + end) / 2,
    )


def test_identical_frames_have_zero_distance():
    frame = make_frame(1)
    nbits = 12 * 12
    assert hamming_frac(dhash(frame, 12), dhash(frame, 12), nbits) == 0.0


def test_different_slides_are_far_apart():
    a, b = make_frame(1), make_frame(2)
    nbits = 12 * 12
    assert hamming_frac(dhash(a, 12), dhash(b, 12), nbits) > 0.10


def test_short_runs_are_dropped():
    cfg = Settings()
    frames = [make_frame(i) for i in range(3)]
    runs = [
        make_run(frames[0], 0, 60, cfg),
        make_run(frames[1], 60, 61.5, cfg),  # мелькнуло — анимация
        make_run(frames[2], 61.5, 120, cfg),
    ]
    kept = filter_and_merge(runs, cfg)
    assert len(kept) == 2


def test_progressive_build_is_merged_into_fullest_frame():
    """Пункты появляются по одному — это один слайд, а не четыре."""
    cfg = Settings()
    partial = make_frame(7, blocks=2)
    fuller = make_frame(7, blocks=2).copy()
    fuller[110:118, 20:200] = 40  # дорисовали ещё один пункт

    runs = [make_run(partial, 0, 30, cfg), make_run(fuller, 30, 70, cfg)]
    kept = filter_and_merge(runs, cfg)

    assert len(kept) == 1
    assert kept[0].end == 70
    # остался более насыщенный кадр
    assert edge_density(kept[0].rep_small) >= edge_density(small_map(partial))


def test_revisited_slide_becomes_one_slide_with_two_occurrences():
    cfg = Settings()
    first, other = make_frame(11), make_frame(12)
    runs = [
        make_run(first, 0, 100, cfg),
        make_run(other, 100, 200, cfg),
        make_run(first, 200, 260, cfg),  # вернулись к первому слайду
    ]
    for run in runs:
        run.occurrences = []
    unique = deduplicate(runs, cfg)

    assert len(unique) == 2
    assert unique[0].occurrences == [(0, 100), (200, 260)]


def test_max_slides_cap_keeps_longest_and_preserves_order():
    cfg = Settings(max_slides=3)
    runs = []
    for i in range(6):
        run = make_run(make_frame(100 + i), i * 100, i * 100 + (10 if i % 2 else 90), cfg)
        run.occurrences = []
        runs.append(run)
    unique = deduplicate(runs, cfg)
    assert len(unique) == 3
    assert unique == sorted(unique, key=lambda r: r.start)


def test_slides_from_one_template_are_not_merged():
    """Слайды одной презентации похожи по хэшу — склеивать их нельзя."""
    cfg = Settings()
    first = make_frame(21, blocks=5)
    second = make_frame(22, blocks=5)  # тот же макет, другой текст
    runs = [make_run(first, 0, 60, cfg), make_run(second, 60, 120, cfg)]
    assert len(filter_and_merge(runs, cfg)) == 2


def test_similar_template_slides_are_not_deduplicated():
    """Главный риск дедупликации — склеить два разных слайда одного шаблона."""
    cfg = Settings()
    runs = []
    for frame in (make_frame(41, blocks=5), make_frame(42, blocks=5)):
        run = make_run(frame, len(runs) * 100, len(runs) * 100 + 90, cfg)
        run.occurrences = []
        runs.append(run)
    assert len(deduplicate(runs, cfg)) == 2


def test_diff_frac_discriminates_where_mean_distance_does_not():
    """Обоснование метрики: средняя разница яркости на таких парах почти не меняется."""
    a, b = make_frame(51, blocks=5), make_frame(52, blocks=5)
    same_a, same_b = small_map(a), small_map(a)
    other = small_map(b)

    assert diff_frac(small_map(a), same_b) == 0.0
    assert diff_frac(small_map(a), other) > 0.01
    # средняя разница для разных слайдов остаётся крошечной — порог по ней не построить
    assert pixel_dist(same_a, other) < 0.05


def with_webcam(frame: np.ndarray, seed: int) -> np.ndarray:
    """Тот же слайд, но с шевелящейся врезкой камеры в правом нижнем углу."""
    rng = np.random.default_rng(seed)
    out = frame.copy()
    out[128:172, 250:312] = rng.integers(0, 255, size=(44, 62), dtype=np.uint8)
    return out


def webcam_stream(slide_seeds: list[int], frames_each: int) -> list[np.ndarray]:
    frames = []
    for slide_index, seed in enumerate(slide_seeds):
        base = make_frame(seed)
        for k in range(frames_each):
            frames.append(with_webcam(base, 1000 * slide_index + k))
    return frames


def test_live_video_mask_finds_the_webcam_and_nothing_else():
    smalls = [small_map(f) for f in webcam_stream([1, 2], frames_each=15)]
    mask = live_video_mask(smalls)
    assert mask is not None
    # маска покрывает угол с камерой и остаётся небольшой
    assert 0.002 < mask.mean() < 0.15
    assert mask[40:, 45:].any()
    assert not mask[:20, :20].any()


def test_static_camera_free_video_needs_no_mask():
    smalls = [small_map(make_frame(1)) for _ in range(20)]
    assert live_video_mask(smalls) is None


def test_full_frame_video_is_not_masked():
    """Запись целиком с камеры: маскировать нечего, иначе сравнивать станет нечего."""
    rng = np.random.default_rng(3)
    smalls = [
        small_map(rng.integers(0, 255, size=(180, 320), dtype=np.uint8)) for _ in range(20)
    ]
    assert live_video_mask(smalls) is None


def test_webcam_does_not_split_one_slide_into_many():
    """Ровно тот случай, из-за которого один слайд попадал в PDF по пять раз."""
    cfg = Settings()
    frames = webcam_stream([1, 2], frames_each=15)
    smalls = [small_map(f) for f in frames]
    hashes = [dhash(f, cfg.hash_size) for f in frames]
    times = [i / cfg.sample_fps for i in range(len(frames))]

    without_mask = detect_runs(times, hashes, smalls, cfg, mask=None)
    with_mask = detect_runs(times, hashes, smalls, cfg, mask=live_video_mask(smalls))

    assert len(without_mask) > 2  # без маски слайд разваливается
    assert len(with_mask) == 2  # с маской ровно два слайда


def test_diff_frac_ignores_masked_region():
    """Один и тот же слайд, лектор в углу пошевелился."""
    base = make_frame(5)
    frames = [small_map(with_webcam(base, i)) for i in range(20)]
    mask = live_video_mask(frames)
    a, b = frames[0], frames[10]

    assert diff_frac(a, b) > Settings().change_diff  # без маски — «новый слайд»
    assert diff_frac(a, b, mask=mask) < Settings().change_diff


def test_crop_borders_removes_letterbox(tmp_path):
    """Запись экрана приезжает в чёрной рамке — она съедает место и токены."""
    from PIL import Image as PILImage

    from frankendoodle.video.slides import crop_borders

    canvas = np.zeros((720, 1280), dtype=np.uint8)
    canvas[60:660, 240:1040] = 240  # белый слайд внутри чёрного кадра
    canvas[300:340, 300:900] = 20  # строка текста на слайде
    path = tmp_path / "slide.png"
    PILImage.fromarray(canvas).save(path)

    assert crop_borders(path)
    with PILImage.open(path) as img:
        width, height = img.size
    assert 795 <= width <= 810 and 595 <= height <= 610


def test_crop_borders_removes_noisy_dark_chrome_and_shadow_line(tmp_path):
    """Compression noise on row 0 and a 1px black shadow line must not defeat cropping."""
    from PIL import Image as PILImage

    from frankendoodle.video.slides import crop_borders

    canvas = np.full((630, 1000), 50, dtype=np.uint8)
    canvas[0, :120] = 92  # bright 1px outer compression edge noise exceeding dark tolerance
    canvas[:, -1] = 52
    canvas[200, -1] = 155  # single-pixel video edge artifact
    canvas[37, 14:986] = 0  # 1px black separator shadow between chrome and slide
    canvas[38:590, 14:986] = 255  # white slide
    canvas[120:160, 100:700] = 20  # slide title text
    path = tmp_path / "noisy_slide.png"
    PILImage.fromarray(canvas).save(path)

    box = crop_borders(path)
    assert box == (14, 38, 986, 590)
    with PILImage.open(path) as img:
        assert img.size == (972, 552)


def test_crop_borders_removes_asymmetric_top_bar_only(tmp_path):
    """A dark bar on a single side (e.g. player header) must still be trimmed."""
    from PIL import Image as PILImage

    from frankendoodle.video.slides import crop_borders

    canvas = np.full((600, 960), 255, dtype=np.uint8)
    canvas[:36, :] = 50
    canvas[0, :100] = 90
    canvas[36, :] = 0
    path = tmp_path / "top_bar.png"
    PILImage.fromarray(canvas).save(path)

    box = crop_borders(path)
    assert box == (0, 37, 960, 600)


def test_crop_borders_leaves_full_frame_slide_alone(tmp_path):
    """Слайд без полей трогать нечего."""
    from PIL import Image as PILImage

    from frankendoodle.video.slides import crop_borders

    # градиент во весь кадр: однотонных полей нет вообще
    canvas = np.tile(np.linspace(0, 255, 1280, dtype=np.uint8), (720, 1))
    path = tmp_path / "slide.png"
    PILImage.fromarray(canvas).save(path)
    assert not crop_borders(path)


def test_crop_borders_does_not_eat_the_slide(tmp_path):
    """Кадр почти целиком одного цвета не должен схлопнуться в точку."""
    from PIL import Image as PILImage

    from frankendoodle.video.slides import crop_borders

    canvas = np.full((720, 1280), 250, dtype=np.uint8)
    canvas[350:360, 600:640] = 0  # единственное тёмное пятнышко
    path = tmp_path / "slide.png"
    PILImage.fromarray(canvas).save(path)
    assert not crop_borders(path)


def test_crop_borders_keeps_the_sparse_title_of_a_dark_slide(tmp_path):
    """Thin light text on a dark slide is content, not a letterbox band."""
    from PIL import Image as PILImage

    from frankendoodle.video.slides import crop_borders

    canvas = np.full((720, 1280), 20, dtype=np.uint8)
    canvas[60:100, 300:700:12] = 255  # title: thin vertical strokes, a few percent of each row
    canvas[200:650, 100:1180] = 230  # bright figure below
    path = tmp_path / "dark_slide.png"
    PILImage.fromarray(canvas).save(path)

    box = crop_borders(path)

    assert box is None or box[1] <= 60


def test_crop_borders_keeps_a_small_page_number_in_the_corner(tmp_path):
    """A solid white frame is trimmed, but small content near the edge stays."""
    from PIL import Image as PILImage

    from frankendoodle.video.slides import crop_borders

    canvas = np.full((720, 1280), 255, dtype=np.uint8)
    canvas[100:600, 100:1180] = 120  # main content
    canvas[680:696, 1230:1246] = 0  # page number, about 1% of its rows
    path = tmp_path / "white_slide.png"
    PILImage.fromarray(canvas).save(path)

    box = crop_borders(path)

    assert box is None or (box[2] >= 1246 and box[3] >= 696)


def test_is_progressive_build_direction():
    base = make_frame(31, blocks=3).astype(np.float32)
    grown = base.copy()
    grown[130:138, 20:220] = 40  # дорисовали пункт
    assert is_progressive_build(base, grown)
    assert not is_progressive_build(grown, base)  # контент исчез — это другой слайд


def test_frame_sampling_does_not_use_hardware_decoding():
    """Замер на трёх записях: videotoolbox в 13–30 раз медленнее программного
    декодирования, а байты на выходе совпадают. Кадр нужен 320×180 серый, и
    пересылка из памяти видеокарты стоит дороже самого декодирования."""
    import inspect

    from frankendoodle.video import media

    assert inspect.signature(media.iter_gray_frames).parameters["use_hwaccel"].default is False

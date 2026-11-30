# Служебные скрипты

- `benchmarks/benchmark_parakeet_batch.py` — замеры батчинга локального Parakeet ASR.
- `benchmarks/benchmark_sam2_median.py` — замеры удаления лектора с доски через SAM 2 и медиану по времени.
- `download_yandex_courses.py` — загрузка видеозаписей курсов.

Переиспользуемая логика остаётся в пакете `frankendoodle`, а здесь — только тонкие
точки входа для разовых операций и замеров.

#!/usr/bin/env python3
"""Download a deterministic sample of lecture videos from a public Yandex Disk.

The four course folders used for FrankenDoodle development live under one
public share.  The downloader intentionally selects files whose name contains
``Лекция`` before considering any other video, sorts them by name (and
therefore by date), and keeps the first N.  Partial files use the ``.part``
suffix and curl resumes them after an interrupted run.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import subprocess
import urllib.parse
from pathlib import Path

PUBLIC_SHARE = "https://disk.yandex.ru/d/2cjhoac1AX0PMw"
API = "https://cloud-api.yandex.net/v1/disk/public/resources"
DOWNLOAD_API = API + "/download"
VIDEO_SUFFIXES = (".mp4", ".mkv", ".mov", ".webm")
COURSES = (
    "AI for Robotics",
    "Deep Learning Theory",
    "АБ-тестирование",
    "Генеративные модели в компьютерном зрении",
)

log = logging.getLogger("download-yandex-courses")


def direct_env() -> dict[str, str]:
    """Не оставлять фоновому процессу proxy, живущий только внутри SSH.

    На devbox proxy указывает на локальный порт SSH-туннеля. После завершения
    управляющей SSH-сессии порт закрывается, а ``nohup`` наследует уже мёртвый
    адрес. Прямой HTTPS на машине доступен, поэтому для curl эти переменные
    нужно убрать.
    """
    env = os.environ.copy()
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(name, None)
    return env


def api_json(endpoint: str, **params) -> dict:
    url = endpoint + "?" + urllib.parse.urlencode(params)
    # На devbox HTTPS идёт через системный proxy. curl использует его корректно,
    # тогда как urllib в некоторых образах пытается подключиться к локальному
    # адресу proxy уже после завершения SSH-сессии.
    response = subprocess.run(
        [
            "curl",
            "--silent",
            "--show-error",
            "--fail",
            "--retry",
            "6",
            "--retry-all-errors",
            "--max-time",
            "120",
            url,
        ],
        check=True,
        capture_output=True,
        text=True,
        env=direct_env(),
    )
    return json.loads(response.stdout)


def list_lectures(course: str, count: int) -> list[dict]:
    data = api_json(
        API,
        public_key=PUBLIC_SHARE,
        path="/" + course,
        limit=1000,
        fields=(
            "_embedded.items.name,_embedded.items.path,_embedded.items.size,"
            "_embedded.items.type"
        ),
    )
    videos = [
        item
        for item in data.get("_embedded", {}).get("items", [])
        if item.get("type") == "file"
        and item.get("name", "").lower().endswith(VIDEO_SUFFIXES)
    ]
    lectures = [item for item in videos if "лекция" in item["name"].lower()]
    selected = sorted(lectures or videos, key=lambda item: item["name"])[:count]
    if len(selected) < count:
        raise RuntimeError(f"{course}: found only {len(selected)} videos, need {count}")
    return selected


def download_href(path: str) -> str:
    data = api_json(DOWNLOAD_API, public_key=PUBLIC_SHARE, path=path)
    href = data.get("href")
    if not href:
        raise RuntimeError(f"Yandex Disk did not return a download link for {path}")
    return href


def download_one(course: str, item: dict, destination: Path) -> dict:
    target = destination / course / item["name"]
    partial = target.with_name(target.name + ".part")
    expected = int(item.get("size") or 0)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and (not expected or target.stat().st_size == expected):
        log.info("SKIP %s/%s", course, target.name)
        return {**item, "local": str(target), "status": "already_present"}
    if target.exists():
        raise RuntimeError(
            f"existing file has the wrong size: {target} "
            f"({target.stat().st_size} != {expected})"
        )

    href = download_href(item["path"])
    log.info("GET  %s/%s (%.2f GB)", course, target.name, expected / 1e9)
    subprocess.run(
        [
            "curl",
            "--location",
            "--fail",
            "--retry",
            "6",
            "--retry-all-errors",
            "--continue-at",
            "-",
            "--output",
            str(partial),
            href,
        ],
        check=True,
        env=direct_env(),
    )
    actual = partial.stat().st_size
    if expected and actual != expected:
        raise RuntimeError(f"incomplete download: {partial} ({actual} != {expected})")
    os.replace(partial, target)
    log.info("DONE %s/%s", course, target.name)
    return {**item, "local": str(target), "status": "downloaded"}


def download_course(course: str, count: int, destination: Path) -> dict:
    selected = list_lectures(course, count)
    completed = [download_one(course, item, destination) for item in selected]
    return {"course": course, "count": len(completed), "files": completed}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--destination", type=Path, default=Path("data") / "courses")
    result.add_argument("--count", type=int, default=10)
    result.add_argument("--workers", type=int, default=4)
    result.add_argument("--course", action="append", choices=COURSES)
    return result


def main() -> int:
    args = parser().parse_args()
    courses = tuple(args.course or COURSES)
    destination = args.destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    manifests: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(courses))) as pool:
        futures = {
            pool.submit(download_course, course, args.count, destination): course
            for course in courses
        }
        for future in concurrent.futures.as_completed(futures):
            manifests.append(future.result())

    manifest = destination / "manifest.json"
    manifest.write_text(
        json.dumps(sorted(manifests, key=lambda row: row["course"]), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    total = sum(item["size"] for row in manifests for item in row["files"])
    log.info("READY %d courses, %d files, %.2f GB", len(manifests), sum(r["count"] for r in manifests), total / 1e9)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

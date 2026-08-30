#!/usr/bin/env python3
"""Benchmark vLLM on the exact sections and slides of one processed video."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from frankendoodle.core.config import Settings
from frankendoodle.ai.llm import make_client
from frankendoodle.core.models import LectureDoc
from frankendoodle.ai.summarize import reduce_document, summarize_sections
from frankendoodle.core.utils import ensure_dir, write_json

MODEL = "google/gemma-4-31B-it"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--concurrency", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = ensure_dir(args.run_dir)
    source = LectureDoc.from_dict(json.loads(args.document.read_text("utf-8")))
    # Re-generate from the same raw transcript and slide assignments.
    for section in source.sections:
        section.title = ""
        section.body_md = ""

    cfg = Settings(
        llm_backend="vllm",
        hf_model=MODEL,
        vllm_base_url=args.url,
        llm_concurrency=max(1, args.concurrency),
        hf_load_4bit=False,
        hf_load_8bit=False,
        thinking=False,
        language="ru",
        doc_language="ru",
        detail="standard",
        temperature=0.1,
        max_tokens=1600,
    )
    client = make_client(cfg)
    server = client.check()
    section_finished: list[dict] = []

    started = time.perf_counter()
    sections = summarize_sections(
        source.sections,
        source.slides,
        client,
        cfg,
        run_dir / "cache",
        on_section=lambda section: section_finished.append(
            {
                "index": section.index,
                "title": section.title,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            }
        ),
    )
    section_seconds = time.perf_counter() - started
    digest_started = time.perf_counter()
    digest = reduce_document(
        sections,
        client,
        cfg,
        source.source_name,
        source.duration,
        run_dir / "cache",
    )
    digest_seconds = time.perf_counter() - digest_started
    finished = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    result = {
        "created_at": finished,
        "source_document": str(args.document.resolve()),
        "source_video": source.source_name,
        "model": MODEL,
        "server": server,
        "backend": "vllm",
        "concurrency": cfg.llm_concurrency,
        "sections": len(sections),
        "slides": len(source.slides),
        "section_seconds": round(section_seconds, 3),
        "digest_seconds": round(digest_seconds, 3),
        "total_seconds": round(section_seconds + digest_seconds, 3),
        "section_finished": section_finished,
        "digest": digest,
        "outputs": [section.to_dict() for section in sections],
    }
    write_json(run_dir / "benchmark.json", result)
    write_json(run_dir / "config.json", cfg.to_dict())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run all local lectures with Parakeet ASR and Gemma 4 on several GPUs.

The run directory is deliberately self-contained: it keeps the clean pipeline
cache, rendered results, per-GPU logs, progress snapshots, and a manifest.  A
separate process owns each GPU so both Parakeet and Gemma stay loaded while that
worker moves through its assigned videos.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from frankendoodle.core.config import Settings
from frankendoodle.video.media import probe
from frankendoodle.pipeline import PipelineResult, run_pipeline
from frankendoodle.core.utils import write_json

GEMMA_MODEL = "google/gemma-4-31B-it"
PARAKEET_MODEL = "nvidia/parakeet-tdt-0.6b-v3"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 2, 3])
    parser.add_argument("--language", default="ru")
    parser.add_argument("--detail", choices=["brief", "standard", "detailed"], default="standard")
    parser.add_argument("--llm-backend", choices=["cuda", "vllm"], default="cuda")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--llm-concurrency", type=int, default=4)
    parser.add_argument("--asr-batch-size", type=int, default=1)
    parser.add_argument(
        "--precision",
        choices=["4bit", "8bit", "bf16"],
        default="8bit",
        help="cuda: точность весов Gemma (bf16 быстрее всего, если VRAM хватает)",
    )
    return parser.parse_args()


def configure_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )


def result_payload(result: PipelineResult, video: Path, started_at: str) -> dict:
    return {
        "status": "completed",
        "source": str(video),
        "started_at": started_at,
        "finished_at": now_iso(),
        "work_dir": str(result.work_dir),
        "pdf": str(result.pdf_path) if result.pdf_path else None,
        "markdown": str(result.md_path) if result.md_path else None,
        "transcript": str(result.transcript_path) if result.transcript_path else None,
        "tex": str(result.tex_path) if result.tex_path else None,
        "engine": result.engine,
        "sections": len(result.doc.sections),
        "slides": len(result.doc.slides),
        "transcript_segments": len(result.transcript.segments),
        "warnings": result.warnings,
    }


def worker(
    gpu: int,
    videos: list[str],
    run_dir_text: str,
    language: str,
    detail: str,
    llm_backend: str,
    vllm_url: str,
    llm_concurrency: int,
    asr_batch_size: int,
    precision: str = "8bit",
) -> None:
    run_dir = Path(run_dir_text)
    configure_logging(run_dir / "logs" / f"gpu_{gpu}.log")
    log = logging.getLogger(f"batch.gpu{gpu}")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    cfg = Settings(
        llm_backend=llm_backend,
        hf_model=GEMMA_MODEL,
        hf_device=f"cuda:{gpu}",
        vllm_base_url=vllm_url,
        llm_concurrency=max(1, llm_concurrency),
        parakeet_model=PARAKEET_MODEL,
        asr_device=f"cuda:{gpu}",
        asr_batch_size=max(1, asr_batch_size),
        language=language,
        doc_language=language,
        detail=detail,
        clean_slides=True,
        clean_crop=True,
        clean_person=True,
        work_root=run_dir / "work_cache",
    )
    cfg.set_hf_precision(precision if llm_backend == "cuda" else "bf16")
    write_json(run_dir / "configs" / f"gpu_{gpu}.json", cfg.to_dict())

    worker_status = run_dir / "status" / f"gpu_{gpu}.json"
    completed = 0
    failed = 0
    for position, video_text in enumerate(videos, start=1):
        video = Path(video_text)
        started_at = now_iso()
        state = {
            "status": "running",
            "gpu": gpu,
            "pid": os.getpid(),
            "position": position,
            "total": len(videos),
            "video": video.name,
            "stage": "starting",
            "fraction": 0.0,
            "message": "",
            "completed": completed,
            "failed": failed,
            "updated_at": started_at,
        }
        write_json(worker_status, state)

        def progress(stage: str, fraction: float, message: str) -> None:
            state.update(
                stage=stage,
                fraction=round(float(fraction), 4),
                message=message,
                updated_at=now_iso(),
            )
            write_json(worker_status, state)

        result_dir = run_dir / "results" / video.stem
        result_dir.mkdir(parents=True, exist_ok=True)
        log.info("START %d/%d: %s", position, len(videos), video.name)
        try:
            result = run_pipeline(video, cfg, progress_fn=progress)
            rendered = result.work_dir / "out"
            if rendered.exists():
                shutil.copytree(rendered, result_dir / "out", dirs_exist_ok=True)
            payload = result_payload(result, video, started_at)
            payload["gpu"] = gpu
            payload["copied_output"] = str(result_dir / "out")
            write_json(result_dir / "result.json", payload)
            completed += 1
            log.info("DONE %d/%d: %s", position, len(videos), video.name)
        except Exception as exc:  # keep the other lectures running
            failed += 1
            payload = {
                "status": "failed",
                "source": str(video),
                "gpu": gpu,
                "started_at": started_at,
                "finished_at": now_iso(),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            write_json(result_dir / "result.json", payload)
            log.exception("FAILED %d/%d: %s", position, len(videos), video.name)
        state.update(completed=completed, failed=failed)

    write_json(
        worker_status,
        {
            "status": "completed" if not failed else "completed_with_errors",
            "gpu": gpu,
            "pid": os.getpid(),
            "total": len(videos),
            "completed": completed,
            "failed": failed,
            "updated_at": now_iso(),
        },
    )


def balanced_assignments(videos: list[Path], gpus: list[int]) -> tuple[dict[int, list[Path]], dict[str, float]]:
    durations = {str(video): probe(video).duration for video in videos}
    assignments = {gpu: [] for gpu in gpus}
    totals = {gpu: 0.0 for gpu in gpus}
    for video in sorted(videos, key=lambda item: durations[str(item)], reverse=True):
        gpu = min(gpus, key=lambda item: totals[item])
        assignments[gpu].append(video)
        totals[gpu] += durations[str(video)]
    for gpu in gpus:
        assignments[gpu].sort()
    return assignments, durations


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    videos = sorted(input_dir.glob("*.mp4"))
    if not videos:
        raise SystemExit(f"No .mp4 videos found in {input_dir}")
    if len(set(args.gpus)) != len(args.gpus):
        raise SystemExit("GPU list contains duplicates")

    run_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(run_dir / "batch.log")
    log = logging.getLogger("batch")
    assignments, durations = balanced_assignments(videos, args.gpus)
    started_at = now_iso()
    manifest = {
        "status": "running",
        "started_at": started_at,
        "input_dir": str(input_dir),
        "run_dir": str(run_dir),
        "models": {"llm": GEMMA_MODEL, "asr": PARAKEET_MODEL},
        "language": args.language,
        "detail": args.detail,
        "llm_backend": args.llm_backend,
        "vllm_url": args.vllm_url if args.llm_backend == "vllm" else None,
        "llm_concurrency": args.llm_concurrency,
        "asr_batch_size": args.asr_batch_size,
        "precision": args.precision,
        "gpus": args.gpus,
        "videos": [
            {"path": str(video), "duration_seconds": durations[str(video)]}
            for video in videos
        ],
        "assignments": {
            str(gpu): [str(video) for video in assigned]
            for gpu, assigned in assignments.items()
        },
    }
    write_json(run_dir / "manifest.json", manifest)
    log.info("Starting %d videos on GPUs %s", len(videos), args.gpus)

    context = mp.get_context("spawn")
    processes = []
    for gpu in args.gpus:
        process = context.Process(
            target=worker,
            args=(
                gpu,
                [str(v) for v in assignments[gpu]],
                str(run_dir),
                args.language,
                args.detail,
                args.llm_backend,
                args.vllm_url,
                args.llm_concurrency,
                args.asr_batch_size,
                args.precision,
            ),
            name=f"frankenDoodle-gpu-{gpu}",
        )
        process.start()
        processes.append(process)

    for process in processes:
        process.join()

    completed = 0
    failed = 0
    for result_file in (run_dir / "results").glob("*/result.json"):
        payload = json.loads(result_file.read_text("utf-8"))
        completed += payload.get("status") == "completed"
        failed += payload.get("status") == "failed"
    exit_codes = {process.name: process.exitcode for process in processes}
    ok = completed == len(videos) and not failed and all(code == 0 for code in exit_codes.values())
    manifest.update(
        status="completed" if ok else "completed_with_errors",
        finished_at=now_iso(),
        completed=completed,
        failed=failed,
        worker_exit_codes=exit_codes,
        elapsed_seconds=round(time.time() - datetime.fromisoformat(started_at).timestamp(), 1),
    )
    write_json(run_dir / "manifest.json", manifest)
    log.info("Finished: completed=%d failed=%d exit_codes=%s", completed, failed, exit_codes)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

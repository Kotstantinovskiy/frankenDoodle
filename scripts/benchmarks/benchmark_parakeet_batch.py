#!/usr/bin/env python3
"""Compare sequential and batched Parakeet on one cached lecture audio."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from frankendoodle.core.config import Settings
from frankendoodle.ai.transcribe import _transcribe_parakeet_torch, slice_wav, transcribe
from frankendoodle.core.utils import ensure_dir, write_json

MODEL = "nvidia/parakeet-tdt-0.6b-v3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = ensure_dir(args.run_dir)
    base = Settings(
        parakeet_model=MODEL,
        asr_device=args.device,
        language="ru",
    )

    # Exclude one-time model loading/JIT from both measurements.
    warmup = slice_wav(args.audio, 0, min(15, args.duration), run_dir / "warmup.wav")
    _transcribe_parakeet_torch(warmup, base)

    runs: dict[str, dict] = {}
    transcripts = {}
    for batch_size in [1, max(2, args.batch_size)]:
        cfg = Settings.from_dict(base.to_dict())
        cfg.asr_batch_size = batch_size
        started = time.perf_counter()
        transcript = transcribe(
            args.audio,
            args.duration,
            cfg,
            run_dir / f"batch_{batch_size}" / "cache",
        )
        elapsed = time.perf_counter() - started
        payload = transcript.to_dict()
        write_json(run_dir / f"batch_{batch_size}" / "transcript.json", payload)
        transcripts[batch_size] = payload
        runs[str(batch_size)] = {
            "seconds": round(elapsed, 3),
            "segments": len(transcript.segments),
        }

    sequential = transcripts[1]
    batched = transcripts[max(2, args.batch_size)]
    exact = sequential == batched
    sequential_text = " ".join(item["text"] for item in sequential["segments"])
    batched_text = " ".join(item["text"] for item in batched["segments"])
    result = {
        "audio": str(args.audio.resolve()),
        "model": MODEL,
        "device": args.device,
        "runs": runs,
        "speedup": round(runs["1"]["seconds"] / runs[str(max(2, args.batch_size))]["seconds"], 3),
        "exact_transcript_match": exact,
        "exact_text_match": sequential_text == batched_text,
    }
    write_json(run_dir / "benchmark.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

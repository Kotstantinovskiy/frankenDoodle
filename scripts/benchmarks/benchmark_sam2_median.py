#!/usr/bin/env python3
"""Compare an ordinary temporal median with a SAM-2-masked median.

The benchmark takes one window centred at minute 20 from every downloaded
course video.  A COCO person detector is used only to provide the box that the
application normally receives from its multimodal LLM.  SAM 2 then tracks that
person through the window.  Results and three-panel contact sheets are written
under ``experiments/sam2-median``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from frankendoodle.video.media import grab_frame, probe
from frankendoodle.video.sam2_mask import lecturer_masks, masked_median

VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".webm"}


def slug(text: str) -> str:
    value = re.sub(r"[^0-9A-Za-zА-Яа-яЁё._-]+", "_", text).strip("_")
    return value[:100] or "video"


def detector(device: str):
    import torch
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_resnet50_fpn_v2,
    )

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights).eval().to(device)
    return model, weights.transforms(), torch


def person_prediction(model, transform, torch, frame: np.ndarray, device: str) -> dict:
    image = Image.fromarray(frame)
    with torch.inference_mode():
        output = model([transform(image).to(device)])[0]
    labels = output["labels"].detach().cpu().numpy()
    scores = output["scores"].detach().float().cpu().numpy()
    boxes = output["boxes"].detach().float().cpu().numpy()
    choices = np.flatnonzero(labels == 1)  # COCO class 1 = person
    if not len(choices):
        return {"score": 0.0, "box": None, "area": 0.0}
    index = int(choices[np.argmax(scores[choices])])
    box = boxes[index].round().astype(int)
    height, width = frame.shape[:2]
    area = max(0, box[2] - box[0]) * max(0, box[3] - box[1]) / (height * width)
    return {
        "score": float(scores[index]),
        "box": [int(v) for v in box],
        "area": float(area),
    }


def temporal_support(
    stack: np.ndarray,
    masks: np.ndarray,
    candidate: np.ndarray,
    area: np.ndarray,
    tolerance: int = 24,
) -> float:
    """How many unmasked source frames agree with a proposed background."""
    close = np.abs(stack.astype(np.int16) - candidate.astype(np.int16)).max(axis=3) <= tolerance
    available = (~masks).sum(axis=0)
    support = np.divide(
        (close & ~masks).sum(axis=0),
        available,
        out=np.zeros(available.shape, dtype=np.float32),
        where=available > 0,
    )
    usable = area & (available > 0)
    return float(support[usable].mean()) if usable.any() else 0.0


def contact_sheet(
    anchor: np.ndarray,
    ordinary: np.ndarray,
    masked: np.ndarray,
    box: list[int],
    mask: np.ndarray,
    out: Path,
) -> None:
    panels = [Image.fromarray(item).convert("RGB") for item in (anchor, ordinary, masked)]
    draw = ImageDraw.Draw(panels[0], "RGBA")
    draw.rectangle(box, outline=(255, 40, 40, 255), width=4)
    overlay = Image.new("RGBA", panels[0].size, (0, 0, 0, 0))
    overlay.putalpha(Image.fromarray(mask.astype(np.uint8) * 90))
    red = Image.new("RGBA", panels[0].size, (255, 20, 20, 0))
    red.putalpha(overlay.getchannel("A"))
    panels[0] = Image.alpha_composite(panels[0].convert("RGBA"), red).convert("RGB")

    labels = ("anchor + SAM mask", "ordinary median", "SAM-masked median")
    width, height = panels[0].size
    sheet = Image.new("RGB", (width * 3, height + 34), "white")
    sheet_draw = ImageDraw.Draw(sheet)
    for index, (panel, label) in enumerate(zip(panels, labels)):
        sheet.paste(panel, (index * width, 34))
        sheet_draw.text((index * width + 8, 9), label, fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)


def evaluate_video(
    video: Path,
    root: Path,
    out_dir: Path,
    model,
    transform,
    torch,
    device: str,
    at: float,
    window: float,
    samples: int,
    max_width: int,
) -> dict:
    info = probe(video)
    moment = min(at, max(0.0, info.duration - window / 2 - 1.0))
    moment = max(window / 2, moment) if info.duration >= window else info.duration / 2
    work = out_dir / ".frames" / slug(video.stem)
    work.mkdir(parents=True, exist_ok=True)

    frames: list[np.ndarray] = []
    offsets = np.linspace(-window / 2, window / 2, samples)
    for index, offset in enumerate(offsets):
        path = work / f"{index:02d}.png"
        grab_frame(video, max(0.0, moment + float(offset)), path, max_width)
        with Image.open(path) as image:
            frames.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
        path.unlink(missing_ok=True)

    anchor_index = min(range(len(offsets)), key=lambda index: abs(float(offsets[index])))
    anchor = frames[anchor_index]
    seed = person_prediction(model, transform, torch, anchor, device)
    row = {
        "course": str(video.relative_to(root).parent),
        "video": video.name,
        "moment": moment,
        "duration": info.duration,
        "seed_person_score": seed["score"],
        "seed_person_area": seed["area"],
        "status": "no_person",
    }
    if seed["box"] is None or seed["score"] < 0.55:
        return row

    masks = lecturer_masks(
        frames,
        anchor_index,
        tuple(seed["box"]),
        device=device,
        dilation=9,
    )
    mask_stack = np.stack(masks)
    union = mask_stack.any(axis=0)
    ordinary = masked_median(frames)
    cleaned = masked_median(frames, masks)
    stack = np.stack(frames)
    difference = np.abs(ordinary.astype(np.int16) - cleaned.astype(np.int16)).max(axis=2)

    ordinary_person = person_prediction(model, transform, torch, ordinary, device)
    cleaned_person = person_prediction(model, transform, torch, cleaned, device)
    row.update(
        {
            "status": "compared",
            "mean_mask_share": float(mask_stack.mean(axis=(1, 2)).mean()),
            "union_mask_share": float(union.mean()),
            "changed_share": float((difference > 12).mean()),
            "changed_inside_union": float((difference[union] > 12).mean()) if union.any() else 0.0,
            "ordinary_unmasked_support": temporal_support(stack, mask_stack, ordinary, union),
            "sam_unmasked_support": temporal_support(stack, mask_stack, cleaned, union),
            "ordinary_person_score": ordinary_person["score"],
            "sam_person_score": cleaned_person["score"],
            "ordinary_person_area": ordinary_person["area"],
            "sam_person_area": cleaned_person["area"],
        }
    )
    contact_sheet(
        anchor,
        ordinary,
        cleaned,
        seed["box"],
        masks[anchor_index],
        out_dir / "contact_sheets" / f"{slug(row['course'])}__{slug(video.stem)}.jpg",
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/courses"))
    parser.add_argument("--out", type=Path, default=Path("experiments/sam2-median"))
    parser.add_argument("--at", type=float, default=20 * 60)
    parser.add_argument("--window", type=float, default=150.0)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--max-width", type=int, default=960)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    root = args.root.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(path for path in root.rglob("*") if path.suffix.lower() in VIDEO_SUFFIXES)
    if args.limit:
        videos = videos[: args.limit]
    model, transform, torch = detector(args.device)

    rows: list[dict] = []
    for index, video in enumerate(videos, 1):
        print(f"[{index}/{len(videos)}] {video.relative_to(root)}", flush=True)
        try:
            row = evaluate_video(
                video,
                root,
                out_dir,
                model,
                transform,
                torch,
                args.device,
                args.at,
                args.window,
                args.samples,
                args.max_width,
            )
        except Exception as exc:  # noqa: BLE001 - keep the corpus run going
            row = {
                "course": str(video.relative_to(root).parent),
                "video": video.name,
                "status": "error",
                "error": str(exc),
            }
        rows.append(row)
        (out_dir / "results.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    fields = sorted({key for row in rows for key in row})
    with (out_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    compared = [row for row in rows if row["status"] == "compared"]
    summary = {
        "videos": len(rows),
        "compared": len(compared),
        "no_person": sum(row["status"] == "no_person" for row in rows),
        "errors": sum(row["status"] == "error" for row in rows),
    }
    for key in (
        "ordinary_unmasked_support",
        "sam_unmasked_support",
        "ordinary_person_score",
        "sam_person_score",
        "changed_share",
    ):
        summary[key] = float(np.mean([row[key] for row in compared])) if compared else 0.0
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

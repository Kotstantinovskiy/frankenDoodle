"""Pipeline settings for local Parakeet ASR, slide extraction, and document rendering."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PARAKEET = "mlx-community/parakeet-tdt-0.6b-v3"
DEFAULT_PARAKEET_HF = "nvidia/parakeet-tdt-0.6b-v3"
DEFAULT_SAM2 = "facebook/sam2.1-hiera-tiny"
DEFAULT_LLM_LABEL = "agent-skill"


@dataclass
class Settings:
    # ---------- ASR ----------
    parakeet_model: str = DEFAULT_PARAKEET
    asr_device: str = "auto"  # auto | cpu | cuda:0 | cuda:1
    language: str | None = "ru"  # None enables auto-detection
    asr_batch_size: int = 1

    # ---------- Slides ----------
    sample_fps: float = 0.5
    hash_size: int = 16
    change_diff: float = 0.006
    change_hash: float = 0.14
    dup_diff: float = 0.005
    dup_hash: float = 0.05
    build_hash: float = 0.20
    mask_live_video: bool = True
    live_ratio: float = 0.30
    dedup_drift: float = 0.0
    capture_mode: str = "slides"  # slides | board | screencast
    board_interval: float = 20.0
    screencast_interval: float = 30.0
    person_removal: bool = True
    stabilise_camera: bool = True
    board_target_frames: int = 70
    camera_tolerance: int = 6
    median_window: float = 40.0
    min_slide_seconds: float = 6.0
    max_slides: int = 250
    slide_max_width: int = 1600
    vision_max_width: int = 1100
    crop_borders: bool = True

    # ---------- Board / Frame Cleanup (SAM 2) ----------
    clean_slides: bool = False
    clean_crop: bool = True
    clean_person: bool = True
    clean_min_area: float = 0.25
    clean_window: float = 150.0
    clean_samples: int = 15
    sam_model: str = DEFAULT_SAM2
    sam_device: str = "auto"  # auto | cpu | cuda:0 | cuda:1
    sam_mask_dilation: int = 9

    # ---------- Sections ----------
    target_section_chars: int = 12000
    min_section_chars: int = max(300, 12000 // 8)
    max_slides_per_section: int = 6

    # ---------- Document ----------
    llm_label: str = DEFAULT_LLM_LABEL
    doc_language: str = "ru"
    detail: str = "standard"  # brief | standard | detailed
    pdf_engine: str = "auto"  # auto | latex | reportlab
    include_slides_in_pdf: bool = True
    include_timecodes: bool = True

    # ---------- Infrastructure ----------
    work_root: Path = field(default=Path.home() / ".cache" / "frankenDoodle")

    def to_dict(self) -> dict:
        serialized = dataclasses.asdict(self)
        serialized["work_root"] = str(self.work_root)
        return serialized

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        copy = dict(data)
        if "work_root" in copy:
            copy["work_root"] = Path(copy["work_root"])
        known = {item.name for item in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in copy.items() if key in known})

    @property
    def llm_model_id(self) -> str:
        return self.llm_label

    @property
    def asr_model_id(self) -> str:
        return self.parakeet_model

    def apply_section_chars(self, target: int) -> None:
        """Update target section character count and its proportional minimum."""
        self.target_section_chars = int(target)
        self.min_section_chars = max(300, int(target) // 8)

    def asr_key(self) -> str:
        return _key(["parakeet", self.parakeet_model])

    def slides_key(self) -> str:
        return _key(
            [
                "single-clean-v2",
                self.sample_fps,
                self.hash_size,
                self.change_diff,
                self.change_hash,
                self.dup_diff,
                self.dup_hash,
                self.build_hash,
                self.mask_live_video,
                self.live_ratio,
                self.capture_mode,
                self.board_interval,
                self.screencast_interval,
                self.person_removal,
                self.stabilise_camera,
                self.board_target_frames,
                self.camera_tolerance,
                self.median_window,
                self.min_slide_seconds,
                self.max_slides,
                self.slide_max_width,
                self.crop_borders,
            ]
        )

    def clean_key(self) -> str:
        """Cache key for SAM 2 board cropping and lecturer removal."""
        return _key(
            [
                "person-mask-patch-v2",
                self.clean_slides,
                self.clean_crop,
                self.clean_person,
                self.clean_min_area,
                self.clean_window,
                self.clean_samples,
                self.sam_model,
                self.sam_device,
                self.sam_mask_dilation,
            ]
        )


def _key(parts: list) -> str:
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False, default=str).encode()).hexdigest()[:12]

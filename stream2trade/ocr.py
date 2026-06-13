"""OCR on video frames with keyword filtering for trading UI text."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
from PIL import Image

from stream2trade.config import AppConfig
from stream2trade.schemas import TimelineEvent

logger = logging.getLogger(__name__)


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


# Match strike + option type patterns like "48000 CE" or "NIFTY 24500 PE"
STRIKE_PATTERN = re.compile(
    r"\b(\d{4,6})\s*(CE|PE)\b|\b(NIFTY|BANKNIFTY|BANK\s*NIFTY)\b.*\b(\d{4,6})\b",
    re.IGNORECASE,
)


def _build_keyword_pattern(keywords: list[str]) -> re.Pattern[str]:
    escaped = [re.escape(kw) for kw in keywords if kw.strip()]
    if not escaped:
        escaped = [r"NIFTY", r"CE", r"PE"]
    return re.compile("|".join(escaped), re.IGNORECASE)


def _frame_index(path: Path) -> int:
    stem = path.stem  # frame_000001
    return int(stem.split("_")[-1])


def _frame_timestamp(
    frame_index: int,
    interval_sec: int,
    segment_start_offset_sec: int,
) -> float:
    return segment_start_offset_sec + (frame_index - 1) * interval_sec


def _bbox_in_top_region(bbox: list, image_height: int, ratio: float) -> bool:
    # EasyOCR bbox: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    ys = [point[1] for point in bbox]
    center_y = sum(ys) / len(ys)
    return center_y <= image_height * ratio


def _matches_trading_text(text: str, keyword_pattern: re.Pattern[str]) -> bool:
    normalized = text.upper()
    if keyword_pattern.search(normalized):
        return True
    return bool(STRIKE_PATTERN.search(normalized))


def run_ocr(
    frames_dir: Path,
    config: AppConfig,
    run_dir: Path,
    segment_start_offset_sec: int = 0,
) -> list[TimelineEvent]:
    """
    Run EasyOCR on extracted frames and keep detections matching trading keywords.

    Only frames with at least one matching detection produce timeline events.
    """
    if config.ocr.engine != "easyocr":
        raise NotImplementedError(
            f"OCR engine '{config.ocr.engine}' is not implemented. Use 'easyocr'."
        )

    try:
        import easyocr
    except ImportError as exc:
        raise ImportError(
            "easyocr is not installed. Run: python -m pip install -r requirements.txt"
        ) from exc

    frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_paths:
        logger.warning("No frames found in %s", frames_dir)
        return []

    keyword_pattern = _build_keyword_pattern(config.ocr.keywords)
    use_gpu = config.whisper.device == "cuda" or (
        config.whisper.device == "auto" and _cuda_available()
    )
    logger.info("Initializing EasyOCR (languages=%s, gpu=%s)", config.ocr.languages, use_gpu)
    reader = easyocr.Reader(config.ocr.languages, gpu=use_gpu)

    events: list[TimelineEvent] = []
    raw_results: list[dict] = []

    for frame_path in frame_paths:
        frame_idx = _frame_index(frame_path)
        start_sec = _frame_timestamp(
            frame_idx,
            config.media.frame_interval_sec,
            segment_start_offset_sec,
        )
        end_sec = start_sec + config.media.frame_interval_sec

        image = np.array(Image.open(frame_path).convert("RGB"))
        image_height = image.shape[0]
        detections = reader.readtext(image, detail=1)

        matched_texts: list[str] = []
        confidences: list[float] = []

        for bbox, text, confidence in detections:
            if config.ocr.filter_top_region and not _bbox_in_top_region(
                bbox, image_height, config.ocr.top_region_ratio
            ):
                continue
            if _matches_trading_text(text, keyword_pattern):
                matched_texts.append(text.strip())
                confidences.append(float(confidence))

        raw_results.append(
            {
                "frame": frame_path.name,
                "start_sec": start_sec,
                "matches": matched_texts,
            }
        )

        if matched_texts:
            avg_conf = sum(confidences) / len(confidences)
            events.append(
                TimelineEvent(
                    source="ocr",
                    start_sec=start_sec,
                    end_sec=end_sec,
                    text=" | ".join(matched_texts),
                    confidence=round(avg_conf, 3),
                )
            )

    ocr_path = run_dir / "ocr_results.json"
    ocr_path.write_text(
        json.dumps(raw_results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("OCR complete: %d frames with matches out of %d", len(events), len(frame_paths))
    return events

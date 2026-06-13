"""
Stream2Trade pipeline orchestrator.

Downloads a YouTube segment, runs local ASR + OCR, fuses timelines,
and extracts structured option trades via Gemini into trades_log.json.

Usage:
    python main.py
    python main.py --url "https://www.youtube.com/watch?v=..." --start 120
    python main.py --skip-download --skip-whisper   # reuse cached artifacts
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from stream2trade.config import load_config
from stream2trade.extract import extract_trades
from stream2trade.ingest import download_segment
from stream2trade.media import extract_audio, extract_frames
from stream2trade.ocr import run_ocr
from stream2trade.schemas import TimelineEvent, TradesLog, RunMetadata
from stream2trade.timeline import build_timeline
from stream2trade.transcribe import transcribe_audio


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _load_cached_events(path: Path, source: str) -> list[TimelineEvent]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if source == "asr":
        items = data.get("events", data)
    else:
        items = data if isinstance(data, list) else data.get("events", [])
    events: list[TimelineEvent] = []
    for item in items:
        if isinstance(item, dict) and "source" in item:
            events.append(TimelineEvent.model_validate(item))
        elif source == "ocr" and isinstance(item, dict) and item.get("matches"):
            events.append(
                TimelineEvent(
                    source="ocr",
                    start_sec=item["start_sec"],
                    end_sec=item["start_sec"] + 5,
                    text=" | ".join(item["matches"]),
                )
            )
    return events


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract structured option trades from a YouTube livestream segment."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml (default: ./config.yaml)",
    )
    parser.add_argument("--url", type=str, default=None, help="Override YouTube URL")
    parser.add_argument(
        "--start",
        type=int,
        default=None,
        help="Segment start offset in seconds",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=None,
        help="Segment duration in seconds (default: 300)",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Working directory for intermediate artifacts",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Reuse existing segment.mp4 in run directory",
    )
    parser.add_argument(
        "--skip-media",
        action="store_true",
        help="Skip audio/frame extraction (requires existing wav + frames)",
    )
    parser.add_argument(
        "--skip-whisper",
        action="store_true",
        help="Reuse transcript.json from run directory",
    )
    parser.add_argument(
        "--skip-ocr",
        action="store_true",
        help="Reuse ocr_results.json from run directory",
    )
    parser.add_argument(
        "--skip-gemini",
        action="store_true",
        help="Stop after building timeline (no API call)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    _setup_logging(args.verbose)
    logger = logging.getLogger("stream2trade")

    # --- 1. Load configuration ---
    overrides: dict = {}
    if args.url:
        overrides.setdefault("youtube", {})["url"] = args.url
    if args.start is not None:
        overrides.setdefault("youtube", {})["start_offset_sec"] = args.start
    if args.duration is not None:
        overrides.setdefault("youtube", {})["duration_sec"] = args.duration

    config = load_config(config_path=args.config, overrides=overrides or None)

    run_dir = args.run_dir or (
        Path(config.paths.output_dir) / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Run directory: %s", run_dir)

    segment_path = run_dir / "segment.mp4"
    audio_path = run_dir / "audio.wav"
    frames_dir = run_dir / "frames"

    start_offset = config.youtube.start_offset_sec
    duration = config.youtube.duration_sec

    # --- 2. Download YouTube segment ---
    if not args.skip_download:
        download_segment(
            url=config.youtube.url,
            output_dir=run_dir,
            start_offset_sec=start_offset,
            duration_sec=duration,
        )
    elif not segment_path.exists():
        logger.error("--skip-download set but %s not found", segment_path)
        return 1

    # --- 3. Split media into audio + frames ---
    if not args.skip_media:
        extract_audio(
            segment_path,
            audio_path,
            sample_rate=config.media.audio_sample_rate,
        )
        extract_frames(
            segment_path,
            frames_dir,
            interval_sec=config.media.frame_interval_sec,
        )
    elif not audio_path.exists() or not frames_dir.exists():
        logger.error("--skip-media set but audio.wav or frames/ missing")
        return 1

    # --- 4. Local ASR (faster-whisper) ---
    transcript_path = run_dir / "transcript.json"
    if args.skip_whisper and transcript_path.exists():
        asr_events = _load_cached_events(transcript_path, "asr")
        logger.info("Loaded %d ASR events from cache", len(asr_events))
    else:
        asr_events = transcribe_audio(
            audio_path,
            config,
            run_dir,
            segment_start_offset_sec=start_offset,
        )

    # --- 5. Local OCR (EasyOCR) ---
    ocr_path = run_dir / "ocr_results.json"
    if args.skip_ocr and ocr_path.exists():
        ocr_events = _load_cached_events(ocr_path, "ocr")
        logger.info("Loaded %d OCR events from cache", len(ocr_events))
    else:
        ocr_events = run_ocr(
            frames_dir,
            config,
            run_dir,
            segment_start_offset_sec=start_offset,
        )

    # --- 6. Fuse timelines ---
    _, timeline_text = build_timeline(asr_events, ocr_events, run_dir)
    if not timeline_text.strip():
        logger.warning("Timeline is empty — Gemini may return no trades")

    if args.skip_gemini:
        logger.info("Skipping Gemini extraction (--skip-gemini)")
        return 0

    # --- 7. Gemini structured extraction ---
    extraction = extract_trades(
        timeline_text,
        config,
        run_dir,
        segment_duration_sec=duration,
    )

    # --- 8. Write trades_log.json ---
    trades_log = TradesLog(
        metadata=RunMetadata(
            source_url=config.youtube.url,
            segment_start_sec=start_offset,
            segment_duration_sec=duration,
            extracted_at=datetime.now(timezone.utc).isoformat(),
            gemini_model=config.gemini.model,
            whisper_model=config.whisper.model_size,
            run_dir=str(run_dir),
        ),
        trades=extraction.trades,
    )

    output_path = Path(config.paths.trades_log)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        trades_log.model_dump_json(indent=2),
        encoding="utf-8",
    )
    logger.info("Saved %d trade(s) to %s", len(extraction.trades), output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Stream2Trade pipeline orchestrator.

Supports analysing multiple YouTube livestreams in parallel. Each stream
runs the full ingest → ASR → OCR → Gemini pipeline in its own output folder.

Usage:
    python main.py
    python main.py --stream trader_one --stream trader_two
    python main.py --url "https://www.youtube.com/watch?v=..." --start 120
    python main.py --workers 4 --executor process
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from stream2trade.config import load_config
from stream2trade.pipeline import PipelineContext, PipelineOptions, run_stream_pipeline
from stream2trade.runner import run_streams_parallel
from stream2trade.schemas import BatchTradesLog


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract structured option trades from YouTube livestream segments."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml (default: ./config.yaml)",
    )
    parser.add_argument(
        "--stream",
        action="append",
        dest="stream_ids",
        metavar="ID",
        help="Process only these stream id(s); repeatable",
    )
    parser.add_argument("--url", type=str, default=None, help="Single-stream CLI override URL")
    parser.add_argument(
        "--start",
        type=int,
        default=None,
        help="Segment start offset in seconds (single-stream mode)",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=None,
        help="Segment duration in seconds (single-stream mode)",
    )
    parser.add_argument(
        "--batch-dir",
        type=Path,
        default=None,
        help="Batch output directory (default: output/<timestamp>/)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Override parallel.max_workers from config",
    )
    parser.add_argument(
        "--executor",
        choices=["thread", "process"],
        default=None,
        help="Override parallel.executor (thread|process)",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Reuse existing segment.mp4 in each stream run directory",
    )
    parser.add_argument(
        "--skip-media",
        action="store_true",
        help="Skip audio/frame extraction (requires existing wav + frames)",
    )
    parser.add_argument(
        "--skip-whisper",
        action="store_true",
        help="Reuse transcript.json from each stream run directory",
    )
    parser.add_argument(
        "--skip-ocr",
        action="store_true",
        help="Reuse ocr_results.json from each stream run directory",
    )
    parser.add_argument(
        "--skip-gemini",
        action="store_true",
        help="Stop after building timelines (no API calls)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    _setup_logging(args.verbose)
    logger = logging.getLogger("stream2trade")

    config = load_config(config_path=args.config)

    if args.workers is not None:
        config = config.model_copy(
            update={"parallel": config.parallel.model_copy(update={"max_workers": args.workers})}
        )
    if args.executor is not None:
        config = config.model_copy(
            update={"parallel": config.parallel.model_copy(update={"executor": args.executor})}
        )

    if args.url:
        config = config.with_stream_overrides(
            url=args.url,
            start_offset_sec=args.start,
            duration_sec=args.duration,
        )

    streams = config.enabled_streams(stream_ids=args.stream_ids)
    if not streams:
        logger.error(
            "No enabled streams to process. Configure streams in config.yaml or pass --url."
        )
        return 1

    batch_dir = args.batch_dir or (
        Path(config.paths.output_dir)
        / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    )

    options = PipelineOptions(
        skip_download=args.skip_download,
        skip_media=args.skip_media,
        skip_whisper=args.skip_whisper,
        skip_ocr=args.skip_ocr,
        skip_gemini=args.skip_gemini,
    )

    # Single stream: run inline (no pool overhead)
    if len(streams) == 1:
        logger.info("Single-stream mode: %s", streams[0].id)
        single_options = PipelineOptions(
            skip_download=options.skip_download,
            skip_media=options.skip_media,
            skip_whisper=options.skip_whisper,
            skip_ocr=options.skip_ocr,
            skip_gemini=options.skip_gemini,
            shared_models=False,
        )
        result = run_stream_pipeline(
            config,
            PipelineContext(batch_dir=batch_dir, stream=streams[0], options=single_options),
        )
        batch_log = BatchTradesLog(
            batch_id=batch_dir.name,
            extracted_at=datetime.now(timezone.utc).isoformat(),
            stream_count=1,
            success_count=1 if result.status == "success" else 0,
            failed_count=0 if result.status == "success" else 1,
            streams=[result],
        )
        (batch_dir / "batch_summary.json").write_text(
            batch_log.model_dump_json(indent=2),
            encoding="utf-8",
        )
    else:
        logger.info("Multi-stream parallel mode: %s", ", ".join(s.id for s in streams))
        batch_log = run_streams_parallel(
            config,
            streams,
            batch_dir,
            options,
            config_path=args.config,
        )

    output_path = Path(config.paths.trades_log)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(batch_log.model_dump_json(indent=2), encoding="utf-8")

    logger.info(
        "Batch complete: %d/%d streams succeeded. Summary: %s",
        batch_log.success_count,
        batch_log.stream_count,
        output_path,
    )
    return 0 if batch_log.failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

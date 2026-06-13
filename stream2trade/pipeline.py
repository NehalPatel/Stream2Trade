"""Single-stream pipeline and shared helpers."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from stream2trade.config import AppConfig, StreamConfig
from stream2trade.extract import extract_trades
from stream2trade.ingest import download_segment
from stream2trade.media import extract_audio, extract_frames
from stream2trade.ocr import run_ocr
from stream2trade.schemas import (
    RunMetadata,
    StreamResult,
    TimelineEvent,
    TradeEntry,
    TradesLog,
)
from stream2trade.timeline import build_timeline
from stream2trade.transcribe import transcribe_audio

logger = logging.getLogger(__name__)


@dataclass
class PipelineOptions:
    """Runtime flags for one stream pipeline execution."""

    skip_download: bool = False
    skip_media: bool = False
    skip_whisper: bool = False
    skip_ocr: bool = False
    skip_gemini: bool = False
    shared_models: bool = False


@dataclass
class PipelineContext:
    """Paths and identifiers for a stream run within a batch."""

    batch_dir: Path
    stream: StreamConfig
    options: PipelineOptions = field(default_factory=PipelineOptions)

    @property
    def run_dir(self) -> Path:
        return self.batch_dir / self.stream.id

    @property
    def segment_path(self) -> Path:
        return self.run_dir / "segment.mp4"

    @property
    def audio_path(self) -> Path:
        return self.run_dir / "audio.wav"

    @property
    def frames_dir(self) -> Path:
        return self.run_dir / "frames"


def load_cached_events(path: Path, source: str, frame_interval_sec: int = 5) -> list[TimelineEvent]:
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
            start = item["start_sec"]
            events.append(
                TimelineEvent(
                    source="ocr",
                    start_sec=start,
                    end_sec=start + frame_interval_sec,
                    text=" | ".join(item["matches"]),
                )
            )
    return events


def _tag_trades(trades: list[TradeEntry], stream_id: str) -> list[TradeEntry]:
    tagged: list[TradeEntry] = []
    for trade in trades:
        tagged.append(trade.model_copy(update={"stream_id": stream_id}))
    return tagged


def run_stream_pipeline(config: AppConfig, context: PipelineContext) -> StreamResult:
    """
    Execute the full ingest → ASR → OCR → fusion → Gemini pipeline for one stream.

    Each stream writes artifacts under batch_dir/<stream_id>/ and a local trades_log.json.
    """
    stream = context.stream
    opts = context.options
    run_dir = context.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    stream_logger = logging.getLogger(f"stream2trade.{stream.id}")
    stream_logger.info("Starting pipeline for stream '%s' (%s)", stream.id, stream.url)

    start_offset = stream.start_offset_sec
    duration = stream.duration_sec

    try:
        if not opts.skip_download:
            download_segment(
                url=stream.url,
                output_dir=run_dir,
                start_offset_sec=start_offset,
                duration_sec=duration,
            )
        elif not context.segment_path.exists():
            raise FileNotFoundError(
                f"--skip-download set but segment not found: {context.segment_path}"
            )

        if not opts.skip_media:
            extract_audio(
                context.segment_path,
                context.audio_path,
                sample_rate=config.media.audio_sample_rate,
            )
            extract_frames(
                context.segment_path,
                context.frames_dir,
                interval_sec=config.media.frame_interval_sec,
            )
        elif not context.audio_path.exists() or not context.frames_dir.exists():
            raise FileNotFoundError("Missing audio.wav or frames/ with --skip-media")

        transcript_path = run_dir / "transcript.json"
        if opts.skip_whisper and transcript_path.exists():
            asr_events = load_cached_events(transcript_path, "asr")
            stream_logger.info("Loaded %d cached ASR events", len(asr_events))
        else:
            asr_events = transcribe_audio(
                context.audio_path,
                config,
                run_dir,
                segment_start_offset_sec=start_offset,
                shared_models=opts.shared_models,
            )

        ocr_path = run_dir / "ocr_results.json"
        if opts.skip_ocr and ocr_path.exists():
            ocr_events = load_cached_events(
                ocr_path,
                "ocr",
                frame_interval_sec=config.media.frame_interval_sec,
            )
            stream_logger.info("Loaded %d cached OCR events", len(ocr_events))
        else:
            ocr_events = run_ocr(
                context.frames_dir,
                config,
                run_dir,
                segment_start_offset_sec=start_offset,
                shared_models=opts.shared_models,
            )

        _, timeline_text = build_timeline(asr_events, ocr_events, run_dir)
        if not timeline_text.strip():
            stream_logger.warning("Timeline is empty — Gemini may return no trades")

        trades: list[TradeEntry] = []
        if not opts.skip_gemini:
            extraction = extract_trades(
                timeline_text,
                config,
                run_dir,
                segment_duration_sec=duration,
            )
            trades = _tag_trades(extraction.trades, stream.id)

        extracted_at = datetime.now(timezone.utc).isoformat()
        metadata = RunMetadata(
            stream_id=stream.id,
            stream_name=stream.name,
            source_url=stream.url,
            segment_start_sec=start_offset,
            segment_duration_sec=duration,
            extracted_at=extracted_at,
            gemini_model=config.gemini.model,
            whisper_model=config.whisper.model_size,
            run_dir=str(run_dir),
        )

        trades_log = TradesLog(metadata=metadata, trades=trades)
        (run_dir / "trades_log.json").write_text(
            trades_log.model_dump_json(indent=2),
            encoding="utf-8",
        )

        stream_logger.info("Stream '%s' complete: %d trade(s)", stream.id, len(trades))
        return StreamResult(
            stream_id=stream.id,
            stream_name=stream.name,
            status="success",
            metadata=metadata,
            trades=trades,
        )

    except Exception as exc:
        stream_logger.exception("Stream '%s' failed", stream.id)
        return StreamResult(
            stream_id=stream.id,
            stream_name=stream.name,
            status="failed",
            error=str(exc),
        )

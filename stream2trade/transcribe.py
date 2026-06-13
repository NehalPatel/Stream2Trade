"""Local audio transcription with faster-whisper."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from stream2trade.config import AppConfig
from stream2trade.models import ModelPool, _resolve_device
from stream2trade.schemas import TimelineEvent

logger = logging.getLogger(__name__)

TRADING_PROMPT = (
    "Indian stock market live trading in Hinglish. Nifty, Bank Nifty, "
    "NIFTY, BANKNIFTY, CE, PE, call, put, strike, buy, sell, lot, "
    "entry, exit, target, stop loss, premium, expiry."
)


def _load_whisper_model(config: AppConfig, shared: bool) -> tuple[Any, Any | None]:
    if shared:
        pool = ModelPool.instance()
        return pool.get_whisper(config), pool.whisper_lock
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ImportError(
            "faster-whisper is not installed. Run: python -m pip install -r requirements.txt"
        ) from exc

    device, _ = _resolve_device(config.whisper.device)
    compute_type = config.whisper.compute_type
    if device == "cuda" and compute_type == "int8":
        compute_type = "float16"

    logger.info(
        "Loading Whisper model '%s' on %s (%s)",
        config.whisper.model_size,
        device,
        compute_type,
    )
    model = WhisperModel(
        config.whisper.model_size,
        device=device,
        compute_type=compute_type,
    )
    return model, None


def transcribe_audio(
    audio_path: Path,
    config: AppConfig,
    run_dir: Path,
    segment_start_offset_sec: int = 0,
    *,
    shared_models: bool = False,
) -> list[TimelineEvent]:
    """
    Transcribe audio locally and return sentence-level timeline events.

    Uses auto language detection with a trading-vocabulary initial prompt
    to improve Hinglish recognition for Nifty/Bank Nifty commentary.
    """
    model, inference_lock = _load_whisper_model(config, shared=shared_models)

    logger.info("Transcribing %s", audio_path)

    def _run_transcription() -> tuple[list, Any]:
        segments, info = model.transcribe(
            str(audio_path),
            language=None,
            initial_prompt=TRADING_PROMPT,
            vad_filter=True,
            word_timestamps=False,
        )
        segment_list = list(segments)
        return segment_list, info

    if inference_lock:
        with inference_lock:
            segment_list, info = _run_transcription()
    else:
        segment_list, info = _run_transcription()

    events: list[TimelineEvent] = []
    for segment in segment_list:
        events.append(
            TimelineEvent(
                source="asr",
                start_sec=segment_start_offset_sec + segment.start,
                end_sec=segment_start_offset_sec + segment.end,
                text=segment.text.strip(),
            )
        )

    transcript_path = run_dir / "transcript.json"
    transcript_path.write_text(
        json.dumps(
            {
                "language": info.language,
                "language_probability": info.language_probability,
                "events": [event.model_dump() for event in events],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    logger.info(
        "Transcription complete: %d segments (language=%s, prob=%.2f)",
        len(events),
        info.language,
        info.language_probability or 0.0,
    )
    return events

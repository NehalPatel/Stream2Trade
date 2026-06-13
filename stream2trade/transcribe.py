"""Local audio transcription with faster-whisper."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from stream2trade.config import AppConfig
from stream2trade.schemas import TimelineEvent

logger = logging.getLogger(__name__)

TRADING_PROMPT = (
    "Indian stock market live trading in Hinglish. Nifty, Bank Nifty, "
    "NIFTY, BANKNIFTY, CE, PE, call, put, strike, buy, sell, lot, "
    "entry, exit, target, stop loss, premium, expiry."
)


def _resolve_device(device: str) -> tuple[str, str]:
    if device == "auto":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda", "float16"
        except ImportError:
            pass
        return "cpu", "int8"
    if device == "cuda":
        return "cuda", "float16"
    return "cpu", "int8"


def transcribe_audio(
    audio_path: Path,
    config: AppConfig,
    run_dir: Path,
    segment_start_offset_sec: int = 0,
) -> list[TimelineEvent]:
    """
    Transcribe audio locally and return sentence-level timeline events.

    Uses auto language detection with a trading-vocabulary initial prompt
    to improve Hinglish recognition for Nifty/Bank Nifty commentary.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ImportError(
            "faster-whisper is not installed. Run: python -m pip install -r requirements.txt"
        ) from exc

    device, default_compute = _resolve_device(config.whisper.device)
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

    logger.info("Transcribing %s", audio_path)
    segments, info = model.transcribe(
        str(audio_path),
        language=None,
        initial_prompt=TRADING_PROMPT,
        vad_filter=True,
        word_timestamps=False,
    )

    events: list[TimelineEvent] = []
    for segment in segments:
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

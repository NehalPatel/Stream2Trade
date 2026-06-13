"""Pydantic schemas for timeline events and structured trade output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TimelineEvent(BaseModel):
    """Single timestamped text event from ASR or OCR."""

    source: Literal["asr", "ocr"]
    start_sec: float
    end_sec: float
    text: str
    confidence: float | None = None


class TradeEntry(BaseModel):
    """One extracted option trade."""

    timestamp: str
    index: Literal["NIFTY", "BANKNIFTY", "OTHER"]
    option_type: Literal["CE", "PE"]
    strike_price: float
    action: Literal["BUY", "SELL"]
    confidence_score: float = Field(ge=0.0, le=1.0)
    stream_id: str | None = None


class TradeExtractionResult(BaseModel):
    """Gemini structured output wrapper."""

    trades: list[TradeEntry] = Field(default_factory=list)


class RunMetadata(BaseModel):
    """Metadata stored alongside extracted trades."""

    stream_id: str
    stream_name: str | None = None
    source_url: str
    segment_start_sec: int
    segment_duration_sec: int
    extracted_at: str
    gemini_model: str
    whisper_model: str
    run_dir: str


class TradesLog(BaseModel):
    """Per-stream output written to trades_log.json."""

    metadata: RunMetadata
    trades: list[TradeEntry]


class StreamResult(BaseModel):
    """Outcome of processing one configured stream."""

    stream_id: str
    stream_name: str | None = None
    status: Literal["success", "failed"]
    error: str | None = None
    metadata: RunMetadata | None = None
    trades: list[TradeEntry] = Field(default_factory=list)


class BatchTradesLog(BaseModel):
    """Aggregated output for a parallel multi-stream run."""

    batch_id: str
    extracted_at: str
    stream_count: int
    success_count: int
    failed_count: int
    streams: list[StreamResult]

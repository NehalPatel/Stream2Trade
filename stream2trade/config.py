"""Load and validate pipeline configuration from YAML and environment."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class StreamConfig(BaseModel):
    """One YouTube livestream source to analyse."""

    id: str
    name: str | None = None
    url: str
    start_offset_sec: int = 0
    duration_sec: int = 300
    enabled: bool = True

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", cleaned):
            raise ValueError(
                f"Stream id '{value}' is invalid; use letters, numbers, underscores, hyphens."
            )
        return cleaned


class StreamDefaults(BaseModel):
    start_offset_sec: int = 0
    duration_sec: int = 300


class ParallelConfig(BaseModel):
    """Controls concurrent analysis of multiple streams."""

    max_workers: int = Field(default=2, ge=1, le=32)
    # thread: share one Whisper/EasyOCR instance (lower memory, serialized inference)
    # process: isolate each worker (higher memory, true multi-core CPU parallelism)
    executor: Literal["thread", "process"] = "thread"
    gemini_max_concurrent: int = Field(default=3, ge=1, le=16)


class MediaConfig(BaseModel):
    audio_sample_rate: int = 16000
    frame_interval_sec: int = 5


class WhisperConfig(BaseModel):
    model_size: Literal["base", "small", "medium"] = "small"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    compute_type: str = "int8"


class OcrConfig(BaseModel):
    engine: Literal["easyocr", "paddleocr"] = "easyocr"
    languages: list[str] = Field(default_factory=lambda: ["en"])
    filter_top_region: bool = True
    top_region_ratio: float = 0.7
    keywords: list[str] = Field(default_factory=list)


class GeminiConfig(BaseModel):
    model: str = "gemini-2.0-flash"
    temperature: float = 0.1


class PathsConfig(BaseModel):
    output_dir: str = "output"
    trades_log: str = "output/trades_log.json"

    def resolve(self, root: Path) -> PathsConfig:
        return PathsConfig(
            output_dir=str((root / self.output_dir).resolve()),
            trades_log=str((root / self.trades_log).resolve()),
        )


class AppConfig(BaseModel):
    streams: list[StreamConfig] = Field(default_factory=list)
    defaults: StreamDefaults = Field(default_factory=StreamDefaults)
    parallel: ParallelConfig = Field(default_factory=ParallelConfig)
    media: MediaConfig = Field(default_factory=MediaConfig)
    whisper: WhisperConfig = Field(default_factory=WhisperConfig)
    ocr: OcrConfig = Field(default_factory=OcrConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    gemini_api_key: str = ""
    project_root: Path = Field(default_factory=lambda: PROJECT_ROOT)

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_youtube(cls, data: Any) -> Any:
        """Support legacy single-stream `youtube:` block in config.yaml."""
        if not isinstance(data, dict):
            return data
        if data.get("streams"):
            return data
        youtube = data.get("youtube")
        if not youtube:
            return data
        stream = {
            "id": youtube.get("id", "default"),
            "name": youtube.get("name"),
            "url": youtube["url"],
            "start_offset_sec": youtube.get("start_offset_sec", 0),
            "duration_sec": youtube.get("duration_sec", 300),
            "enabled": True,
        }
        migrated = dict(data)
        migrated["streams"] = [stream]
        return migrated

    @field_validator("gemini_api_key")
    @classmethod
    def key_not_empty_when_set(cls, value: str) -> str:
        return value.strip()

    def resolve_paths(self) -> AppConfig:
        resolved_paths = self.paths.resolve(self.project_root)
        return self.model_copy(update={"paths": resolved_paths})

    def enabled_streams(self, stream_ids: list[str] | None = None) -> list[StreamConfig]:
        """Return enabled streams, optionally filtered by id."""
        streams = [stream for stream in self.streams if stream.enabled]
        if stream_ids:
            allowed = set(stream_ids)
            streams = [stream for stream in streams if stream.id in allowed]
        return streams

    def with_stream_overrides(
        self,
        url: str | None = None,
        start_offset_sec: int | None = None,
        duration_sec: int | None = None,
        stream_id: str = "cli",
    ) -> AppConfig:
        """Build a single-stream config from CLI overrides."""
        defaults = self.defaults
        stream = StreamConfig(
            id=stream_id,
            name="CLI override",
            url=url or (self.streams[0].url if self.streams else ""),
            start_offset_sec=start_offset_sec
            if start_offset_sec is not None
            else defaults.start_offset_sec,
            duration_sec=duration_sec
            if duration_sec is not None
            else defaults.duration_sec,
            enabled=True,
        )
        return self.model_copy(update={"streams": [stream]})


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(
    config_path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Load config.yaml, apply optional overrides, and inject GEMINI_API_KEY from env."""
    load_dotenv(PROJECT_ROOT / ".env")

    path = config_path or (PROJECT_ROOT / "config.yaml")
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    if overrides:
        raw = _deep_merge(raw, overrides)

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    config = AppConfig(**raw, gemini_api_key=api_key, project_root=PROJECT_ROOT)
    return config.resolve_paths()


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS for timeline display."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

"""Load and validate pipeline configuration from YAML and environment."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class YouTubeConfig(BaseModel):
    url: str
    start_offset_sec: int = 0
    duration_sec: int = 300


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
    youtube: YouTubeConfig
    media: MediaConfig = Field(default_factory=MediaConfig)
    whisper: WhisperConfig = Field(default_factory=WhisperConfig)
    ocr: OcrConfig = Field(default_factory=OcrConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    gemini_api_key: str = ""
    project_root: Path = Field(default_factory=lambda: PROJECT_ROOT)

    @field_validator("gemini_api_key")
    @classmethod
    def key_not_empty_when_set(cls, value: str) -> str:
        return value.strip()

    def resolve_paths(self) -> AppConfig:
        resolved_paths = self.paths.resolve(self.project_root)
        return self.model_copy(update={"paths": resolved_paths})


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

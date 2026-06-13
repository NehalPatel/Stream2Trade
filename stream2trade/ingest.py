"""Download a time-bounded segment from YouTube using yt-dlp."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yt_dlp

logger = logging.getLogger(__name__)


def _seconds_to_hms(seconds: int) -> str:
    hours, remainder = divmod(max(0, seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def download_segment(
    url: str,
    output_dir: Path,
    start_offset_sec: int,
    duration_sec: int,
) -> dict[str, Any]:
    """
    Download a video segment from YouTube.

    Uses yt-dlp section download with forced keyframes for accurate cuts.
    Returns metadata including the path to the downloaded segment file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    segment_path = output_dir / "segment.mp4"
    end_sec = start_offset_sec + duration_sec
    section = f"*{_seconds_to_hms(start_offset_sec)}-{_seconds_to_hms(end_sec)}"

    ydl_opts: dict[str, Any] = {
        "format": "bestvideo[height<=720]+bestaudio/best[height<=720]/best",
        "outtmpl": str(segment_path.with_suffix(".%(ext)s")),
        "merge_output_format": "mp4",
        "download_sections": [section],
        "force_keyframes_at_cuts": True,
        "quiet": False,
        "no_warnings": False,
        "overwrites": True,
        "postprocessors": [
            {
                "key": "FFmpegVideoRemuxer",
                "preferedformat": "mp4",
            }
        ],
    }

    logger.info(
        "Downloading segment %s (%s sec) from %s",
        section,
        duration_sec,
        url,
    )

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    # yt-dlp may write segment.mp4 or segment.mkv depending on source; normalize name.
    downloaded = _find_segment_file(output_dir)
    if downloaded != segment_path and downloaded.exists():
        downloaded.replace(segment_path)

    if not segment_path.exists():
        raise FileNotFoundError(
            f"Segment download failed; expected file at {segment_path}"
        )

    return {
        "url": url,
        "title": info.get("title") if info else None,
        "start_offset_sec": start_offset_sec,
        "duration_sec": duration_sec,
        "end_sec": end_sec,
        "filepath": str(segment_path),
        "section": section,
    }


def _find_segment_file(output_dir: Path) -> Path:
    for candidate in output_dir.glob("segment.*"):
        if candidate.suffix.lower() in {".mp4", ".mkv", ".webm"}:
            return candidate
    return output_dir / "segment.mp4"

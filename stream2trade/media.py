"""Extract audio and video frames from a downloaded segment using ffmpeg."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def _require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg not found on PATH. Install it (e.g. winget install Gyan.FFmpeg) "
            "and restart your terminal."
        )
    return ffmpeg


def _run_ffmpeg(args: list[str]) -> None:
    ffmpeg = _require_ffmpeg()
    command = [ffmpeg, "-y", *args]
    logger.debug("Running: %s", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (exit {result.returncode}):\n{result.stderr[-2000:]}"
        )


def extract_audio(
    video_path: Path,
    output_wav: Path,
    sample_rate: int = 16000,
) -> Path:
    """Extract mono 16 kHz PCM WAV suitable for Whisper."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            str(output_wav),
        ]
    )
    logger.info("Audio extracted to %s", output_wav)
    return output_wav


def extract_frames(
    video_path: Path,
    frames_dir: Path,
    interval_sec: int = 5,
) -> Path:
    """Extract JPEG frames at one frame every `interval_sec` seconds."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(frames_dir / "frame_%06d.jpg")
    _run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-vf",
            f"fps=1/{interval_sec}",
            "-q:v",
            "2",
            pattern,
        ]
    )
    frame_count = len(list(frames_dir.glob("frame_*.jpg")))
    logger.info("Extracted %d frames to %s", frame_count, frames_dir)
    return frames_dir

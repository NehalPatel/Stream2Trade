"""Merge ASR and OCR events into a unified timeline for Gemini."""

from __future__ import annotations

import json
from pathlib import Path

from stream2trade.config import format_timestamp
from stream2trade.schemas import TimelineEvent


def merge_events(
    asr_events: list[TimelineEvent],
    ocr_events: list[TimelineEvent],
) -> list[TimelineEvent]:
    """Combine and sort all timeline events by start time."""
    merged = asr_events + ocr_events
    merged.sort(key=lambda event: (event.start_sec, event.source))
    return merged


def format_timeline_text(events: list[TimelineEvent]) -> str:
    """Render events as a human-readable timeline block for the LLM prompt."""
    lines: list[str] = []
    for event in events:
        start = format_timestamp(event.start_sec)
        end = format_timestamp(event.end_sec)
        source = event.source.upper()
        conf = ""
        if event.confidence is not None:
            conf = f" [conf={event.confidence:.2f}]"
        lines.append(f'[{start} - {end}] ({source}){conf} "{event.text}"')
    return "\n".join(lines)


def build_timeline(
    asr_events: list[TimelineEvent],
    ocr_events: list[TimelineEvent],
    run_dir: Path,
) -> tuple[list[TimelineEvent], str]:
    """
    Merge sources, persist JSON debug artifact, and return formatted text.
    """
    events = merge_events(asr_events, ocr_events)
    timeline_text = format_timeline_text(events)

    timeline_path = run_dir / "timeline.json"
    timeline_path.write_text(
        json.dumps(
            {
                "event_count": len(events),
                "events": [event.model_dump() for event in events],
                "formatted": timeline_text,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return events, timeline_text

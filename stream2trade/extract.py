"""Structured trade extraction via Google Gemini API."""

from __future__ import annotations

import logging
from pathlib import Path

from google import genai
from google.genai import types
from pydantic import ValidationError

from stream2trade.config import AppConfig
from stream2trade.schemas import TradeExtractionResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert analyst of Indian options trading livestreams.

You receive a fused timeline of:
- ASR: spoken commentary (often Hinglish) from the trader
- OCR: on-screen broker UI text, strike prices, P&L, order details

Your task: extract ONLY executed option trades (actual buys/sells), not watchlist items,
hypotheticals, or future intentions.

Rules:
1. ASR is primary for trade intent (buy/sell, which index, CE/PE).
2. OCR confirms strike prices, index names, and order execution when visible.
3. If ASR and OCR conflict, lower confidence_score accordingly.
4. Map "Bank Nifty" / "BANKNIFTY" -> index "BANKNIFTY"; "Nifty" / "NIFTY" -> "NIFTY".
5. timestamp must be HH:MM:SS relative to the segment start (same as timeline labels).
6. confidence_score: 0.0-1.0 reflecting certainty that a real trade was executed.
7. Return {"trades": [...]} — empty list if no executed trades found.
8. Do not invent trades not supported by the timeline evidence.
"""


def _build_user_prompt(timeline_text: str, segment_duration_sec: int) -> str:
    return f"""Analyze this {segment_duration_sec // 60}-minute trading livestream segment timeline.
Extract executed NIFTY and BANKNIFTY option trades (CE/PE) into the required JSON schema.

TIMELINE:
{timeline_text}
"""


def extract_trades(
    timeline_text: str,
    config: AppConfig,
    run_dir: Path,
    segment_duration_sec: int,
) -> TradeExtractionResult:
    """
    Send fused timeline to Gemini and parse structured trade output.

    On parse failure, saves raw response to gemini_raw.txt for debugging.
    """
    if not config.gemini_api_key:
        raise ValueError(
            "GEMINI_API_KEY not set. Copy .env.example to .env and add your key."
        )

    client = genai.Client(api_key=config.gemini_api_key)
    user_prompt = _build_user_prompt(timeline_text, segment_duration_sec)

    logger.info("Calling Gemini model '%s' for trade extraction", config.gemini.model)

    response = client.models.generate_content(
        model=config.gemini.model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=config.gemini.temperature,
            response_mime_type="application/json",
            response_schema=TradeExtractionResult.model_json_schema(),
        ),
    )

    raw_text = response.text or ""
    raw_path = run_dir / "gemini_raw.txt"
    raw_path.write_text(raw_text, encoding="utf-8")

    try:
        result = TradeExtractionResult.model_validate_json(raw_text)
    except ValidationError as exc:
        raise ValueError(
            f"Gemini returned invalid JSON schema. Raw response saved to {raw_path}.\n{exc}"
        ) from exc

    logger.info("Extracted %d trade(s) from timeline", len(result.trades))
    return result

# Stream2Trade: Local YouTube Options-Trade Extraction Pipeline

## Context

Academic research prototype that extracts structured options trading entries from YouTube livestream segments using local open-source tools and Gemini free-tier API for structured extraction.

## Architecture

```mermaid
flowchart LR
  subgraph ingest [Ingestion]
    URL[YouTube_URL] --> YTDLP[yt-dlp_segment]
    YTDLP --> Video[segment.mp4]
  end

  subgraph media [MediaSplit]
    Video --> FFmpegAudio[ffmpeg_to_wav]
    Video --> FFmpegFrames[ffmpeg_1fps_per_5s]
    FFmpegAudio --> WAV[audio.wav]
    FFmpegFrames --> Frames[frames_folder]
  end

  subgraph localAI [LocalExtraction]
    WAV --> Whisper[faster-whisper]
    Frames --> OCR[EasyOCR_filter]
    Whisper --> ASRTimeline[timestamped_transcript]
    OCR --> OCRTimeline[timestamped_ocr]
  end

  subgraph fusion [FusionAndLLM]
    ASRTimeline --> Merge[unified_timeline]
    OCRTimeline --> Merge
    Merge --> Gemini[gemini-2.0-flash]
    Gemini --> JSON[trades_log.json]
  end
```

## Project layout

```
Stream2Trade/
├── main.py                      # CLI orchestrator (well-commented)
├── requirements.txt
├── config.yaml                  # Pipeline settings (no secrets)
├── .env.example                 # GEMINI_API_KEY template
├── .gitignore                   # .env, output/, models cache, __pycache__
├── project-planner.md           # This file
└── stream2trade/
    ├── __init__.py
    ├── config.py                # Load YAML + env vars
    ├── schemas.py               # Pydantic models for trade JSON
    ├── ingest.py                # yt-dlp segment download
    ├── media.py                 # ffmpeg audio + frame extraction
    ├── transcribe.py            # faster-whisper ASR
    ├── ocr.py                   # EasyOCR + keyword filter
    ├── timeline.py              # Merge ASR + OCR into one timeline
    └── extract.py               # Gemini structured extraction
```

Intermediate artifacts land under `output/<run_id>/` (video, wav, frames, intermediate JSON). Final trades written to `output/trades_log.json` (configurable path).

## Prerequisites

| Requirement | Purpose |
|-------------|---------|
| Python 3.10+ | typing, pathlib |
| **ffmpeg** on PATH | Required by yt-dlp sections + frame/audio split |
| **GEMINI_API_KEY** | Free tier at [Google AI Studio](https://aistudio.google.com/apikey) |
| Optional CUDA | Speeds up faster-whisper + EasyOCR |

**Windows:** Install ffmpeg via `winget install Gyan.FFmpeg` or add to PATH manually.

**Gemini:** Default model is `gemini-2.0-flash` (current free-tier friendly; `gemini-1.5-flash` is deprecated). Billing may need to be linked on the GCP project for free-tier quotas.

**Hinglish ASR:** Uses faster-whisper `small` with auto language detection and a trading-vocabulary `initial_prompt`. Upgrade path: Hinglish-finetuned Whisper converted to CTranslate2.

## Module design

### Configuration — `config.yaml` + `stream2trade/config.py`

Secrets in `.env` (`GEMINI_API_KEY`). Pipeline settings in YAML. Loaded via pyyaml + python-dotenv, validated with Pydantic.

### Ingestion — `stream2trade/ingest.py`

yt-dlp Python API with `--download-sections`, `--force-keyframes-at-cuts`, 720p cap.

### Media extraction — `stream2trade/media.py`

ffmpeg subprocess for 16 kHz mono WAV and frames at 1 frame / 5 seconds.

### Transcription — `stream2trade/transcribe.py`

faster-whisper with VAD, sentence-level timestamps, trading initial prompt.

### Visual OCR — `stream2trade/ocr.py`

EasyOCR with keyword regex filter and optional top-region bbox filter.

### Timeline fusion — `stream2trade/timeline.py`

Merge ASR + OCR events sorted by time; format for Gemini prompt.

### Gemini extraction — `stream2trade/extract.py`

Official `google-genai` SDK with JSON schema constrained output.

### Orchestrator — `main.py`

CLI with skip flags for iterative development.

## Output shape — `trades_log.json`

```json
{
  "metadata": {
    "source_url": "https://www.youtube.com/watch?v=...",
    "segment_start_sec": 0,
    "segment_duration_sec": 300,
    "extracted_at": "2026-06-13T12:00:00Z",
    "gemini_model": "gemini-2.0-flash",
    "whisper_model": "small"
  },
  "trades": [
    {
      "timestamp": "00:02:15",
      "index": "BANKNIFTY",
      "option_type": "CE",
      "strike_price": 48000,
      "action": "BUY",
      "confidence_score": 0.82
    }
  ]
}
```

## Risk mitigations

| Risk | Mitigation |
|------|------------|
| Hinglish ASR quality | Trading `initial_prompt`; save raw transcript for manual review |
| OCR noise from overlays | Keyword regex + optional top-region bbox filter |
| Gemini JSON parse failures | `response_schema` + save raw response on error |
| Large livestream downloads | `--download-sections` limits to configured window only |
| Re-running expensive steps | `--skip-download`, `--skip-whisper`, `--skip-ocr` flags |

## Implementation status

- [x] Scaffold package, config, schemas
- [x] Ingest + media modules
- [x] Transcribe + OCR modules
- [x] Timeline + Gemini extractor
- [x] main.py orchestrator

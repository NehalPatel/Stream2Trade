# Stream2Trade

Local research prototype that extracts structured options trading entries from YouTube livestream segments. The pipeline downloads a short video clip, transcribes Hinglish commentary with local ASR, reads on-screen broker UI text with OCR, fuses both into a timestamped timeline, and uses Google Gemini (free tier) to produce structured trade records.

## Pipeline

```
YouTube URL
    │
    ▼
┌─────────────┐     ┌──────────────────┐
│  yt-dlp     │────▶│  segment.mp4     │
│  (5 min)    │     └────────┬─────────┘
└─────────────┘              │
                    ┌────────┴────────┐
                    ▼                 ▼
              audio.wav         frames/ (1 per 5s)
                    │                 │
                    ▼                 ▼
            faster-whisper        EasyOCR
              (local ASR)      (keyword filter)
                    │                 │
                    └────────┬────────┘
                             ▼
                      unified timeline
                             │
                             ▼
                    Gemini 2.0 Flash
                    (structured JSON)
                             │
                             ▼
                    trades_log.json
```

## Features

- **Zero-cost local processing** — ASR and OCR run entirely on your machine
- **Hinglish-aware transcription** — faster-whisper with trading-vocabulary prompt for Nifty / Bank Nifty commentary
- **Visual extraction** — EasyOCR with keyword filtering for strikes, CE/PE, P&L, and order UI text
- **Structured output** — Gemini extracts trades into a strict JSON schema with confidence scores
- **Modular design** — each pipeline stage is a separate module under `stream2trade/`
- **Skip flags** — reuse cached artifacts while iterating on prompts or OCR settings

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python 3.10+ | Tested on 3.10 |
| [ffmpeg](https://ffmpeg.org/) | Required for segment cuts, audio extraction, and frame capture |
| [Gemini API key](https://aistudio.google.com/apikey) | Free tier; stored in `.env` |
| ~2 GB disk | Whisper + EasyOCR model downloads on first run |
| Optional CUDA GPU | Speeds up ASR and OCR |

### Install ffmpeg (Windows)

```powershell
winget install Gyan.FFmpeg
```

Restart your terminal after installation so `ffmpeg` is on PATH.

## Installation

```powershell
git clone <your-repo-url>
cd Stream2Trade

python -m venv .venv
.venv\Scripts\activate

python -m pip install -r requirements.txt
```

Copy the environment template and add your API key:

```powershell
copy .env.example .env
```

Edit `.env`:

```
GEMINI_API_KEY=your_api_key_here
```

## Configuration

Edit [`config.yaml`](config.yaml) before running:

```yaml
youtube:
  url: "https://www.youtube.com/watch?v=YOUR_VIDEO_ID"
  start_offset_sec: 0      # where to start in the video (seconds)
  duration_sec: 300          # segment length (default: 5 minutes)

whisper:
  model_size: "small"        # base | small
  device: "auto"             # auto | cpu | cuda

gemini:
  model: "gemini-2.0-flash"
```

Secrets (`GEMINI_API_KEY`) belong in `.env`, not in `config.yaml`.

## Usage

Run the full pipeline:

```powershell
python main.py
```

Override settings from the command line:

```powershell
python main.py --url "https://www.youtube.com/watch?v=..." --start 120 --duration 300
```

### CLI options

| Flag | Description |
|------|-------------|
| `--url` | YouTube video URL |
| `--start` | Segment start offset (seconds) |
| `--duration` | Segment length (seconds) |
| `--run-dir` | Directory for intermediate artifacts |
| `--skip-download` | Reuse existing `segment.mp4` |
| `--skip-media` | Skip audio/frame extraction |
| `--skip-whisper` | Reuse cached `transcript.json` |
| `--skip-ocr` | Reuse cached `ocr_results.json` |
| `--skip-gemini` | Build timeline only; no API call |
| `-v, --verbose` | Debug logging |

Example — re-run Gemini extraction on a previous run:

```powershell
python main.py --skip-download --skip-media --skip-whisper --skip-ocr --run-dir output\20260613_120000
```

## Output

### Final result

[`output/trades_log.json`](output/trades_log.json):

```json
{
  "metadata": {
    "source_url": "https://www.youtube.com/watch?v=...",
    "segment_start_sec": 0,
    "segment_duration_sec": 300,
    "extracted_at": "2026-06-13T12:00:00+00:00",
    "gemini_model": "gemini-2.0-flash",
    "whisper_model": "small",
    "run_dir": "output/20260613_120000"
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

### Debug artifacts

Each run creates a timestamped folder under `output/`:

| File | Contents |
|------|----------|
| `segment.mp4` | Downloaded video clip |
| `audio.wav` | 16 kHz mono audio for Whisper |
| `frames/` | JPEG frames (1 every 5 seconds) |
| `transcript.json` | ASR segments with timestamps |
| `ocr_results.json` | Per-frame OCR matches |
| `timeline.json` | Merged ASR + OCR timeline |
| `gemini_raw.txt` | Raw Gemini response |

## Project structure

```
Stream2Trade/
├── main.py                 # CLI orchestrator
├── config.yaml             # Pipeline settings
├── requirements.txt
├── .env.example
├── project-planner.md      # Architecture and design notes
└── stream2trade/
    ├── config.py           # Config loader
    ├── schemas.py          # Pydantic models
    ├── ingest.py           # yt-dlp segment download
    ├── media.py            # ffmpeg audio + frame extraction
    ├── transcribe.py       # faster-whisper ASR
    ├── ocr.py              # EasyOCR + keyword filter
    ├── timeline.py         # ASR + OCR fusion
    └── extract.py          # Gemini structured extraction
```

## Limitations

- **Hinglish ASR** — Standard Whisper models do not romanize Hindi perfectly. A Hinglish-finetuned Whisper model is a possible upgrade path.
- **OCR noise** — Chat overlays and compressed video can produce false positives. Tune keywords and `top_region_ratio` in `config.yaml`.
- **Gemini free tier** — Google may require a billing account linked to your project before free-tier quotas activate. If you see `429 limit: 0`, check your [AI Studio](https://aistudio.google.com/) project settings.
- **VOD only** — Downloads a time-bounded segment from a published video; real-time live capture is out of scope.

## Disclaimer

This project is an academic research prototype. Extracted trades are inferred from speech and on-screen text and may be incomplete or inaccurate. Do not use output for financial decisions without independent verification.

## License

Add your license here.

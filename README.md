# Stream2Trade

Local research prototype that extracts structured options trading entries from **multiple YouTube livestream segments in parallel**. Each stream is downloaded, transcribed (Hinglish ASR), OCR-scanned, and fused into a timeline; Google Gemini (free tier) then produces structured trade records per stream.

## Pipeline

```
config.yaml (streams[])
        │
        ▼
┌───────────────────────────────────────────┐
│         Parallel runner (thread/process)     │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐   │
│  │Stream A │  │Stream B │  │Stream C │   │
│  └────┬────┘  └────┬────┘  └────┬────┘   │
└───────┼────────────┼────────────┼─────────┘
        ▼            ▼            ▼
   yt-dlp → ffmpeg → Whisper + EasyOCR → Gemini
        │            │            │
        └────────────┴────────────┘
                     ▼
           batch_summary.json
           output/trades_log.json
```

## Features

- **Multi-stream parallel analysis** — monitor several YouTubers concurrently
- **Zero-cost local processing** — ASR and OCR run on your machine
- **Shared or isolated ML workers** — `thread` (shared models, lower RAM) or `process` (multi-core CPU)
- **Hinglish-aware transcription** — faster-whisper with trading-vocabulary prompt
- **Visual extraction** — EasyOCR with keyword filtering for strikes, CE/PE, P&L
- **Structured output** — per-stream and aggregated batch JSON with confidence scores
- **Skip flags** — reuse cached artifacts while iterating on prompts or OCR settings

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python 3.10+ | Tested on 3.10 |
| [ffmpeg](https://ffmpeg.org/) | Required for segment cuts, audio extraction, and frame capture |
| [Gemini API key](https://aistudio.google.com/apikey) | Free tier; stored in `.env` |
| ~2 GB disk per worker | Whisper + EasyOCR model downloads on first run |
| Optional CUDA GPU | Speeds up ASR and OCR |

### Install ffmpeg (Windows)

```powershell
winget install Gyan.FFmpeg
```

Restart your terminal after installation so `ffmpeg` is on PATH.

## Installation

```powershell
git clone https://github.com/NehalPatel/Stream2Trade.git
cd Stream2Trade

python -m venv .venv
.venv\Scripts\activate

python -m pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY=your_api_key_here`.

## Configuration

Edit [`config.yaml`](config.yaml) to list the YouTube channels/streams you want to analyse:

```yaml
streams:
  - id: trader_one
    name: "Trader One"
    url: "https://www.youtube.com/watch?v=..."
    start_offset_sec: 0
    duration_sec: 300
    enabled: true

  - id: trader_two
    name: "Trader Two"
    url: "https://www.youtube.com/watch?v=..."
    enabled: true

parallel:
  max_workers: 2       # concurrent streams
  executor: thread     # thread | process
```

| `executor` | When to use |
|------------|-------------|
| `thread` | Default. Shares one Whisper + EasyOCR load; best for GPU or limited RAM |
| `process` | Isolated workers with own model loads; better for multi-core CPU |

Tune `max_workers` to your hardware — each active stream uses significant CPU/RAM during ASR and OCR.

## Usage

Analyse all enabled streams in parallel:

```powershell
python main.py
```

Run specific streams only:

```powershell
python main.py --stream trader_one --stream trader_two
```

Single-stream override (CLI):

```powershell
python main.py --url "https://www.youtube.com/watch?v=..." --start 120 --duration 300
```

Control parallelism:

```powershell
python main.py --workers 4 --executor process
```

### CLI options

| Flag | Description |
|------|-------------|
| `--stream ID` | Process only this stream id (repeatable) |
| `--url` | Single-stream URL override |
| `--start` | Segment start offset (seconds, single-stream) |
| `--duration` | Segment length (seconds, single-stream) |
| `--batch-dir` | Batch output directory |
| `--workers` | Override `parallel.max_workers` |
| `--executor` | Override `parallel.executor` (`thread` \| `process`) |
| `--skip-download` | Reuse existing `segment.mp4` per stream |
| `--skip-media` | Skip audio/frame extraction |
| `--skip-whisper` | Reuse cached `transcript.json` |
| `--skip-ocr` | Reuse cached `ocr_results.json` |
| `--skip-gemini` | Build timelines only; no API call |
| `-v, --verbose` | Debug logging |

Re-run Gemini on a previous batch:

```powershell
python main.py --skip-download --skip-media --skip-whisper --skip-ocr --batch-dir output\20260613_120000
```

## Output

### Batch summary

[`output/trades_log.json`](output/trades_log.json) contains all streams from the latest run:

```json
{
  "batch_id": "20260613_120000",
  "extracted_at": "2026-06-13T12:00:00+00:00",
  "stream_count": 2,
  "success_count": 2,
  "failed_count": 0,
  "streams": [
    {
      "stream_id": "trader_one",
      "stream_name": "Trader One",
      "status": "success",
      "metadata": { "source_url": "...", "run_dir": "output/20260613_120000/trader_one" },
      "trades": [
        {
          "timestamp": "00:02:15",
          "index": "BANKNIFTY",
          "option_type": "CE",
          "strike_price": 48000,
          "action": "BUY",
          "confidence_score": 0.82,
          "stream_id": "trader_one"
        }
      ]
    }
  ]
}
```

### Per-stream artifacts

```
output/20260613_120000/
├── batch_summary.json
├── trader_one/
│   ├── segment.mp4
│   ├── audio.wav
│   ├── frames/
│   ├── transcript.json
│   ├── ocr_results.json
│   ├── timeline.json
│   ├── gemini_raw.txt
│   └── trades_log.json
└── trader_two/
    └── ...
```

## Project structure

```
Stream2Trade/
├── main.py                 # CLI orchestrator
├── config.yaml             # Multi-stream configuration
├── requirements.txt
└── stream2trade/
    ├── config.py           # Config loader
    ├── schemas.py          # Pydantic models
    ├── pipeline.py         # Single-stream pipeline
    ├── runner.py           # Parallel orchestration
    ├── models.py           # Shared Whisper/EasyOCR pool
    ├── ingest.py           # yt-dlp segment download
    ├── media.py            # ffmpeg audio + frame extraction
    ├── transcribe.py       # faster-whisper ASR
    ├── ocr.py              # EasyOCR + keyword filter
    ├── timeline.py         # ASR + OCR fusion
    └── extract.py          # Gemini structured extraction
```

## Limitations

- **Hinglish ASR** — Standard Whisper models do not romanize Hindi perfectly.
- **OCR noise** — Chat overlays and compressed video can produce false positives.
- **Gemini free tier** — Rate limits apply when many streams call Gemini concurrently.
- **Resource usage** — Parallel ASR/OCR is CPU/GPU intensive; start with `max_workers: 2`.
- **VOD segments** — Downloads time-bounded clips from published videos; true live capture is out of scope.

## Disclaimer

This project is an academic research prototype. Extracted trades are inferred from speech and on-screen text and may be incomplete or inaccurate. Do not use output for financial decisions without independent verification.

## License

Add your license here.

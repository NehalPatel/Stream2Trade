"""Parallel orchestration for multi-stream analysis."""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from stream2trade.config import AppConfig, StreamConfig, load_config
from stream2trade.pipeline import PipelineContext, PipelineOptions, run_stream_pipeline
from stream2trade.schemas import BatchTradesLog, StreamResult

logger = logging.getLogger(__name__)


def _process_worker(payload: dict) -> StreamResult:
    """
    Process-pool entry point. Each worker loads its own ML models (shared_models=False).
    """
    config = load_config(config_path=Path(payload["config_path"]))
    stream = StreamConfig.model_validate(payload["stream"])
    context = PipelineContext(
        batch_dir=Path(payload["batch_dir"]),
        stream=stream,
        options=PipelineOptions(
            skip_download=payload["skip_download"],
            skip_media=payload["skip_media"],
            skip_whisper=payload["skip_whisper"],
            skip_ocr=payload["skip_ocr"],
            skip_gemini=payload["skip_gemini"],
            shared_models=False,
        ),
    )
    return run_stream_pipeline(config, context)


def _build_process_payload(
    config_path: Path,
    batch_dir: Path,
    stream: StreamConfig,
    options: PipelineOptions,
) -> dict:
    return {
        "config_path": str(config_path),
        "batch_dir": str(batch_dir),
        "stream": stream.model_dump(),
        "skip_download": options.skip_download,
        "skip_media": options.skip_media,
        "skip_whisper": options.skip_whisper,
        "skip_ocr": options.skip_ocr,
        "skip_gemini": options.skip_gemini,
    }


def run_streams_parallel(
    config: AppConfig,
    streams: list[StreamConfig],
    batch_dir: Path,
    options: PipelineOptions,
    *,
    config_path: Path | None = None,
) -> BatchTradesLog:
    """
    Analyse multiple YouTube streams concurrently.

    thread executor: shares Whisper/EasyOCR across workers (lower RAM).
    process executor: one model load per worker (better CPU parallelism).
    """
    if not streams:
        raise ValueError("No streams to process. Add enabled streams to config.yaml.")

    batch_dir.mkdir(parents=True, exist_ok=True)
    batch_id = batch_dir.name
    max_workers = min(config.parallel.max_workers, len(streams))
    executor_type = config.parallel.executor

    logger.info(
        "Processing %d stream(s) in parallel (executor=%s, workers=%d)",
        len(streams),
        executor_type,
        max_workers,
    )

    results: list[StreamResult] = []

    if executor_type == "process":
        resolved_config_path = config_path or (config.project_root / "config.yaml")
        payloads = [
            _build_process_payload(resolved_config_path, batch_dir, stream, options)
            for stream in streams
        ]
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_process_worker, payload) for payload in payloads]
            for future in as_completed(futures):
                results.append(future.result())
    else:
        thread_options = PipelineOptions(
            skip_download=options.skip_download,
            skip_media=options.skip_media,
            skip_whisper=options.skip_whisper,
            skip_ocr=options.skip_ocr,
            skip_gemini=options.skip_gemini,
            shared_models=True,
        )
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(
                    run_stream_pipeline,
                    config,
                    PipelineContext(batch_dir=batch_dir, stream=stream, options=thread_options),
                ): stream
                for stream in streams
            }
            for future in as_completed(futures):
                results.append(future.result())

    results.sort(key=lambda item: item.stream_id)
    success_count = sum(1 for item in results if item.status == "success")
    failed_count = len(results) - success_count

    batch_log = BatchTradesLog(
        batch_id=batch_id,
        extracted_at=datetime.now(timezone.utc).isoformat(),
        stream_count=len(results),
        success_count=success_count,
        failed_count=failed_count,
        streams=results,
    )

    batch_summary_path = batch_dir / "batch_summary.json"
    batch_summary_path.write_text(batch_log.model_dump_json(indent=2), encoding="utf-8")
    logger.info(
        "Batch %s finished: %d/%d succeeded",
        batch_id,
        success_count,
        len(results),
    )
    return batch_log

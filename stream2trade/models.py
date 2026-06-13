"""Shared ML model pool for parallel stream analysis (thread executor)."""

from __future__ import annotations

import logging
import threading
from typing import Any

from stream2trade.config import AppConfig

logger = logging.getLogger(__name__)


def _resolve_device(device: str) -> tuple[str, str]:
    if device == "auto":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda", "float16"
        except ImportError:
            pass
        return "cpu", "int8"
    if device == "cuda":
        return "cuda", "float16"
    return "cpu", "int8"


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


class ModelPool:
    """
    Thread-safe singleton pool for Whisper and EasyOCR models.

    Used when parallel.executor=thread so multiple streams share one model
    load while serializing inference through per-model locks.
    """

    _instance: ModelPool | None = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self._whisper_model: Any = None
        self._ocr_reader: Any = None
        self._whisper_lock = threading.Lock()
        self._ocr_lock = threading.Lock()
        self._whisper_key: tuple[str, str, str] | None = None
        self._ocr_key: tuple[tuple[str, ...], bool] | None = None

    @classmethod
    def instance(cls) -> ModelPool:
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Release cached models (useful between test runs)."""
        with cls._instance_lock:
            cls._instance = None

    def get_whisper(self, config: AppConfig) -> Any:
        device, default_compute = _resolve_device(config.whisper.device)
        compute_type = config.whisper.compute_type
        if device == "cuda" and compute_type == "int8":
            compute_type = "float16"
        key = (config.whisper.model_size, device, compute_type)

        if self._whisper_model is None or self._whisper_key != key:
            with self._whisper_lock:
                if self._whisper_model is None or self._whisper_key != key:
                    try:
                        from faster_whisper import WhisperModel
                    except ImportError as exc:
                        raise ImportError(
                            "faster-whisper is not installed. "
                            "Run: python -m pip install -r requirements.txt"
                        ) from exc
                    logger.info(
                        "Loading shared Whisper model '%s' on %s (%s)",
                        config.whisper.model_size,
                        device,
                        compute_type,
                    )
                    self._whisper_model = WhisperModel(
                        config.whisper.model_size,
                        device=device,
                        compute_type=compute_type,
                    )
                    self._whisper_key = key
        return self._whisper_model

    def get_ocr_reader(self, config: AppConfig) -> Any:
        use_gpu = config.whisper.device == "cuda" or (
            config.whisper.device == "auto" and _cuda_available()
        )
        key = (tuple(config.ocr.languages), use_gpu)

        if self._ocr_reader is None or self._ocr_key != key:
            with self._ocr_lock:
                if self._ocr_reader is None or self._ocr_key != key:
                    try:
                        import easyocr
                    except ImportError as exc:
                        raise ImportError(
                            "easyocr is not installed. "
                            "Run: python -m pip install -r requirements.txt"
                        ) from exc
                    logger.info(
                        "Loading shared EasyOCR reader (languages=%s, gpu=%s)",
                        config.ocr.languages,
                        use_gpu,
                    )
                    self._ocr_reader = easyocr.Reader(config.ocr.languages, gpu=use_gpu)
                    self._ocr_key = key
        return self._ocr_reader

    @property
    def whisper_lock(self) -> threading.Lock:
        return self._whisper_lock

    @property
    def ocr_lock(self) -> threading.Lock:
        return self._ocr_lock

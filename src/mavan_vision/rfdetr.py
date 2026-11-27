"""RF-DETR adapter. This is the only module that knows RF-DETR/PyTorch APIs."""

from __future__ import annotations

import gc
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from rfdetr import RFDETRInference

from mavan_vision.model_lock import MODEL_LOCK

logger = logging.getLogger(__name__)


def get_model_class(size: str) -> type:
    """Resolve a supported RF-DETR model size in one place."""
    from rfdetr import RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall

    models = {
        "nano": RFDETRNano,
        "small": RFDETRSmall,
        "medium": RFDETRMedium,
        "large": RFDETRLarge,
    }
    try:
        return models[size.casefold()]
    except KeyError as exc:
        raise ValueError(f"Unsupported RF-DETR model size: {size!r}") from exc


class RFDETRDetector:
    """Own one RF-DETR model and expose it through the unified RFDETRInference API."""

    def __init__(
        self,
        model_class: type,
        device_name: str = "cuda:0",
        require_cuda: bool = True,
    ) -> None:
        self.device = torch.device(device_name)
        self._lock = MODEL_LOCK
        self._closed = False

        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                if require_cuda:
                    raise RuntimeError("CUDA is unavailable, but GPU inference is required.")
                logger.warning("CUDA is unavailable; using CPU.")
                self.device = torch.device("cpu")
            else:
                index = (
                    self.device.index
                    if self.device.index is not None
                    else torch.cuda.current_device()
                )
                if index >= torch.cuda.device_count():
                    raise ValueError(f"CUDA device cuda:{index} is not available.")
                self.device = torch.device(f"cuda:{index}")
                torch.cuda.set_device(self.device)
                logger.info("GPU: %s", torch.cuda.get_device_name(self.device))
                logger.info("CUDA runtime: %s", torch.version.cuda)
        elif require_cuda:
            raise ValueError("require_cuda=True requires a CUDA device.")

        logger.info("Loading %s on %s", model_class.__name__, self.device)
        self._model = model_class(device=self.device.type)
        # RFDETRInference borrows this live model; it does not duplicate weights.
        self._predictor = RFDETRInference(self._model)
        self.model_name = model_class.__name__
        logger.info("Model loaded.")

    @property
    def is_closed(self) -> bool:
        return self._closed

    @contextmanager
    def inference_session(self) -> Iterator[None]:
        with self._lock:
            self._ensure_open()
            yield

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("RF-DETR detector is closed.")

    def predict_frame(self, image_rgb: np.ndarray, threshold: float) -> Any:
        with self._lock:
            self._ensure_open()
            return self._predictor.predict(
                np.ascontiguousarray(image_rgb),
                threshold=threshold,
                include_source_image=False,
            )

    def iter_source_stream(
        self,
        source: str,
        threshold: float,
        batch_size: int = 1,
    ) -> Iterator[Any]:
        """Yield source frames lazily. The model lock is held only during each inference."""

        with self._lock:
            self._ensure_open()
            results = self._predictor.predict(
                source,
                threshold=threshold,
                stream=True,
                batch=batch_size,
                include_source_image=True,
            )

        iterator = iter(results)
        try:
            while True:
                with self._lock:
                    self._ensure_open()
                    try:
                        result = next(iterator)
                    except StopIteration:
                        break
                yield result
        finally:
            close = getattr(results, "close", None)
            if callable(close):
                close()

    def reset_peak_memory_stats(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            with self._lock:
                self._ensure_open()
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)

    def synchronize(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def peak_memory_allocated_gib(self) -> float:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return 0.0
        with self._lock:
            torch.cuda.synchronize(self.device)
            return torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._predictor = None
            self._model = None
            self._closed = True
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

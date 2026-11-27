"""Technology-independent image detection logic."""

from __future__ import annotations

import time
from collections.abc import Collection, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np


class ObjectDetector(Protocol):
    """The small interface required from an inference backend."""

    model_name: str
    device: Any

    def inference_session(self) -> AbstractContextManager[None]: ...
    def predict_frame(self, image_rgb: np.ndarray, threshold: float) -> Any: ...
    def iter_source_stream(
        self, source: str, threshold: float, batch_size: int = 1
    ) -> Iterator[Any]: ...
    def reset_peak_memory_stats(self) -> None: ...
    def synchronize(self) -> None: ...
    def peak_memory_allocated_gib(self) -> float: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "xyxy": list(self.box),
        }


@dataclass(frozen=True)
class ImageDetectionResult:
    detections: tuple[Detection, ...]
    image_width: int
    image_height: int
    elapsed_seconds: float
    inference_fps: float
    peak_gpu_memory_gib: float
    annotated_image: np.ndarray = field(repr=False, compare=False)

    @property
    def detection_count(self) -> int:
        return len(self.detections)


def normalize_classes(classes: Collection[str] | None) -> frozenset[str] | None:
    if classes is None:
        return None
    if isinstance(classes, str):
        raise TypeError("target_classes must be a collection of names, not a string.")
    normalized = frozenset(str(name).strip().casefold() for name in classes if str(name).strip())
    if not normalized:
        raise ValueError("Use None for all classes or provide at least one class name.")
    return normalized


def convert_detections(
    raw: Any,
    width: int,
    height: int,
    target_classes: Collection[str] | None = None,
) -> tuple[Detection, ...]:
    """Convert RF-DETR/Supervision output to simple application data."""

    names = raw.data.get("class_name")
    ids, confidences, boxes = raw.class_id, raw.confidence, raw.xyxy
    if names is None or ids is None or confidences is None or boxes is None:
        raise RuntimeError("Detector output is missing class names, IDs, confidences or boxes.")
    if not (len(names) == len(ids) == len(confidences) == len(boxes)):
        raise RuntimeError("Detector output arrays have different lengths.")

    selected = normalize_classes(target_classes)
    converted = []
    for name, class_id, confidence, box in zip(names, ids, confidences, boxes):
        name = str(name).strip()
        if selected is not None and name.casefold() not in selected:
            continue
        x1, y1, x2, y2 = np.rint(box).astype(int)
        x1, x2 = int(np.clip(x1, 0, width - 1)), int(np.clip(x2, 0, width - 1))
        y1, y2 = int(np.clip(y1, 0, height - 1)), int(np.clip(y2, 0, height - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        converted.append(Detection(int(class_id), name, float(confidence), (x1, y1, x2, y2)))
    return tuple(converted)


def annotate_image(
    image_bgr: np.ndarray,
    detections: tuple[Detection, ...],
    box_thickness: int = 2,
    font_scale: float = 0.6,
) -> np.ndarray:
    for item in detections:
        x1, y1, x2, y2 = item.box
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 255, 0), box_thickness)
        cv2.putText(
            image_bgr,
            f"{item.class_name}: {item.confidence:.0%}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return image_bgr


class ObjectDetectionService:
    """Runs image inference using an already-created detector."""

    def __init__(self, detector: ObjectDetector) -> None:
        self.detector = detector

    def detect(
        self,
        image_bgr: np.ndarray,
        threshold: float = 0.25,
        target_classes: Collection[str] | None = None,
        box_thickness: int = 2,
        font_scale: float = 0.6,
    ) -> ImageDetectionResult:
        if not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
            raise ValueError("image_bgr must be a non-empty NumPy image.")
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
            raise ValueError("image_bgr must be an HxWx3 uint8 BGR image.")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")
        if box_thickness < 1 or font_scale <= 0:
            raise ValueError("Invalid annotation settings.")

        selected_classes = normalize_classes(target_classes)
        height, width = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        with self.detector.inference_session():
            self.detector.reset_peak_memory_stats()
            started = time.perf_counter()
            raw = self.detector.predict_frame(image_rgb, threshold)
            self.detector.synchronize()
            elapsed = max(time.perf_counter() - started, 1e-9)
            peak_memory = self.detector.peak_memory_allocated_gib()

        detections = convert_detections(raw, width, height, selected_classes)
        annotated = annotate_image(image_bgr.copy(), detections, box_thickness, font_scale)
        return ImageDetectionResult(
            detections=detections,
            image_width=width,
            image_height=height,
            elapsed_seconds=elapsed,
            inference_fps=1.0 / elapsed,
            peak_gpu_memory_gib=peak_memory,
            annotated_image=annotated,
        )

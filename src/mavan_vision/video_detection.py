"""Video Object Detection. Uses the same detector as Image Object Detection."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from mavan_vision.config.paths import PROJECT_ROOT
from mavan_vision.object_detection import (
    ObjectDetector,
    annotate_image,
    convert_detections,
    normalize_classes,
)


class InferenceMode(str, Enum):
    FRAME_BY_FRAME = "frame"
    RFDETR_STREAM = "stream"


@dataclass(frozen=True)
class VideoDetectionConfig:
    source: str | Path
    inference_mode: InferenceMode = InferenceMode.FRAME_BY_FRAME
    confidence_threshold: float = 0.30
    target_classes: Collection[str] | None = None
    stream_resolution: str = "720p"
    capture_fps: int = 30
    stream_batch_size: int = 1
    camgear_logging: bool = True
    display: bool = True
    window_name: str = "Mavan Vision - Video Object Detection"

    def __post_init__(self) -> None:
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        if self.capture_fps < 1 or self.stream_batch_size < 1:
            raise ValueError("capture_fps and stream_batch_size must be >= 1.")
        normalize_classes(self.target_classes)


@dataclass(frozen=True)
class VideoDetectionSummary:
    processed_frames: int
    elapsed_seconds: float
    average_fps: float
    peak_gpu_memory_gib: float


def _resolve_source(source: str | Path) -> str:
    value = str(source).strip()
    if not value:
        raise ValueError("Video source cannot be empty.")
    if value.startswith(("http://", "https://", "rtsp://")):
        return value
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {path}")
    return str(path)


class VideoObjectDetectionService:
    """Runs video detection; detector/model lifetime belongs to the caller."""

    def __init__(self, detector: ObjectDetector, source_opener: Callable[..., Any]) -> None:
        self.detector = detector
        self.source_opener = source_opener

    def run(self, config: VideoDetectionConfig) -> VideoDetectionSummary:
        source = _resolve_source(config.source)
        classes = normalize_classes(config.target_classes)
        mode = InferenceMode(config.inference_mode)
        started = time.perf_counter()
        frame_count = 0
        fps_started = started
        fps_frames = 0
        display_fps = 0.0

        self.detector.reset_peak_memory_stats()
        try:
            if mode is InferenceMode.FRAME_BY_FRAME:
                capture = self.source_opener(
                    source,
                    stream_resolution=config.stream_resolution,
                    capture_fps=config.capture_fps,
                    logging=config.camgear_logging,
                )
                if capture is None:
                    raise RuntimeError("The video source could not be opened.")
                try:
                    while True:
                        frame = capture.read()
                        if frame is None:
                            break
                        frame_count, fps_frames, fps_started, display_fps = self._process_frame(
                            frame,
                            config,
                            classes,
                            frame_count,
                            fps_frames,
                            fps_started,
                            display_fps,
                        )
                        if config.display and self._should_stop():
                            break
                finally:
                    capture.stop()
            else:
                results = self.detector.iter_source_stream(
                    source, config.confidence_threshold, config.stream_batch_size
                )
                try:
                    for raw in results:
                        source_rgb = raw.metadata.get("source_image")
                        if source_rgb is None:
                            raise RuntimeError(
                                "RF-DETR stream did not return source_image metadata."
                            )
                        frame_bgr = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR)
                        frame_count, fps_frames, fps_started, display_fps = self._process_frame(
                            frame_bgr,
                            config,
                            classes,
                            frame_count,
                            fps_frames,
                            fps_started,
                            display_fps,
                            raw,
                        )
                        if config.display and self._should_stop():
                            break
                finally:
                    close = getattr(results, "close", None)
                    if callable(close):
                        close()
        finally:
            if config.display:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass
            self.detector.synchronize()

        elapsed = max(time.perf_counter() - started, 1e-9)
        return VideoDetectionSummary(
            processed_frames=frame_count,
            elapsed_seconds=elapsed,
            average_fps=frame_count / elapsed,
            peak_gpu_memory_gib=self.detector.peak_memory_allocated_gib(),
        )

    def _process_frame(
        self,
        frame_bgr: np.ndarray,
        config: VideoDetectionConfig,
        classes: frozenset[str] | None,
        frame_count: int,
        fps_frames: int,
        fps_started: float,
        display_fps: float,
        raw: Any | None = None,
    ) -> tuple[int, int, float, float]:
        if raw is None:
            image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            raw = self.detector.predict_frame(image_rgb, config.confidence_threshold)

        height, width = frame_bgr.shape[:2]
        detections = convert_detections(raw, width, height, classes)
        annotate_image(frame_bgr, detections)
        frame_count += 1
        fps_frames += 1
        now = time.perf_counter()
        if now - fps_started >= 1.0:
            display_fps = fps_frames / (now - fps_started)
            fps_frames, fps_started = 0, now

        if config.display:
            cv2.putText(
                frame_bgr,
                f"FPS: {display_fps:.1f} | Objects: {len(detections)} | Frame: {frame_count}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(config.window_name, frame_bgr)
        return frame_count, fps_frames, fps_started, display_fps

    @staticmethod
    def _should_stop() -> bool:
        # ESC or Q stops processing. waitKey is called once per displayed frame.
        key = cv2.waitKey(1) & 0xFF
        return key in (27, ord("q"))

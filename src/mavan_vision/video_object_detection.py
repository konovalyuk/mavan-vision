"""Unified Video Object Detection for local video files and YouTube.

Backends
--------
1. FRAME_BY_FRAME:
   CamGear obtains each frame. RF-DETR's model.predict() processes the frame.
   This mode gives the application direct control over frame acquisition.

2. RFDETR_STREAM:
   RFDETRInference.predict(source, stream=True) opens and decodes the source,
   yielding one result per frame. This mode delegates source reading to RF-DETR.

Both modes use the same model, class filter, annotation, FPS meter and cleanup.
"""

from __future__ import annotations

import os
import ssl
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Collection


# ---------------------------------------------------------------------------
# SSL configuration
# Must run before importing OpenCV and VidGear. This exposes Python's system
# OpenSSL trust-store paths to FFmpeg/related components without overriding
# certificate paths explicitly configured by the user.
# ---------------------------------------------------------------------------

def configure_ssl_defaults() -> None:
    """Expose the system OpenSSL trust store to FFmpeg and related libraries."""

    paths = ssl.get_default_verify_paths()

    if paths.openssl_cafile_env and paths.cafile:
        os.environ.setdefault(paths.openssl_cafile_env, paths.cafile)

    if paths.openssl_capath_env and paths.capath:
        os.environ.setdefault(paths.openssl_capath_env, paths.capath)


configure_ssl_defaults()


# Import third-party packages only after SSL defaults have been configured.
import cv2
import numpy as np
import torch
from rfdetr import RFDETRInference, RFDETRNano, RFDETRSmall
from vidgear.gears import CamGear


# ---------------------------------------------------------------------------
# Types and configuration
# ---------------------------------------------------------------------------

class SourceType(str, Enum):
    YOUTUBE = "youtube"
    FILE = "file"


class InferenceMode(str, Enum):
    FRAME_BY_FRAME = "frame"
    RFDETR_STREAM = "stream"


@dataclass(frozen=True)
class VideoDetectionConfig:
    """Runtime configuration; suitable for construction by a CLI or web UI."""

    source_type: SourceType
    inference_mode: InferenceMode
    model_class: type = RFDETRSmall

    youtube_url: str | None = None
    video_file: Path | None = None

    confidence_threshold: float = 0.30
    target_classes: Collection[str] | None = None

    # Used by CamGear in FRAME_BY_FRAME mode for YouTube sources.
    stream_resolution: str = "720p"
    capture_fps: int = 30
    camgear_logging: bool = True

    # Used by RFDETRInference.predict(..., stream=True).
    stream_batch_size: int = 1

    # Desktop UI. Set False when frames are consumed by a web/app callback.
    display: bool = True
    window_name: str = "RF-DETR - Video Object Detection"


@dataclass(frozen=True)
class FrameInfo:
    frame_index: int
    processing_fps: float
    detection_count: int


@dataclass(frozen=True)
class VideoDetectionSummary:
    processed_frames: int
    elapsed_seconds: float
    average_fps: float
    peak_gpu_memory_gib: float


@dataclass
class _Progress:
    processed_frames: int = 0


# A callback receives an annotated BGR frame and its metrics.
# Return True to request termination; return False/None to continue.
FrameCallback = Callable[[np.ndarray, FrameInfo], bool | None]


class _FPSMeter:
    """Calculate rolling processing FPS over approximately one-second windows."""

    def __init__(self) -> None:
        self._window_start = time.perf_counter()
        self._window_frames = 0
        self.value = 0.0

    def update(self) -> float:
        self._window_frames += 1
        now = time.perf_counter()
        elapsed = now - self._window_start

        if elapsed >= 1.0:
            self.value = self._window_frames / elapsed
            self._window_frames = 0
            self._window_start = now

        return self.value


def _normalize_target_classes(
    target_classes: Collection[str] | None,
) -> frozenset[str] | None:
    """None means no class filtering; a supplied collection enables filtering."""

    if target_classes is None:
        return None
    if isinstance(target_classes, str):
        raise TypeError(
            "target_classes must be a collection of class names, "
            "for example {'person'}, not a single string."
        )

    normalized = frozenset(
        str(class_name).strip().casefold()
        for class_name in target_classes
        if str(class_name).strip()
    )

    if not normalized:
        raise ValueError(
            "target_classes is empty. Use None to disable class filtering, "
            "or provide one or more class names (for example {'person', 'car'})."
        )

    return normalized


def _resolve_source(config: VideoDetectionConfig) -> str:
    """Validate and return the selected source as a string."""

    source_type = SourceType(config.source_type)

    if source_type == SourceType.YOUTUBE:
        if not config.youtube_url or not config.youtube_url.strip():
            raise ValueError("youtube_url must be provided for source_type='youtube'.")
        url = config.youtube_url.strip()
        if not url.startswith(("https://", "http://")):
            raise ValueError("youtube_url must be an HTTP or HTTPS URL.")
        return url

    if source_type == SourceType.FILE:
        if config.video_file is None:
            raise ValueError("video_file must be provided for source_type='file'.")

        path = Path(config.video_file).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        path = path.resolve()

        if not path.is_file():
            raise FileNotFoundError(f"Cannot find video file: {path}")

        return str(path)

    raise ValueError(f"Unsupported source type: {config.source_type!r}")


def _validate_config(config: VideoDetectionConfig) -> None:
    if not 0.0 <= config.confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between 0.0 and 1.0.")

    if config.stream_batch_size < 1:
        raise ValueError("stream_batch_size must be >= 1.")

    _normalize_target_classes(config.target_classes)
    _resolve_source(config)


def _open_camgear_source(
    config: VideoDetectionConfig,
    source: str,
):
    """Open the source through CamGear for manually controlled frame reading."""

    if SourceType(config.source_type) == SourceType.YOUTUBE:
        # STREAM_RESOLUTION applies to CamGear's yt-dlp Stream Mode.
        options = {
            "STREAM_RESOLUTION": config.stream_resolution,
            "CAP_PROP_FPS": config.capture_fps,
        }
        return CamGear(
            source=source,
            stream_mode=True,
            logging=config.camgear_logging,
            **options,
        ).start()

    # CamGear accepts local file paths with stream_mode=False.
    return CamGear(
        source=source,
        stream_mode=False,
        logging=config.camgear_logging,
    ).start()


def _annotate_frame(
    frame_bgr: np.ndarray,
    detections,
    target_classes: frozenset[str] | None,
) -> int:
    """Draw accepted detections onto frame_bgr; return the number drawn."""

    class_names = detections.data.get("class_name")
    if class_names is None:
        raise RuntimeError(
            "RF-DETR result does not contain detections.data['class_name']. "
            "Check that the selected model is a detection model."
        )

    height, width = frame_bgr.shape[:2]
    drawn_count = 0

    for box, confidence, class_name in zip(
        detections.xyxy,
        detections.confidence,
        class_names,
    ):
        class_name = str(class_name)

        if target_classes is not None and class_name.casefold() not in target_classes:
            continue

        x1, y1, x2, y2 = np.rint(box).astype(int)

        x1 = int(np.clip(x1, 0, width - 1))
        y1 = int(np.clip(y1, 0, height - 1))
        x2 = int(np.clip(x2, 0, width - 1))
        y2 = int(np.clip(y2, 0, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        color = (0, 255, 0)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)

        label = f"{class_name}: {float(confidence):.0%}"
        cv2.putText(
            frame_bgr,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

        drawn_count += 1

    return drawn_count


def _present_frame(
    frame_bgr: np.ndarray,
    info: FrameInfo,
    config: VideoDetectionConfig,
    on_frame: FrameCallback | None,
) -> bool:
    """Send a frame to a callback or display it with OpenCV."""

    cv2.putText(
        frame_bgr,
        (
            f"Processing FPS: {info.processing_fps:.1f} | "
            f"Objects: {info.detection_count} | Frame: {info.frame_index}"
        ),
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if on_frame is not None:
        return bool(on_frame(frame_bgr, info))

    if config.display:
        cv2.imshow(config.window_name, frame_bgr)
        key = cv2.waitKey(1) & 0xFF
        return key in (27, ord("q"))

    return False


def _run_frame_by_frame(
    config: VideoDetectionConfig,
    source: str,
    model,
    target_classes: frozenset[str] | None,
    fps_meter: _FPSMeter,
    progress: _Progress,
    on_frame: FrameCallback | None,
) -> None:
    """Use CamGear for frame acquisition and model.predict() for inference."""

    capture = None

    try:
        capture = _open_camgear_source(config, source)
        if capture is None:
            raise RuntimeError("CamGear could not initialize the selected source.")

        while True:
            frame_bgr = capture.read()
            if frame_bgr is None:
                break

            if not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # Single-frame inference: the source frame is already held by us,
            # so do not attach another copy to the detections metadata.
            detections = model.predict(
                frame_rgb,
                threshold=config.confidence_threshold,
                include_source_image=False,
            )

            detection_count = _annotate_frame(
                frame_bgr,
                detections,
                target_classes,
            )

            progress.processed_frames += 1
            processing_fps = fps_meter.update()
            info = FrameInfo(
                frame_index=progress.processed_frames,
                processing_fps=processing_fps,
                detection_count=detection_count,
            )

            if _present_frame(frame_bgr, info, config, on_frame):
                break

    finally:
        if capture is not None:
            capture.stop()



def _run_rfdetr_stream(
    config: VideoDetectionConfig,
    source: str,
    predictor: RFDETRInference,
    target_classes: frozenset[str] | None,
    fps_meter: _FPSMeter,
    progress: _Progress,
    on_frame: FrameCallback | None,
) -> None:
    """Let RFDETRInference read/decode the source and yield frames lazily."""

    results = None

    try:
        results = predictor.predict(
            source,
            threshold=config.confidence_threshold,
            stream=True,
            batch=config.stream_batch_size,
            include_source_image=True,
        )

        for detections in results:
            # RF-DETR stores the original source frame as uint8 RGB when
            # include_source_image=True. OpenCV drawing expects BGR.
            source_rgb = detections.metadata.get("source_image")
            if source_rgb is None:
                raise RuntimeError(
                    "RF-DETR did not return metadata['source_image']; "
                    "include_source_image must remain True for display."
                )

            frame_bgr = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR)
            detection_count = _annotate_frame(
                frame_bgr,
                detections,
                target_classes,
            )

            progress.processed_frames += 1
            processing_fps = fps_meter.update()
            info = FrameInfo(
                frame_index=progress.processed_frames,
                processing_fps=processing_fps,
                detection_count=detection_count,
            )

            if _present_frame(frame_bgr, info, config, on_frame):
                break

    finally:
        if results is not None:
            close = getattr(results, "close", None)
            if callable(close):
                close()



def run_video_object_detection(
    config: VideoDetectionConfig,
    on_frame: FrameCallback | None = None,
) -> VideoDetectionSummary:
    """Run Video Object Detection and return processing statistics.

    For a desktop program, leave ``on_frame=None`` and set ``display=True``.
    A web application can set ``display=False`` and supply ``on_frame`` to
    forward annotated BGR frames to its own UI/streaming layer.
    """

    _validate_config(config)
    source = _resolve_source(config)
    target_classes = _normalize_target_classes(config.target_classes)
    source_type = SourceType(config.source_type)
    inference_mode = InferenceMode(config.inference_mode)

    # Explicit CUDA initialization, as requested. This application is
    # intentionally configured for GPU inference rather than silent CPU fallback.
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. This script is configured for GPU inference."
        )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"CUDA Runtime: {torch.version.cuda}")

    print(f"Source type: {source_type.value}")
    print(f"Inference mode: {inference_mode.value}")
    print(f"Source: {source}")
    print(f"Model: {config.model_class.__name__}")
    print(f"Confidence threshold: {config.confidence_threshold:.2f}")
    print(
        "Target classes: "
        f"{sorted(target_classes) if target_classes is not None else 'ALL'}"
    )

    model = None
    predictor = None
    progress = _Progress()
    fps_meter = _FPSMeter()
    processing_started_at: float | None = None
    gpu_stats_ready = False
    peak_memory_gib = 0.0

    try:
        # Load one model. RFDETRInference wraps this same model for source-level
        # streaming; it does not require a second model instance.
        model = config.model_class(device="cuda")
        predictor = RFDETRInference(model)
        print("Model loaded successfully!")

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        gpu_stats_ready = True

        # Exclude model download/initialization time from processing FPS.
        processing_started_at = time.perf_counter()
        fps_meter = _FPSMeter()

        if inference_mode == InferenceMode.FRAME_BY_FRAME:
            _run_frame_by_frame(
                config,
                source,
                model,
                target_classes,
                fps_meter,
                progress,
                on_frame,
            )
        elif inference_mode == InferenceMode.RFDETR_STREAM:
            _run_rfdetr_stream(
                config,
                source,
                predictor,
                target_classes,
                fps_meter,
                progress,
                on_frame,
            )
        else:
            raise ValueError(f"Unsupported inference mode: {inference_mode!r}")

    finally:
        # Cleanup is performed for normal completion, keyboard exit and errors.
        if config.display and on_frame is None:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                # A headless OpenCV build may not provide GUI window support.
                pass

        ended_at = time.perf_counter()
        elapsed_seconds = (
            max(ended_at - processing_started_at, 1e-9)
            if processing_started_at is not None
            else 0.0
        )
        average_fps = (
            progress.processed_frames / elapsed_seconds
            if elapsed_seconds > 0.0
            else 0.0
        )

        if gpu_stats_ready:
            try:
                torch.cuda.synchronize(device)
                peak_memory_gib = (
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                )
            except RuntimeError as exc:
                print(f"Could not read peak GPU memory: {exc}")

        print(f"\nProcessed frames: {progress.processed_frames}")
        print(f"Processing time: {elapsed_seconds:.2f} seconds")
        print(f"Average processing FPS: {average_fps:.2f}")
        if gpu_stats_ready:
            print(f"Peak GPU memory allocated: {peak_memory_gib:.2f} GiB")

    return VideoDetectionSummary(
        processed_frames=progress.processed_frames,
        elapsed_seconds=elapsed_seconds,
        average_fps=average_fps,
        peak_gpu_memory_gib=peak_memory_gib,
    )


# ---------------------------------------------------------------------------
# User configuration
# Change these values in main(); a web application can construct
# VideoDetectionConfig directly and call run_video_object_detection().
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

SOURCE_TYPE = SourceType.YOUTUBE        # SourceType.YOUTUBE or SourceType.FILE
INFERENCE_MODE = InferenceMode.FRAME_BY_FRAME  # FRAME_BY_FRAME or RFDETR_STREAM

YOUTUBE_URL = "https://www.youtube.com/watch?v=zMCea32gpmg"
VIDEO_FILE_PATH = BASE_DIR / "video" / "video1.mp4"

MODEL_CLASS = RFDETRNano  # Change to RFDETRNano/RFDETRSmall if VRAM is insufficient.
CONFIDENCE_THRESHOLD = 0.30

# None = no class filtering (all classes returned by the COCO model).
# Examples: {"person"}, {"car"}, {"person", "car"}.
TARGET_CLASSES: set[str] | None = None

STREAM_RESOLUTION = "720p"  # CamGear YouTube setting; frame-by-frame mode only.
CAPTURE_FPS = 30             # CamGear capture property; not a guarantee of inference FPS.
STREAM_BATCH_SIZE = 1        # Conservative setting for the 4 GB Quadro P1000.
DISPLAY = True
CAMGEAR_LOGGING = True


def main() -> VideoDetectionSummary:
    """Desktop entry point. A web UI can replace this function."""

    config = VideoDetectionConfig(
        source_type=SOURCE_TYPE,
        inference_mode=INFERENCE_MODE,
        model_class=MODEL_CLASS,
        youtube_url=YOUTUBE_URL,
        video_file=VIDEO_FILE_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        target_classes=TARGET_CLASSES,
        stream_resolution=STREAM_RESOLUTION,
        capture_fps=CAPTURE_FPS,
        stream_batch_size=STREAM_BATCH_SIZE,
        display=DISPLAY,
        camgear_logging=CAMGEAR_LOGGING,
    )

    return run_video_object_detection(config)


if __name__ == "__main__":
    main()

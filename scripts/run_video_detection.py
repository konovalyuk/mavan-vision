"""Run video detection locally. Edit USER CONFIGURATION and execute this file."""

import logging

from mavan_vision.video_source import open_camgear_source
from mavan_vision.config.paths import SAMPLE_VIDEOS_DIR
from mavan_vision.rfdetr import RFDETRDetector, get_model_class
from mavan_vision.video_detection import (
    InferenceMode,
    VideoDetectionConfig,
    VideoObjectDetectionService,
)

# USER CONFIGURATION
# VIDEO_SOURCE = SAMPLE_VIDEOS_DIR / "video1.mp4"  # Or a YouTube/RTSP URL
VIDEO_SOURCE = "https://www.youtube.com/watch?v=zMCea32gpmg"
# Choose inference strategy: FRAME_BY_FRAME or RFDETR_STREAM
INFERENCE_MODE = InferenceMode.FRAME_BY_FRAME
MODEL_SIZE = "small"                            # nano, small, medium or large
CONFIDENCE_THRESHOLD = 0.30
TARGET_CLASSES: set[str] | None = None           # None = all classes
STREAM_RESOLUTION = "720p"                      # CamGear frame mode only
CAPTURE_FPS = 30
STREAM_BATCH_SIZE = 1                            # RFDETR_STREAM mode
DEVICE_NAME = "cuda:0"
REQUIRE_CUDA = True
DISPLAY = True


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    model_class = get_model_class(MODEL_SIZE)
    detector = RFDETRDetector(model_class, DEVICE_NAME, REQUIRE_CUDA)
    try:
        service = VideoObjectDetectionService(detector, open_camgear_source)
        result = service.run(
            VideoDetectionConfig(
                source=VIDEO_SOURCE,
                inference_mode=INFERENCE_MODE,
                confidence_threshold=CONFIDENCE_THRESHOLD,
                target_classes=TARGET_CLASSES,
                stream_resolution=STREAM_RESOLUTION,
                capture_fps=CAPTURE_FPS,
                stream_batch_size=STREAM_BATCH_SIZE,
                display=DISPLAY,
            )
        )
        print(f"Model: {detector.model_name}")
        print(f"Processed frames: {result.processed_frames}")
        print(f"Elapsed: {result.elapsed_seconds:.2f}s")
        print(f"Average FPS: {result.average_fps:.2f}")
        print(f"Peak GPU memory: {result.peak_gpu_memory_gib:.2f} GiB")
    finally:
        detector.close()


if __name__ == "__main__":
    main()

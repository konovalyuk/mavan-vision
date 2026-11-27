from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mavan_vision.video_detection import (
    InferenceMode,
    VideoDetectionConfig,
    VideoObjectDetectionService,
)


class FakeDetector:
    def __init__(self):
        self.calls = 0

    @contextmanager
    def inference_session(self):
        yield

    def predict_frame(self, image_rgb, threshold):
        self.calls += 1
        return SimpleNamespace(
            data={"class_name": ["person"]},
            class_id=np.array([0]),
            confidence=np.array([0.9]),
            xyxy=np.array([[1, 1, 8, 8]]),
        )

    def iter_source_stream(self, source, threshold, batch_size):
        rgb = np.zeros((10, 10, 3), np.uint8)
        yield SimpleNamespace(
            metadata={"source_image": rgb},
            data={"class_name": ["person"]},
            class_id=np.array([0]),
            confidence=np.array([0.9]),
            xyxy=np.array([[1, 1, 8, 8]]),
        )

    def reset_peak_memory_stats(self):
        pass

    def synchronize(self):
        pass

    def peak_memory_allocated_gib(self):
        return 0.0


class FakeCapture:
    def __init__(self):
        self.frames = [np.zeros((10, 10, 3), np.uint8), None]
        self.stopped = False

    def read(self):
        return self.frames.pop(0)

    def stop(self):
        self.stopped = True


def test_frame_by_frame_uses_injected_video_source(tmp_path: Path):
    video = tmp_path / "sample.mp4"
    video.touch()
    detector = FakeDetector()
    capture = FakeCapture()
    service = VideoObjectDetectionService(detector, lambda *args, **kwargs: capture)

    result = service.run(VideoDetectionConfig(source=video, display=False))

    assert result.processed_frames == 1
    assert detector.calls == 1
    assert capture.stopped


def test_rfdetr_stream_processes_source_images(tmp_path: Path):
    video = tmp_path / "sample.mp4"
    video.touch()
    detector = FakeDetector()
    service = VideoObjectDetectionService(detector, lambda *args, **kwargs: None)

    result = service.run(
        VideoDetectionConfig(
            source=video,
            inference_mode=InferenceMode.RFDETR_STREAM,
            display=False,
        )
    )

    assert result.processed_frames == 1
    assert detector.calls == 0

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from mavan_vision.object_detection import ObjectDetectionService


class FakeDetector:
    model_name = "FakeModel"
    device = "cpu"

    def __init__(self):
        self.reset_count = 0

    @contextmanager
    def inference_session(self):
        yield

    def predict_frame(self, image_rgb, threshold):
        assert image_rgb.shape == (20, 30, 3)
        assert threshold == 0.4
        return SimpleNamespace(
            data={"class_name": ["person", "car"]},
            class_id=np.array([0, 1]),
            confidence=np.array([0.95, 0.80]),
            xyxy=np.array([[1.2, 2.2, 10.1, 15.8], [12, 3, 25, 18]]),
        )

    def reset_peak_memory_stats(self):
        self.reset_count += 1

    def synchronize(self):
        pass

    def peak_memory_allocated_gib(self):
        return 0.0

    def close(self):
        pass


def test_image_detection_filters_and_annotates():
    detector = FakeDetector()
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    result = ObjectDetectionService(detector).detect(image, 0.4, {"PERSON"})

    assert result.detection_count == 1
    assert result.detections[0].class_name == "person"
    assert result.detections[0].box == (1, 2, 10, 16)
    assert result.annotated_image.shape == image.shape
    assert detector.reset_count == 1


def test_empty_class_filter_is_rejected():
    detector = FakeDetector()
    with pytest.raises(ValueError):
        ObjectDetectionService(detector).detect(np.zeros((10, 10, 3), np.uint8), target_classes=set())

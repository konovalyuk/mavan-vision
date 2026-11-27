import importlib
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
from fastapi.testclient import TestClient


class FakeModelClass:
    pass


class FakeRFDETRInference:
    def __init__(self, model):
        self.model = model


class FakeDetector:
    model_name = "FakeModel"
    device = "cpu"
    is_closed = False
    closed = False

    def __init__(self, **kwargs):
        self.__class__.closed = False
        self.__class__.is_closed = False

    @contextmanager
    def inference_session(self):
        yield

    def predict_frame(self, image_rgb, threshold):
        return SimpleNamespace(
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

    def close(self):
        self.__class__.closed = True
        self.__class__.is_closed = True


def test_fastapi_loads_model_once_and_reuses_it(monkeypatch):
    fake_rfdetr = ModuleType("rfdetr")
    fake_rfdetr.RFDETRNano = FakeModelClass
    fake_rfdetr.RFDETRSmall = FakeModelClass
    fake_rfdetr.RFDETRMedium = FakeModelClass
    fake_rfdetr.RFDETRLarge = FakeModelClass
    fake_rfdetr.RFDETRInference = FakeRFDETRInference
    monkeypatch.setitem(sys.modules, "rfdetr", fake_rfdetr)

    import main
    importlib.reload(main)
    monkeypatch.setattr(main, "get_model_class", lambda size: FakeModelClass)
    monkeypatch.setattr(main, "RFDETRDetector", FakeDetector)

    image = np.zeros((12, 12, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok

    with TestClient(main.app) as client:
        health = client.get("/api/v1/health")
        assert health.json()["status"] == "ok"

        response = client.post(
            "/api/v1/objects/detect-image",
            files={"file": ("test.jpg", encoded.tobytes(), "image/jpeg")},
            data={"confidence_threshold": "0.25"},
        )
        assert response.status_code == 200
        assert response.json()["detection_count"] == 1
        assert response.json()["detections"][0]["class_name"] == "person"
        assert response.json()["annotated_image_base64"]

    assert FakeDetector.closed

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


class FakeObjectDetector:
    model_name = "FakeRFDETR"
    device = "cpu"
    is_closed = False

    def __init__(self, **kwargs):
        pass

    @contextmanager
    def inference_session(self):
        yield

    def close(self):
        self.is_closed = True


class FakeFaceBackend:
    created = 0
    closed = 0

    def __init__(self, config):
        type(self).created += 1

    def detect_faces(self, image):
        return []

    def extract_embedding(self, image):
        return np.ones(512, dtype=np.float32)

    def close(self):
        type(self).closed += 1


def test_face_api_initializes_backend_once_and_closes_it(monkeypatch, tmp_path):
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
    monkeypatch.setattr(main, "RFDETRDetector", FakeObjectDetector)

    import mavan_vision.api.routes as routes
    monkeypatch.setattr(routes, "FaceXLibBackend", FakeFaceBackend)
    monkeypatch.setattr(main.settings, "face_gallery_path", tmp_path / "gallery.sqlite3")
    FakeFaceBackend.created = 0
    FakeFaceBackend.closed = 0

    ok, encoded = cv2.imencode(".jpg", np.zeros((12, 12, 3), dtype=np.uint8))
    assert ok
    with TestClient(main.app) as client:
        stats = client.get("/api/v1/faces/gallery")
        assert stats.status_code == 200
        assert stats.json() == {"people": 0, "samples": 0}
        assert FakeFaceBackend.created == 0  # Gallery stats must not load a GPU model.

        for _ in range(2):
            response = client.post(
                "/api/v1/faces/detect-image",
                files={"file": ("face.jpg", encoded.tobytes(), "image/jpeg")},
            )
            assert response.status_code == 200
            assert response.json()["face_count"] == 0
        assert FakeFaceBackend.created == 1

    assert FakeFaceBackend.closed == 1

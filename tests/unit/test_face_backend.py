import importlib
import sys
from types import ModuleType

import numpy as np
import pytest
import torch


def _package(name):
    module = ModuleType(name)
    module.__path__ = []
    return module


def test_facexlib_backend_loads_arcface_lazily(monkeypatch, tmp_path):
    calls = {"retinaface": 0, "arcface": 0, "weights": 0}

    class FakeRetinaFace:
        reference = np.zeros((5, 2), dtype=np.float32)

        def detect_faces(self, image, **kwargs):
            points = np.array(
                [[5, 5], [15, 5], [10, 10], [6, 15], [14, 15]], dtype=np.float32
            ).reshape(-1)
            return [np.concatenate(([2, 2, 18, 18, 0.99], points))]

    def init_detection_model(*args, **kwargs):
        calls["retinaface"] += 1
        return FakeRetinaFace()

    def warp_and_crop_face(*args, **kwargs):
        return np.zeros((112, 112, 3), dtype=np.uint8)

    class FakeBackbone(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            calls["arcface"] += 1

        def forward(self, tensor):
            output = torch.zeros((1, 512), device=tensor.device)
            output[:, 0] = 1.0
            return output

    facexlib = _package("facexlib")
    detection = _package("facexlib.detection")
    detection.init_detection_model = init_detection_model
    align = ModuleType("facexlib.detection.align_trans")
    align.warp_and_crop_face = warp_and_crop_face
    recognition = _package("facexlib.recognition")
    arcface = ModuleType("facexlib.recognition.arcface_arch")
    arcface.Backbone = FakeBackbone
    utils = ModuleType("facexlib.utils")

    def load_file_from_url(**kwargs):
        calls["weights"] += 1
        return "fake-weights.pth"

    utils.load_file_from_url = load_file_from_url
    for name, module in {
        "facexlib": facexlib,
        "facexlib.detection": detection,
        "facexlib.detection.align_trans": align,
        "facexlib.recognition": recognition,
        "facexlib.recognition.arcface_arch": arcface,
        "facexlib.utils": utils,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {})
    import mavan_vision.face_backend as backend_module
    importlib.reload(backend_module)

    backend = backend_module.FaceXLibBackend(
        backend_module.FaceBackendConfig(
            device_name="cpu",
            require_cuda=False,
            cache_dir=tmp_path,
        )
    )
    assert calls == {"retinaface": 1, "arcface": 0, "weights": 0}

    faces = backend.detect_faces(np.zeros((20, 20, 3), dtype=np.uint8))
    assert len(faces) == 1
    assert faces[0].bbox == (2, 2, 18, 18)
    assert calls["arcface"] == 0

    embedding = backend.extract_embedding(faces[0].aligned_face_bgr)
    assert embedding.shape == (512,)
    assert np.linalg.norm(embedding) == pytest.approx(1.0)
    assert calls == {"retinaface": 1, "arcface": 1, "weights": 1}

    backend.close()
    backend.close()
    with pytest.raises(RuntimeError, match="closed"):
        backend.detect_faces(np.zeros((20, 20, 3), dtype=np.uint8))

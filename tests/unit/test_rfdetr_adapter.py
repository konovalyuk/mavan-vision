import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np


def test_adapter_uses_one_model_and_unified_predictor(monkeypatch):
    calls = []

    class FakeModel:
        def __init__(self, device):
            calls.append(("model", device))

    class FakeInference:
        def __init__(self, model):
            calls.append(("inference", model))
            self.model = model

        def predict(self, source, **kwargs):
            calls.append(("predict", source, kwargs))
            if kwargs.get("stream"):
                return iter(["frame-1"])
            return "image-result"

    fake_rfdetr = ModuleType("rfdetr")
    fake_rfdetr.RFDETRInference = FakeInference
    monkeypatch.setitem(sys.modules, "rfdetr", fake_rfdetr)

    import mavan_vision.rfdetr as adapter
    importlib.reload(adapter)

    detector = adapter.RFDETRDetector(FakeModel, device_name="cpu", require_cuda=False)
    assert detector.predict_frame(np.zeros((4, 4, 3), np.uint8), 0.3) == "image-result"
    assert list(detector.iter_source_stream("sample.mp4", 0.3, 1)) == ["frame-1"]
    detector.close()

    assert [call[0] for call in calls].count("model") == 1
    assert [call[0] for call in calls].count("inference") == 1
    assert calls[2][2]["include_source_image"] is False
    assert calls[3][2]["stream"] is True

"""FaceXLib/PyTorch implementation of the Face Analysis model boundary."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from mavan_vision.face_analysis import FaceDetection
from mavan_vision.model_lock import MODEL_LOCK

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceBackendConfig:
    device_name: str = "cuda:0"
    require_cuda: bool = True
    detector_name: str = "retinaface_resnet50"
    detector_confidence: float = 0.80
    detector_nms_threshold: float = 0.40
    max_detection_side: int = 1600
    cache_dir: Path = Path.home() / ".cache" / "mavan-vision" / "face-analysis"

    def __post_init__(self) -> None:
        if not 0 <= self.detector_confidence <= 1:
            raise ValueError("detector_confidence must be between 0 and 1.")
        if not 0 <= self.detector_nms_threshold <= 1:
            raise ValueError("detector_nms_threshold must be between 0 and 1.")
        if self.max_detection_side < 1:
            raise ValueError("max_detection_side must be positive.")


class FaceXLibBackend:
    """RetinaFace detection and lazy ArcFace embedding extraction."""

    ARCFACE_WEIGHTS_URL = (
        "https://github.com/xinntao/facexlib/releases/download/v0.1.0/"
        "recognition_arcface_ir_se50.pth"
    )
    INPUT_SIZE = 112
    EMBEDDING_SIZE = 512

    def __init__(self, config: FaceBackendConfig) -> None:
        from facexlib.detection import init_detection_model

        self.config = config
        self.device = self._select_device(config.device_name, config.require_cuda)
        self._lock = MODEL_LOCK
        self._recognizer = None
        self._closed = False
        self.config.cache_dir.expanduser().mkdir(parents=True, exist_ok=True)

        logger.info("Loading RetinaFace model %s on %s", config.detector_name, self.device)
        with self._lock:
            self._detector = init_detection_model(
                config.detector_name,
                half=False,
                device=self.device,
                model_rootpath=str(config.cache_dir.expanduser()),
            )
        self._reference_landmarks = self._detector.reference
        logger.info("RetinaFace is ready; ArcFace will load when first needed.")

    @staticmethod
    def _select_device(device_name: str, require_cuda: bool) -> torch.device:
        device = torch.device(device_name)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                if require_cuda:
                    raise RuntimeError(
                        "CUDA is unavailable, but Face Analysis requires GPU inference."
                    )
                logger.warning("CUDA is unavailable; using CPU for Face Analysis.")
                return torch.device("cpu")
            index = device.index if device.index is not None else torch.cuda.current_device()
            if index >= torch.cuda.device_count():
                raise RuntimeError(
                    f"Requested {device}, but only {torch.cuda.device_count()} CUDA device(s) exist."
                )
            device = torch.device(f"cuda:{index}")
            torch.cuda.set_device(device)
        elif require_cuda:
            raise ValueError("require_cuda=True requires a CUDA device.")
        return device

    @torch.inference_mode()
    def detect_faces(self, image_bgr: np.ndarray) -> list[FaceDetection]:
        from facexlib.detection.align_trans import warp_and_crop_face

        if (
            image_bgr is None
            or image_bgr.size == 0
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
        ):
            raise ValueError("Expected a non-empty three-channel BGR image.")

        with self._lock:
            self._ensure_open()
            original_height, original_width = image_bgr.shape[:2]
            scale = min(
                1.0,
                self.config.max_detection_side / float(max(original_height, original_width)),
            )
            if scale < 1.0:
                height, width = image_bgr.shape[:2]
                detection_image = cv2.resize(
                    image_bgr,
                    (max(1, round(width * scale)), max(1, round(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                detection_image = image_bgr

            raw = self._detector.detect_faces(
                detection_image,
                conf_threshold=self.config.detector_confidence,
                nms_threshold=self.config.detector_nms_threshold,
                use_origin_size=True,
            )
            if raw is None or len(raw) == 0:
                return []

            inverse_scale = 1.0 / scale
            faces = []
            for row in raw:
                values = np.asarray(row, dtype=np.float32)
                x1, y1, x2, y2 = values[:4] * inverse_scale
                landmarks = values[5:15].reshape(5, 2) * inverse_scale
                x1 = int(np.clip(round(float(x1)), 0, original_width - 1))
                y1 = int(np.clip(round(float(y1)), 0, original_height - 1))
                x2 = int(np.clip(round(float(x2)), 0, original_width - 1))
                y2 = int(np.clip(round(float(y2)), 0, original_height - 1))
                if x2 <= x1 or y2 <= y1:
                    continue

                aligned = warp_and_crop_face(
                    image_bgr,
                    landmarks,
                    self._reference_landmarks,
                    crop_size=(self.INPUT_SIZE, self.INPUT_SIZE),
                )
                if aligned is None or aligned.size == 0:
                    continue
                faces.append(
                    FaceDetection(
                        bbox=(x1, y1, x2, y2),
                        confidence=float(values[4]),
                        landmarks=landmarks.astype(np.float32),
                        aligned_face_bgr=aligned,
                    )
                )
            return faces

    @torch.inference_mode()
    def extract_embedding(self, aligned_face_bgr: np.ndarray) -> np.ndarray:
        from facexlib.recognition.arcface_arch import Backbone
        from facexlib.utils import load_file_from_url

        with self._lock:
            self._ensure_open()
            if aligned_face_bgr is None or aligned_face_bgr.size == 0:
                raise ValueError("Aligned face image is empty.")
            if aligned_face_bgr.shape[:2] != (self.INPUT_SIZE, self.INPUT_SIZE):
                aligned_face_bgr = cv2.resize(
                    aligned_face_bgr,
                    (self.INPUT_SIZE, self.INPUT_SIZE),
                    interpolation=cv2.INTER_LINEAR,
                )

            if self._recognizer is None:
                logger.info("Loading ArcFace IR-SE50 on %s", self.device)
                weights_path = load_file_from_url(
                    url=self.ARCFACE_WEIGHTS_URL,
                    model_dir="facexlib/weights",
                    progress=True,
                    file_name="recognition_arcface_ir_se50.pth",
                    save_dir=str(self.config.cache_dir.expanduser()),
                )
                recognizer = Backbone(num_layers=50, drop_ratio=0.6, mode="ir_se")
                state = torch.load(weights_path, map_location="cpu", weights_only=True)
                recognizer.load_state_dict(state, strict=True)
                recognizer.to(self.device).eval()
                self._recognizer = recognizer

            # The FaceXLib checkpoint expects BGR pixels scaled to [-1, 1].
            face = (aligned_face_bgr.astype(np.float32) - 127.5) / 127.5
            tensor = torch.from_numpy(face).permute(2, 0, 1).unsqueeze(0).to(self.device)
            embedding = F.normalize(self._recognizer(tensor), p=2, dim=1)
            vector = embedding.squeeze(0).cpu().numpy().astype(np.float32)
            if vector.size != self.EMBEDDING_SIZE:
                raise RuntimeError(
                    f"ArcFace returned {vector.size} values; expected {self.EMBEDDING_SIZE}."
                )
            return vector

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("FaceXLib backend is closed.")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._recognizer = None
            self._detector = None
            self._closed = True
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

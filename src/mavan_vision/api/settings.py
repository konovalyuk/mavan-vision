"""Small environment-backed settings object for the HTTP API."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from mavan_vision.config.paths import (
    FACE_GALLERY_PATH,
    FACE_MODEL_CACHE_DIR,
    PROJECT_ROOT,
)


class ApiSettings(BaseSettings):
    app_name: str = "Mavan Vision API"
    api_prefix: str = "/api/v1"
    model_size: Literal["nano", "small", "medium", "large"] = "small"
    device_name: str = "cuda:0"
    require_cuda: bool = True
    default_confidence_threshold: float = Field(0.25, ge=0, le=1)
    max_upload_size_mb: int = Field(15, ge=1, le=500)
    max_image_pixels: int = Field(20_000_000, ge=1_000_000)
    jpeg_quality: int = Field(90, ge=50, le=100)

    face_detector_name: str = "retinaface_resnet50"
    face_detector_confidence: float = Field(0.80, ge=0, le=1)
    face_detector_nms_threshold: float = Field(0.40, ge=0, le=1)
    face_max_detection_side: int = Field(1600, ge=320, le=4096)
    face_similarity_threshold: float = Field(0.50, ge=-1, le=1)
    face_recognition_model_id: str = "facexlib_arcface_ir_se50_v1"
    face_gallery_path: Path = FACE_GALLERY_PATH
    face_model_cache_dir: Path = FACE_MODEL_CACHE_DIR

    model_config = SettingsConfigDict(
        env_prefix="MAVAN_VISION_",
        env_file=PROJECT_ROOT / ".env",
        extra="ignore",
    )


settings = ApiSettings()

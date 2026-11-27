"""HTTP endpoints. Shared model services are owned by the root main.py lifespan."""

from __future__ import annotations

import base64
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from mavan_vision.face_analysis import FaceAnalysisService, decode_image_bytes
from mavan_vision.face_backend import FaceBackendConfig, FaceXLibBackend
from mavan_vision.face_gallery import SQLiteFaceGallery

router = APIRouter(tags=["Mavan Vision"])
SUPPORTED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}


class DetectionItem(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    xyxy: list[int]


class ImageDetectionResponse(BaseModel):
    image_width: int
    image_height: int
    detection_count: int
    detections: list[DetectionItem]
    elapsed_seconds: float
    inference_fps: float
    peak_gpu_memory_gib: float
    annotated_image_base64: str | None = None


@router.get("/health")
def health(request: Request) -> dict[str, str]:
    detector = getattr(request.app.state, "detector", None)
    if detector is None or detector.is_closed:
        return {"status": "not_ready", "model": "unavailable", "device": "unavailable"}
    return {"status": "ok", "model": detector.model_name, "device": str(detector.device)}


async def _read_image(file: UploadFile, request: Request) -> np.ndarray:
    if file.content_type and file.content_type not in SUPPORTED_IMAGE_TYPES:
        raise HTTPException(415, "Only JPEG, PNG and WebP images are supported.")
    limit = request.app.state.settings.max_upload_size_mb * 1024 * 1024
    payload = await file.read(limit + 1)
    if not payload:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(payload) > limit:
        raise HTTPException(413, "Uploaded image is too large.")
    try:
        image = decode_image_bytes(payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    height, width = image.shape[:2]
    if width * height > request.app.state.settings.max_image_pixels:
        raise HTTPException(413, "Image dimensions exceed the configured limit.")
    return image


def _encode_image(image: np.ndarray, quality: int = 90) -> str:
    ok, buffer = cv2.imencode(
        ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise HTTPException(500, "Could not encode the annotated image.")
    return base64.b64encode(buffer).decode("ascii")


async def _get_face_service(request: Request) -> FaceAnalysisService:
    """Create RetinaFace once on first use; ArcFace weights remain lazy until needed."""
    service = request.app.state.face_analysis_service
    if service is not None:
        return service

    async with request.app.state.face_analysis_lock:
        service = request.app.state.face_analysis_service
        if service is None:
            cfg = request.app.state.settings

            def create_service() -> FaceAnalysisService:
                backend = FaceXLibBackend(
                    FaceBackendConfig(
                        device_name=cfg.device_name,
                        require_cuda=cfg.require_cuda,
                        detector_name=cfg.face_detector_name,
                        detector_confidence=cfg.face_detector_confidence,
                        detector_nms_threshold=cfg.face_detector_nms_threshold,
                        max_detection_side=cfg.face_max_detection_side,
                        cache_dir=cfg.face_model_cache_dir,
                    )
                )
                try:
                    gallery = SQLiteFaceGallery(cfg.face_gallery_path)
                    return FaceAnalysisService(backend, gallery, cfg.face_recognition_model_id)
                except Exception:
                    backend.close()
                    raise

            try:
                service = await run_in_threadpool(create_service)
            except Exception as exc:
                raise HTTPException(503, f"Could not initialize Face Analysis: {exc}") from exc
            request.app.state.face_analysis_service = service
    return service


@router.post("/objects/detect-image", response_model=ImageDetectionResponse)
async def detect_image(
    request: Request,
    file: Annotated[UploadFile, File(description="JPEG, PNG or WebP image")],
    confidence_threshold: Annotated[float | None, Form(ge=0, le=1)] = None,
    target_classes: Annotated[str | None, Form()] = None,
    include_annotated_image: Annotated[bool, Form()] = True,
) -> ImageDetectionResponse:
    image = await _read_image(file, request)
    classes = {name.strip() for name in (target_classes or "").split(",") if name.strip()} or None
    threshold = (
        request.app.state.settings.default_confidence_threshold
        if confidence_threshold is None else confidence_threshold
    )
    result = await run_in_threadpool(
        request.app.state.object_detection_service.detect, image, threshold, classes
    )
    encoded = (
        _encode_image(result.annotated_image, request.app.state.settings.jpeg_quality)
        if include_annotated_image else None
    )
    return ImageDetectionResponse(
        image_width=result.image_width,
        image_height=result.image_height,
        detection_count=result.detection_count,
        detections=[DetectionItem(**item.to_dict()) for item in result.detections],
        elapsed_seconds=result.elapsed_seconds,
        inference_fps=result.inference_fps,
        peak_gpu_memory_gib=result.peak_gpu_memory_gib,
        annotated_image_base64=encoded,
    )


@router.post("/faces/detect-image")
async def detect_faces(
    request: Request,
    file: Annotated[UploadFile, File()],
    show_landmarks: Annotated[bool, Form()] = False,
    include_annotated_image: Annotated[bool, Form()] = True,
) -> dict:
    image = await _read_image(file, request)
    service = await _get_face_service(request)
    faces = await run_in_threadpool(service.detect, image)
    annotated = await run_in_threadpool(
        service.annotate, image, faces, show_landmarks
    )
    return {
        "face_count": len(faces),
        "faces": [face.to_dict() for face in faces],
        "annotated_image_base64": (
            _encode_image(annotated, request.app.state.settings.jpeg_quality)
            if include_annotated_image else None
        ),
    }


@router.post("/faces/enroll")
async def enroll_face(
    request: Request,
    file: Annotated[UploadFile, File()],
    name: Annotated[str, Form(min_length=1, max_length=200)],
    extra_info: Annotated[str, Form()] = "",
) -> dict:
    image = await _read_image(file, request)
    service = await _get_face_service(request)
    try:
        result = await run_in_threadpool(
            service.enroll, image, name, extra_info, file.filename or "<upload>"
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    gallery = service.gallery
    assert gallery is not None
    result["people_count"] = gallery.count_people()
    result["sample_count"] = gallery.count_embeddings()
    return result


@router.post("/faces/identify")
async def identify_faces(
    request: Request,
    file: Annotated[UploadFile, File()],
    threshold: Annotated[float | None, Form(ge=-1, le=1)] = None,
    show_landmarks: Annotated[bool, Form()] = False,
    include_annotated_image: Annotated[bool, Form()] = True,
) -> dict:
    image = await _read_image(file, request)
    service = await _get_face_service(request)
    selected_threshold = (
        request.app.state.settings.face_similarity_threshold
        if threshold is None else threshold
    )
    try:
        matches = await run_in_threadpool(service.identify, image, selected_threshold)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    annotated = await run_in_threadpool(service.annotate, image, matches, show_landmarks)
    return {
        "face_count": len(matches),
        "matches": [match.to_dict() for match in matches],
        "annotated_image_base64": (
            _encode_image(annotated, request.app.state.settings.jpeg_quality)
            if include_annotated_image else None
        ),
    }


@router.post("/faces/verify")
async def verify_faces(
    request: Request,
    file_a: Annotated[UploadFile, File()],
    file_b: Annotated[UploadFile, File()],
    threshold: Annotated[float | None, Form(ge=-1, le=1)] = None,
) -> dict:
    image_a, image_b = await _read_image(file_a, request), await _read_image(file_b, request)
    service = await _get_face_service(request)
    selected_threshold = (
        request.app.state.settings.face_similarity_threshold
        if threshold is None else threshold
    )
    try:
        result = await run_in_threadpool(service.verify, image_a, image_b, selected_threshold)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return result.to_dict()


@router.get("/faces/gallery")
def face_gallery_stats(request: Request) -> dict[str, int]:
    # Reading gallery statistics does not load GPU models.
    gallery = SQLiteFaceGallery(request.app.state.settings.face_gallery_path)
    return {"people": gallery.count_people(), "samples": gallery.count_embeddings()}

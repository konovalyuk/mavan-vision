"""FastAPI application entry point. Run with: uvicorn main:app --workers 1"""

import asyncio
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from mavan_vision.api.routes import router
from mavan_vision.api.settings import settings
from mavan_vision.config.paths import ensure_runtime_directories
from mavan_vision.object_detection import ObjectDetectionService
from mavan_vision.rfdetr import RFDETRDetector, get_model_class

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load one model at startup and release it when this worker shuts down."""
    ensure_runtime_directories()
    model_class = get_model_class(settings.model_size)
    logger.info(
        "Starting %s with %s on %s",
        settings.app_name, model_class.__name__, settings.device_name,
    )

    detector = RFDETRDetector(
        model_class=model_class,
        device_name=settings.device_name,
        require_cuda=settings.require_cuda,
    )
    app.state.settings = settings
    app.state.detector = detector
    app.state.object_detection_service = ObjectDetectionService(detector)
    # Face models are loaded only when a Face Analysis endpoint is first used.
    app.state.face_analysis_service = None
    app.state.face_analysis_lock = asyncio.Lock()
    try:
        yield
    finally:
        face_service = app.state.face_analysis_service
        if face_service is not None:
            face_service.close()
        detector.close()
        app.state.object_detection_service = None
        app.state.detector = None
        app.state.face_analysis_service = None
        logger.info("RF-DETR resources released.")


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(router, prefix=settings.api_prefix)

"""Run Face Analysis locally. Edit USER CONFIGURATION and execute this file."""

import logging
from enum import Enum
from pathlib import Path

import cv2

from mavan_vision.config.paths import (
    FACE_ANALYSIS_OUTPUT_DIR,
    FACE_GALLERY_PATH,
    FACE_MODEL_CACHE_DIR,
    SAMPLE_IMAGES_DIR,
    ensure_runtime_directories,
)
from mavan_vision.face_analysis import (
    DEFAULT_SIMILARITY_THRESHOLD,
    FaceAnalysisService,
    load_bgr_image,
    write_image,
)
from mavan_vision.face_backend import FaceBackendConfig, FaceXLibBackend
from mavan_vision.face_gallery import SQLiteFaceGallery


class FaceTask(str, Enum):
    DETECT = "detect"
    ENROLL = "enroll"
    ENROLL_FOLDER = "enroll_folder"
    IDENTIFY = "identify"
    VERIFY = "verify"


# USER CONFIGURATION
TASK = FaceTask.DETECT
DEVICE_NAME = "cuda:0"
REQUIRE_CUDA = True

INPUT_IMAGE_PATH = SAMPLE_IMAGES_DIR / "example_image.jpg"  # detect / identify
ENROLL_IMAGE_PATH = SAMPLE_IMAGES_DIR / "person3.jpg"
ENROLL_PERSON_NAME = "John Doe"
ENROLL_PERSON_INFO = "Occupation: Engineer"
ENROLL_FOLDER_PATH = SAMPLE_IMAGES_DIR / "face_gallery"
VERIFY_IMAGE_A_PATH = SAMPLE_IMAGES_DIR / "person1_a.jpg"
VERIFY_IMAGE_B_PATH = SAMPLE_IMAGES_DIR / "person1_b.jpg"

DATABASE_PATH = FACE_GALLERY_PATH
MODEL_CACHE_DIR = FACE_MODEL_CACHE_DIR
DETECTOR_MODEL_NAME = "retinaface_resnet50"  # or retinaface_mobile0.25
DETECTOR_CONFIDENCE_THRESHOLD = 0.80
DETECTOR_NMS_THRESHOLD = 0.40
MAX_DETECTION_SIDE = 1600
COSINE_SIMILARITY_THRESHOLD = DEFAULT_SIMILARITY_THRESHOLD
RECOGNITION_MODEL_ID = "facexlib_arcface_ir_se50_v1"
OUTPUT_IMAGE_PATH: Path | None = None  # None creates a task-specific filename
SHOW_PREVIEW = True
SHOW_LANDMARKS = False


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ensure_runtime_directories()
    task = FaceTask(TASK)
    config = FaceBackendConfig(
        device_name=DEVICE_NAME,
        require_cuda=REQUIRE_CUDA,
        detector_name=DETECTOR_MODEL_NAME,
        detector_confidence=DETECTOR_CONFIDENCE_THRESHOLD,
        detector_nms_threshold=DETECTOR_NMS_THRESHOLD,
        max_detection_side=MAX_DETECTION_SIDE,
        cache_dir=MODEL_CACHE_DIR,
    )

    backend = FaceXLibBackend(config)
    service = None
    try:
        needs_gallery = task in {FaceTask.ENROLL, FaceTask.ENROLL_FOLDER, FaceTask.IDENTIFY}
        gallery = SQLiteFaceGallery(DATABASE_PATH) if needs_gallery else None
        service = FaceAnalysisService(backend, gallery, RECOGNITION_MODEL_ID)
        if task is FaceTask.DETECT:
            image = load_bgr_image(INPUT_IMAGE_PATH)
            faces = service.detect(image)
            for index, face in enumerate(faces, start=1):
                print(f"Face {index}: confidence={face.confidence:.4f}, bbox={face.bbox}")
            print(f"Detected faces: {len(faces)}")
            _save_and_show(
                service.annotate(image, faces, SHOW_LANDMARKS),
                OUTPUT_IMAGE_PATH
                or FACE_ANALYSIS_OUTPUT_DIR / f"{INPUT_IMAGE_PATH.stem}_faces.jpg",
                "Face Detection",
            )

        elif task is FaceTask.ENROLL:
            result = service.enroll_file(ENROLL_IMAGE_PATH, ENROLL_PERSON_NAME, ENROLL_PERSON_INFO)
            print(f"Enrolled: {result}")
            _print_gallery_stats(gallery)

        elif task is FaceTask.ENROLL_FOLDER:
            report = service.enroll_directory(ENROLL_FOLDER_PATH)
            print(f"Enrollment report: {report.to_dict()}")
            _print_gallery_stats(gallery)

        elif task is FaceTask.IDENTIFY:
            image = load_bgr_image(INPUT_IMAGE_PATH)
            matches = service.identify(image, COSINE_SIMILARITY_THRESHOLD)
            for index, match in enumerate(matches, start=1):
                if match.is_known:
                    print(
                        f"Face {index}: {match.name} (person_id={match.person_id}), "
                        f"cosine_similarity={match.similarity:.4f}"
                    )
                    if match.extra_info:
                        print(f"  Info: {match.extra_info}")
                else:
                    print(f"Face {index}: Unknown; best_similarity={match.similarity}")
            _save_and_show(
                service.annotate(image, matches, SHOW_LANDMARKS),
                OUTPUT_IMAGE_PATH
                or FACE_ANALYSIS_OUTPUT_DIR / f"{INPUT_IMAGE_PATH.stem}_identified.jpg",
                "Face Identification",
            )

        elif task is FaceTask.VERIFY:
            result = service.verify(
                load_bgr_image(VERIFY_IMAGE_A_PATH),
                load_bgr_image(VERIFY_IMAGE_B_PATH),
                COSINE_SIMILARITY_THRESHOLD,
            )
            print(f"Cosine similarity: {result.similarity:.4f}")
            print(f"Threshold: {result.threshold:.4f}")
            print(f"Same identity: {result.same_identity}")
    finally:
        if service is not None:
            service.close()
        else:
            backend.close()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()


def _save_and_show(image, output_path: Path, window_name: str) -> None:
    path = write_image(image, output_path)
    print(f"Saved: {path}")
    if SHOW_PREVIEW:
        cv2.imshow(window_name, image)
        cv2.waitKey(0)
        cv2.destroyWindow(window_name)


def _print_gallery_stats(gallery: SQLiteFaceGallery | None) -> None:
    if gallery is not None:
        print(f"People in gallery: {gallery.count_people()}")
        print(f"Face samples in gallery: {gallery.count_embeddings()}")


if __name__ == "__main__":
    main()

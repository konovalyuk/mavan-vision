"""Run image detection locally. Edit USER CONFIGURATION and execute this file."""

import logging

import cv2
from mavan_vision.config.paths import (
    OBJECT_DETECTION_OUTPUT_DIR,
    SAMPLE_IMAGES_DIR,
    ensure_runtime_directories,
)
from mavan_vision.object_detection import ObjectDetectionService
from mavan_vision.rfdetr import RFDETRDetector, get_model_class

# USER CONFIGURATION
IMAGE_PATH = SAMPLE_IMAGES_DIR / "image3.jpg"
MODEL_SIZE = "small"             # nano, small, medium or large
CONFIDENCE_THRESHOLD = 0.25
TARGET_CLASSES: set[str] | None = None  # None = all classes; e.g. {"person", "car"}
DEVICE_NAME = "cuda:0"
REQUIRE_CUDA = True
SAVE_RESULT = True
DISPLAY = True


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ensure_runtime_directories()

    image = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {IMAGE_PATH}")

    model_class = get_model_class(MODEL_SIZE)
    detector = RFDETRDetector(model_class, DEVICE_NAME, REQUIRE_CUDA)
    try:
        result = ObjectDetectionService(detector).detect(
            image, CONFIDENCE_THRESHOLD, TARGET_CLASSES
        )
        print(f"Model: {detector.model_name}")
        print(f"Detected objects: {result.detection_count}")
        for item in result.detections:
            print(f"{item.class_name}: {item.confidence:.2%} | Box: {item.box}")
        print(f"Inference: {result.elapsed_seconds:.3f}s ({result.inference_fps:.2f} FPS)")
        print(f"Peak GPU memory: {result.peak_gpu_memory_gib:.2f} GiB")

        if SAVE_RESULT:
            output = OBJECT_DETECTION_OUTPUT_DIR / f"{IMAGE_PATH.stem}_detected.jpg"
            if not cv2.imwrite(str(output), result.annotated_image):
                raise OSError(f"Could not save result: {output}")
            print(f"Saved: {output}")
        if DISPLAY:
            try:
                cv2.imshow("Mavan Vision - Image Detection", result.annotated_image)
                cv2.waitKey(0)
            finally:
                cv2.destroyAllWindows()
    finally:
        detector.close()


if __name__ == "__main__":
    main()

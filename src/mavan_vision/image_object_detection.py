import cv2
import numpy as np
import torch

from pathlib import Path
from rfdetr import RFDETRLarge

# --------------------------------------------------
# Project configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
IMAGE_PATH = BASE_DIR / "images" / "image3.jpg"

# Object categories:
# TARGET_CLASSES = {"person", "car"}

CONFIDENCE_THRESHOLD = 0.25

# --------------------------------------------------
# GPU initialization
# --------------------------------------------------

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available!")

print("GPU:", torch.cuda.get_device_name(0))
print("CUDA Runtime:", torch.version.cuda)

# --------------------------------------------------
# Load image
# --------------------------------------------------

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise FileNotFoundError(f"Cannot load image: {IMAGE_PATH}")

# Preserve original image for visualization
annotated_image = image.copy()

# --------------------------------------------------
# Convert BGR to RGB
# --------------------------------------------------

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# --------------------------------------------------
# Load pretrained RF-DETR model
# --------------------------------------------------

model = RFDETRLarge(device="cuda")

print("Model:", type(model).__name__)
print("Model loaded successfully!")

# --------------------------------------------------
# Object detection
# --------------------------------------------------

torch.cuda.reset_peak_memory_stats()

detections = model.predict(
    image_rgb,
    threshold=CONFIDENCE_THRESHOLD,
    include_source_image=False
)

# --------------------------------------------------
# Process detected objects
# --------------------------------------------------

detected_count = 0

for i, (box, confidence, class_name) in enumerate(
        zip(detections.xyxy, detections.confidence, detections.data["class_name"])
):

    # Filter only requested object categories
    # if class_name not in TARGET_CLASSES:
    #     continue

    # Convert bounding box coordinates to integers
    x1, y1, x2, y2 = np.rint(box).astype(int)

    # Keep coordinates inside image boundaries
    x1 = int(np.clip(x1, 0, image.shape[1] - 1))
    y1 = int(np.clip(y1, 0, image.shape[0] - 1))
    x2 = int(np.clip(x2, 0, image.shape[1] - 1))
    y2 = int(np.clip(y2, 0, image.shape[0] - 1))

    # Ignore invalid bounding boxes
    if x2 <= x1 or y2 <= y1:
        continue

    # Select bounding box color
    color = (0, 255, 0)

    # Draw bounding box
    cv2.rectangle(
        annotated_image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    # Format detection label
    label = f"{class_name}: {confidence:.2%}"

    # Draw detection label
    cv2.putText(
        annotated_image,
        label,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA
    )

    # Print detection information
    print(f"{label} | Box: {(x1, y1, x2, y2)}")

    detected_count += 1

# --------------------------------------------------
# Print detection summary
# --------------------------------------------------

# print("\nTarget categories:", TARGET_CLASSES)

print("Detected objects:", detected_count)

# --------------------------------------------------
# GPU memory monitoring
# --------------------------------------------------

torch.cuda.synchronize()

peak_memory = (torch.cuda.max_memory_allocated() / 1024 ** 3)

print(f"Peak GPU memory allocated: {peak_memory:.2f} GiB")

# --------------------------------------------------
# Save result
# --------------------------------------------------

# class_suffix = "_".join(sorted(TARGET_CLASSES))

output_path = IMAGE_PATH.with_name(
    f"{IMAGE_PATH.stem}_detected.jpg"
)

if not cv2.imwrite(str(output_path), annotated_image):
    raise OSError(f"Cannot save result: {output_path}")

print(f"Result saved: {output_path}")

# --------------------------------------------------
# Display result
# --------------------------------------------------

cv2.imshow("RF-DETR Object Detection", annotated_image)

cv2.waitKey(0)
cv2.destroyAllWindows()

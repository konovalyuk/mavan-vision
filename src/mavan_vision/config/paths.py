"""Project paths, always resolved relative to the project root."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_IMAGES_DIR = DATA_DIR / "samples" / "images"
SAMPLE_VIDEOS_DIR = DATA_DIR / "samples" / "videos"
OBJECT_DETECTION_OUTPUT_DIR = DATA_DIR / "outputs" / "object_detection"
FACE_ANALYSIS_OUTPUT_DIR = DATA_DIR / "outputs" / "face_analysis"
FACE_GALLERY_PATH = DATA_DIR / "local" / "face_gallery.sqlite3"
FACE_MODEL_CACHE_DIR = Path.home() / ".cache" / "mavan-vision" / "face-analysis"


def ensure_runtime_directories() -> None:
    for path in (
        DATA_DIR / "local",
        DATA_DIR / "uploads",
        OBJECT_DETECTION_OUTPUT_DIR,
        FACE_ANALYSIS_OUTPUT_DIR,
        DATA_DIR / "tmp",
        PROJECT_ROOT / "logs",
    ):
        path.mkdir(parents=True, exist_ok=True)

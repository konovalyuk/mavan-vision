"""Face Analysis use cases, independent of FaceXLib and SQLite."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceDetection:
    """One face in original-image coordinates, including its aligned 112x112 crop."""

    bbox: tuple[int, int, int, int]
    confidence: float
    landmarks: np.ndarray = field(repr=False, compare=False)
    aligned_face_bgr: np.ndarray = field(repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "confidence": float(self.confidence),
            "landmarks": self.landmarks.astype(float).tolist(),
        }


@dataclass(frozen=True)
class FaceIdentification:
    detection: FaceDetection
    person_id: int | None
    name: str | None
    extra_info: str | None
    similarity: float | None

    @property
    def is_known(self) -> bool:
        return self.person_id is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "detection": self.detection.to_dict(),
            "person_id": self.person_id,
            "name": self.name if self.is_known else "Unknown",
            "extra_info": self.extra_info,
            "cosine_similarity": self.similarity,
            "is_known": self.is_known,
        }


@dataclass(frozen=True)
class VerificationResult:
    similarity: float
    threshold: float
    same_identity: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "cosine_similarity": self.similarity,
            "threshold": self.threshold,
            "same_identity": self.same_identity,
        }


@dataclass(frozen=True)
class EnrollmentReport:
    added_samples: int
    failed_samples: int
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "added_samples": self.added_samples,
            "failed_samples": self.failed_samples,
            "errors": list(self.errors),
        }


class FaceBackend(Protocol):
    """Small model boundary; another face detector/recognizer can implement it."""

    def detect_faces(self, image_bgr: np.ndarray) -> list[FaceDetection]: ...
    def extract_embedding(self, aligned_face_bgr: np.ndarray) -> np.ndarray: ...
    def close(self) -> None: ...


class FaceGalleryStore(Protocol):
    """Storage boundary used by the application; SQLite is the current adapter."""

    def get_or_create_person(self, name: str, extra_info: str = "") -> int: ...
    def add_embedding(
        self, person_id: int, source_ref: str, embedding: np.ndarray, model_id: str
    ) -> int: ...
    def load_embeddings(self, model_id: str) -> list[tuple[int, str, str, np.ndarray]]: ...
    def count_people(self) -> int: ...
    def count_embeddings(self) -> int: ...


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_SIMILARITY_THRESHOLD = 0.50
DEFAULT_RECOGNITION_MODEL_ID = "facexlib_arcface_ir_se50_v1"


def load_bgr_image(path: str | Path) -> np.ndarray:
    image_path = Path(path).expanduser().resolve()
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    return image


def decode_image_bytes(payload: bytes) -> np.ndarray:
    if not payload:
        raise ValueError("Uploaded image is empty.")
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Uploaded bytes are not a supported image.")
    return image


def write_image(image: np.ndarray, path: str | Path) -> Path:
    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"Could not save image: {output_path}")
    return output_path


def ensure_single_face(faces: Sequence[FaceDetection], source: str) -> FaceDetection:
    if not faces:
        raise ValueError(f"No face detected in {source}.")
    if len(faces) != 1:
        raise ValueError(f"Found {len(faces)} faces in {source}; exactly one face is required.")
    return faces[0]


def identify_embedding(
    query_embedding: np.ndarray,
    known_embeddings: Sequence[tuple[int, str, str, np.ndarray]],
    threshold: float,
) -> tuple[int | None, str | None, str | None, float | None]:
    """Return the best identity; a person's best enrolled sample is used."""
    if not known_embeddings:
        return None, None, None, None

    query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(query))
    if norm == 0:
        raise ValueError("Query embedding has zero norm.")
    query /= norm

    best_by_person: dict[int, tuple[str, str, float]] = {}
    for person_id, name, info, vector in known_embeddings:
        known = np.asarray(vector, dtype=np.float32).reshape(-1)
        if known.shape != query.shape:
            continue
        score = float(np.dot(query, known))
        previous = best_by_person.get(person_id)
        if previous is None or score > previous[2]:
            best_by_person[person_id] = (name, info, score)

    if not best_by_person:
        return None, None, None, None

    person_id, (name, info, score) = max(best_by_person.items(), key=lambda item: item[1][2])
    if score >= threshold:
        return person_id, name, info, score
    return None, None, None, score


class FaceAnalysisService:
    """Detect, enroll, identify and verify faces using injected model/storage adapters."""

    def __init__(
        self,
        backend: FaceBackend,
        gallery: FaceGalleryStore | None = None,
        recognition_model_id: str = DEFAULT_RECOGNITION_MODEL_ID,
    ) -> None:
        self.backend = backend
        self.gallery = gallery
        self.recognition_model_id = recognition_model_id

    def close(self) -> None:
        self.backend.close()

    def detect(self, image_bgr: np.ndarray) -> list[FaceDetection]:
        _validate_image(image_bgr)
        return self.backend.detect_faces(image_bgr)

    def enroll(
        self,
        image_bgr: np.ndarray,
        name: str,
        extra_info: str = "",
        source_ref: str = "<memory>",
    ) -> dict[str, Any]:
        gallery = self._require_gallery()
        face = ensure_single_face(self.detect(image_bgr), source_ref)
        embedding = self.backend.extract_embedding(face.aligned_face_bgr)
        person_id = gallery.get_or_create_person(name, extra_info)
        embedding_id = gallery.add_embedding(
            person_id, source_ref, embedding, self.recognition_model_id
        )
        return {
            "person_id": person_id,
            "embedding_id": embedding_id,
            "name": name.strip(),
            "detection_confidence": face.confidence,
        }

    def enroll_file(
        self, image_path: str | Path, name: str, extra_info: str = ""
    ) -> dict[str, Any]:
        path = Path(image_path).expanduser().resolve()
        return self.enroll(load_bgr_image(path), name, extra_info, str(path))

    def enroll_directory(self, folder_path: str | Path) -> EnrollmentReport:
        """Enroll root images by filename and nested images by containing folder name."""
        folder = Path(folder_path).expanduser().resolve()
        if not folder.is_dir():
            raise NotADirectoryError(f"Gallery folder does not exist: {folder}")

        root_images = sorted(
            path for path in folder.iterdir()
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
        )
        person_folders = sorted(
            path for path in folder.iterdir() if path.is_dir() and not path.name.startswith(".")
        )

        added, errors = 0, []
        for image_path in root_images:
            try:
                self.enroll_file(image_path, image_path.stem)
                added += 1
            except Exception as exc:
                errors.append(f"{image_path}: {exc}")

        for person_folder in person_folders:
            photos = sorted(
                path for path in person_folder.rglob("*")
                if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
            )
            if not photos:
                errors.append(f"No supported images found in {person_folder}")
                continue
            for image_path in photos:
                try:
                    self.enroll_file(image_path, person_folder.name)
                    added += 1
                except Exception as exc:
                    errors.append(f"{image_path}: {exc}")

        return EnrollmentReport(added, len(errors), tuple(errors))

    def identify(
        self,
        image_bgr: np.ndarray,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> list[FaceIdentification]:
        _validate_threshold(threshold)
        gallery = self._require_gallery()
        known = gallery.load_embeddings(self.recognition_model_id)
        if not known:
            raise RuntimeError("The face gallery is empty. Enroll people before identification.")

        matches = []
        for face in self.detect(image_bgr):
            embedding = self.backend.extract_embedding(face.aligned_face_bgr)
            person_id, name, info, score = identify_embedding(embedding, known, threshold)
            matches.append(FaceIdentification(face, person_id, name, info, score))
        return matches

    def verify(
        self,
        image_a_bgr: np.ndarray,
        image_b_bgr: np.ndarray,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> VerificationResult:
        _validate_threshold(threshold)
        face_a = ensure_single_face(self.detect(image_a_bgr), "image A")
        face_b = ensure_single_face(self.detect(image_b_bgr), "image B")
        embedding_a = self.backend.extract_embedding(face_a.aligned_face_bgr)
        embedding_b = self.backend.extract_embedding(face_b.aligned_face_bgr)
        similarity = float(np.dot(embedding_a, embedding_b))
        return VerificationResult(similarity, threshold, similarity >= threshold)

    @staticmethod
    def annotate(
        image_bgr: np.ndarray,
        faces: Sequence[FaceDetection] | Sequence[FaceIdentification],
        show_landmarks: bool = False,
    ) -> np.ndarray:
        output = image_bgr.copy()
        for index, item in enumerate(faces, start=1):
            if isinstance(item, FaceIdentification):
                face = item.detection
                label = (
                    f"{item.name} ({item.similarity:.3f})"
                    if item.is_known
                    else "Unknown" if item.similarity is None
                    else f"Unknown ({item.similarity:.3f})"
                )
                color = (0, 210, 0) if item.is_known else (0, 0, 255)
            else:
                face = item
                label = f"Face {index}: {face.confidence:.1%}"
                color = (0, 210, 0)

            x1, y1, x2, y2 = face.bbox
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                output, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, color, 2, cv2.LINE_AA,
            )
            if show_landmarks:
                for point in face.landmarks:
                    px, py = np.rint(point).astype(int)
                    cv2.circle(output, (int(px), int(py)), 2, (0, 0, 255), -1)
        return output

    def _require_gallery(self) -> FaceGalleryStore:
        if self.gallery is None:
            raise RuntimeError("This operation requires a face gallery.")
        return self.gallery


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Expected a non-empty image.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image.")
    if image.dtype != np.uint8:
        raise TypeError("Image must use uint8 pixels.")


def _validate_threshold(threshold: float) -> None:
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("Cosine similarity threshold must be between -1.0 and 1.0.")

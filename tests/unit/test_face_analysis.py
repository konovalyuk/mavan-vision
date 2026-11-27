import numpy as np
import pytest

from mavan_vision.face_analysis import (
    FaceAnalysisService,
    FaceDetection,
    identify_embedding,
)
from mavan_vision.face_gallery import SQLiteFaceGallery


class FakeBackend:
    def __init__(self):
        self.closed = False
        self.faces = [self.make_face()]

    @staticmethod
    def make_face():
        return FaceDetection(
            bbox=(2, 3, 15, 17),
            confidence=0.98,
            landmarks=np.zeros((5, 2), dtype=np.float32),
            aligned_face_bgr=np.zeros((112, 112, 3), dtype=np.uint8),
        )

    def detect_faces(self, image_bgr):
        return self.faces

    def extract_embedding(self, aligned_face_bgr):
        vector = np.zeros(512, dtype=np.float32)
        vector[0] = 1.0
        return vector

    def close(self):
        self.closed = True


def test_enroll_and_identify_uses_gallery(tmp_path):
    backend = FakeBackend()
    gallery = SQLiteFaceGallery(tmp_path / "gallery.sqlite3")
    service = FaceAnalysisService(backend, gallery)
    image = np.zeros((24, 24, 3), dtype=np.uint8)

    enrolled = service.enroll(image, "Alice", "Engineer", "alice.jpg")
    matches = service.identify(image, threshold=0.5)

    assert enrolled["person_id"] == 1
    assert gallery.count_people() == 1
    assert gallery.count_embeddings() == 1
    assert matches[0].is_known
    assert matches[0].name == "Alice"
    assert matches[0].similarity == pytest.approx(1.0)


def test_enroll_requires_exactly_one_face(tmp_path):
    backend = FakeBackend()
    backend.faces = [backend.make_face(), backend.make_face()]
    service = FaceAnalysisService(backend, SQLiteFaceGallery(tmp_path / "gallery.sqlite3"))

    with pytest.raises(ValueError, match="exactly one face"):
        service.enroll(np.zeros((24, 24, 3), dtype=np.uint8), "Alice")


def test_verify_compares_one_face_per_image():
    service = FaceAnalysisService(FakeBackend())
    image = np.zeros((24, 24, 3), dtype=np.uint8)

    result = service.verify(image, image, threshold=0.5)

    assert result.same_identity
    assert result.similarity == pytest.approx(1.0)


def test_identify_embedding_returns_unknown_below_threshold():
    known = [(1, "Alice", "", np.array([1.0, 0.0], dtype=np.float32))]
    result = identify_embedding(np.array([0.0, 1.0], dtype=np.float32), known, 0.5)
    assert result == (None, None, None, 0.0)


def test_gallery_filters_embeddings_by_model_id(tmp_path):
    gallery = SQLiteFaceGallery(tmp_path / "gallery.sqlite3")
    person_id = gallery.get_or_create_person("Alice")
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1.0
    gallery.add_embedding(person_id, "a.jpg", vector, "model-a")

    assert len(gallery.load_embeddings("model-a")) == 1
    assert gallery.load_embeddings("model-b") == []


def test_old_gallery_schema_is_migrated(tmp_path):
    import sqlite3

    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT NOT NULL, extra_info TEXT)"
        )
        db.execute(
            """CREATE TABLE face_embeddings (
                id INTEGER PRIMARY KEY,
                person_id INTEGER NOT NULL,
                source_path TEXT NOT NULL,
                embedding BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL
            )"""
        )

    SQLiteFaceGallery(path)
    with sqlite3.connect(path) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(face_embeddings)")}
    assert "model_id" in columns

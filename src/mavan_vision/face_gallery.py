"""SQLite implementation of the Face Analysis gallery storage boundary."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np


class SQLiteFaceGallery:
    EMBEDDING_SIZE = 512
    DEFAULT_MODEL_ID = "facexlib_arcface_ir_se50_v1"

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path).expanduser().resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(self.database_path, timeout=30.0)
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS people (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    extra_info TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS face_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    source_path TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    model_id TEXT NOT NULL DEFAULT 'facexlib_arcface_ir_se50_v1',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(person_id) REFERENCES people(id) ON DELETE CASCADE
                )"""
            )
            columns = {row[1] for row in db.execute("PRAGMA table_info(face_embeddings)")}
            if "model_id" not in columns:
                db.execute(
                    "ALTER TABLE face_embeddings ADD COLUMN model_id TEXT "
                    "NOT NULL DEFAULT 'facexlib_arcface_ir_se50_v1'"
                )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_face_embeddings_person_id "
                "ON face_embeddings(person_id)"
            )

    def get_or_create_person(self, name: str, extra_info: str = "") -> int:
        name = name.strip()
        if not name:
            raise ValueError("Person name cannot be empty.")
        with self._connection() as db:
            row = db.execute(
                "SELECT id FROM people WHERE name = ? COLLATE NOCASE", (name,)
            ).fetchone()
            if row:
                person_id = int(row[0])
                if extra_info:
                    db.execute(
                        "UPDATE people SET extra_info = ? WHERE id = ?",
                        (extra_info, person_id),
                    )
                return person_id
            cursor = db.execute(
                "INSERT INTO people(name, extra_info) VALUES (?, ?)", (name, extra_info)
            )
            return int(cursor.lastrowid)

    def add_embedding(
        self,
        person_id: int,
        source_ref: str,
        embedding: np.ndarray,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> int:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vector.size != self.EMBEDDING_SIZE:
            raise ValueError(f"Expected a {self.EMBEDDING_SIZE}-D embedding, got {vector.size}.")
        with self._connection() as db:
            cursor = db.execute(
                """INSERT INTO face_embeddings
                   (person_id, source_path, embedding, embedding_dim, model_id)
                   VALUES (?, ?, ?, ?, ?)""",
                (person_id, source_ref, vector.tobytes(), int(vector.size), model_id),
            )
            return int(cursor.lastrowid)

    def load_embeddings(
        self, model_id: str = DEFAULT_MODEL_ID
    ) -> list[tuple[int, str, str, np.ndarray]]:
        with self._connection() as db:
            rows = db.execute(
                """SELECT p.id, p.name, p.extra_info, e.embedding, e.embedding_dim
                   FROM people p JOIN face_embeddings e ON e.person_id = p.id
                   WHERE e.model_id = ? ORDER BY p.id, e.id""",
                (model_id,),
            ).fetchall()

        result = []
        for person_id, name, info, blob, dimension in rows:
            if int(dimension) != self.EMBEDDING_SIZE:
                continue
            vector = np.frombuffer(blob, dtype=np.float32).copy()
            if vector.size != self.EMBEDDING_SIZE:
                continue
            norm = float(np.linalg.norm(vector))
            if norm == 0:
                continue
            vector /= norm
            result.append((int(person_id), name, info, vector))
        return result

    def count_people(self) -> int:
        with self._connection() as db:
            return int(db.execute("SELECT COUNT(*) FROM people").fetchone()[0])

    def count_embeddings(self) -> int:
        with self._connection() as db:
            return int(db.execute("SELECT COUNT(*) FROM face_embeddings").fetchone()[0])

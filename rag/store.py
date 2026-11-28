"""SQLite vector store: one row per chunk, vector as float32 BLOB."""
import sqlite3

import numpy as np


class Store:
    def __init__(self, path):
        self.cx = sqlite3.connect(path)
        self.cx.execute(
            "CREATE TABLE IF NOT EXISTS chunks ("
            "id INTEGER PRIMARY KEY, doc_id TEXT NOT NULL, "
            "chunk_text TEXT NOT NULL, vector BLOB NOT NULL)"
        )

    def add(self, chunks, vectors):
        """chunks: iterable of (doc_id, text); vectors: same-length numpy arrays."""
        rows = list(zip(chunks, vectors))
        widths = {len(v) for _, v in rows}
        if len(widths) > 1:
            raise ValueError(f"mixed vector widths: {sorted(widths)}")
        doc_ids = {doc_id for (doc_id, _), _ in rows}
        with self.cx:
            # Re-ingesting a document replaces its old chunks.
            self.cx.executemany(
                "DELETE FROM chunks WHERE doc_id = ?", [(d,) for d in doc_ids]
            )
            self.cx.executemany(
                "INSERT INTO chunks (doc_id, chunk_text, vector) VALUES (?, ?, ?)",
                [
                    (doc_id, text, np.asarray(vec, dtype=np.float32).tobytes())
                    for (doc_id, text), vec in rows
                ],
            )

    def search(self, query_vec, k=5):
        """Cosine ranking; returns [(score, chunk_text, doc_id)] sorted by score desc."""
        rows = self.cx.execute(
            "SELECT doc_id, chunk_text, vector FROM chunks"
        ).fetchall()
        if not rows:
            return []
        # ponytail: full in-memory scan; swap for sqlite-vec/FAISS past ~1e5 chunks.
        matrix = np.vstack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
        scores = matrix @ np.asarray(query_vec, dtype=np.float32)
        best = np.argsort(-scores)[:k]
        return [(float(scores[i]), rows[i][1], rows[i][0]) for i in best]

    def texts(self):
        """All (doc_id, chunk_text) in insertion order."""
        return self.cx.execute(
            "SELECT doc_id, chunk_text FROM chunks ORDER BY id"
        ).fetchall()

    def close(self):
        self.cx.close()

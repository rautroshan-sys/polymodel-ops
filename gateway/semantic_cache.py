import hashlib
import os
from collections.abc import Callable

import numpy as np
import psycopg


def hash_embedding(text: str, dim: int = 384) -> list[float]:
    vec = np.zeros(dim, dtype=np.float32)
    tokens = text.lower().split() or [text.lower()]
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return (vec / norm).tolist() if norm > 0 else vec.tolist()


class PgVectorSemanticCache:
    def __init__(
        self,
        dsn: str | None = None,
        dim: int = 384,
        similarity_threshold: float = 0.88,
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self.dsn = dsn or os.getenv("DATABASE_URL", "")
        self.dim = dim
        self.similarity_threshold = similarity_threshold
        self.embed_fn = embed_fn or (lambda t: hash_embedding(t, dim=self.dim))
        self.enabled = bool(self.dsn)

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=True)

    def ensure_schema(self) -> None:
        if not self.enabled:
            return
        with self._connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id BIGSERIAL PRIMARY KEY,
                    query TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    embedding vector({self.dim}) NOT NULL
                );
                """
            )

    def lookup(self, query: str) -> tuple[str, str, float] | None:
        if not self.enabled:
            return None
        emb = self.embed_fn(query)
        vec_literal = "[" + ",".join(f"{x:.6f}" for x in emb) + "]"
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT intent, response_text, 1 - (embedding <=> %s::vector) AS sim
                FROM semantic_cache
                ORDER BY embedding <=> %s::vector
                LIMIT 1;
                """,
                (vec_literal, vec_literal),
            ).fetchone()
        if row is None:
            return None
        intent, response_text, sim = row[0], row[1], float(row[2])
        if sim >= self.similarity_threshold:
            return intent, response_text, round(sim, 4)
        return None

    def store(self, query: str, intent: str, response_text: str) -> None:
        if not self.enabled:
            return
        emb = self.embed_fn(query)
        vec_literal = "[" + ",".join(f"{x:.6f}" for x in emb) + "]"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO semantic_cache (query, intent, response_text, embedding)
                VALUES (%s, %s, %s, %s::vector);
                """,
                (query, intent, response_text, vec_literal),
            )


class RecordingConnection:
    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple[object, ...] | None]] = []

    def __enter__(self) -> "RecordingConnection":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(
        self, sql: str, params: tuple[object, ...] | None = None
    ) -> "RecordingConnection":
        self.executed.append((sql, params))
        return self


def test_semantic_cache_store_formats_vector_and_inserts(monkeypatch) -> None:
    cache = PgVectorSemanticCache(
        dsn="postgresql://test:test@localhost:5432/test",
        dim=2,
        embed_fn=lambda _: [1.0, 0.0],
    )
    conn = RecordingConnection()
    monkeypatch.setattr(cache, "_connect", lambda: conn)

    cache.store("when is my card due", "billing", "Pay before due date.")

    assert len(conn.executed) == 1
    sql, params = conn.executed[0]
    assert "INSERT INTO semantic_cache" in sql
    assert params == (
        "when is my card due",
        "billing",
        "Pay before due date.",
        "[1.000000,0.000000]",
    )

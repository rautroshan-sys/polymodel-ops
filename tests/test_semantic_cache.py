from gateway.semantic_cache import PgVectorSemanticCache


def _unit_embed(text: str) -> list[float]:
    return [1.0, 0.0] if "card" in text else [0.0, 1.0]


class FakeCursor:
    def __init__(self, row: tuple[str, str, float] | None) -> None:
        self._row = row
        self.queries: list[tuple[str, tuple[object, ...] | None]] = []

    def execute(
        self, sql: str, params: tuple[object, ...] | None = None
    ) -> "FakeCursor":
        self.queries.append((sql, params))
        return self

    def fetchone(self) -> tuple[str, str, float] | None:
        return self._row


class FakeConnection:
    def __init__(self, row: tuple[str, str, float] | None) -> None:
        self.cursor = FakeCursor(row)

    def __enter__(self) -> "FakeConnection":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[object, ...] | None = None) -> FakeCursor:
        return self.cursor.execute(sql, params)


def test_semantic_cache_threshold_filtering(monkeypatch) -> None:
    cache = PgVectorSemanticCache(
        dsn="postgresql://test:test@localhost:5432/test",
        dim=2,
        similarity_threshold=0.88,
        embed_fn=_unit_embed,
    )

    hit_row = ("billing", "Pay due date.", 0.94)
    monkeypatch.setattr(cache, "_connect", lambda: FakeConnection(row=hit_row))
    assert cache.lookup("when is my card due") == hit_row

    low_row = ("billing", "Pay due date.", 0.72)
    monkeypatch.setattr(cache, "_connect", lambda: FakeConnection(row=low_row))
    assert cache.lookup("when is my card due") is None

    monkeypatch.setattr(cache, "_connect", lambda: FakeConnection(row=None))
    assert cache.lookup("when is my card due") is None

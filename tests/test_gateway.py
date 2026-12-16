from fastapi.testclient import TestClient

import gateway.main as main_mod
from gateway.llm_escalator import EscalationResult
from gateway.router import TieredRouter
from gateway.semantic_cache import PgVectorSemanticCache


class FakeClassifier:
    def __init__(self, intent: str, confidence: float, ready: bool = True) -> None:
        self.version = "fake-onnx-v1"
        self._intent = intent
        self._confidence = confidence
        self._ready = ready

    @property
    def is_ready(self) -> bool:
        return self._ready

    def predict(self, text: str) -> tuple[str, float]:
        return self._intent, self._confidence


class FakeEscalator:
    def __init__(self) -> None:
        self.model = "fake-llm-v1"

    def escalate(
        self, query: str, local_intent: str, local_confidence: float
    ) -> EscalationResult:
        return EscalationResult(
            intent="escalated_intent",
            answer=f"Handled '{query}' via fallback",
            needs_human_review=local_intent == "oos",
            rationale=f"local_conf={local_confidence}",
        )


def test_health_endpoint() -> None:
    client = TestClient(main_mod.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["version"] == "0.2.0"
    assert body["classifier"] in {"loaded", "unloaded"}


def test_predict_routes_fast_path_exact_cache_and_escalates(
    monkeypatch,
) -> None:
    client = TestClient(main_mod.app)

    fast_router = TieredRouter(
        classifier=FakeClassifier("order_status", 0.82),
        confidence_threshold=0.25,
        escalator=FakeEscalator(),
    )
    monkeypatch.setattr(main_mod, "router", fast_router)

    first = client.post("/v1/predict", json={"query": "where is my package"})
    assert first.status_code == 200
    assert first.json()["route"] == "onnx_fast_path"
    assert first.json()["intent"] == "order_status"

    repeat = client.post("/v1/predict", json={"query": "  Where Is My Package "})
    assert repeat.status_code == 200
    assert repeat.json()["route"] == "exact_cache"

    esc_router = TieredRouter(
        classifier=FakeClassifier("oos", 0.10),
        confidence_threshold=0.25,
        escalator=FakeEscalator(),
    )
    monkeypatch.setattr(main_mod, "router", esc_router)

    esc_resp = client.post(
        "/v1/predict", json={"query": "explain quantum entanglement"}
    )
    assert esc_resp.status_code == 200
    assert esc_resp.json()["route"] == "llm_escalation"
    assert esc_resp.json()["intent"] == "escalated_intent"


def test_predict_rejects_invalid_payloads_with_422() -> None:
    client = TestClient(main_mod.app)

    empty_resp = client.post("/v1/predict", json={"query": ""})
    assert empty_resp.status_code == 422

    missing_resp = client.post("/v1/predict", json={})
    assert missing_resp.status_code == 422


class StubSemanticCache(PgVectorSemanticCache):
    def __init__(self, hit: tuple[str, str, float] | None) -> None:
        super().__init__(dsn="")
        self.enabled = True
        self._hit = hit

    def lookup(self, query: str) -> tuple[str, str, float] | None:
        return self._hit

    def store(self, query: str, intent: str, response_text: str) -> None:
        return None


def test_predict_returns_semantic_cache_hit(monkeypatch) -> None:
    client = TestClient(main_mod.app)
    classifier = FakeClassifier("billing", 0.90)
    semantic_cache = StubSemanticCache(hit=("billing", "Cached due date answer.", 0.95))
    router = TieredRouter(
        classifier=classifier,
        confidence_threshold=0.25,
        escalator=FakeEscalator(),
        semantic_cache=semantic_cache,
    )
    monkeypatch.setattr(main_mod, "router", router)

    resp = client.post("/v1/predict", json={"query": "when is my credit card due"})
    body = resp.json()

    assert resp.status_code == 200
    assert body["route"] == "semantic_cache"
    assert body["intent"] == "billing"
    assert body["confidence"] == 0.95
    assert body["model_version"] == "pgvector-cache-v1"
    assert body["response_text"] == "Cached due date answer."

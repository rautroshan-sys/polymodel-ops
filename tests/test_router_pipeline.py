from types import SimpleNamespace

from gateway.llm_escalator import EscalationResult, StructuredLLMEscalator
from gateway.router import TieredRouter
from gateway.schemas import PredictRequest
from gateway.semantic_cache import PgVectorSemanticCache


class StubClassifier:
    def __init__(self, intent: str, confidence: float, ready: bool = True) -> None:
        self.version = "stub-onnx-v1"
        self._intent = intent
        self._confidence = confidence
        self._ready = ready
        self.calls = 0

    @property
    def is_ready(self) -> bool:
        return self._ready

    def predict(self, text: str) -> tuple[str, float]:
        self.calls += 1
        return self._intent, self._confidence


class StubEscalator:
    def __init__(self) -> None:
        self.model = "stub-llm-v1"
        self.calls = 0

    def escalate(
        self, query: str, local_intent: str, local_confidence: float
    ) -> EscalationResult:
        self.calls += 1
        return EscalationResult(
            intent="escalated_intent",
            answer=f"Escalated: {query}",
            needs_human_review=local_intent == "oos",
            rationale=f"conf={local_confidence}",
        )


def test_exact_cache_hit_skips_classifier() -> None:
    clf = StubClassifier("transfer", 0.91)
    esc = StubEscalator()
    router = TieredRouter(clf, confidence_threshold=0.25, escalator=esc)

    first = router.route_query(PredictRequest(query="  Send   Money Now "))
    second = router.route_query(PredictRequest(query="send money now"))

    assert first.route == "onnx_fast_path"
    assert second.route == "exact_cache"
    assert clf.calls == 1
    assert esc.calls == 0


def test_onnx_routing_escalates_on_oos_or_low_confidence() -> None:
    clf = StubClassifier("oos", 0.95)
    esc = StubEscalator()
    router = TieredRouter(clf, confidence_threshold=0.25, escalator=esc)

    res = router.route_query(PredictRequest(query="weird query"))

    assert res.route == "llm_escalation"
    assert res.intent == "escalated_intent"
    assert esc.calls == 1


def test_semantic_cache_fallback_when_disabled() -> None:
    cache = PgVectorSemanticCache(dsn="")
    assert cache.enabled is False
    assert cache.lookup("any query") is None
    cache.store("any query", "intent_a", "answer_a")


def test_structured_llm_escalator_without_key_and_with_mock(
    monkeypatch,
) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    offline = StructuredLLMEscalator(api_key="")
    fallback = offline.escalate("help me", "oos", 0.12)
    assert fallback.needs_human_review is True

    class FakeClient:
        def __init__(self, timeout: float) -> None:
            self.timeout = timeout

        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def post(self, url: str, json: dict, headers: dict) -> SimpleNamespace:
            content = (
                '{"intent":"billing","answer":"Checked billing.",'
                '"needs_human_review":false,"rationale":"Clear billing match"}'
            )
            body = {"choices": [{"message": {"content": content}}]}
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    monkeypatch.setattr("gateway.llm_escalator.httpx.Client", FakeClient)
    online = StructuredLLMEscalator(api_key="test-key")
    result = online.escalate("where is my bill", "oos", 0.10)
    assert result.intent == "billing"
    assert result.needs_human_review is False

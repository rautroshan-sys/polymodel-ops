import time
from typing import Protocol

from gateway.llm_escalator import StructuredLLMEscalator
from gateway.schemas import PredictRequest, PredictResponse
from gateway.semantic_cache import PgVectorSemanticCache


class IntentClassifier(Protocol):
    version: str

    @property
    def is_ready(self) -> bool: ...

    def predict(self, text: str) -> tuple[str, float]: ...


class TieredRouter:
    def __init__(
        self,
        classifier: IntentClassifier,
        confidence_threshold: float = 0.25,
        escalator: StructuredLLMEscalator | None = None,
        semantic_cache: PgVectorSemanticCache | None = None,
    ) -> None:
        self.classifier = classifier
        self.confidence_threshold = confidence_threshold
        self.escalator = escalator or StructuredLLMEscalator()
        self.semantic_cache = semantic_cache or PgVectorSemanticCache()
        self.exact_cache: dict[str, tuple[str, float, str, str]] = {}

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.strip().lower().split())

    def _elapsed_ms(self, start: float) -> float:
        return round((time.perf_counter() - start) * 1000, 3)

    def route_query(self, payload: PredictRequest) -> PredictResponse:
        start = time.perf_counter()
        norm_key = self._normalize(payload.query)

        if payload.user_id is None and norm_key in self.exact_cache:
            intent, confidence, version, response_text = self.exact_cache[norm_key]
            return PredictResponse(
                intent=intent,
                confidence=confidence,
                route="exact_cache",
                latency_ms=self._elapsed_ms(start),
                model_version=version,
                response_text=response_text,
            )

        sem_hit = self.semantic_cache.lookup(payload.query)
        if sem_hit is not None:
            intent, response_text, sim = sem_hit
            return PredictResponse(
                intent=intent,
                confidence=sim,
                route="semantic_cache",
                latency_ms=self._elapsed_ms(start),
                model_version="pgvector-cache-v1",
                response_text=response_text,
            )

        local_intent, local_conf = (
            self.classifier.predict(payload.query)
            if self.classifier.is_ready
            else ("oos", 0.0)
        )
        local_version = (
            self.classifier.version if self.classifier.is_ready else "unloaded"
        )

        if local_intent != "oos" and local_conf >= self.confidence_threshold:
            response_text = f"Resolved locally via ONNX ({local_intent})"
            if payload.user_id is None:
                self.exact_cache[norm_key] = (
                    local_intent,
                    local_conf,
                    local_version,
                    response_text,
                )
            return PredictResponse(
                intent=local_intent,
                confidence=local_conf,
                route="onnx_fast_path",
                latency_ms=self._elapsed_ms(start),
                model_version=local_version,
                response_text=response_text,
            )

        esc = self.escalator.escalate(payload.query, local_intent, local_conf)
        self.semantic_cache.store(payload.query, esc.intent, esc.answer)
        if payload.user_id is None:
            self.exact_cache[norm_key] = (
                esc.intent,
                local_conf,
                self.escalator.model,
                esc.answer,
            )

        return PredictResponse(
            intent=esc.intent,
            confidence=local_conf,
            route="llm_escalation",
            latency_ms=self._elapsed_ms(start),
            model_version=self.escalator.model,
            response_text=esc.answer,
        )

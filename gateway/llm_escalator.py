import json
import os

import httpx
from pydantic import BaseModel, Field


class EscalationResult(BaseModel):
    intent: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    needs_human_review: bool = False
    rationale: str = Field(..., min_length=1)


class StructuredLLMEscalator:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.base_url = (
            base_url or os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
        ).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
        self.timeout_s = timeout_s

    def escalate(
        self, query: str, local_intent: str, local_confidence: float
    ) -> EscalationResult:
        if not self.api_key:
            return EscalationResult(
                intent=local_intent if local_intent != "oos" else "general_escalation",
                answer=f"Escalated query '{query}' (no LLM_API_KEY configured).",
                needs_human_review=local_intent == "oos",
                rationale=(
                    f"Local confidence {local_confidence:.4f} or "
                    f"intent '{local_intent}' triggered escalation."
                ),
            )

        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a routing and assistant fallback. Respond ONLY with "
                        "valid JSON matching keys: intent (string), answer (string), "
                        "needs_human_review (boolean), rationale (string)."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Query: {query}\n"
                        f"Local intent: {local_intent} ({local_confidence:.4f})"
                    ),
                },
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(
                    f"{self.base_url}/chat/completions", json=payload, headers=headers
                )
                resp.raise_for_status()
            parsed = json.loads(resp.json()["choices"][0]["message"]["content"])
            return EscalationResult.model_validate(parsed)
        except Exception as exc:
            return EscalationResult(
                intent="escalation_error",
                answer="Unable to complete escalation response right now.",
                needs_human_review=True,
                rationale=f"Fallback after escalation error: {exc}",
            )

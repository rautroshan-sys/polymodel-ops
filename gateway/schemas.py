from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    query: str = Field(
        ..., min_length=1, max_length=1000, description="User input text"
    )
    user_id: str | None = Field(
        default=None, description="Optional user/session context"
    )


class PredictResponse(BaseModel):
    intent: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    route: Literal[
        "exact_cache", "onnx_fast_path", "semantic_cache", "llm_escalation"
    ]
    latency_ms: float
    model_version: str
    response_text: str | None = None

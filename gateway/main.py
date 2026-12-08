import time

from fastapi import FastAPI

from gateway.schemas import PredictRequest, PredictResponse

app = FastAPI(title="PolyModel-Ops Gateway", version="0.1.0")


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "healthy", "version": "0.1.0"}


@app.post("/v1/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    start = time.perf_counter()
    latency_ms = round((time.perf_counter() - start) * 1000, 3)
    return PredictResponse(
        intent="oos",
        confidence=0.0,
        route="onnx_fast_path",
        latency_ms=latency_ms,
        model_version="stub-v0",
        response_text=f"Received: {payload.query}",
    )

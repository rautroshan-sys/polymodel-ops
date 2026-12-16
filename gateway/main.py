from fastapi import FastAPI

from gateway.onnx_classifier import OnnxIntentClassifier
from gateway.router import TieredRouter
from gateway.schemas import PredictRequest, PredictResponse

app = FastAPI(title="PolyModel-Ops Gateway", version="0.2.0")
classifier = OnnxIntentClassifier()
router = TieredRouter(classifier=classifier, confidence_threshold=0.25)


@app.get("/health")
def health_check() -> dict[str, str]:
    status = "loaded" if classifier.is_ready else "unloaded"
    return {"status": "healthy", "version": "0.2.0", "classifier": status}


@app.post("/v1/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    return router.route_query(payload)

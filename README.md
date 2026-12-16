# polymodel-ops

Hybrid intent classification and tiered LLM routing gateway in Python (`FastAPI`,
INT8 ONNX `DistilBERT` on `clinc_oos`, exact memory cache, `pgvector` semantic
cache, and Pydantic-validated LLM escalation).

## Architecture & Routing Flow

Queries sent to `POST /v1/predict` move through four tiers in order:

1. **Exact Cache (`exact_cache`):** Normalized lowercase whitespace-collapsed key in
   memory for stateless requests (`user_id is None`), returning in `< 1 ms`.
2. **Semantic Cache (`semantic_cache`):** `pgvector` cosine similarity lookup (`<=>`)
   against `similarity_threshold` (disabled cleanly when `DATABASE_URL` is unset).
3. **Local Fast-Path (`onnx_fast_path`):** INT8 quantized `DistilBERT` ONNX model
   (`distilbert-int8-onnx-v1`) when `intent != "oos"` and
   `confidence >= confidence_threshold`.
4. **LLM Escalation (`llm_escalation`):** `StructuredLLMEscalator` calls an
   OpenAI-compatible endpoint (defaulting to OpenRouter) with JSON output and
   validates the response into `EscalationResult` via Pydantic, with a safe
   offline/error fallback.

## Project Structure

polymodel-ops/
├── gateway/
│   ├── __init__.py
│   ├── main.py
│   ├── router.py
│   ├── schemas.py
│   ├── llm_escalator.py
│   └── semantic_cache.py
├── ml/
├── models/
│   └── distilbert_clinc/
│       ├── best/
│       └── model_int8.onnx
├── tests/
│   ├── test_gateway.py
│   ├── test_router_pipeline.py
│   └── test_semantic_cache.py
├── Makefile
└── pyproject.toml

## Setup & Commands

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

Run formatting, linting (`ruff` with `line-length = 88`, rules `E`, `F`, `I`, `B`,
`UP`), tests, and the FastAPI server via `Makefile`:

make format
make lint
make test
make run

Optional environment variables for external tiers:

export DATABASE_URL="postgresql://user:pass@localhost:5432/polymodel"
export LLM_API_KEY="your-api-key"
export LLM_BASE_URL="https://openrouter.ai/api/v1"
export LLM_MODEL="openai/gpt-4o-mini"

## Model & Observed Metrics

Exact training cross-entropy and loss values were not recorded in this session;
add your fine-tuning train/eval cross-entropy and loss numbers here once logged.

| Metric / Probe | Observed Value | Notes |
| --- | --- | --- |
| Backbone & Dataset | DistilBERT on `clinc_oos` | Quantized to INT8 ONNX (`model_int8.onnx`) |
| Cross-Entropy / Loss | Not recorded in session | Record train/val cross-entropy after fine-tune |
| `/health` check | `200 OK` (`v0.2.0`, `loaded`) | Verified with classifier loaded |
| `"where is my order right now"` | `order_status` (`conf=0.305`) | `onnx_fast_path`, `37.441 ms` end-to-end |
| `"tell me a joke about quantum physics"` | `tell_joke` (`conf=0.5112`) | `onnx_fast_path`, `36.658 ms` end-to-end |

## Test Suite & Passing Cases

All 8 pytest test cases pass (`make format && make lint && make test`):

- `tests/test_gateway.py`
  - `test_health_endpoint`: Verifies `GET /health` returns `200`, `status == "healthy"`,
    `version == "0.2.0"`, and valid `classifier` state.
  - `test_predict_routes_fast_path_exact_cache_and_escalates`: Verifies first query
    hits `onnx_fast_path`, normalized repeat query hits `exact_cache`, and `oos` /
    low-confidence query escalates to `llm_escalation`.
  - `test_predict_rejects_invalid_payloads_with_422`: Verifies invalid/empty or
    missing `query` payloads return `422`.
  - `test_predict_returns_semantic_cache_hit`: Verifies `POST /v1/predict` returns
    `route == "semantic_cache"`, `model_version == "pgvector-cache-v1"`, and
    similarity score when `PgVectorSemanticCache.lookup()` matches.
- `tests/test_router_pipeline.py`
  - `test_exact_cache_hit_skips_classifier`: Verifies normalized repeat query hits
    `exact_cache` without calling `classifier.predict()` or `escalator.escalate()`.
  - `test_onnx_routing_escalates_on_oos_or_low_confidence`: Verifies `oos` or
    below-threshold predictions route to `llm_escalation`.
  - `test_semantic_cache_fallback_when_disabled`: Verifies `PgVectorSemanticCache`
    safely no-ops when `dsn` / `DATABASE_URL` is empty.
  - `test_structured_llm_escalator_without_key_and_with_mock`: Verifies fallback
    when `LLM_API_KEY` is missing and validates structured JSON via `httpx.Client`.
- `tests/test_semantic_cache.py`
  - `test_semantic_cache_threshold_filtering`: Verifies `lookup()` returns matches
    above `similarity_threshold` and returns `None` below threshold or on empty rows.

## Issues Encountered & Fixes Applied

1. `tomllib.TOMLDecodeError: Unclosed array` in `pyproject.toml`
   - Cause: Missing comma after `"onnxscript>=0.1.0"` inside `dependencies`.
   - Fix: Added the trailing comma and re-ran `pip install -e ".[dev]"`.
2. `ModuleNotFoundError: No module named 'gateway.llm_escalator'`
   - Cause: `gateway/router.py` imported `gateway.llm_escalator` and
     `gateway.semantic_cache` before those modules existed.
   - Fix: Created `gateway/llm_escalator.py` and `gateway/semantic_cache.py`.
3. Shell `cat` / `EOF` lines pasted into `gateway/llm_escalator.py`
   - Cause: Shell heredoc commands were written into the Python file instead of
     executed

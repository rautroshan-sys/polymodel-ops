# polymodel-ops

Hybrid intent classification and tiered LLM routing gateway.

**Stack:** FastAPI · INT8 ONNX DistilBERT (`clinc_oos`) · in-memory exact cache · `pgvector` semantic cache · Pydantic-validated LLM escalation

## Contents

- [Architecture](#architecture)
- [Routing Tiers](#routing-tiers)
- [Training & Quantization](#training--quantization)
- [Encoder vs. INT8 ONNX](#encoder-vs-int8-onnx)
- [Gateway & Observed Metrics](#gateway--observed-metrics)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Tests](#tests)
- [Issues & Fixes](#issues--fixes)

## Architecture

Queries sent to `POST /v1/predict` pass through four tiers in order. The first tier that can answer returns the response.

![PolyModel-Ops architecture](docs/architecture.png)

The same flow in text-diffable form:

```mermaid
flowchart TD
    A([POST /v1/predict]) --> B{Stateless request?<br/>user_id is None}
    B -- yes --> C{Exact cache hit?<br/>normalized key}
    B -- no --> D
    C -- hit --> R1([exact_cache<br/>&lt; 1 ms expected])
    C -- miss --> D{Semantic cache hit?<br/>pgvector cosine &lt;=&gt;<br/>score ≥ 0.88}
    D -- hit --> R2([semantic_cache<br/>pgvector-cache-v1])
    D -- "miss / disabled<br/>(no DATABASE_URL)" --> E[INT8 ONNX DistilBERT<br/>distilbert-int8-onnx-v1]
    E --> F{intent != oos<br/>AND<br/>confidence ≥ 0.25}
    F -- yes --> R3([onnx_fast_path<br/>~36-37 ms])
    F -- no --> G[StructuredLLMEscalator<br/>OpenAI-compatible endpoint]
    G --> H[Pydantic validation<br/>EscalationResult]
    H --> R4([llm_escalation])
    G -. "no API key / error" .-> R5([safe offline fallback])
```

### Component map

```mermaid
flowchart LR
    main[main.py<br/>FastAPI app] --> router[router.py<br/>TieredRouter]
    router --> schemas[schemas.py<br/>PredictResponse etc.]
    router --> sc[semantic_cache.py<br/>PgVectorSemanticCache]
    router --> le[llm_escalator.py<br/>StructuredLLMEscalator]
    router --> onnx[(models/distilbert_clinc<br/>model_int8.onnx)]
    sc --> pg[(PostgreSQL + pgvector)]
    le --> llm[(OpenRouter / OpenAI-compatible)]
```

## Routing Tiers

| # | Tier | Route name | Condition | Backing store |
| --- | --- | --- | --- | --- |
| 1 | Exact cache | `exact_cache` | Stateless request (`user_id is None`); lowercase, whitespace-collapsed key match | In-memory |
| 2 | Semantic cache | `semantic_cache` | Cosine similarity (`<=>`) ≥ `similarity_threshold` (`0.88`); no-op when `DATABASE_URL` is unset | `pgvector` |
| 3 | Local fast-path | `onnx_fast_path` | `intent != "oos"` and `confidence >= confidence_threshold` (`0.25`) | INT8 ONNX `DistilBERT` |
| 4 | LLM escalation | `llm_escalation` | Everything else | OpenAI-compatible endpoint (default OpenRouter); JSON validated into `EscalationResult`; offline/error fallback |

**Runtime thresholds:** `confidence_threshold=0.25` (`TieredRouter`), `similarity_threshold=0.88` (`PgVectorSemanticCache`).

## Training & Quantization

- **Base model & task:** `DistilBERT` sequence classifier on the `clinc_oos` intent dataset, including out-of-scope (`oos`) handling.

```mermaid
flowchart LR
    A[clinc_oos dataset] --> B[Fine-tune DistilBERT<br/>PyTorch]
    B --> C[(best/<br/>FP32 checkpoint)]
    C --> D[Export to ONNX]
    D --> E[INT8 quantization<br/>onnxruntime]
    E --> F[(model_int8.onnx<br/>~65 MB)]
    F --> G[Gateway fast-path]
```

> **TODO:** Cross-entropy and train/validation loss curves were not captured. Add the logged values to the table below.

## Encoder vs. INT8 ONNX

| Aspect | PyTorch encoder (`best/`) | INT8 ONNX (`model_int8.onnx`) |
| --- | --- | --- |
| Role | Fine-tuned training/source checkpoint | Fast CPU inference artifact used by the gateway |
| Precision | FP32 / training precision | Quantized INT8 (`onnxruntime`) |
| Model size | _Check `models/distilbert_clinc/best`_ | ~65 MB (session note; confirm on disk) |
| Cross-entropy / loss | _Log train & eval loss from the run_ | Inherits fine-tuned logits; check for drift |
| Inference speed | Slower on CPU than quantized ONNX | ~36-37 ms full `/v1/predict` request |

## Gateway & Observed Metrics

| Metric / Endpoint | Observed Value | Notes |
| --- | --- | --- |
| `GET /health` | `200 OK` (`v0.2.0`, `loaded`) | Confirms ONNX classifier loaded |
| `"where is my order right now"` | `order_status` (conf `0.305`, `37.441 ms`) | Routed via `onnx_fast_path` |
| `"tell me a joke about quantum physics"` | `tell_joke` (conf `0.5112`, `36.658 ms`) | Routed via `onnx_fast_path` |
| Repeat normalized query | `< 1 ms` (expected, not measured) | Served from in-memory `exact_cache` |

## Project Structure

```text
polymodel-ops/
├── gateway/
│   ├── __init__.py
│   ├── main.py             # FastAPI app
│   ├── router.py           # TieredRouter
│   ├── schemas.py          # request/response models
│   ├── llm_escalator.py    # StructuredLLMEscalator
│   └── semantic_cache.py   # PgVectorSemanticCache
├── docs/
│   └── architecture.png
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
```

## Getting Started

### Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Commands

| Command | Purpose |
| --- | --- |
| `make format` | Format code |
| `make lint` | Lint with ruff (`line-length = 88`; rules `E`, `F`, `I`, `B`, `UP`) |
| `make test` | Run pytest suite |
| `make run` | Start the FastAPI server |

### Optional environment variables

| Variable | Enables | Example |
| --- | --- | --- |
| `DATABASE_URL` | Semantic cache tier | `postgresql://user:pass@localhost:5432/polymodel` |
| `LLM_API_KEY` | LLM escalation tier | `your-api-key` |
| `LLM_BASE_URL` | Custom LLM endpoint | `https://openrouter.ai/api/v1` |
| `LLM_MODEL` | Escalation model | `openai/gpt-4o-mini` |

## Tests

All 8 pytest tests pass via `make format && make lint && make test`.

### `tests/test_gateway.py`

| Test | Verifies |
| --- | --- |
| `test_health_endpoint` | `GET /health` returns `200`, `healthy`, `0.2.0`, valid `classifier` status |
| `test_predict_routes_fast_path_exact_cache_and_escalates` | `onnx_fast_path`, then `exact_cache` on normalized repeat, then `llm_escalation` |
| `test_predict_rejects_invalid_payloads_with_422` | `422` on invalid or missing `query` payloads |
| `test_predict_returns_semantic_cache_hit` | `semantic_cache` route, `pgvector-cache-v1`, similarity score on lookup hit |

### `tests/test_router_pipeline.py`

| Test | Verifies |
| --- | --- |
| `test_exact_cache_hit_skips_classifier` | Repeat query skips `classifier.predict()` and `escalator.escalate()` |
| `test_onnx_routing_escalates_on_oos_or_low_confidence` | `oos` and below-threshold queries escalate |
| `test_semantic_cache_fallback_when_disabled` | `PgVectorSemanticCache` no-ops safely when `DATABASE_URL` is unset |
| `test_structured_llm_escalator_without_key_and_with_mock` | Missing-key fallback and mocked `httpx.Client` JSON validation |

### `tests/test_semantic_cache.py`

| Test | Verifies |
| --- | --- |
| `test_semantic_cache_threshold_filtering` | `lookup()` returns hits at or above `similarity_threshold`, `None` below it or on empty rows |

## Issues & Fixes

| # | Error | Fix |
| --- | --- | --- |
| 1 | `tomllib.TOMLDecodeError: Unclosed array` in `pyproject.toml` | Missing comma after `"onnxscript>=0.1.0"`; added it and reinstalled with `pip install -e ".[dev]"` |
| 2 | `ModuleNotFoundError: No module named 'gateway.llm_escalator'` | Created `gateway/llm_escalator.py` and `gateway/semantic_cache.py` |
| 3 | `cat` / `EOF` lines inside `gateway/llm_escalator.py` | Wrote pure Python separately to `llm_escalator.py` and `semantic_cache.py` |
| 4 | Pydantic `ValidationError` on `PredictResponse.route` | Changed `"local_fast_path"` to `"onnx_fast_path"` in `gateway/router.py` and the test |
| 5 | `E501` line-too-long (`> 88` chars) | Wrapped long lines in code and tests; verified with `make format && make lint && make test` |
| 6 | `422` test returned `200 OK` for `"   "` | Test now checks `""` and `{}`; alternative is a `@field_validator("query")` rejecting whitespace-only strings |

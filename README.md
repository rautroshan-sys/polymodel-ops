# polymodel-ops

Hybrid intent classification and tiered LLM routing gateway.

**Stack:** FastAPI · INT8 ONNX DistilBERT (`clinc_oos`) · in-memory exact cache · `pgvector` semantic cache · Pydantic-validated LLM escalation

## Contents

- [Architecture](#architecture)
- [Routing Tiers](#routing-tiers)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Model & Observed Metrics](#model--observed-metrics)
- [Tests](#tests)
- [Issues & Fixes](#issues--fixes)

## Architecture

Queries sent to `POST /v1/predict` pass through four tiers in order. The first tier that can answer returns the response.

```mermaid
flowchart TD
    A([POST /v1/predict]) --> B{Stateless request?<br/>user_id is None}
    B -- yes --> C{Exact cache hit?<br/>normalized key}
    B -- no --> D
    C -- hit --> R1([exact_cache<br/>&lt; 1 ms])
    C -- miss --> D{Semantic cache hit?<br/>pgvector cosine &lt;=&gt;<br/>score ≥ similarity_threshold}
    D -- hit --> R2([semantic_cache<br/>pgvector-cache-v1])
    D -- "miss / disabled<br/>(no DATABASE_URL)" --> E[INT8 ONNX DistilBERT<br/>distilbert-int8-onnx-v1]
    E --> F{intent != oos<br/>AND<br/>confidence ≥ confidence_threshold}
    F -- yes --> R3([onnx_fast_path])
    F -- no --> G[StructuredLLMEscalator<br/>OpenAI-compatible endpoint]
    G --> H[Pydantic validation<br/>EscalationResult]
    H --> R4([llm_escalation])
    G -. "no API key / error" .-> R5([safe offline fallback])
```

### Component map

```mermaid
flowchart LR
    main[main.py<br/>FastAPI app] --> router[router.py<br/>tier orchestration]
    router --> schemas[schemas.py<br/>request / response models]
    router --> sc[semantic_cache.py<br/>PgVectorSemanticCache]
    router --> le[llm_escalator.py<br/>StructuredLLMEscalator]
    router --> onnx[(models/distilbert_clinc<br/>model_int8.onnx)]
    sc --> pg[(PostgreSQL + pgvector)]
    le --> llm[(OpenRouter / OpenAI-compatible)]
```

## Routing Tiers

| # | Tier | Route name | Condition | Backing store |
| --- | --- | --- | --- | --- |
| 1 | Exact cache | `exact_cache` | Stateless request (`user_id is None`); lowercase, whitespace-collapsed key match | In-memory, `< 1 ms` |
| 2 | Semantic cache | `semantic_cache` | Cosine similarity (`<=>`) ≥ `similarity_threshold`; cleanly disabled when `DATABASE_URL` is unset | `pgvector` |
| 3 | Local fast-path | `onnx_fast_path` | `intent != "oos"` and `confidence >= confidence_threshold` | INT8 ONNX `DistilBERT` (`distilbert-int8-onnx-v1`) |
| 4 | LLM escalation | `llm_escalation` | Everything else | OpenAI-compatible endpoint (default OpenRouter); JSON output validated into `EscalationResult`; safe offline/error fallback |

## Project Structure

```text
polymodel-ops/
├── gateway/
│   ├── __init__.py
│   ├── main.py             # FastAPI app
│   ├── router.py           # tier orchestration
│   ├── schemas.py          # request/response models
│   ├── llm_escalator.py    # StructuredLLMEscalator
│   └── semantic_cache.py   # PgVectorSemanticCache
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

Linting uses `ruff` (`line-length = 88`, rules `E`, `F`, `I`, `B`, `UP`).

| Command | Purpose |
| --- | --- |
| `make format` | Format code |
| `make lint` | Lint with ruff |
| `make test` | Run pytest suite |
| `make run` | Start the FastAPI server |

### Optional environment variables

| Variable | Enables | Example |
| --- | --- | --- |
| `DATABASE_URL` | Semantic cache tier | `postgresql://user:pass@localhost:5432/polymodel` |
| `LLM_API_KEY` | LLM escalation tier | `your-api-key` |
| `LLM_BASE_URL` | Custom LLM endpoint | `https://openrouter.ai/api/v1` |
| `LLM_MODEL` | Escalation model | `openai/gpt-4o-mini` |

## Model & Observed Metrics

> **TODO:** Train/eval cross-entropy and loss values were not recorded in this session. Add the fine-tuning numbers here once logged.

| Metric / Probe | Observed Value | Notes |
| --- | --- | --- |
| Backbone & dataset | DistilBERT on `clinc_oos` | Quantized to INT8 ONNX (`model_int8.onnx`) |
| Cross-entropy / loss | Not recorded | Record train/val cross-entropy after fine-tune |
| `/health` | `200 OK` (`v0.2.0`, `loaded`) | Verified with classifier loaded |
| `"where is my order right now"` | `order_status` (conf `0.305`) | `onnx_fast_path`, 37.441 ms end-to-end |
| `"tell me a joke about quantum physics"` | `tell_joke` (conf `0.5112`) | `onnx_fast_path`, 36.658 ms end-to-end |

## Tests

All 8 pytest cases pass via `make format && make lint && make test`.

### `tests/test_gateway.py`

| Test | Verifies |
| --- | --- |
| `test_health_endpoint` | `GET /health` returns `200`, `status == "healthy"`, `version == "0.2.0"`, valid `classifier` state |
| `test_predict_routes_fast_path_exact_cache_and_escalates` | First query hits `onnx_fast_path`; normalized repeat hits `exact_cache`; `oos` / low-confidence query escalates to `llm_escalation` |
| `test_predict_rejects_invalid_payloads_with_422` | Empty or missing `query` returns `422` |
| `test_predict_returns_semantic_cache_hit` | `route == "semantic_cache"`, `model_version == "pgvector-cache-v1"`, and similarity score when `PgVectorSemanticCache.lookup()` matches |

### `tests/test_router_pipeline.py`

| Test | Verifies |
| --- | --- |
| `test_exact_cache_hit_skips_classifier` | Normalized repeat hits `exact_cache` without calling `classifier.predict()` or `escalator.escalate()` |
| `test_onnx_routing_escalates_on_oos_or_low_confidence` | `oos` or below-threshold predictions route to `llm_escalation` |
| `test_semantic_cache_fallback_when_disabled` | `PgVectorSemanticCache` no-ops safely when `dsn` / `DATABASE_URL` is empty |
| `test_structured_llm_escalator_without_key_and_with_mock` | Fallback when `LLM_API_KEY` is missing; structured JSON validated via mocked `httpx.Client` |

### `tests/test_semantic_cache.py`

| Test | Verifies |
| --- | --- |
| `test_semantic_cache_threshold_filtering` | `lookup()` returns matches above `similarity_threshold`, `None` below it or on empty rows |

## Issues & Fixes

| # | Error | Cause | Fix |
| --- | --- | --- | --- |
| 1 | `tomllib.TOMLDecodeError: Unclosed array` in `pyproject.toml` | Missing comma after `"onnxscript>=0.1.0"` in `dependencies` | Added the trailing comma; re-ran `pip install -e ".[dev]"` |
| 2 | `ModuleNotFoundError: No module named 'gateway.llm_escalator'` | `gateway/router.py` imported `llm_escalator` and `semantic_cache` before they existed | Created `gateway/llm_escalator.py` and `gateway/semantic_cache.py` |
| 3 | Shell `cat` / `EOF` lines inside `gateway/llm_escalator.py` | Heredoc commands were pasted into the Python file instead of being executed | _(Source text was cut off here; add the fix.)_ |

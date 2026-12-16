import time
from pathlib import Path

import joblib
import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "baseline_tfidf.joblib"


def benchmark_latency(
    pipeline: Pipeline, texts: list[str], n_runs: int = 300
) -> tuple[float, float]:
    sample = texts[:n_runs]
    for text in sample[:10]:
        pipeline.predict_proba([text])

    latencies_ms: list[float] = []
    for text in sample:
        start = time.perf_counter()
        pipeline.predict_proba([text])
        latencies_ms.append((time.perf_counter() - start) * 1000)

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    return round(p50, 3), round(p95, 3)


def evaluate_routing_thresholds(
    y_true: np.ndarray,
    pred_ids: np.ndarray,
    confidences: np.ndarray,
    oos_id: int,
) -> None:
    print("\n--- Routing Threshold Simulation (Validation Set) ---")
    print(
        f"{'Threshold':<10} | {'Local Coverage':<15} | "
        f"{'Local Precision':<16} | {'OOS Caught':<10}"
    )
    print("-" * 60)

    is_actual_oos = y_true == oos_id
    for tau in [0.50, 0.70, 0.85, 0.90]:
        keep_local = (pred_ids != oos_id) & (confidences >= tau)
        coverage = float(np.mean(keep_local)) * 100

        if np.any(keep_local):
            local_precision = (
                float(np.mean(pred_ids[keep_local] == y_true[keep_local])) * 100
            )
        else:
            local_precision = 0.0

        escalated = ~keep_local
        oos_caught = (
            float(np.sum(escalated & is_actual_oos) / np.sum(is_actual_oos)) * 100
        )
        print(
            f"{tau:<10.2f} | {coverage:>13.1f}% | "
            f"{local_precision:>14.1f}% | {oos_caught:>8.1f}%"
        )


def train_and_evaluate() -> None:
    print("Loading clinc/clinc_oos (plus) dataset...")
    try:
        ds = load_dataset("clinc/clinc_oos", "plus")
    except Exception:
        ds = load_dataset("clinc/clinc_oos")

    train_texts = list(ds["train"]["text"])
    y_train = np.array(ds["train"]["intent"])

    val_texts = list(ds["validation"]["text"])
    y_val = np.array(ds["validation"]["intent"])

    label_names: list[str] = ds["train"].features["intent"].names
    oos_id = label_names.index("oos")

    print(
        f"Training TF-IDF + Logistic Regression on {len(train_texts)} samples "
        f"({len(label_names)} classes)..."
    )
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=25000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=5.0,
                ),
            ),
        ]
    )
    pipeline.fit(train_texts, y_train)

    probs = pipeline.predict_proba(val_texts)
    pred_ids = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)

    acc = accuracy_score(y_val, pred_ids) * 100
    f1 = f1_score(y_val, pred_ids, average="weighted") * 100
    p50, p95 = benchmark_latency(pipeline, val_texts)

    print("\n--- Baseline Model Metrics (Validation Set) ---")
    print(f"Overall Accuracy : {acc:.2f}%")
    print(f"Weighted F1 Score: {f1:.2f}%")
    print(f"Latency (p50/p95): {p50} ms / {p95} ms")

    evaluate_routing_thresholds(y_val, pred_ids, confidences, oos_id)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "id2label": label_names,
        "oos_id": oos_id,
        "version": "tfidf-lr-v1",
    }
    joblib.dump(artifact, MODEL_PATH)
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"\nSaved artifact to {MODEL_PATH} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    train_and_evaluate()

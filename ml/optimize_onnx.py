import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from datasets import load_dataset
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path("models/distilbert_clinc")
BEST_DIR = MODEL_DIR / "best"
ONNX_FP32_PATH = MODEL_DIR / "model.onnx"
ONNX_INT8_PATH = MODEL_DIR / "model_int8.onnx"


def export_and_quantize() -> None:
    if not BEST_DIR.exists():
        raise FileNotFoundError(
            f"Fine-tuned model not found at {BEST_DIR}. "
            "Run python3 -m ml.train_encoder first."
        )

    tokenizer = AutoTokenizer.from_pretrained(BEST_DIR)
    model = (
        AutoModelForSequenceClassification.from_pretrained(BEST_DIR).to("cpu").eval()
    )

    sample = tokenizer(
        "where is my order right now",
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=128,
    )

    print("Exporting model to ONNX (FP32)...")
    torch.onnx.export(
        model,
        (sample["input_ids"], sample["attention_mask"]),
        str(ONNX_FP32_PATH),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        opset_version=14,
        do_constant_folding=True,
    )

    print("Applying INT8 dynamic quantization...")
    quantize_dynamic(
        model_input=str(ONNX_FP32_PATH),
        model_output=str(ONNX_INT8_PATH),
        weight_type=QuantType.QInt8,
    )

    fp32_mb = ONNX_FP32_PATH.stat().st_size / (1024 * 1024)
    int8_mb = ONNX_INT8_PATH.stat().st_size / (1024 * 1024)
    print(f"ONNX FP32 size: {fp32_mb:.1f} MB -> ONNX INT8 size: {int8_mb:.1f} MB")

    # Evaluate INT8 ONNX Runtime on validation set
    try:
        ds = load_dataset("clinc/clinc_oos", "plus")
    except Exception:
        ds = load_dataset("clinc/clinc_oos")

    val_texts = list(ds["validation"]["text"])
    y_val = np.array(ds["validation"]["intent"])
    label_names: list[str] = json.loads(
        (BEST_DIR / "labels.json").read_text(encoding="utf-8")
    )
    oos_id = label_names.index("oos")

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(ONNX_INT8_PATH), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    def softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e / np.sum(e, axis=-1, keepdims=True)

    def predict_probs_batch(texts: list[str], batch_size: int = 64) -> np.ndarray:
        all_probs = []
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="np",
            )
            logits = session.run(
                ["logits"],
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                },
            )[0]
            all_probs.append(softmax(logits))
        return np.vstack(all_probs)

    probs = predict_probs_batch(val_texts)
    pred_ids = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)

    acc = accuracy_score(y_val, pred_ids) * 100
    f1 = f1_score(y_val, pred_ids, average="weighted") * 100

    # Single-query latency benchmark
    latencies_ms: list[float] = []
    for text in val_texts[:150]:
        enc = tokenizer(text, truncation=True, max_length=128, return_tensors="np")
        start = time.perf_counter()
        session.run(
            ["logits"],
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )
        latencies_ms.append((time.perf_counter() - start) * 1000)

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))

    print("\n--- INT8 ONNX Model Metrics (Validation Set) ---")
    print(f"Overall Accuracy : {acc:.2f}%")
    print(f"Weighted F1 Score: {f1:.2f}%")
    print(f"Latency (p50/p95): {p50:.2f} ms / {p95:.2f} ms")

    is_actual_oos = y_val == oos_id
    print("\n--- INT8 ONNX Routing Threshold Simulation ---")
    print(
        f"{'Threshold':<10} | {'Local Coverage':<15} | "
        f"{'Local Precision':<16} | {'OOS Caught':<10}"
    )
    print("-" * 60)
    for tau in [0.50, 0.70, 0.85, 0.90]:
        keep_local = (pred_ids != oos_id) & (confidences >= tau)
        coverage = float(np.mean(keep_local)) * 100
        local_precision = (
            float(np.mean(pred_ids[keep_local] == y_val[keep_local])) * 100
            if np.any(keep_local)
            else 0.0
        )
        escalated = ~keep_local
        oos_caught = (
            float(np.sum(escalated & is_actual_oos) / np.sum(is_actual_oos)) * 100
        )
        print(
            f"{tau:<10.2f} | {coverage:>13.1f}% | "
            f"{local_precision:>14.1f}% | {oos_caught:>8.1f}%"
        )


if __name__ == "__main__":
    export_and_quantize()

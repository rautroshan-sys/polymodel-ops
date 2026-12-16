import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


class OnnxIntentClassifier:
    def __init__(
        self,
        model_dir: Path = Path("models/distilbert_clinc"),
        onnx_filename: str = "model_int8.onnx",
        version: str = "distilbert-int8-onnx-v1",
        max_length: int = 64,
        intra_op_threads: int = 4,
    ) -> None:
        self.version = version
        self.max_length = max_length
        self.model_path = model_dir / onnx_filename
        self.best_dir = model_dir / "best"
        self.tokenizer: AutoTokenizer | None = None
        self.session: ort.InferenceSession | None = None
        self.id2label: list[str] = []

        if self.model_path.exists() and self.best_dir.exists():
            self._load(intra_op_threads=intra_op_threads)

    def _load(self, intra_op_threads: int) -> None:
        labels_path = self.best_dir / "labels.json"
        if labels_path.exists():
            self.id2label = json.loads(labels_path.read_text(encoding="utf-8"))

        self.tokenizer = AutoTokenizer.from_pretrained(self.best_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    @property
    def is_ready(self) -> bool:
        return (
            self.session is not None
            and self.tokenizer is not None
            and bool(self.id2label)
        )

    def predict(self, text: str) -> tuple[str, float]:
        if not self.is_ready:
            return "oos", 0.0

        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        logits = self.session.run(
            ["logits"],
            {
                "input_ids": encoded["input_ids"].astype(np.int64),
                "attention_mask": encoded["attention_mask"].astype(np.int64),
            },
        )[0][0]
        probs = _softmax(logits)
        pred_id = int(np.argmax(probs))
        confidence = round(float(probs[pred_id]), 4)
        return self.id2label[pred_id], confidence

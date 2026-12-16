import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from torch.nn.functional import cross_entropy
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = Path("models/distilbert_clinc")


def load_clinc() -> tuple:
    try:
        ds = load_dataset("clinc/clinc_oos", "plus")
    except Exception:
        ds = load_dataset("clinc/clinc_oos")
    label_names: list[str] = ds["train"].features["intent"].names
    label2id = {name: i for i, name in enumerate(label_names)}
    id2label = {i: name for i, name in enumerate(label_names)}
    return ds, label_names, label2id, id2label


def run_error_analysis(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    val_texts: list[str],
    y_val: np.ndarray,
    id2label: dict[int, str],
    device: torch.device,
    top_k: int = 8,
) -> None:
    """Rank validation examples by cross-entropy loss to surface hard/noisy cases."""
    model.eval()
    losses: list[float] = []
    pred_ids: list[int] = []

    batch_size = 64
    for start in range(0, len(val_texts), batch_size):
        batch_texts = val_texts[start : start + batch_size]
        batch_labels = torch.tensor(
            y_val[start : start + batch_size], dtype=torch.long, device=device
        )
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            logits = model(**encoded).logits
            per_sample_loss = cross_entropy(logits, batch_labels, reduction="none")
            preds = torch.argmax(logits, dim=-1)

        losses.extend(per_sample_loss.cpu().numpy().tolist())
        pred_ids.extend(preds.cpu().numpy().tolist())

    loss_arr = np.array(losses)
    pred_arr = np.array(pred_ids)
    worst_indices = np.argsort(loss_arr)[::-1][:top_k]

    print(f"\n--- Top {top_k} Highest-Loss Validation Samples (Error Analysis) ---")
    for idx in worst_indices:
        true_intent = id2label[int(y_val[idx])]
        pred_intent = id2label[int(pred_arr[idx])]
        print(
            f"Loss: {loss_arr[idx]:.2f} | True: {true_intent:<22} | "
            f"Pred: {pred_intent:<22} | Text: {val_texts[idx]!r}"
        )


def train() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ds, label_names, label2id, id2label = load_clinc()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_fn(batch: dict[str, list]) -> dict[str, list]:
        enc = tokenizer(batch["text"], truncation=True, max_length=128)
        enc["labels"] = batch["intent"]
        return enc

    encoded_ds = ds.map(
        tokenize_fn, batched=True, remove_columns=ds["train"].column_names
    )
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    def compute_metrics(eval_pred) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": float(accuracy_score(labels, preds)),
            "f1_weighted": float(f1_score(labels, preds, average="weighted")),
        }

    # Keep epochs modest (2-3) so CPU runs stay manageable; bump if you have a GPU
    epochs = 2 if device.type == "cpu" else 4
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "runs"),
        num_train_epochs=epochs,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        learning_rate=3e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
        logging_steps=100,
        save_total_limit=1,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded_ds["train"],
        eval_dataset=encoded_ds["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    save_dir = OUTPUT_DIR / "best"
    save_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    (save_dir / "labels.json").write_text(
        json.dumps(label_names, indent=2), encoding="utf-8"
    )
    print(f"\nSaved fine-tuned DistilBERT model to {save_dir}")

    val_texts = list(ds["validation"]["text"])
    y_val = np.array(ds["validation"]["intent"])
    print("\n--- Validation Set ---")
    print(f"Number of samples: {len(val_texts)}")
    run_error_analysis(
        trainer.model, tokenizer, val_texts, y_val, id2label, device=device
    )


if __name__ == "__main__":
    train()

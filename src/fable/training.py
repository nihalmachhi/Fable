"""Reproducible fine tuning of local Transformer pair classifiers."""

import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from fable.data import LABELS, read_rows
from fable.metrics import classification_metrics
from fable.tokenization import load_tokenizer

logger = logging.getLogger(__name__)
MODEL_REVISIONS = {
    "dleemiller/finecat-nli-v2-xs": "93ff5867c4ca614e6fc7a1f39464404c03a5930b",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "sentence-transformers/paraphrase-MiniLM-L3-v2": "4ca70771034acceecb2e72475f72050fcdde4ddc",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(rows: list[dict], tokenizer, length: int, batch: int, shuffle: bool):
    def collate(items: list[dict]) -> dict:
        encoded = tokenizer(
            [r["premise"] for r in items],
            [r["hypothesis"] for r in items],
            padding=True,
            truncation=True,
            max_length=length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([int(r["label"]) for r in items], dtype=torch.long)
        return encoded

    # PyTorch accepts sequences at runtime although its annotation requires Dataset.
    return DataLoader(
        rows,  # type: ignore[arg-type]
        batch_size=batch,
        shuffle=shuffle,
        collate_fn=collate,
    )


@torch.inference_mode()
def evaluate_model(model, loader, device, names: list[str]) -> dict:
    model.eval()
    labels, probabilities = [], []
    for batch in loader:
        labels.extend(batch.pop("labels").tolist())
        logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
        probabilities.extend(logits.softmax(dim=-1).cpu().tolist())
    return classification_metrics(labels, probabilities, names)


def train(task: str, data_dir: Path, output: Path, config: dict, limit: int | None = None) -> dict:
    """Fine tune on training data and select checkpoints using validation macro F1."""
    if (output / "calibration.json").exists():
        raise ValueError(
            "Output contains calibration for an older checkpoint. Use a new directory."
        )
    names = LABELS[task]
    seed_everything(config["seed"])
    rows = {s: read_rows(data_dir / task / f"{s}.jsonl") for s in ("train", "validation")}
    if limit:
        for split in rows:
            rows[split] = random.sample(rows[split], min(limit, len(rows[split])))
    validation_limit = config.get("validation_limit")
    if validation_limit and len(rows["validation"]) > validation_limit:
        rows["validation"] = random.sample(rows["validation"], validation_limit)
    if not all(rows.values()):
        raise ValueError("training and validation splits must be nonempty")
    revision = MODEL_REVISIONS.get(config["model_name"])
    tokenizer = load_tokenizer(config["model_name"], revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"],
        revision=revision,
        num_labels=len(names),
        id2label=dict(enumerate(names)),
        label2id={n: i for i, n in enumerate(names)},
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loaders = {
        s: make_loader(
            rows[s],
            tokenizer,
            config["max_length"],
            config["batch_size"] if s == "train" else config["eval_batch_size"],
            s == "train",
        )
        for s in rows
    }
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, 0, len(loaders["train"]) * config["epochs"]
    )
    counts = np.bincount([r["label"] for r in rows["train"]], minlength=len(names))
    weights = torch.tensor(
        len(rows["train"]) / (len(names) * np.maximum(counts, 1)),
        dtype=torch.float32,
        device=device,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    best, stale = -1.0, 0
    history = []
    start = time.perf_counter()
    metadata_path = data_dir / task / "metadata.jsonl"
    dataset_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8").splitlines()[0])
        if metadata_path.exists()
        else None
    )
    output.mkdir(parents=True, exist_ok=True)
    for epoch in range(config["epochs"]):
        model.train()
        total = 0.0
        for step, batch in enumerate(loaders["train"], start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            optimizer.zero_grad()
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
            optimizer.step()
            scheduler.step()
            total += loss.item()
            if step % 100 == 0:
                logger.info(
                    "epoch=%d step=%d/%d mean_loss=%.4f elapsed_seconds=%.1f",
                    epoch + 1,
                    step,
                    len(loaders["train"]),
                    total / step,
                    time.perf_counter() - start,
                )
        metrics = evaluate_model(model, loaders["validation"], device, names)
        history.append(
            {"epoch": epoch + 1, "loss": total / len(loaders["train"]), "validation": metrics}
        )
        logger.info("epoch=%d validation_macro_f1=%.4f", epoch + 1, metrics["macro_f1"])
        if metrics["macro_f1"] > best:
            best, stale = metrics["macro_f1"], 0
            model.save_pretrained(output)
            tokenizer.save_pretrained(output)
        else:
            stale += 1
        report = {
            "task": task,
            "config": config,
            "model_revision": revision,
            "dataset_metadata": dataset_metadata,
            "limit": limit,
            "device": str(device),
            "counts": {k: len(v) for k, v in rows.items()},
            "history": history,
            "best_validation_macro_f1": best,
            "duration_seconds": time.perf_counter() - start,
        }
        (output / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if stale >= config["patience"]:
            break
    return report

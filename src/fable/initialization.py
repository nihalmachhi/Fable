"""Evaluate a documented pretrained NLI initialization on validation data."""

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification

from fable.data import LABELS, read_rows
from fable.metrics import classification_metrics
from fable.tokenization import load_tokenizer
from fable.training import MODEL_REVISIONS

MODEL = "dleemiller/finecat-nli-v2-xs"


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()
    if args.validation.name != "validation.jsonl" or args.count < 1 or args.max_length < 8:
        parser.error("Provide validation.jsonl, a positive count and a valid sequence length")
    rows = read_rows(args.validation)
    rows = random.Random(42).sample(rows, min(args.count, len(rows)))
    if not rows:
        parser.error("Validation split is empty")
    revision = MODEL_REVISIONS[MODEL]
    if args.checkpoint:
        tokenizer = load_tokenizer(str(args.checkpoint), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(args.checkpoint), local_files_only=True
        ).eval()
    else:
        tokenizer = load_tokenizer(MODEL, revision=revision)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=revision).eval()
    probabilities = []
    for start in range(0, len(rows), 16):
        batch = rows[start : start + 16]
        inputs = tokenizer(
            [r["premise"] for r in batch],
            [r["hypothesis"] for r in batch],
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        probabilities.extend(model(**inputs).logits.softmax(-1).tolist())
    report = {
        "model": MODEL,
        "revision": revision,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "split": str(args.validation),
        "count": len(rows),
        "max_length": args.max_length,
        "metrics": classification_metrics(
            [r["label"] for r in rows], probabilities, LABELS["support"]
        ),
        "limitations": "Upstream training may overlap MultiNLI. "
        "Label order follows the model card.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Check prepared splits for exact pair and group overlap."""

import random
from collections import Counter
from pathlib import Path

from fable.data import LABELS, read_rows


def audit_data(task: str, root: Path, training_limit: int | None = None, seed: int = 42) -> dict:
    """Summarize split sizes, labels and overlap without altering data."""
    splits = {
        split: read_rows(root / task / f"{split}.jsonl")
        for split in ("train", "validation", "test")
    }
    pairs = {
        split: {
            (
                " ".join(r["premise"].casefold().split()),
                " ".join(r["hypothesis"].casefold().split()),
            )
            for r in rows
        }
        for split, rows in splits.items()
    }
    groups = {split: {r["group"] for r in rows} for split, rows in splits.items()}
    overlap = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap[f"{a}/{b}"] = {
            "pairs": len(pairs[a] & pairs[b]),
            "groups": len(groups[a] & groups[b]),
        }
    result = {
        "task": task,
        "splits": {
            split: {
                "count": len(rows),
                "unique_pairs": len(pairs[split]),
                "groups": len(groups[split]),
                "labels": dict(Counter(LABELS[task][r["label"]] for r in rows)),
            }
            for split, rows in splits.items()
        },
        "overlap": overlap,
        "limitations": "Exact normalized pairs and group IDs only. Near duplicates and upstream "
        "pretraining overlap are not detected.",
    }
    if training_limit is not None:
        if training_limit < 1:
            raise ValueError("training limit must be positive")
        selected = random.Random(seed).sample(
            splits["train"], min(training_limit, len(splits["train"]))
        )
        selected_pairs = {
            (
                " ".join(r["premise"].casefold().split()),
                " ".join(r["hypothesis"].casefold().split()),
            )
            for r in selected
        }
        result["sampled_train_overlap"] = {
            "count": len(selected),
            "seed": seed,
            "validation_pairs": len(selected_pairs & pairs["validation"]),
            "test_pairs": len(selected_pairs & pairs["test"]),
        }
    return result

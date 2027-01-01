"""Prepare FEVER gold-evidence pairs for factual-domain experiments."""

import json
import random
from pathlib import Path

from datasets import load_dataset

from fable.data import read_rows, write_rows

FEVER_GOLD_REVISION = "39fc477d37d30d4b11dfb0669ec49fbc3725207a"
FEVER_LABELS = {"SUPPORTS": 0, "NOT ENOUGH INFO": 1, "REFUTES": 2}


def prepare_fact(root: Path) -> None:
    """Preserve upstream splits and join supplied evidence for each claim."""
    dataset = load_dataset("copenlu/fever_gold_evidence", revision=FEVER_GOLD_REVISION)
    counts = {}
    for split in ("train", "validation", "test"):
        rows = []
        for record in dataset[split]:
            label = FEVER_LABELS.get(record["label"])
            evidence = [
                str(item[2]).strip()
                for item in record["evidence"]
                if len(item) >= 3 and item[2] and str(item[2]).strip()
            ]
            claim = record["claim"].strip()
            if label is None or not evidence or not claim:
                continue
            rows.append(
                {
                    "id": str(record["id"]),
                    "group": str(record["id"]),
                    "premise": " ".join(evidence),
                    "hypothesis": claim,
                    "label": label,
                }
            )
        write_rows(root / "support" / f"{split}.jsonl", rows)
        counts[split] = len(rows)
    write_rows(
        root / "support" / "metadata.jsonl",
        [
            {
                "dataset": "copenlu/fever_gold_evidence",
                "revision": FEVER_GOLD_REVISION,
                "counts": counts,
                "note": "NEI uses retrieved evidence. Joined evidence may include alternatives.",
            }
        ],
    )


def prepare_fact_relevance(root: Path, seed: int = 42) -> None:
    """Create weak retrieval pairs from supported and refuted FEVER evidence."""
    counts = {}
    for split in ("train", "validation", "test"):
        source = read_rows(root / "support" / f"{split}.jsonl")
        seen: set[tuple[str, str]] = set()
        positives = []
        for row in source:
            pair = (row["hypothesis"].casefold(), row["premise"].casefold())
            if row["label"] in (0, 2) and pair not in seen:
                seen.add(pair)
                positives.append(row)
        rng = random.Random(f"{seed}:{split}")
        output = root / "relevance" / f"{split}.jsonl"
        output.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with output.open("w", encoding="utf-8") as handle:
            for i, row in enumerate(positives):
                other = rng.choice(positives)
                for _ in range(30):
                    if (
                        other["group"] != row["group"]
                        and other["hypothesis"].casefold() != row["hypothesis"].casefold()
                        and other["premise"].casefold() != row["premise"].casefold()
                    ):
                        break
                    other = rng.choice(positives)
                else:
                    continue
                for label, evidence in ((1, row["premise"]), (0, other["premise"])):
                    item = {
                        "id": f"{split}:{i}:{label}",
                        "group": row["group"],
                        "premise": row["hypothesis"],
                        "hypothesis": evidence,
                        "label": label,
                    }
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                    count += 1
        counts[split] = count
    write_rows(
        root / "relevance" / "metadata.jsonl",
        [
            {
                "seed": seed,
                "counts": counts,
                "note": "Random other-claim evidence is weak negative data.",
            }
        ],
    )

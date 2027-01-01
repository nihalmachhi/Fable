"""Task specific dataset adapters with reproducible group splits."""

import hashlib
import json
import random
from pathlib import Path

from datasets import load_dataset

LABELS = {
    "support": ["entailment", "neutral", "contradiction"],
    "relevance": ["irrelevant", "relevant"],
}
MULTINLI_REVISION = "da70db2af9d09693783c3320c4249840212ee221"
SCIFACT_REVISION = "b3b5335604bf5ee3c4447671af975ea25143d4f5"
SCIFACT_QRELS_REVISION = "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029"


def validation_group(group: str, seed: int) -> bool:
    digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % 10 == 0


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_support(root: Path, seed: int = 42, revision: str = MULTINLI_REVISION) -> None:
    """Prepare MultiNLI with grouped training validation and matched evaluation."""
    data = load_dataset("nyu-mll/multi_nli", revision=revision)
    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    seen: set[tuple[str, str]] = set()
    for split in ("train", "validation_matched"):
        for row in data[split]:
            label = int(row["label"])
            pair = (row["premise"].strip(), row["hypothesis"].strip())
            if label not in range(3) or not all(pair) or pair in seen:
                continue
            seen.add(pair)
            target = (
                "test"
                if split != "train"
                else "validation"
                if validation_group(str(row["promptID"]), seed)
                else "train"
            )
            splits[target].append(
                {
                    "id": row["pairID"],
                    "group": str(row["promptID"]),
                    "premise": pair[0],
                    "hypothesis": pair[1],
                    "label": label,
                }
            )
    for split, rows in splits.items():
        write_rows(root / "support" / f"{split}.jsonl", rows)
    write_rows(
        root / "support" / "metadata.jsonl",
        [
            {
                "dataset": "nyu-mll/multi_nli",
                "revision": revision or "unresolved",
                "seed": seed,
                "test": "validation_matched",
                "counts": {k: len(v) for k, v in splits.items()},
            }
        ],
    )


def prepare_relevance(root: Path, seed: int = 42) -> None:
    """Prepare SciFact pairs using judged positives and sampled unjudged negatives."""
    corpus = {
        str(r["_id"]): (r.get("title", "") + " " + r["text"]).strip()
        for r in load_dataset("BeIR/scifact", "corpus", split="corpus", revision=SCIFACT_REVISION)
    }
    queries = {
        str(r["_id"]): r["text"]
        for r in load_dataset("BeIR/scifact", "queries", split="queries", revision=SCIFACT_REVISION)
    }
    qrels = load_dataset("BeIR/scifact-qrels", revision=SCIFACT_QRELS_REVISION)
    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    keys = sorted(corpus)
    for split in ("train", "test"):
        positive: dict[str, set[str]] = {}
        for row in qrels[split]:
            if int(row["score"]) > 0:
                positive.setdefault(str(row["query-id"]), set()).add(str(row["corpus-id"]))
        for qid, docs in sorted(positive.items()):
            if qid not in queries:
                continue
            target = (
                "test"
                if split == "test"
                else "validation"
                if validation_group(qid, seed)
                else "train"
            )
            negatives = rng.sample(
                [k for k in keys if k not in docs], min(len(docs), len(keys) - len(docs))
            )
            for label, ids in ((1, sorted(docs)), (0, negatives)):
                for did in ids:
                    if did in corpus and corpus[did] and queries[qid].strip():
                        splits[target].append(
                            {
                                "id": f"{qid}:{did}",
                                "group": qid,
                                "premise": queries[qid],
                                "hypothesis": corpus[did],
                                "label": label,
                            }
                        )
    for split, rows in splits.items():
        write_rows(root / "relevance" / f"{split}.jsonl", rows)
    write_rows(
        root / "relevance" / "metadata.jsonl",
        [
            {
                "dataset": "BeIR/scifact",
                "revision": SCIFACT_REVISION,
                "qrels_revision": SCIFACT_QRELS_REVISION,
                "seed": seed,
                "negative_policy": "unjudged random",
                "counts": {k: len(v) for k, v in splits.items()},
            }
        ],
    )


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]

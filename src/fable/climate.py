"""Prepare Climate FEVER as an external evidence verification benchmark."""

from pathlib import Path

from datasets import load_dataset

from fable.data import write_rows

CLIMATE_REVISION = "ae61ccb9320a78109a246414139ff3a2bd677b8b"


def prepare_climate(root: Path, revision: str | None = None) -> None:
    """Flatten evidence labels, keeping the original test split intact."""
    name = "tdiggelm/climate_fever"
    revision = revision or CLIMATE_REVISION
    data = load_dataset(name, revision=revision, split="test")
    mapping = {0: 0, 1: 2, 2: 1}
    rows = []
    for claim in data:
        for evidence in claim["evidences"]:
            label = int(evidence["evidence_label"])
            if label not in mapping or not evidence["evidence"].strip():
                continue
            rows.append(
                {
                    "id": evidence["evidence_id"],
                    "group": claim["claim_id"],
                    "premise": evidence["evidence"],
                    "hypothesis": claim["claim"],
                    "label": mapping[label],
                }
            )
    write_rows(root / "climate" / "test.jsonl", rows)
    write_rows(
        root / "climate" / "metadata.jsonl",
        [{"dataset": name, "revision": revision, "count": len(rows), "split": "test"}],
    )

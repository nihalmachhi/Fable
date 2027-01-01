"""Convert locally supplied FEVER claims and Wikipedia sentence files."""

import json
from pathlib import Path

from fable.data import write_rows


def prepare_fever(claims: Path, wiki: Path, output: Path) -> dict:
    """Extract complete annotated evidence sets for supported and refuted claims."""
    records = []
    needed: set[tuple[str, int]] = set()
    with claims.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("label") not in {"SUPPORTS", "REFUTES"}:
                continue
            for group in row.get("evidence", []):
                keys = [
                    (str(e[2]), int(e[3]))
                    for e in group
                    if len(e) >= 4 and e[2] is not None and e[3] is not None
                ]
                if keys:
                    needed.update(keys)
                    records.append((row, keys))
    sentences = {}
    with wiki.open(encoding="utf-8") as handle:
        for line in handle:
            page = json.loads(line)
            title = str(page["id"])
            for entry in page.get("lines", "").splitlines():
                fields = entry.split("\t", 2)
                if len(fields) >= 2 and fields[0].isdigit():
                    key = (title, int(fields[0]))
                    if key in needed:
                        sentences[key] = fields[1]
    result: list[dict] = []
    for row, keys in records:
        if not all(sentences.get(key) for key in keys):
            continue
        result.append(
            {
                "id": f"{row['id']}:{len(result)}",
                "group": str(row["id"]),
                "premise": " ".join(sentences[key] for key in keys),
                "hypothesis": row["claim"],
                "label": 0 if row["label"] == "SUPPORTS" else 2,
            }
        )
    write_rows(output, result)
    return {
        "evidence_sets": len(result),
        "missing_sets": len(records) - len(result),
        "note": "NOT ENOUGH INFO omitted because no gold evidence is supplied",
    }

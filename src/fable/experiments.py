"""Held out evaluation and local performance measurements."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi

from fable.data import LABELS, read_rows
from fable.metrics import classification_metrics
from fable.models import EmbeddingBaseline, TransformerPairs
from fable.performance import peak_memory_bytes


def evaluate(
    task: str,
    model_path: Path,
    data_path: Path,
    output: Path,
    limit: int | None = None,
    predictions_path: Path | None = None,
    group_claims: bool = False,
) -> dict:
    """Evaluate a saved model on the untouched test split."""
    rows = read_rows(data_path)
    if limit:
        rows = rows[:limit]
    predictor = TransformerPairs(model_path)
    probs = predictor.predict([(r["premise"], r["hypothesis"]) for r in rows])
    if predictions_path:
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        predictions_path.write_text(
            json.dumps(
                {
                    "model": str(model_path),
                    "data": str(data_path),
                    "task": task,
                    "rows": [
                        {"id": r["id"], "probabilities": p}
                        for r, p in zip(rows, probs, strict=True)
                    ],
                }
            ),
            encoding="utf-8",
        )
    names = LABELS[task]
    ordered = [[p[n] for n in names] for p in probs]
    report = {
        "task": task,
        "split": str(data_path),
        "count": len(rows),
        "metrics": classification_metrics([r["label"] for r in rows], ordered, names),
    }
    if group_claims:
        if task != "support":
            raise ValueError("claim grouping is only available for support")
        grouped: dict[tuple[str, str], list[tuple[int, list[float]]]] = {}
        for row, probabilities in zip(rows, ordered, strict=True):
            grouped.setdefault((row["group"], row["hypothesis"]), []).append(
                (row["label"], probabilities)
            )
        consistent = [values for values in grouped.values() if len({v[0] for v in values}) == 1]
        report["claim_group_metrics"] = classification_metrics(
            [values[0][0] for values in consistent],
            [np.mean([v[1] for v in values], axis=0).tolist() for values in consistent],
            names,
        )
        report["claim_groups_excluded"] = len(grouped) - len(consistent)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    errors = [
        {"id": r["id"], "label": r["label"], "prediction": int(np.argmax(p))}
        for r, p in zip(rows, ordered, strict=True)
        if int(np.argmax(p)) != r["label"]
    ]
    output.with_suffix(".errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    examples = []
    for row, probabilities in zip(rows, ordered, strict=True):
        prediction = int(np.argmax(probabilities))
        if prediction != row["label"]:
            examples.append(
                {
                    "id": row["id"],
                    "premise": row["premise"][:500],
                    "hypothesis": row["hypothesis"][:500],
                    "actual": names[row["label"]],
                    "predicted": names[prediction],
                }
            )
            if len(examples) >= 20:
                break
    output.with_suffix(".examples.json").write_text(
        json.dumps(examples, indent=2), encoding="utf-8"
    )
    return report


def benchmark(
    model_path: Path, data_path: Path, count: int = 100, batch_size: int = 16, device: str = "cpu"
) -> dict:
    """Measure warm inference latency and serialized checkpoint size."""
    rows = read_rows(data_path)[:count]
    if not rows or batch_size < 1:
        raise ValueError("nonempty data and positive batch size required")
    pairs = [(r["premise"], r["hypothesis"]) for r in rows]
    model = TransformerPairs(model_path, device=device)
    model.predict(pairs[:1])
    timings = []
    for pair in pairs:
        start = time.perf_counter()
        model.predict([pair])
        if model.device.startswith("cuda"):
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
    start = time.perf_counter()
    for i in range(0, len(pairs), batch_size):
        model.predict(pairs[i : i + batch_size])
    elapsed = time.perf_counter() - start
    return {
        "count": len(pairs),
        "device": model.device,
        "process_peak_memory_bytes": peak_memory_bytes(),
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated()
        if model.device.startswith("cuda")
        else None,
        "size_bytes": sum(p.stat().st_size for p in model_path.rglob("*") if p.is_file()),
        "p50_ms": float(np.percentile(timings, 50) * 1000),
        "p95_ms": float(np.percentile(timings, 95) * 1000),
        "batch_size": batch_size,
        "batch_examples_per_second": len(pairs) / elapsed,
    }


def relevance_baselines(data_path: Path, embedding_path: str) -> dict:
    """Compare lexical and embedding signals on the same labelled pairs."""
    rows = read_rows(data_path)
    encoder = EmbeddingBaseline(embedding_path)
    pairs = [(r["premise"], r["hypothesis"]) for r in rows]
    cosine = encoder.similarity(pairs)
    corpus = [doc.lower().split() for _, doc in pairs]
    bm25 = BM25Okapi(corpus)
    scores = [
        float(bm25.get_batch_scores(query.lower().split(), [i])[0])
        for i, (query, _) in enumerate(pairs)
    ]
    return {
        "count": len(rows),
        "bm25": scores,
        "cosine": cosine,
        "labels": [r["label"] for r in rows],
        "note": "Raw pair scores; select thresholds on validation data.",
    }

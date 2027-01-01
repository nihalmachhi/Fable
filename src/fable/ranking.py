"""Query level ranking evaluation on prepared SciFact pairs."""

from collections import defaultdict
from pathlib import Path

from fable.comparison import LexicalFeatures
from fable.data import read_rows
from fable.metrics import ranking_metrics
from fable.models import EmbeddingBaseline, TransformerPairs


def evaluate_ranking(model_path: Path, data_root: Path, embedding_model: str | None = None) -> dict:
    """Compare lexical and neural rankings within each sampled query group."""
    train = read_rows(data_root / "relevance" / "train.jsonl")
    test = read_rows(data_root / "relevance" / "test.jsonl")
    lexical = LexicalFeatures().fit(train).transform(test)
    predictions = TransformerPairs(model_path).predict(
        [(r["premise"], r["hypothesis"]) for r in test]
    )
    groups: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(test):
        groups[row["group"]].append(i)
    result: dict[str, dict] = {}
    score_sets = [
        ("bm25", [float(v[0]) for v in lexical]),
        ("tfidf_cosine", [float(v[1]) for v in lexical]),
        ("neural", [p["relevant"] for p in predictions]),
    ]
    if embedding_model:
        pairs = [(r["premise"], r["hypothesis"]) for r in test]
        score_sets.append(
            ("embedding_cosine", EmbeddingBaseline(embedding_model).similarity(pairs))
        )
    for name, scores in score_sets:
        result[name] = {}
        for k in (1, 3, 5):
            measurements = []
            for indices in groups.values():
                relevant = {str(i) for i in indices if test[i]["label"] == 1}
                ranked = [str(i) for i in sorted(indices, key=lambda i: -scores[i])]
                measurements.append(ranking_metrics(relevant, ranked, k))
            result[name][str(k)] = {
                key: sum(m[key] for m in measurements) / len(measurements)
                for key in measurements[0]
            }
    return {
        "queries": len(groups),
        "pairs": len(test),
        "metrics": result,
        "scope": "sampled candidates with unjudged negatives, not full corpus retrieval",
    }

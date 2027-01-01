"""Compare lexical, neural and thresholded predictions on the same split."""

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from fable.data import LABELS, read_rows
from fable.metrics import classification_metrics
from fable.models import TransformerPairs


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


class LexicalFeatures:
    """Fit corpus statistics on training premises only."""

    def fit(self, rows: list[dict]) -> "LexicalFeatures":
        documents = [r["premise"] for r in rows]
        self.vectorizer = TfidfVectorizer().fit(documents + [r["hypothesis"] for r in rows])
        self.df = Counter(t for doc in documents for t in set(tokens(doc)))
        self.n = len(documents)
        self.avg_len = sum(len(tokens(d)) for d in documents) / max(1, self.n)
        return self

    def transform(self, rows: list[dict]) -> np.ndarray:
        left = self.vectorizer.transform([r["premise"] for r in rows])
        right = self.vectorizer.transform([r["hypothesis"] for r in rows])
        cosine = np.asarray(left.multiply(right).sum(axis=1)).ravel()
        values = []
        for row, sim in zip(rows, cosine, strict=True):
            doc, query = tokens(row["premise"]), tokens(row["hypothesis"])
            freq = Counter(doc)
            bm25 = 0.0
            for term in set(query):
                tf = freq[term]
                idf = math.log(1 + (self.n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                bm25 += (
                    idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(doc) / max(1, self.avg_len)))
                )
            overlap = len(set(doc) & set(query)) / max(1, len(set(query)))
            values.append([bm25, sim, overlap, len(doc), len(query)])
        return np.asarray(values)


def compare(task: str, model: Path, data: Path, predictions_path: Path | None = None) -> dict:
    """Fit a lexical baseline on train and evaluate on the official test file."""
    train = read_rows(data / task / "train.jsonl")
    test = read_rows(data / task / "test.jsonl")
    # Bound the lexical fit deterministically for memory usage.
    if len(train) > 20000:
        rng = np.random.default_rng(42)
        train = [train[i] for i in rng.choice(len(train), 20000, replace=False)]
    lexical = LexicalFeatures().fit(train)
    classifier = LogisticRegression(max_iter=1000, random_state=42)
    classifier.fit(lexical.transform(train), [r["label"] for r in train])
    names = LABELS[task]
    truth = [r["label"] for r in test]
    baseline = classifier.predict_proba(lexical.transform(test)).tolist()
    if predictions_path:
        saved = json.loads(predictions_path.read_text(encoding="utf-8"))
        if saved["task"] != task or saved["model"] != str(model):
            raise ValueError("Prediction task or model does not match")
        if saved["data"] != str(data / task / "test.jsonl"):
            raise ValueError("Prediction dataset does not match")
        if [r["id"] for r in saved["rows"]] != [r["id"] for r in test]:
            raise ValueError("Prediction IDs do not match test records")
        probabilities = [r["probabilities"] for r in saved["rows"]]
    else:
        predictor = TransformerPairs(model)
        probabilities = predictor.predict([(r["premise"], r["hypothesis"]) for r in test])
    neural = [[p[n] for n in names] for p in probabilities]
    # Apply the same support gates as the SDK. No source metadata is present here.
    gated = []
    for p in probabilities:
        if task == "support":
            label = 2 if p["contradiction"] >= 0.7 else 0 if p["entailment"] >= 0.7 else 1
        else:
            label = int(p["relevant"] >= 0.5)
        gated.append([float(i == label) for i in range(len(names))])
    hybrid = classification_metrics(truth, gated, names)
    hybrid.pop("ece")
    hybrid.pop("brier")
    return {
        "task": task,
        "count": len(test),
        "baseline_train_count": len(train),
        "lexical": classification_metrics(truth, baseline, names),
        "neural": classification_metrics(truth, neural, names),
        "threshold_policy": hybrid,
        "limitations": "Lexical logistic regression uses BM25, TF-IDF cosine and overlap. "
        "Metadata is absent in these pairs. Hybrid utility is a ranking signal and is not "
        "a comparable multiclass probability. The threshold policy is a partial hybrid "
        "comparison because these datasets lack source and freshness labels.",
    }

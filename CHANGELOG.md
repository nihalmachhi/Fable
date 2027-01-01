# Changelog

## 0.1.0

Initial experimental release candidate.

- Local relevance and claim support classifiers with a typed Python SDK.
- Evidence ranking, freshness, provenance and duplicate handling.
- Bounded retrieval recommendations, FastAPI and optional Groq generation.
- Reproducible data preparation, training, evaluation and MLflow tracking.
- ONNX export, quantization and CPU benchmarking.

The FEVER support checkpoint reached 0.8033 macro F1 by row and 0.7967 by
claim group. It scored 0.4091 on external Climate FEVER. Upstream training
overlap is possible. Source quality and end to end answer quality still
require independent annotations. See [evaluation](docs/evaluation.md)
before deployment.

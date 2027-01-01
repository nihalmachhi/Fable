# Fable

See the evidence. Trust the answer.

## Live demo

Try [Fable on Hugging Face Spaces](https://huggingface.co/spaces/NihalMachhi/fable).
Enter a question, claim and evidence passages to view relevance, support and
contradiction scores. The demo uses the published
[support](https://huggingface.co/NihalMachhi/fable) and
[relevance](https://huggingface.co/NihalMachhi/fable-relevance) checkpoints.
Scores are experimental and cannot establish source truth.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/fable/` | Python SDK, models, training, CLI and API |
| `config/` | Training and scoring configurations |
| `tests/` | Automated tests |
| `space/` | Gradio deployment for Hugging Face |
| `docs/` and `research/` | Evaluation, limitations and research notes |
| `examples/` | Sample evaluation requests |

Fable evaluates supplied passages against explicit claims. It combines local
relevance and support classifiers with provenance, freshness and redundancy
signals, and returns a typed evidence report. It cannot establish truth from
unverified sources.

The factual-domain checkpoint and its limitations are described in the
[evaluation report](docs/evaluation.md) and [model card](docs/model_card.md).
FEVER test macro F1 was 0.8033 by row and 0.7967 by claim group.
External Climate FEVER macro F1 was only 0.4091.

## Installation

Install Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). From the
repository root, install dependencies and copy the environment example.

Windows PowerShell

```powershell
uv sync --extra dev --extra research
Copy-Item .env.example .env
```

Linux and macOS

```bash
uv sync --extra dev --extra research
cp .env.example .env
```

## Prepare and train

These commands work in both shells. Training downloads public data and model
weights and can take an hour or more on CPU. The relevance initialization
depends on the SciFact checkpoint trained in the first step.

```text
uv run fable prepare --task relevance
uv run fable train --task relevance --output artifacts/models/relevance
uv run fable prepare-fact
uv run fable prepare-fact-relevance
uv run fable train --task support --data data/fever_splits --output artifacts/models/support_fever --config config/fact_training.json --limit 6000
uv run fable train --task relevance --data data/fever_splits --output artifacts/models/relevance_fever --config config/fact_relevance.json --limit 6000
uv run fable calibrate --task support --model artifacts/models/support_fever --validation data/fever_splits/support/validation.jsonl --limit 2000
```

Use new output directories when retraining calibrated checkpoints. The support
and relevance training runs select checkpoints using validation macro F1.
MLflow records runs in a local SQLite database. The FEVER relevance negatives
are sampled and may contain relevant material.

## Evaluate and run

```text
uv run fable evaluate --task support --model artifacts/models/support_fever --data data/fever_splits/support/test.jsonl --output artifacts/reports/fever.json --predictions artifacts/reports/fever_predictions.json --group-claims
uv run fable compare --task support --model artifacts/models/support_fever --data data/fever_splits --predictions artifacts/reports/fever_predictions.json --output artifacts/reports/comparison.json
uv run fable evaluate --task relevance --model artifacts/models/relevance_fever --data data/fever_splits/relevance/test.jsonl --output artifacts/reports/relevance.json
uv run fable evaluate-pipeline --support artifacts/models/support_fever --relevance artifacts/models/relevance_fever --data data/fever_splits/support/test.jsonl --count 1000 --config config/fact_scoring.json --output artifacts/reports/pipeline.json
uv run fable benchmark --model artifacts/models/support_fever --data data/fever_splits/support/test.jsonl
uv run fable demo --model artifacts/models/support_fever --relevance artifacts/models/relevance_fever --scoring config/fact_scoring.json --input examples/request.json
uv run fable demo --model artifacts/models/support_fever --relevance artifacts/models/relevance_fever --scoring config/fact_scoring.json --input examples/conflict.json
uv run fable demo --model artifacts/models/support_fever --relevance artifacts/models/relevance_fever --scoring config/fact_scoring.json --input examples/request.json --groq
uv run uvicorn fable.api:app
```

The supplied scoring configuration was selected on 500 validation cases.
To repeat threshold selection, use `fable tune-pipeline` with the validation
split and the same model paths. The command writes a trial report and a
configuration file. Do not tune on the test split.

The optional Groq provider receives the question and selected text. Set
`GROQ_API_KEY` in `.env` to enable it. The local extractive fallback works
without a key. Live generation has not been verified.

## Python SDK

```python
from fable import Document, Fable
from fable.settings import ScoringConfig

checker = Fable.from_pretrained(
    "artifacts/models/support_fever",
    relevance_path="artifacts/models/relevance_fever",
    config=ScoringConfig.from_file("config/fact_scoring.json"),
)
report = checker.evaluate(
    "What is retrieval augmented generation?",
    [Document(id="doc1", text="RAG combines retrieval with generation.",
              claim="RAG combines retrieval with generation.")],
)
print(report.model_dump_json(indent=2))
```

Supply `quality_path` for a separately trained source classifier or
`embedding_path` for semantic similarity. Otherwise source quality is
unknown and duplication uses TF-IDF. Pass `historical=True` for questions
where age should not reduce freshness. The API accepts the same documents
at `POST /evaluate` and reads the model paths from `.env`.

## Other experiments

MultiNLI and SciFact experiments remain available through `fable prepare`,
`fable train`, `fable evaluate` and `fable rank`. Climate FEVER can be
prepared with `fable prepare-climate` and evaluated as an external domain
check. See [dataset details](docs/dataset_card.md) and the
[factual-domain design](research/factual_domain_experiment.md).

```text
uv run fable audit-data --task support --data data/fever_splits --training-limit 6000 --output artifacts/reports/audit.json
uv run fable export --model artifacts/models/support_fever --output artifacts/onnx/support.onnx --quantize
uv run fable compare-onnx --task support --model artifacts/models/support_fever --onnx artifacts/onnx/support.int8.onnx --data data/fever_splits/support/validation.jsonl --output artifacts/reports/onnx.json
```

The pipeline evaluation uses one supplied passage and one unjudged distractor.
It does not evaluate full retrieval, source credibility or generated answers.
Source quality and answer metrics require human annotations. See the
[annotation guide](docs/source_annotation.md).

## Development

```text
uv run pytest tests/test_engine.py
uv run pytest --cov=fable
uv run ruff check src tests
uv run mypy src/fable
```

The code is distributed under the [MIT license](LICENSE). Dataset and model
terms apply separately. See [architecture](docs/architecture.md),
[limitations](docs/limitations.md) and [contributing](CONTRIBUTING.md).

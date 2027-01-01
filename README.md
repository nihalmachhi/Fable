# Fable

### See the evidence. Trust the answer.

**Evidence intelligence for AI agents and Retrieval-Augmented Generation (RAG) systems.**

Fable evaluates retrieved passages against explicit claims to help AI applications understand whether information is relevant, supports a claim, contradicts it, or provides insufficient evidence.

It combines locally run relevance and support classifiers with evidence-selection logic and additional signals for provenance, freshness and redundancy.

**[Live Demo](https://huggingface.co/spaces/NihalMachhi/fable) · [GitHub](https://github.com/nihalmachhi/Fable) · [Report an Issue](https://github.com/nihalmachhi/Fable/issues)**

---

## Overview

Retrieving information is not the same as finding reliable evidence.

A RAG system can retrieve documents that look relevant but contain outdated information, contradict one another, or fail to support the answer being generated.

Fable is an evidence-evaluation layer designed to help developers inspect retrieved information before it is used by an AI application.

Given a claim and a collection of passages, Fable evaluates:

- **Relevance:** Is the passage related to the claim?
- **Support:** Does the passage support the claim?
- **Contradiction:** Does the passage provide evidence against the claim?
- **Evidence selection:** Which passages should be retained or rejected?
- **Freshness:** Is the information potentially outdated?
- **Provenance:** Is source information available?
- **Redundancy:** Are multiple passages repeating similar information?

Fable returns a structured evidence report containing scores, classifications, warnings, conflicts and selection decisions.

> Fable is an experimental evidence-evaluation system, not a truth detector. Its predictions depend on model quality, supplied evidence and available metadata.

## Try Fable

The interactive Hugging Face demo lets you submit a question, claim and evidence passages.

**[Open the Fable Demo](https://huggingface.co/spaces/NihalMachhi/fable)**

The demo displays relevance, support and contradiction scores alongside evidence classifications and warnings.

## How It Works

```text
       User Question / Claim
                |
                v
       Retrieved Documents
                |
                v
       Document Normalization
                |
          +-----+-----+
          |           |
          v           v
     Relevance    Support /
     Classifier   Contradiction
          |           |
          +-----+-----+
                |
                v
       Evidence Evaluation
                |
       +--------+---------+
       |        |         |
       v        v         v
    Scoring  Conflicts  Redundancy
       |        |         |
       +--------+---------+
                |
                v
       Evidence Selection
                |
                v
       Structured Report
                |
                v
       AI Application
```

Fable evaluates supplied passages. It does not replace the retrieval system or independently establish whether a source is truthful.

## Benchmark Results

The following results are from the documented Fable evaluation runs.

### 1. FEVER Support Evaluation

| Metric | Result |
|---|---:|
| Test rows | 18,774 |
| Support Macro F1 | **80.33%** |
| Claim-group Macro F1 | 79.67% |
| Expected Calibration Error | 0.0075 |
| Lexical Logistic Regression Baseline | 29.54% |

The model was fine-tuned using 6,000 FEVER gold-evidence training rows.

On a common 2,000-row validation sample:

| Model | Macro F1 |
|---|---:|
| Pretrained model | 68.73% |
| Fine-tuned model | 82.58% |

The reported test result reached the 80% row-level target. Claim-group F1 remained slightly below that target.

### 2. Per-Class Support Performance

| Class | F1 |
|---|---:|
| Entailment | 84.51% |
| Neutral | 75.05% |
| Contradiction | 81.42% |

These results show that performance differs across evidence relationships, particularly for neutral examples.

### 3. FEVER Relevance Evaluation

| Metric | Result |
|---|---:|
| Test pairs | 19,172 |
| Relevance Macro F1 | **93.03%** |
| Expected Calibration Error | 0.0250 |
| Best validation Macro F1 | 94.20% |

The relevance classifier was initialized from a SciFact checkpoint and fine-tuned on 6,000 FEVER pairs.

The negative examples were sampled from other claims' evidence. Some sampled negatives may still be relevant, so this benchmark is easier than realistic retrieval evaluation.

### 4. Evidence Selection

| Metric | Result |
|---|---:|
| Selection Precision | 80.12% |
| Supported-selection Recall | 82.35% |
| Selection F1 | **81.22%** |
| Abstained cases | 674 / 1,000 |

The selection thresholds were chosen on 500 validation cases and evaluated using a frozen selection policy.

This evaluation uses supplied evidence and a distractor. It does not represent full-corpus retrieval performance.

### 5. Cross-Domain Evaluation

| Benchmark | Support Macro F1 |
|---|---:|
| FEVER | 80.33% |
| Climate FEVER | **40.91%** |

Climate FEVER is an important limitation.

The significant performance drop indicates that the current factual-domain model does not generalize reliably to this external domain.

Fable should not currently be relied upon for cross-domain factual verification without additional evaluation and domain-specific validation.

### 6. Runtime and Model Size

Reported CPU measurements:

| Metric | Result |
|---|---:|
| Original checkpoint directory | 131.75 MB |
| CPU P50 latency | 25.06 ms |
| CPU P95 latency | 40.76 ms |
| Batch throughput | 29.18 examples/sec |
| Batch size | 16 |
| Process peak memory | 686.7 MB |

#### INT8 ONNX comparison

| Metric | PyTorch | INT8 ONNX |
|---|---:|---:|
| Model size | 131.75 MB | 32.48 MB |
| P50 latency | 38.02 ms | 13.08 ms |
| Macro F1 on 100 validation rows | 85.76% | 84.57% |

The INT8 ONNX file is approximately 75% smaller than the original checkpoint directory.

The ONNX timing measurements were collected during concurrent work and should be treated as preliminary. PyTorch remains the default inference path.

All performance measurements are specific to the documented machine and benchmark setup.

## Important Evaluation Limitations

Fable is an active research project. Its benchmark results should be interpreted within their evaluation boundaries.

1. **Cross-domain generalization:** Climate FEVER performance remains weak.
2. **Possible upstream exposure:** The FineCat pretrained model uses a broad fact-verification mixture. Independent upstream exposure to benchmark material cannot be ruled out.
3. **Dataset overlap:** The full prepared support training split shared two normalized pairs with test. The actual 6,000-row training sample shared no exact normalized pairs with validation or test.
4. **Relevance negatives:** Sampled negative examples may still contain relevant evidence.
5. **Selection evaluation:** The pipeline evaluation uses one supplied passage and one unjudged distractor rather than full-corpus retrieval.
6. **Source quality:** Human-labelled source-quality annotations are not currently bundled.
7. **Answer correctness:** The benchmark does not establish the correctness of generated answers.
8. **Calibration:** Confidence scores should not be interpreted as guaranteed probabilities of truth.

See [docs/evaluation.md](docs/evaluation.md) for the detailed methodology and results.

## Installation

### Requirements

- Python 3.11 or 3.12
- [uv](https://docs.astral.sh/uv/)
- Git

Clone the repository:

```bash
git clone https://github.com/nihalmachhi/Fable.git
cd Fable
```

Install dependencies:

```bash
uv sync --extra dev --extra research
```

Create your environment file.

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**

```bash
cp .env.example .env
```

## Quick Start

Fable includes a Python SDK, CLI and FastAPI interface.

### Python SDK

```python
from fable import Document, Fable
from fable.settings import ScoringConfig

checker = Fable.from_pretrained(
    "artifacts/models/support_fever",
    relevance_path="artifacts/models/relevance_fever",
    config=ScoringConfig.from_file(
        "config/fact_scoring.json"
    ),
)

report = checker.evaluate(
    "What is retrieval augmented generation?",
    [
        Document(
            id="doc1",
            text="RAG combines retrieval with generation.",
            claim="RAG combines retrieval with generation.",
        ),
    ],
)

print(report.model_dump_json(indent=2))
```

The example assumes that the model checkpoints have already been prepared or downloaded to the specified paths.

### CLI

Evaluate a supplied example:

```bash
uv run fable demo \
  --model artifacts/models/support_fever \
  --relevance artifacts/models/relevance_fever \
  --scoring config/fact_scoring.json \
  --input examples/request.json
```

Test contradictory evidence:

```bash
uv run fable demo \
  --model artifacts/models/support_fever \
  --relevance artifacts/models/relevance_fever \
  --scoring config/fact_scoring.json \
  --input examples/conflict.json
```

### FastAPI

Start the API:

```bash
uv run uvicorn fable.api:app
```

The evaluation endpoint is:

```http
POST /evaluate
```

The API reads model paths from the environment configuration.

## Training and Evaluation

Fable includes workflows for preparing datasets, training classifiers, evaluating predictions and comparing inference backends.

### Training

The documented workflow:

```bash
uv run fable prepare --task relevance

uv run fable train \
  --task relevance \
  --output artifacts/models/relevance

uv run fable prepare-fact

uv run fable prepare-fact-relevance

uv run fable train \
  --task support \
  --data data/fever_splits \
  --output artifacts/models/support_fever \
  --config config/fact_training.json \
  --limit 6000

uv run fable train \
  --task relevance \
  --data data/fever_splits \
  --output artifacts/models/relevance_fever \
  --config config/fact_relevance.json \
  --limit 6000
```

### Evaluation

```bash
uv run fable evaluate \
  --task support \
  --model artifacts/models/support_fever \
  --data data/fever_splits/support/test.jsonl \
  --output artifacts/reports/fever.json \
  --predictions artifacts/reports/fever_predictions.json \
  --group-claims
```

Evaluate relevance:

```bash
uv run fable evaluate \
  --task relevance \
  --model artifacts/models/relevance_fever \
  --data data/fever_splits/relevance/test.jsonl \
  --output artifacts/reports/relevance.json
```

Evaluate the evidence-selection pipeline:

```bash
uv run fable evaluate-pipeline \
  --support artifacts/models/support_fever \
  --relevance artifacts/models/relevance_fever \
  --data data/fever_splits/support/test.jsonl \
  --count 1000 \
  --config config/fact_scoring.json \
  --output artifacts/reports/pipeline.json
```

### ONNX Export

Export and quantize:

```bash
uv run fable export \
  --model artifacts/models/support_fever \
  --output artifacts/onnx/support.onnx \
  --quantize
```

Compare ONNX and PyTorch:

```bash
uv run fable compare-onnx \
  --task support \
  --model artifacts/models/support_fever \
  --onnx artifacts/onnx/support.int8.onnx \
  --data data/fever_splits/support/validation.jsonl \
  --output artifacts/reports/onnx.json
```

## Repository Structure

```text
Fable/
├── .github/
│   └── workflows/
├── config/
│   └── Training and scoring configurations
├── docs/
│   └── Evaluation and technical documentation
├── examples/
│   └── Sample evaluation requests
├── research/
│   └── Research experiments and notes
├── scripts/
│   └── Utility scripts
├── space/
│   └── Hugging Face Gradio application
├── src/
│   └── fable/
│       ├── Core engine
│       ├── Models
│       ├── Training
│       ├── CLI
│       └── API
├── tests/
│   └── Automated tests
├── pyproject.toml
├── uv.lock
├── CHANGELOG.md
├── CONTRIBUTING.md
└── README.md
```

## Technology Stack

| Technology | Role |
|---|---|
| Python | Core implementation |
| PyTorch | Model training and inference |
| Transformers | Pretrained language models |
| scikit-learn | Evaluation metrics and baselines |
| ONNX | Portable model export |
| ONNX Runtime | Optimized inference |
| FastAPI | HTTP API |
| Gradio | Interactive demo |
| MLflow | Experiment tracking |
| uv | Dependency and environment management |

## Intended Use Cases

Fable is designed to be explored as an evidence-evaluation component in:

- Retrieval-Augmented Generation systems.
- AI research assistants.
- Document analysis pipelines.
- Knowledge-base applications.
- AI agent workflows.
- Evidence inspection and selection systems.

Fable currently evaluates supplied evidence. Full retrieval quality, source credibility and generated-answer correctness require additional systems and evaluation.

## Roadmap

- [x] Support classification
- [x] Relevance classification
- [x] Evidence scoring and selection
- [x] Contradiction detection
- [x] Structured evidence reports
- [x] CLI interface
- [x] Python SDK
- [x] FastAPI interface
- [x] Hugging Face demo
- [x] ONNX export and INT8 experiment
- [ ] Improve cross-domain generalization
- [ ] Strengthen independent benchmark evaluation
- [ ] Expand real-world retrieval evaluation
- [ ] Improve source-quality evaluation with human annotations
- [ ] Publish a stable developer package
- [ ] Expand integration examples

## Contributing

Contributions, bug reports and research discussions are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Add tests for your changes.
4. Run the test suite and lint checks.
5. Open a pull request describing your changes.

Run tests:

```bash
uv run pytest --cov=fable
```

Run linting:

```bash
uv run ruff check src tests
```

Run type checking:

```bash
uv run mypy src/fable
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

The Fable source code is distributed under the MIT License.

See [LICENSE](LICENSE).

Dataset and pretrained-model licences and usage terms apply separately.

---

**Built by [Nihal Machhi](https://github.com/nihalmachhi)**

Fable is an experimental open-source project exploring how AI systems can evaluate evidence before using it to generate answers.

**See the evidence. Trust the answer.**

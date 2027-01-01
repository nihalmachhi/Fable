# Project status

## Research and design

The reports in `research/` cover the literature, related systems, dataset
selection, architecture and evaluation plan. The design separates passage
relevance from claim support and combines the results with transparent metadata,
freshness and redundancy signals.

## Foundation and data

The package lives in `src/fable/`, with configuration in `config/` and
dependencies in `pyproject.toml` and `uv.lock`. The adapters prepare MultiNLI
and SciFact from pinned revisions. Climate FEVER is an optional external test
set. The FEVER converter accepts locally supplied source files. Data and model
artifacts are excluded from version control.

## Training and evaluation

The selected checkpoints are `artifacts/models/support_fever` and
`artifacts/models/relevance_fever`. Both were fine tuned on FEVER-derived
training pairs. The support model scored 0.8033 macro F1 on test rows and
0.7967 when grouped by claim. See [evaluation](evaluation.md) for limitations
and the earlier MultiNLI and SciFact experiments. MLflow runs are stored in
the local SQLite tracking database.
The external Climate FEVER score remains 0.4091. Source-quality and
generated-answer validation still require independent annotations.

## SDK and integration

The SDK is in `engine.py` and `schemas.py`. Scoring, optional quality
training, sentence excerpts, bounded search recommendations, generation and the
API are in their corresponding modules. Source quality and end to end
evaluation require independent human annotations. The repository includes no
such labels. The requested instruction detector is outside the implemented
scope.

## Validation and release

Ruff, mypy and the automated test suite are available through uv. Windows
installation and execution were tested. Linux and macOS commands are provided
for portability and remain unverified on those platforms. No public release
has been published.

## Phase inventory

| Phase | Files and outcomes |
| --- | --- |
| Research | `research/*.md` records the literature, data and evaluation choices. |
| Foundation | `pyproject.toml`, `uv.lock`, `config/` and CI workflows support installation and checks. |
| Baselines | `comparison.py`, `ranking.py` and `metrics.py` implement lexical, embedding and neural comparisons. |
| Training | `training.py`, `data.py`, `fact_data.py`, `climate.py`, `fever.py` and `tracking.py` cover data preparation and local training. |
| Scoring | `engine.py`, `scoring.py`, `schemas.py`, `quality.py` and `sentences.py` implement evidence evaluation. |
| Agent integration | `agent.py` provides bounded decisions and search callbacks. Instruction detection was not implemented. |
| Optimization | `optimization.py` and `performance.py` support ONNX, quantization and measurement. |
| Demonstration | `generation.py`, `api.py`, `cli.py` and `examples/` provide local and optional Groq interfaces. |
| Evaluation | `experiments.py`, `calibration.py`, `fact_pipeline.py`, `audit.py`, `pipeline_metrics.py` and `weighting.py` support evaluation and annotation-based analysis. |
| Release checks | `tests/`, `README.md`, `docs/` and `CONTRIBUTING.md` cover validation and usage. |

The Windows checks passed 20 tests, Ruff and mypy. An in-process API
request with the real checkpoints returned HTTP 200. The test suite emits
one Starlette deprecation warning.

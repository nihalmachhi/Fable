# Architecture

The SDK accepts validated documents with explicit claims. Separate pair classifiers estimate relevance and entailment. Contradiction comparisons between claims can flag conflicting documents. A support threshold gates selection. Metadata completeness and a configurable time decay are reported separately. TF-IDF similarity and maximal marginal relevance reduce duplication. Scores are experimental and require validation in the deployment domain.

The optional source classifier accepts structured provenance features. Train it only with human reviewed annotations using `fable train-quality --data annotations.jsonl --output artifacts/quality.joblib`. Each row needs a document, a binary label and a split. Assign each source to only one split.

The agent decision function returns bounded recommendations. A caller owns execution and must enforce its own timeouts and retries.

# Source annotation guide

Use a human reviewer to assess whether the supplied provenance is adequate for the intended use. Record the evidence for the decision and the review date separately. Label 1 when the reviewer can trace the passage to a named primary source or an accountable publication with documented review. Label 0 when provenance is demonstrably inadequate. Exclude ambiguous cases from binary training and retain them for review.

Keep claim support independent of this label. A reviewed publication can contain unsupported claims. Assign all examples from a source to one split. Reserve a source held out test set and report class balance and agreement between reviewers.

Each JSONL row supplied to `train-quality` contains `document`, `label` and `split`. Document fields follow the SDK schema. No human annotations are bundled.

# Evaluation plan

Tune on validation only. Report held-out accuracy, macro, micro and weighted F1, per-class precision and recall, confusion matrices, ECE and multiclass Brier score. For retrieval report P@K, recall, MRR and nDCG using query-level judgments. Compare lexical and embedding baselines, the neural classifier and hybrid selection on matching examples where tasks are comparable. Report unsupported selection and context reduction separately from classification metrics. Evaluate generation only with independently annotated claims and citations.

Measure serialized size, process memory, warm and cold latency, P50, P95, throughput and batch size on named hardware. Record seeds, dataset versions and split provenance. Report error examples and limitations. The 0.80 macro F1 and ECE below 0.10 targets are unverified until real experiments finish. Tune weights and thresholds only on validation.

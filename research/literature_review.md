# Literature review

Natural language inference (NLI) estimates whether a premise entails, contradicts or leaves a hypothesis unresolved. It is conditional on the supplied text and cannot establish real-world truth. Retrieval relevance asks a different question: whether a passage helps answer a query. Semantic similarity alone cannot establish either entailment or truth.

FEVER (Thorne et al., 2018) pairs Wikipedia-derived claims with evidence and verdicts. MultiNLI (Williams et al., 2018) uses human-labelled sentence pairs across genres. Fable uses pair classification for support and keeps retrieval relevance separate. BEIR (Thakur et al., 2021) demonstrates the value of BM25 and cross-domain retrieval evaluation. AVeriTeC 2025 (Akhtar et al.) evaluates verdicts together with retrieved evidence under compute constraints. Its web claims expose context and temporal issues beyond sentence NLI.

Source quality requires observable provenance and human labels for supervised assessment. Until such labels exist, Fable reports metadata completeness as a heuristic. Freshness is query dependent. Old historical evidence can remain useful. Redundancy can be reduced with similarity and maximal marginal relevance, while retaining distinct conflicting passages. Calibration must be measured on held-out data.

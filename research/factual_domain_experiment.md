# Factual-domain experiment

## Design

The [FEVER gold-evidence dataset](https://huggingface.co/datasets/copenlu/fever_gold_evidence)
provides supplied evidence for supported and refuted claims and retrieved
evidence for insufficient-information claims. It is closer to Fable's
claim-support task than MultiNLI. The [dataset paper](https://aclanthology.org/2020.emnlp-main.256/)
describes the evidence construction. The dataset card lists CC BY-SA 3.0
and GPL 3.0; consult the upstream terms before redistribution.

The adapter preserves the pinned upstream splits and joins supplied evidence
sentences per row. Some rows repeat claims or evidence. Multiple sentences
may include alternatives. Labels describe the claim against the evidence
construction and may be imperfect for individual passages.

The experiment starts from the pinned FineCat NLI initialization and uses
validation macro F1 for checkpoint selection. The initial trial samples 6,000
training rows and 2,000 validation rows with seed 42. A separate fixed
2,000-row validation sample compares the initialization and fine tune.
No Climate FEVER examples are used for training or selection.

The claim-group evaluation averages probabilities within a claim group.
The pipeline evaluation adds one sampled, unjudged distractor per claim.
This measures a limited selection task and cannot establish retrieval,
source-quality or generated-answer performance.

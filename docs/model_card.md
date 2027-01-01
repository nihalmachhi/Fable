# Model card

## Intended use

Fable ranks supplied passages and assesses whether they support explicit
claims. It is unsuitable as an authority on truth or as the sole basis for
consequential decisions.

## Checkpoints

The support model fine tunes
[FineCat NLI v2 XS](https://huggingface.co/dleemiller/finecat-nli-v2-xs)
on 6,000 FEVER gold-evidence rows for two epochs. It uses a 256-token
sequence limit and a learning rate of 0.000005. The relevance model fine
tunes MiniLM L6 from the SciFact checkpoint on 6,000 FEVER relevance
pairs. Its negative examples are sampled and may be relevant.

The support model uses temperature scaling fitted on 2,000 validation
examples. The scoring thresholds were selected on 500 validation cases.
Configurations and pinned upstream revisions are recorded in the code and
local training reports.

## Results

The support model scored 0.8033 macro F1 over 18,774 FEVER test rows and
0.7967 when averaging predictions by claim group. On the shared
2,000-row validation sample, FineCat improved from 0.6873 to 0.8258 after
fine tuning. See [evaluation](evaluation.md) for baselines and limitations.

FineCat was trained on a broad NLI and fact-verification mixture. Its
upstream data may overlap these benchmarks. FEVER evidence is supplied,
and insufficient-information examples use retrieved evidence. These scores
do not measure end-to-end factual accuracy.

The external Climate FEVER result was 0.4091 macro F1. The model remains
unreliable for cross-domain fact verification.

## Limitations

English sentence inference can fail on long passages, subtle negation,
numbers, domain shifts and context dependent claims. Training data may
encode social and genre biases. The model does not verify source truth.
Source quality requires independent annotations. Upstream model and dataset
terms apply separately.

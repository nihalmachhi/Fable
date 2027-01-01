# Model design

Use a Transformer sequence classification cross encoder over (evidence, claim) with entailment, neutral and contradiction outputs. Train a separate relevance classifier over (question, passage). Shared pretrained candidates are configurable. Start with MiniLM L6 and compare paraphrase MiniLM L3 on identical validation data before selecting a production model. Sentence embedding pretraining is not evidence of NLI accuracy. Both candidates require task fine tuning.

L6 has approximately 22 million parameters and L3 approximately 17 million. FP32 weights alone exceed 20 MB. Evaluate ONNX and INT8 size, latency and quality before making footprint claims. The model is independent of optional answer generation. Keep quality, freshness and usefulness separate from support. Apply support gates before ranking.

The initial matched CPU trial used 256 training and 256 validation pairs for one epoch. L3 achieved validation macro F1 0.3673 and L6 0.3437. These small samples do not establish a reliable ranking. The extended experiment uses L3 for its smaller footprint and evaluates it on more data. The relevance model remains L6.

After the extended run remained below target, a further candidate was selected for
an exploratory fine tune. [FineCat NLI v2 XS](https://huggingface.co/dleemiller/finecat-nli-v2-xs)
is an Apache 2.0 NLI cross encoder with 32 million parameters, based on Ettin.
Its model card reports training on a mixture including NLI datasets. MultiNLI
evaluation may therefore overlap upstream training and cannot establish independent
generalization. The original CLIMATE-FEVER test provides an additional domain check,
with unknown upstream overlap. The candidate has a larger footprint than L3.

# Dataset card

MultiNLI is a human annotated English inference corpus by Williams, Nangia and Bowman. Its labels are entailment, neutral and contradiction. Training examples are grouped by prompt ID into train and validation. The matched validation set is reserved for testing. The mismatched split is not currently used.

SciFact is an English scientific claim retrieval dataset distributed through BEIR. Query judgments provide positives. Sampled unjudged passages are weak negatives. Queries are grouped across splits. The BEIR SciFact cards list CC BY SA 4.0. MultiNLI includes material with multiple licenses. Consult the original terms before redistributing examples.

Dataset metadata is written beside each split. The dataset adapters remove exact duplicate NLI pairs. The public test splits are reserved for final evaluation.

The optional FEVER converter accepts original claim JSONL and Wikipedia page JSONL. It preserves complete evidence sets and omits claims without gold evidence. Run `fable prepare-fever --claims CLAIMS --wiki WIKI --output OUTPUT` on locally obtained files from [FEVER](https://fever.ai/). The resulting labels cover support and refutation only. They require separate evaluation from the three class NLI task.

The optional `prepare-climate` command prepares the original [CLIMATE-FEVER](https://huggingface.co/datasets/tdiggelm/climate_fever) test split for external evaluation. Evidence labels, rather than overall claim verdicts, are mapped to NLI labels. The source card does not specify a license. Consult upstream terms before redistribution. The dataset is not used for training or tuning.

The `prepare-fact` command prepares [FEVER gold evidence](https://huggingface.co/datasets/copenlu/fever_gold_evidence)
at a pinned revision under `data/fever_splits/support`. It retains the
upstream splits, joins evidence sentences and skips empty evidence. The
insufficient-information examples use retrieved evidence. Repeated claims
and pairs make claim-group metrics useful alongside row-level metrics.
See [the experiment design](../research/factual_domain_experiment.md).

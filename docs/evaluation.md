# Evaluation

## Factual-domain support

The selected model was fine tuned on 6,000 FEVER gold-evidence rows. The
validation checkpoint score rose from 0.8143 at epoch one to 0.8253 at
epoch two. On a common 2,000-row validation sample, the pretrained model
scored 0.6873 macro F1 and the fine tune scored 0.8258. Temperature scaling
was fitted on validation data only.

On 18,774 test rows the calibrated model scored 0.8033 macro F1, ECE 0.0075.
The lexical logistic regression baseline scored 0.2954. Averaging predictions
by claim group gave 0.7967 macro F1 across 9,999 claims. The 0.80 target
was narrowly reached at row level and missed at claim level.

Per-class F1 was 0.8451 for entailment, 0.7505 for neutral and 0.8142 for
contradiction. Inspected errors included missing entity context, implicit
contradictions and claims whose supporting details were absent. These
examples were inspected after selection.

The FEVER split contains repeated pairs and claims. The full prepared support
train split shared two normalized pairs with test. The actual 6,000-row
training sample shared none with validation or test. Exact-match checks cannot
detect near duplicates or upstream pretraining overlap. FineCat used a broad
fact-verification mixture, so independent upstream exposure cannot be ruled out.

## Relevance and selection

The relevance model was initialized from the SciFact checkpoint and fine tuned
on 6,000 FEVER pairs. Positive examples use supported or refuted evidence.
Negative examples use other claims' evidence and may be relevant. The best
validation macro F1 was 0.9420.

On 19,172 test relevance pairs, macro F1 was 0.9303 and ECE was 0.0250.
The sampled negative construction makes this an easier task than real
retrieval. The 6,000-row relevance training sample had no exact normalized
pair overlap with validation or test.

Thresholds were selected on 500 validation cases using one supplied passage
and one unjudged distractor. Best selection F1 was 0.8430 with the FEVER
relevance model and 0.6786 with the SciFact model. The chosen thresholds
are recorded in `config/fact_scoring.json`. This evaluation uses the claim as
the query and does not measure retrieval over a real corpus.

On 1,000 test cases the frozen selection policy achieved precision 0.8012,
supported-selection recall 0.8235 and F1 0.8122. It abstained on 674 cases.
The test sample is drawn from rows and can repeat claims. Distractors are
assumed non-supporting and may be relevant.

## Runtime

On 100 CPU pairs, the selected checkpoint directory occupied 131,749,141
bytes. Warm P50 latency was 25.06 ms, P95 was 40.76 ms and batch throughput
was 29.18 examples per second at batch size 16. Process peak memory was
686,686,208 bytes. These measurements are specific to this machine.

The selected support checkpoint's INT8 ONNX file was 32,481,145 bytes.
On the first 100 validation rows, PyTorch macro F1 was 0.8576 and INT8 was
0.8457. P50 latency was 38.02 ms and 13.08 ms respectively. These timings
were collected during concurrent work. PyTorch remains the default.

## External domain check

The FEVER-trained support model scored 0.4091 macro F1 on 7,675 Climate
FEVER pairs, with ECE 0.1202. Entailment F1 was 0.2022 and contradiction F1
was 0.2646. This remains poor and is close to the earlier MultiNLI-trained
model's 0.4089. Fable should not be relied on for cross-domain verification.

## Earlier experiments

The extended MiniLM L3 support run scored 0.5041 macro F1 on the MultiNLI
test split, versus 0.4600 for the lexical baseline. The earlier FineCat
MultiNLI fine tune scored 0.8006 on that split and 0.4089 on Climate FEVER.
FineCat lists MultiNLI among its training sources, so the MultiNLI result
cannot establish independent generalization.

The SciFact relevance model scored 0.9145 macro F1 on 678 test pairs, versus
0.9203 for lexical logistic regression. On 300 sampled query groups, neural
MRR at one was 0.9733, BM25 was 0.9633 and embedding cosine was 1.0000.
These easy sampled candidates cannot estimate full-corpus retrieval quality.

## Evaluation boundaries

The `evaluate-pipeline` command measures selection against supplied evidence
and a weak distractor. It does not evaluate source credibility, freshness,
actual retrieval or generated answers. The `evaluate-annotations` command
aggregates independent answer annotations. No human source-quality or
answer annotations are bundled.

Climate FEVER was not used for training or threshold selection. Its earlier
results informed the decision to pursue factual-domain training, so later
results are an external diagnostic rather than a pristine final test.

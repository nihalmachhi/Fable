"""ONNX export, dynamic quantization and local inference."""

import json
from pathlib import Path
from typing import Any

import torch

from fable.models import TransformerPairs


class Logits(torch.nn.Module):
    """Expose only classifier logits for export."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            inputs["token_type_ids"] = token_type_ids
        return self.model(**inputs).logits


def export(model_path: Path, output: Path, quantize: bool = False) -> None:
    """Export a local classifier with variable batch and sequence lengths."""
    predictor = TransformerPairs(model_path, device="cpu")
    output.parent.mkdir(parents=True, exist_ok=True)
    sample = predictor.tokenizer("Example evidence", "Example claim", return_tensors="pt")
    wrapper = Logits(predictor.model).eval()
    input_names = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in sample]
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            tuple(sample[k] for k in input_names),
            str(output),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes={
                **{k: {0: "batch", 1: "sequence"} for k in input_names},
                "logits": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            str(output), str(output.with_suffix(".int8.onnx")), weight_type=QuantType.QInt8
        )


class OnnxPairs:
    """Run an exported classifier using ONNX Runtime on CPU."""

    def __init__(self, onnx_path: Path, model_path: Path, max_length: int = 256):
        import onnxruntime as ort
        from transformers import AutoConfig

        from fable.tokenization import load_tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = load_tokenizer(str(model_path), local_files_only=True)
        self.labels = AutoConfig.from_pretrained(str(model_path), local_files_only=True).id2label
        self.max_length = max_length
        self.input_names = [item.name for item in self.session.get_inputs()]
        calibration = model_path / "calibration.json"
        self.temperature = (
            float(json.loads(calibration.read_text(encoding="utf-8"))["temperature"])
            if calibration.exists()
            else 1.0
        )

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        import numpy as np

        results: list[dict[str, float]] = []
        for start in range(0, len(pairs), 32):
            batch = pairs[start : start + 32]
            tokens = self.tokenizer(
                [p[0] for p in batch],
                [p[1] for p in batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            logits = self.session.run(
                ["logits"],
                {k: tokens[k] for k in self.input_names},
            )[0]
            logits = logits / self.temperature
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = exp / exp.sum(axis=1, keepdims=True)
            results.extend(
                {str(self.labels[i]).lower(): float(p) for i, p in enumerate(row)} for row in probs
            )
        return results


def compare_onnx(
    task: str, model_path: Path, onnx_path: Path, data_path: Path, count: int = 100
) -> dict:
    """Measure CPU quality and latency on the same examples for both runtimes."""
    import time

    import numpy as np

    from fable.data import LABELS, read_rows
    from fable.metrics import classification_metrics

    rows = read_rows(data_path)[:count]
    if not rows:
        raise ValueError("comparison requires examples")
    pairs = [(r["premise"], r["hypothesis"]) for r in rows]
    names = LABELS[task]
    truth = [r["label"] for r in rows]
    result: dict[str, Any] = {}
    for name, predictor in (
        ("pytorch", TransformerPairs(model_path, device="cpu")),
        ("onnx", OnnxPairs(onnx_path, model_path)),
    ):
        predictor.predict(pairs[:1])
        timings = []
        for pair in pairs:
            start = time.perf_counter()
            predictor.predict([pair])
            timings.append((time.perf_counter() - start) * 1000)
        probs = predictor.predict(pairs)
        result[name] = {
            "metrics": classification_metrics(truth, [[p[n] for n in names] for p in probs], names),
            "p50_ms": float(np.percentile(timings, 50)),
            "p95_ms": float(np.percentile(timings, 95)),
        }
    result["onnx_bytes"] = onnx_path.stat().st_size
    result["count"] = len(rows)
    return result

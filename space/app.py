"""Public Fable evidence evaluation demo."""

import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import spaces
import torch
from huggingface_hub import snapshot_download

from fable import Document, Fable
from fable.settings import ScoringConfig


@lru_cache(maxsize=1)
def checker() -> Fable:
    """Download both public checkpoints once per Space process."""
    torch.set_num_threads(2)
    os.environ["MODEL_DEVICE"] = "cuda"
    support = snapshot_download("NihalMachhi/fable")
    relevance = snapshot_download("NihalMachhi/fable-relevance")
    config = ScoringConfig.from_file(Path(__file__).parent / "config" / "fact_scoring.json")
    return Fable.from_pretrained(support, relevance_path=relevance, config=config)


engine = checker()


@spaces.GPU
def evaluate(question: str, claim: str, passage: str, second: str) -> dict:
    """Evaluate up to two supplied passages against a claim."""
    second = second or ""
    if not question.strip() or not claim.strip() or not passage.strip():
        raise gr.Error("Enter a question, claim and first passage.")
    if any(len(value) > 12000 for value in (question, claim, passage, second)):
        raise gr.Error("Each field must be 12,000 characters or fewer.")
    documents = [Document(id="passage-1", text=passage, claim=claim)]
    if second.strip():
        documents.append(Document(id="passage-2", text=second, claim=claim))
    return engine.evaluate(question, documents).model_dump(mode="json")


demo = gr.Interface(
    fn=evaluate,
    inputs=[
        gr.Textbox(label="Question"),
        gr.Textbox(label="Claim to verify"),
        gr.Textbox(label="Evidence passage", lines=5),
        gr.Textbox(label="Second passage (optional)", lines=5),
    ],
    outputs=gr.JSON(label="Evidence report"),
    title="Fable",
    description="Evaluate claim support and relevance in supplied passages. "
    "Scores are experimental and do not establish source truth.",
    examples=[
        [
            "Did the city open the public library on Monday?",
            "The city opened the public library on Monday.",
            "The city opened the public library on Monday morning.",
            "The city did not open the public library on Monday. It remained closed all day.",
        ]
    ],
    analytics_enabled=False,
)

if __name__ == "__main__":
    demo.launch()

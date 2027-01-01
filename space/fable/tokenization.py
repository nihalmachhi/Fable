"""Load compatible fast tokenizers from local or pinned model repositories."""

from transformers import AutoTokenizer, PreTrainedTokenizerFast


def load_tokenizer(path: str, **kwargs):
    """Handle tokenizer metadata written by newer Transformers releases."""
    try:
        return AutoTokenizer.from_pretrained(path, **kwargs)
    except ValueError as exc:
        if "TokenizersBackend" not in str(exc):
            raise
        return PreTrainedTokenizerFast.from_pretrained(path, **kwargs)

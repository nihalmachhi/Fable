---
title: Fable
emoji: 📚
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12"
app_file: app.py
license: mit
---

# Fable

Evaluate the relevance and support of supplied passages against an explicit
claim. This experimental demo uses the
[support model](https://huggingface.co/NihalMachhi/fable) and
[relevance model](https://huggingface.co/NihalMachhi/fable-relevance).

FEVER test macro F1 was 0.8033 by row and 0.7967 by claim group. Climate
FEVER macro F1 was 0.4091. Possible upstream training overlap and weak
cross-domain results limit generalization. Fable does not verify source truth.
The code is MIT licensed. Model and dataset terms apply separately.

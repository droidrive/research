"""Rerank candidate descriptions with the pinned CPU MiniLM classifier."""

import json
from functools import lru_cache
from pathlib import Path

import torch

from runner import MAX_LENGTH, PAIR_COUNT, logits_of, rank as rank_eight


@lru_cache(maxsize=1)
def _load_model():
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    directory = Path(snapshot_download(
        repo_id="cross-encoder/ms-marco-MiniLM-L6-v2",
        revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
        allow_patterns=[
            "config.json", "model.safetensors", "tokenizer_config.json",
            "tokenizer.json", "vocab.txt",
        ],
    ))
    settings = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
    keys = (
        "model_max_length", "do_lower_case", "tokenize_chinese_chars",
        "strip_accents", "pad_token", "unk_token", "cls_token", "sep_token", "mask_token",
    )
    tokenizer = BertTokenizerFast(
        vocab_file=str(directory / "vocab.txt"),
        tokenizer_file=str(directory / "tokenizer.json"),
        **{key: settings[key] for key in keys},
    )
    config = BertConfig.from_json_file(directory / "config.json")
    model = BertForSequenceClassification(config).cpu().float()
    weights = load_file(directory / "model.safetensors", device="cpu")
    positions = weights.pop("bert.embeddings.position_ids")
    if not torch.equal(positions, model.bert.embeddings.position_ids):
        raise ValueError("Stored position IDs differ from built-in BERT")
    model.load_state_dict(weights, strict=True)
    return model.eval(), tokenizer


@torch.inference_mode()
def rank(query, descriptions):
    """Return raw scores in input order and ranked zero-based indices."""
    descriptions = list(descriptions)
    if not descriptions:
        return [], []
    model, tokenizer = _load_model()
    if len(descriptions) == PAIR_COUNT:
        return rank_eight(model, tokenizer, query, descriptions)

    inputs = tokenizer(
        [query] * len(descriptions), descriptions,
        padding=True, truncation="longest_first", max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    scores = logits_of(model(**inputs).logits, len(descriptions))
    order = sorted(range(len(descriptions)), key=scores.__getitem__, reverse=True)
    return scores, order

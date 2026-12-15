"""Rank eight descriptions with a caller's original FP32 MiniLM model."""

from itertools import combinations
from math import isfinite

import torch


FIELDS = ("input_ids", "token_type_ids", "attention_mask")
PAIR_COUNT = 8
MAX_LENGTH = 192
CUTS = tuple(cuts for count in range(4)
             for cuts in combinations(range(1, PAIR_COUNT), count))


def choose_cuts(lengths):
    """Return optimal cut positions for eight ascending token lengths."""
    best_cost = float("inf")
    best_cuts = ()
    # CUTS already visits fewer batches and then lexicographically earlier cuts.
    for cuts in CUTS:
        start = 0
        cost = 32 * len(cuts)
        for end in (*cuts, PAIR_COUNT):
            cost += (end - start) * lengths[end - 1]
            start = end
        if cost < best_cost:
            best_cost, best_cuts = cost, cuts
    return best_cuts


def pad_batch(encoded, indices, width, tokenizer):
    pads = (tokenizer.pad_token_id, tokenizer.pad_token_type_id, 0)
    inputs = {}
    for name, pad in zip(FIELDS, pads):
        column = encoded[name]
        rows = []
        for index in indices:
            values = column[index]
            rows.append(values + [pad] * (width - len(values)))
        inputs[name] = torch.tensor(rows, dtype=torch.int64, device="cpu")
    return inputs


def logits_of(output, count):
    if tuple(output.shape) != (count, 1):
        raise ValueError("Expected one raw logit per pair")
    return output[:, 0].tolist()


def rank_logits(logits):
    if len(logits) != PAIR_COUNT or any(
        type(value) not in (float, int) or not isfinite(value) for value in logits
    ):
        raise ValueError("Expected eight finite raw logits")
    return sorted(range(PAIR_COUNT), key=logits.__getitem__, reverse=True)


def rank_split(predict, tokenizer, query, descriptions, partition, observe=None):
    encoded = tokenizer([query] * PAIR_COUNT, list(descriptions),
                        padding=False, truncation="longest_first", max_length=MAX_LENGTH)
    lengths = [len(row) for row in encoded["input_ids"]]
    indices = sorted(range(PAIR_COUNT), key=lengths.__getitem__)
    sorted_lengths = [lengths[index] for index in indices]
    logits = [None] * PAIR_COUNT
    start = 0
    for end in (*partition(sorted_lengths), PAIR_COUNT):
        batch = indices[start:end]
        inputs = pad_batch(encoded, batch, sorted_lengths[end - 1], tokenizer)
        values = logits_of(predict(**inputs), len(batch))
        if observe is not None:
            observe(batch, inputs, values)
        for index, value in zip(batch, values):
            logits[index] = value
        start = end
    return logits, rank_logits(logits)


@torch.inference_mode()
def rank(model, tokenizer, query, descriptions, *, observe=None):
    """Return raw logits in supplied order and ranked zero-based indices.

    Supply an eval-mode CPU BertForSequenceClassification with its original
    FP32 parameters and a right-padding BertTokenizerFast. Set the CPU thread
    counts when starting the application.
    """
    if len(descriptions) != PAIR_COUNT:
        raise ValueError("Expected eight descriptions")
    return rank_split(lambda **inputs: model(**inputs).logits,
                      tokenizer, query, descriptions, choose_cuts, observe)

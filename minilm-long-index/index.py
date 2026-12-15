"""Build and search the fixed MiniLM passage index using local FP32 MiniLM."""

import json
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

DIMENSIONS = 384
CONTENT = 254
MAX_WINDOWS = 6
GROUP = 32
BATCH = 16
METHODS = ("prefix", "ends", "fp32", "int8", "int4")
HEADER = struct.Struct("<4sBII")
MAGIC = b"MLI1"
UINT = np.dtype("<u4")
FLOAT = np.dtype("<f4")
HALF = np.dtype("<f2")


def window_starts(token_count):
    count = min(MAX_WINDOWS, max(1, (token_count + CONTENT - 1) // CONTENT))
    if count == 1:
        return (0,)
    return tuple(i * (token_count - CONTENT) // (count - 1) for i in range(count))


class Encoder:
    """Use explicit built-in BERT classes and verified local model files."""

    def __init__(self, directory):
        import torch
        from safetensors.torch import load_file
        from transformers import BertConfig, BertModel, BertTokenizerFast

        self.torch = torch
        self.tokenizer = BertTokenizerFast(
            tokenizer_file=str(directory / "tokenizer.json"),
            vocab_file=str(directory / "vocab.txt"),
            model_max_length=CONTENT + 2,
            **json.loads((directory / "special_tokens_map.json").read_bytes()),
        )
        config = BertConfig(**json.loads((directory / "config.json").read_bytes()))
        self.model = BertModel(config).cpu().float().eval()
        state = load_file(str(directory / "model.safetensors"), device="cpu")
        position_ids = state.pop("embeddings.position_ids")
        if not torch.equal(position_ids, self.model.embeddings.position_ids):
            raise ValueError("Stored position IDs differ from built-in BERT")
        self.model.load_state_dict(state, strict=True)

    def content_ids(self, text):
        return self.tokenizer.encode(
            text, add_special_tokens=False, truncation=False, padding=False, verbose=False
        )

    def encode(self, windows):
        torch = self.torch
        cls_id, sep_id = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
        sequences = [[cls_id, *window, sep_id] for window in windows]
        batch = self.tokenizer.pad(
            {"input_ids": sequences}, padding=True, return_attention_mask=True, return_tensors="pt"
        )
        with torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            return torch.nn.functional.normalize(pooled, p=2, dim=1).numpy()

    def query(self, text):
        return self.encode([self.content_ids(text)[:CONTENT]])[0]


def prepare_documents(encoder, documents):
    """Take (docid, text) pairs in any order and return sorted, windowed input."""
    items = sorted(documents, key=lambda item: item[0].encode("utf-8"))
    ids = tuple(docid for docid, _ in items)
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Documents need distinct, nonempty IDs")
    offsets = [0]
    starts, windows, token_counts = [], [], []
    for _, text in items:
        tokens = encoder.content_ids(text)
        positions = window_starts(len(tokens))
        token_counts.append(len(tokens))
        starts.extend(positions)
        windows.extend(tokens[start:start + CONTENT] for start in positions)
        offsets.append(len(starts))
    return ids, offsets, starts, windows, token_counts


def encode_documents(encoder, windows):
    return np.concatenate([
        encoder.encode(windows[first:first + BATCH])
        for first in range(0, len(windows), BATCH)
    ])


def select_windows(method, offsets, starts, vectors):
    if method not in ("prefix", "ends"):
        return offsets, starts, vectors
    selected, selected_offsets = [], [0]
    for first, end in zip(offsets, offsets[1:]):
        selected.append(first)
        if method == "ends" and end > first + 1:
            selected.append(end - 1)
        selected_offsets.append(len(selected))
    return selected_offsets, np.asarray(starts)[selected], vectors[selected]


def quantize4(vectors):
    groups = vectors.reshape(len(vectors), DIMENSIONS // GROUP, GROUP)
    maxima = np.abs(groups).max(axis=2)
    scales = np.where(maxima == 0, 1, maxima / 7).astype(HALF)
    divisors = scales.astype(FLOAT)[..., None]
    codes = np.divide(groups, divisors, out=np.zeros_like(groups), where=divisors != 0)
    nibbles = (np.rint(codes).clip(-7, 7).astype(np.int8) & 15).astype(np.uint8)
    nibbles = nibbles.reshape(len(vectors), DIMENSIONS)
    return scales, nibbles[:, ::2] | (nibbles[:, 1::2] << 4)


def decode4(scales, packed):
    nibbles = np.empty((len(packed), DIMENSIONS), dtype=np.int8)
    nibbles[:, ::2] = packed & 15
    nibbles[:, 1::2] = packed >> 4
    signed = (nibbles ^ 8) - 8
    return (signed.reshape(len(packed), DIMENSIONS // GROUP, GROUP)
            * scales.astype(FLOAT)[..., None]).reshape(len(packed), DIMENSIONS)


def quantize8(vectors):
    maxima = np.abs(vectors).max(axis=1)
    scales = np.where(maxima == 0, 1, maxima / 127).astype(FLOAT)
    codes = np.rint(vectors / scales[:, None]).clip(-127, 127).astype(np.int8)
    return scales, codes


def offsets_for(lengths):
    offsets = np.zeros(len(lengths) + 1, dtype=UINT)
    np.cumsum(lengths, out=offsets[1:])
    return offsets


def serialize(method, ids, offsets, starts, vectors):
    """Serialize only document IDs, offsets, winning-start lookup and vectors."""
    if vectors.shape != (len(starts), DIMENSIONS) or not np.isfinite(vectors).all():
        raise ValueError("Window encodings have invalid shape or scores")
    id_bytes = [docid.encode("utf-8") for docid in ids]
    parts = [
        HEADER.pack(MAGIC, METHODS.index(method), len(ids), len(vectors)),
        offsets_for([len(value) for value in id_bytes]).tobytes(),
        b"".join(id_bytes),
        np.asarray(offsets, dtype=UINT).tobytes(),
        np.asarray(starts, dtype=UINT).tobytes(),
    ]
    if method == "int4":
        scales, codes = quantize4(vectors)
        parts.extend((scales.tobytes(), codes.tobytes()))
    elif method == "int8":
        scales, codes = quantize8(vectors)
        parts.extend((scales.tobytes(), codes.tobytes()))
    else:
        parts.append(vectors.astype(FLOAT, copy=False).tobytes())
    return b"".join(parts)


def write_index(path, payload):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def build_index(encoder, documents, path):
    """Build the fixed int4 index from unrelated (docid, text) pairs."""
    ids, offsets, starts, windows, _ = prepare_documents(encoder, documents)
    vectors = encode_documents(encoder, windows)
    write_index(path, serialize("int4", ids, offsets, starts, vectors))


class Index:
    def __init__(self, method, ids, offsets, starts, vectors):
        self.method = method
        self.ids = ids
        self.offsets = offsets
        self.starts = starts
        self.vectors = vectors

    @classmethod
    def open(cls, path):
        """Load a self-contained index and materialize FP32 vectors once."""
        data = Path(path).read_bytes()
        if len(data) < HEADER.size:
            raise ValueError("Truncated index header")
        magic, method_code, doc_count, window_count = HEADER.unpack_from(data)
        if magic != MAGIC or method_code >= len(METHODS) or not doc_count:
            raise ValueError("Invalid index header")
        method = METHODS[method_code]
        cursor = HEADER.size

        def take(dtype, count):
            nonlocal cursor
            array = np.frombuffer(data, dtype=dtype, count=count, offset=cursor)
            cursor += array.nbytes
            return array

        id_offsets = take(UINT, doc_count + 1)
        id_size = int(id_offsets[-1])
        if id_offsets[0] or np.any(id_offsets[1:] <= id_offsets[:-1]):
            raise ValueError("Invalid ID offsets")
        keys = [data[cursor + a:cursor + b] for a, b in zip(id_offsets, id_offsets[1:])]
        if keys != sorted(set(keys)):
            raise ValueError("Document IDs are not in unique UTF-8 order")
        ids = tuple(key.decode("utf-8") for key in keys)
        cursor += id_size
        offsets = take(UINT, doc_count + 1).astype(np.intp)
        counts = np.diff(offsets)
        if offsets[0] or offsets[-1] != window_count or np.any((counts < 1) | (counts > MAX_WINDOWS)):
            raise ValueError("Invalid window offsets")
        starts = take(UINT, window_count).copy()
        if method == "int4":
            scales = take(HALF, window_count * (DIMENSIONS // GROUP))
            packed = take(np.uint8, window_count * (DIMENSIONS // 2))
            vectors = decode4(
                scales.reshape(window_count, -1), packed.reshape(window_count, -1)
            )
        elif method == "int8":
            scales = take(FLOAT, window_count)
            codes = take(np.int8, window_count * DIMENSIONS).reshape(window_count, DIMENSIONS)
            vectors = codes * scales[:, None]
        else:
            vectors = take(FLOAT, window_count * DIMENSIONS).reshape(window_count, DIMENSIONS).copy()
        if cursor != len(data) or not np.isfinite(vectors).all():
            raise ValueError("Invalid vector payload")
        if method in ("int8", "int4"):
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            np.divide(vectors, norms, out=vectors, where=norms != 0)
        return cls(method, ids, offsets, starts, vectors)

    def score_query(self, encoder, text):
        window_scores = self.vectors @ encoder.query(text)
        if not np.isfinite(window_scores).all():
            raise ValueError("Nonfinite window scores")
        document_scores = np.maximum.reduceat(window_scores, self.offsets[:-1])
        order = np.argsort(-document_scores, kind="stable")
        return window_scores, document_scores, order

    def search(self, encoder, text, limit=10):
        window_scores, scores, order = self.score_query(encoder, text)
        results = []
        for doc in order[:limit]:
            first, end = self.offsets[doc:doc + 2]
            best = first + window_scores[first:end].argmax()
            results.append((self.ids[doc], float(scores[doc]), int(self.starts[best])))
        return results


@lru_cache(maxsize=1)
def _encoder():
    from huggingface_hub import snapshot_download

    directory = snapshot_download(
        repo_id="sentence-transformers/all-MiniLM-L6-v2",
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        allow_patterns=[
            "config.json", "tokenizer.json", "vocab.txt",
            "special_tokens_map.json", "model.safetensors",
        ],
    )
    return Encoder(Path(directory))


def build(documents, path):
    """Build the CPU index from (document ID, text) pairs."""
    build_index(_encoder(), documents, path)


def search(path, question, k=10):
    """Return (document ID, score, window start) triples in rank order."""
    return Index.open(path).search(_encoder(), question, limit=k)

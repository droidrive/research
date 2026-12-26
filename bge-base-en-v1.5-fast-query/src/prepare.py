"""Build only the registered development index, with restartable sorted ranges."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns, process_time_ns
import unicodedata

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import BertConfig, BertModel, BertTokenizerFast

ROOT = Path(os.environ.get("WORK_DIR", "work")).resolve()
CODE_DIR = Path(__file__).resolve().parent
AIM = ROOT / "development"
ASSETS = ROOT / "assets"
TEACHER = ASSETS / "teacher"
OLD = ROOT / "inputs"
CACHE = AIM / "cache"
OUT = AIM / "out"
DATA_SHA = "cce13db25427255b2064d9be32dcc1d8a4e8ff181dad155953e2ebc8eb0d55ab"
TEACHER_SHA = "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7"
REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
DIM, MAX_LENGTH, BATCH, RANGE = 768, 512, 16, 128
PREFIX = "Represent this sentence for searching relevant passages: "
TOKENS = ("tokenizer_config.json", "tokenizer.json", "vocab.txt", "special_tokens_map.json")
TOKEN_ARGS = {"max_length": MAX_LENGTH, "truncation": "longest_first"}
INPUTS = ("queries.json", "documents.json", "judgments.json", "miracl-train-hashes.tsv")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(pending, path)


def write_array(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(pending, path)


def identity(path):
    with path.open("rb") as handle:
        return {"bytes": path.stat().st_size, "sha256": file_digest(handle, "sha256").hexdigest()}


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def text_digest(text):
    return digest(" ".join(unicodedata.normalize("NFKC", text).casefold().split()))


def data():
    pins = {name: identity(OLD / "cache" / name) for name in INPUTS}
    check(pins == {
        "queries.json": {"bytes": 132992, "sha256": "36720cc9af1cf5f9bb96cebf2d8034de56728ffc14d3ae8d5d05c688190cda36"},
        "documents.json": {"bytes": 3997768, "sha256": "e064570303205568b1ea4fd90ed33d61de0a5b19a802c0547509c1029c42a22a"},
        "judgments.json": {"bytes": 94339, "sha256": "9705eca152af4da307a423758d5ca26c8751c822b19d931b82956f82f288e2ca"},
        "miracl-train-hashes.tsv": {"bytes": 372224, "sha256": "04131401893f1c0747adc77d916277f465013cb80ba387a2ffb9e084e6f2312b"},
    }, "registered development input identities")
    queries, documents, judgments = (read(OLD / "cache" / name) for name in INPUTS[:3])
    keys = [(key, text_digest(raw)) for key, raw, _ in queries]
    check(keys == sorted(keys) and len(set(keys)) == len(keys) == len(queries) == len(judgments) == 512,
          "query membership and order")
    check(digest("".join(f"{key}\t{text}\n" for key, text in keys)) == DATA_SHA,
          "registered development membership digest")
    doc_keys = [(digest(key), key.encode("utf-8")) for key, _, _ in documents]
    check(doc_keys == sorted(set(doc_keys)) and len(doc_keys) == 5058, "document order and uniqueness")
    histogram = Counter()
    joined = set()
    for (key, raw, rows), (label_key, grades) in zip(queries, judgments):
        check(isinstance(raw, str) and raw and key == label_key and len(rows) == len(grades) > 0
              and all(type(row) is int and 0 <= row < len(documents) for row in rows)
              and rows == sorted(set(rows)) and all(type(grade) is int and grade >= 0 for grade in grades),
              f"query pool or judgment axis: {key}")
        histogram[len(rows)] += 1
        joined.update(rows)
    check(len(joined) == 5058 and sum(size * n for size, n in histogram.items()) == 5248,
          "registered judgment and passage counts")
    return queries, documents, judgments, pins


def tokenizer(directory=TEACHER):
    options = read(directory / TOKENS[0])
    check(options.pop("tokenizer_class") in ("BertTokenizer", "BertTokenizerFast"), "tokenizer class")
    for key, value in read(directory / TOKENS[3]).items():
        if isinstance(value, dict):
            value = value["content"]
        configured = options.get(key, value)
        if isinstance(configured, dict):
            configured = configured["content"]
        check(configured == value, f"{directory.name} special token {key}")
    model = BertTokenizerFast(vocab_file=str(directory / TOKENS[2]),
                              tokenizer_file=str(directory / TOKENS[1]), **options)
    check(model.vocab_size == 30522 and model.padding_side == "right"
          and model.truncation_side == "right", "WordPiece configuration")
    return model


def bert(directory, weights, blocks=None):
    config = BertConfig(**read(directory / "config.json"), attn_implementation="sdpa")
    if blocks is not None:
        config.num_hidden_layers = len(blocks)
    model = BertModel(config).eval()
    state = load_file(str(weights), device="cpu")
    for name in ("position_ids", "token_type_ids"):
        known = state.pop(f"embeddings.{name}", None)
        if known is not None:
            check(torch.equal(known, getattr(model.embeddings, name)), f"legacy buffer {name}")
    check(all(t.dtype == torch.float32 for t in state.values()), "BERT weights must be FP32")
    if blocks is not None:
        layers = {old: new for new, old in enumerate(blocks)}
        selected = {}
        for name, tensor in state.items():
            if name.startswith("encoder.layer."):
                _, _, layer, suffix = name.split(".", 3)
                if int(layer) not in layers:
                    continue
                name = f"encoder.layer.{layers[int(layer)]}.{suffix}"
            selected[name] = tensor
        state = selected
    model.load_state_dict(state, strict=True)
    return model


def vectors(hidden):
    check(hidden.ndim == 3 and hidden.shape[2] == DIM and hidden.dtype == np.float32,
          "unexpected BERT last_hidden_state")
    cls = hidden[:, 0, :]
    norms = np.linalg.norm(cls, axis=1, keepdims=True)
    check(np.isfinite(norms).all() and (norms > 0).all(), "nonfinite or zero CLS")
    return cls / norms


def torch_threads():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def clocks():
    return perf_counter_ns(), process_time_ns()


def elapsed(start):
    wall, cpu = clocks()
    return {"wall_ns": wall - start[0], "cpu_ns": cpu - start[1]}


def build(max_ranges=None):
    start = clocks()
    _, documents, _, pins = data()
    model_names = ("config.json", "model.safetensors", *TOKENS)
    model_pins = {name: identity(TEACHER / name) for name in model_names}
    check(model_pins["model.safetensors"] ["sha256"] == TEACHER_SHA, "pinned teacher weights")
    torch_threads()
    tok = tokenizer()
    encoded = tok([title + " " + body for _, title, body in documents], **TOKEN_ARGS)
    lengths = [len(ids) for ids in encoded["input_ids"]]
    order = sorted(range(len(documents)), key=lambda row: (lengths[row], row))
    spec = {
        "revision": REVISION, "inputs": pins, "teacher": model_pins,
        "builder": identity(Path(__file__)), "membership": DATA_SHA,
        "shape": [len(order), DIM], "batch": BATCH, "range": RANGE,
        "max_length": MAX_LENGTH, "order_sha256": digest(",".join(map(str, order))),
    }
    meta = CACHE / "document-progress.json"
    progress = read(meta) if meta.exists() else {"spec": spec, "ranges": {}, "sessions": []}
    check(progress["spec"] == spec, "document checkpoint differs from current pinned build")
    matrix = np.empty((len(order), DIM), dtype=np.float32)
    model = None
    new_ranges = 0
    progress["sessions"].append({"validation_and_tokenization": elapsed(start)})
    session = progress["sessions"] [-1]
    with torch.inference_mode():
        for offset in range(0, len(order), RANGE):
            stop = min(offset + RANGE, len(order))
            key = f"{offset:04d}-{stop:04d}"
            rows = order[offset:stop]
            path = CACHE / f"document-range-{key}.npy"
            if key in progress["ranges"]:
                check(identity(path) == progress["ranges"] [key] ["file"], f"invalid saved range {key}")
                part = np.load(path, allow_pickle=False)
            else:
                if max_ranges is not None and new_ranges >= max_ranges:
                    return
                if model is None:
                    load_start = clocks()
                    model = bert(TEACHER, TEACHER / "model.safetensors")
                    check(model.config.num_hidden_layers == 12 and model.config.hidden_size == DIM,
                          "document teacher shape")
                    session["model_load"] = elapsed(load_start)
                part = np.empty((len(rows), DIM), dtype=np.float32)
                range_start = clocks()
                for lo in range(0, len(rows), BATCH):
                    selected = rows[lo:lo + BATCH]
                    inputs = tok.pad({key: [values[row] for row in selected]
                                      for key, values in encoded.items()}, padding=True, return_tensors="pt")
                    part[lo:lo + len(selected)] = vectors(model(**inputs).last_hidden_state.numpy())
                duration = elapsed(range_start)
                write_array(path, part)
                progress["ranges"] [key] = {"file": identity(path), "build": duration,
                                           "lengths": [lengths[rows[0]], lengths[rows[-1]]]}
                write(meta, progress)
                new_ranges += 1
                print(f"document range {key}: {duration['wall_ns'] / 1e9:.3f} s", flush=True)
            check(part.shape == (len(rows), DIM) and part.dtype == np.float32
                  and np.allclose(np.linalg.norm(part, axis=1), 1, rtol=0, atol=2e-6), f"range {key} vectors")
            matrix[rows] = part
    result = CACHE / "documents.npy"
    final_start = clocks()
    if not result.exists():
        write_array(result, matrix)
    check(np.array_equal(matrix, np.load(result, mmap_mode="r", allow_pickle=False)), "final document matrix")
    index = identity(result)
    elapsed_totals = {key: sum(row["build"] [key] for row in progress["ranges"].values())
                      for key in ("wall_ns", "cpu_ns")}
    progress["index"] = index
    session["finalize"] = elapsed(final_start)
    write(meta, progress)
    write(OUT / "prepare.json", {"spec": spec, "index": index, "build": elapsed_totals,
                                 "completed_ranges": len(progress["ranges"]),
                                 "progress": identity(meta), "tokens": [min(lengths), max(lengths)]})
    print(f"document matrix {matrix.shape} {index}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-new-ranges", type=int)
    build(parser.parse_args().max_new_ranges)

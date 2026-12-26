"""Compare BGE query methods on the official English MIRACL dev questions: ranking quality and CPU time.

Usage: python3 -B src/evaluate.py --work FOLDER

FOLDER holds the public files listed in src/inputs.json and src/sources.json, the released model in
student/, and the three hash tables that src/train.py writes in output/internal/. See the README.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
from functools import partial
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
import unicodedata

import numpy as np


# The functions below came from several modules and take some of them as arguments. All are in this file.
SELF = FAST = sys.modules[__name__]
HERE = Path(__file__).resolve().parent

# Settings fixed before the measurement.
PREFIX = "Represent this sentence for searching relevant passages: "
TOKENIZER = ("tokenizer_config.json", "tokenizer.json", "vocab.txt", "special_tokens_map.json")
CONFIG = ("config.json", *TOKENIZER)
TIMED, PASSES, WARMUP, DRAWS, SEED = 128, 5, 3, 10000, 314159
DOC_BATCH, DIMENSION = 16, 384
CLOCKS = ("wall_ns", "cpu_ns")
JOB = "six-layer"
CANDIDATES = {JOB: {"blocks": [0, 2, 4, 7, 9, 11], "pair_weight": 10}}
CANDIDATE = f"{JOB}/epoch-14"
UNTRAINED = f"untrained/{JOB}"
REFERENCES = ("publisher_onnx", "teacher_fp32")
TEST_SIDES = (*REFERENCES, "qdrant_bge", "dynamic_qint8", CANDIDATE, UNTRAINED)
GATES = {"wall_median_ratio_min": 1.25, "wall_ratio_lower_strictly_above": 1.0,
         "wall_p95_ratio_max": 1.0, "bundle_ratio_max": 0.85,
         "ndcg_delta_min": -0.010, "ndcg_lower_min": -0.025,
         "cosine_gain_min": 0.010, "cosine_lower_strictly_above": 0.0}
MIN_QUESTIONS = 650
SHA = re.compile(r"[0-9a-f]{64}")
SPAN_HEADER = b"normalized_text_sha256\tdocid_sha256\tstart_word\tword_count\n"
SPAN_COUNT = 105706
TRAIN_TOPICS = "miracl/miracl-v1.0-en/topics/topics.miracl-v1.0-en-train.tsv"
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "TOKENIZERS_PARALLELISM": "false", "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


# Files, hashes and the runtime record.

def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative(path):
    return path.relative_to(ROOT).as_posix()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value, compact=False):
    pending = path.with_name(f".{path.name}.writing")
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=None if compact else 2, allow_nan=False, ensure_ascii=False)
        stream.write("\n")
    pending.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def hash_id(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def load_mldr(path):
    ids, texts = set(), set()
    counts = Counter()
    with path.open(encoding="utf-8") as stream:
        check(next(stream).rstrip("\n") == "split\tid_sha256\tnormalized_query_sha256",
              "invalid MLDR hash header")
        for line in stream:
            split, id_hash, text_hash = line.rstrip("\n").split("\t")
            check(all(len(h) == 64 and all(c in "0123456789abcdef" for c in h)
                      for h in (id_hash, text_hash)), "invalid MLDR digest")
            check(split == ("diagnostic" if int(id_hash, 16) % 10 == 0 else "train"),
                  "MLDR split assignment mismatch")
            check(id_hash not in ids and text_hash not in texts, "duplicate MLDR hash")
            ids.add(id_hash)
            texts.add(text_hash)
            counts[split] += 1
    return ids, texts, counts


def identity(path, git_blob=False):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and path.resolve() == path, f"not a local regular file: {path}")
    sha = hashlib.sha256()
    git = hashlib.sha1(f"blob {info.st_size}\0".encode()) if git_blob else None
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
            if git is not None:
                git.update(chunk)
    result = {"bytes": info.st_size, "sha256": sha.hexdigest()}
    if git is not None:
        result["git_blob"] = git.hexdigest()
    return result


def pin(pins, identity, path, expected=None):
    record = identity(path)
    if isinstance(expected, str):
        require(record["sha256"] == expected, f"SHA-256 mismatch: {relative(path)}")
    elif expected is not None:
        require(record == expected, f"Size or SHA-256 mismatch: {relative(path)}")
    pins[relative(path)] = record
    return record


def runtime():
    env = {key: os.environ.get(key, "") for key in OFFLINE}
    require(all(env[key] == value for key, value in OFFLINE.items()),
            "Set these environment variables first: " + " ".join(f"{k}={v!r}" for k, v in OFFLINE.items()))
    packages = {name: importlib.metadata.version(name) for name in
                ("numpy", "torch", "transformers", "tokenizers", "onnxruntime", "safetensors")}
    require(packages["onnxruntime"] == "1.19.2" and packages["torch"].endswith("+cpu"), "Unexpected CPU runtime")
    host = os.uname()
    return {"environment": env, "python": sys.version.split()[0], "packages": packages,
            "platform": [host.sysname, host.release, host.machine], "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "torch": {"attention": "sdpa", "mode": "eval/inference_mode", "threads": [1, 1], "qint8": "fbgemm"},
            "ort": {"provider": "CPUExecutionProvider", "execution": "ORT_SEQUENTIAL",
                    "optimization": "ORT_ENABLE_ALL", "threads": [1, 1]}}


# How each method encodes a document and a query.

def runtime_torch():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261215)
    torch.backends.quantized.engine = "fbgemm"
    return torch


def strict_interface(session):
    inputs = {item.name: item for item in session.get_inputs()}
    require(set(inputs) == {"input_ids", "attention_mask", "token_type_ids"}
            and all(item.type == "tensor(int64)" and len(item.shape) == 2
                    and all(not isinstance(axis, int) for axis in item.shape) for item in inputs.values()),
            "Expected three int64 inputs with dynamic batch and sequence")
    outputs = session.get_outputs()
    require(len(outputs) == 1, "Expected a single ONNX output")
    output = outputs[0]
    require(output.name == "last_hidden_state" and output.type == "tensor(float)"
            and len(output.shape) == 3 and output.shape[2] == 384
            and all(not isinstance(axis, int) for axis in output.shape[:2]), "Invalid dynamic FP32 token output")


def load_bert(directory):
    import torch
    from safetensors.torch import load_file
    from transformers import BertConfig, BertModel

    config = BertConfig(**read_json(directory / "config.json"), attn_implementation="sdpa")
    model = BertModel(config).eval()
    check(model.config._attn_implementation == "sdpa", "unexpected Torch attention implementation")
    state = load_file(str(directory / "model.safetensors"), device="cpu")
    legacy = {}
    for name in ("position_ids", "token_type_ids"):
        value = state.pop(f"embeddings.{name}", None)
        if value is not None:
            reference = getattr(model.embeddings, name)
            check(value.dtype == reference.dtype and torch.equal(value, reference),
                  f"legacy {name} differs from built-in BERT")
            legacy[name] = {"dtype": str(value.dtype), "shape": list(value.shape),
                            "first": value.flatten()[0].item(), "last": value.flatten()[-1].item(),
                            "equal_to_builtin": True}
    check(all(tensor.dtype == torch.float32 for tensor in state.values()), "non-FP32 weight")
    model.load_state_dict(state, strict=True)
    return model, legacy


def bert_tokenizer():
    from transformers import BertTokenizerFast

    options = read_json(TEACHER / "tokenizer_config.json")
    options.pop("tokenizer_class")
    check(all(options[key] == value for key, value in read_json(TEACHER / "special_tokens_map.json").items()),
          "tokenizer special token definitions disagree")
    tokenizer = BertTokenizerFast(vocab_file=str(TEACHER / "vocab.txt"),
                                  tokenizer_file=str(TEACHER / "tokenizer.json"), **options)
    check(tokenizer.model_max_length == 512 and tokenizer.vocab_size == 30522, "unexpected WordPiece settings")
    return tokenizer


def cls_vector(hidden):
    import torch

    check(hidden.ndim == 3 and hidden.shape[-1] == DIMENSION and hidden.dtype == torch.float32,
          "malformed last hidden state")
    return torch.nn.functional.normalize(hidden[:, 0], p=2, dim=1).numpy()


def torch_vector(model, batch):
    return cls_vector(model(**batch).last_hidden_state)


def encode_documents(tokenizer, teacher, documents):
    encoded = tokenizer([title + " " + body for _, title, body in documents],
                        truncation="longest_first", max_length=512)
    order = sorted(range(len(documents)), key=lambda i: (len(encoded["input_ids"] [i]), i))
    vectors = np.empty((len(order), DIMENSION), dtype=np.float32)
    for offset in range(0, len(order), DOC_BATCH):
        rows = order[offset:offset + DOC_BATCH]
        batch = tokenizer.pad({key: [value[i] for i in rows] for key, value in encoded.items()},
                              padding=True, return_tensors="pt")
        vectors[rows] = torch_vector(teacher, batch)
    check(np.isfinite(vectors).all() and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-6),
          "nonfinite or unnormalized document vectors")
    return vectors


def quantized_package(teacher):
    import torch
    from safetensors.torch import save_file

    torch.backends.quantized.engine = "fbgemm"
    qconfig = torch.ao.quantization.per_channel_dynamic_qconfig
    observer = qconfig.weight()
    activation = qconfig.activation()
    check(observer.dtype == torch.qint8 and observer.qscheme == torch.per_channel_symmetric
          and observer.ch_axis == 0 and activation.dtype == torch.quint8 and activation.is_dynamic,
          "unexpected dynamic quantization configuration")
    model = torch.ao.quantization.quantize_dynamic(teacher, {torch.nn.Linear: qconfig}, inplace=False)
    linear_names = [name for name, layer in teacher.named_modules() if isinstance(layer, torch.nn.Linear)]
    state = {name: tensor.contiguous() for name, tensor in model.state_dict().items()
             if not name.startswith(tuple(f"{stem}." for stem in linear_names))}
    observed = {}
    for name in linear_names:
        layer = model.get_submodule(name)
        check(isinstance(layer, torch.ao.nn.quantized.dynamic.Linear), f"unconverted Linear: {name}")
        weight = layer.weight()
        check(weight.dtype == torch.qint8 and weight.qscheme() == torch.per_channel_affine
              and weight.q_per_channel_axis() == 0
              and weight.q_per_channel_scales().numel() == layer.out_features
              and torch.count_nonzero(weight.q_per_channel_zero_points()).item() == 0,
              f"incorrect packed weight axis, dtype or qparams: {name}")
        base = f"quantized.{name}."
        state[base + "weight"] = weight.int_repr().contiguous()
        state[base + "scales"] = weight.q_per_channel_scales().contiguous()
        state[base + "zero_points"] = weight.q_per_channel_zero_points().contiguous()
        state[base + "bias"] = layer.bias().detach().contiguous()
        observed[name] = {"shape": list(weight.shape), "axis": weight.q_per_channel_axis(),
                          "dtype": str(weight.dtype), "qscheme": str(weight.qscheme()),
                          "scales": weight.q_per_channel_scales().numel(), "all_zero_points_zero": True}
    save_file(state, str(INT8))
    return model, {"engine": torch.backends.quantized.engine, "supported_engines": torch.backends.quantized.supported_engines,
                   "qconfig": str(qconfig), "weight_observer_qscheme": str(observer.qscheme),
                   "weight_observer_axis": observer.ch_axis, "activation_dtype": str(activation.dtype),
                   "activation_dynamic": activation.is_dynamic, "linears": observed}


def reopen_quantized():
    import torch
    from safetensors.torch import load_file
    from transformers import BertConfig, BertModel

    model = BertModel(BertConfig(**read_json(TEACHER / "config.json"), attn_implementation="sdpa")).eval()
    state = load_file(str(INT8), device="cpu")
    linears = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, torch.nn.Linear)]
    packed = {name: tensor for name, tensor in state.items() if name.startswith("quantized.")}
    restored = model.load_state_dict({name: t for name, t in state.items() if name not in packed}, strict=False)
    check(not restored.unexpected_keys and set(restored.missing_keys) ==
          {f"{name}.{parameter}" for name, _ in linears for parameter in ("weight", "bias")},
          "unexpected quantized package keys")
    for name, layer in linears:
        prefix = f"quantized.{name}."
        weight = torch._make_per_channel_quantized_tensor(
            packed.pop(prefix + "weight"), packed.pop(prefix + "scales"), packed.pop(prefix + "zero_points"), 0)
        quantized = torch.ao.nn.quantized.dynamic.Linear(layer.in_features, layer.out_features, dtype=torch.qint8)
        quantized.set_weight_bias(weight, packed.pop(prefix + "bias"))
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child, quantized)
    check(not packed, "unused packed quantized tensors")
    return model.eval()


def session_for(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(path.read_bytes(), sess_options=options, providers=["CPUExecutionProvider"])
    input_names = {item.name for item in session.get_inputs()}
    require(input_names in ({"input_ids", "attention_mask"}, {"input_ids", "attention_mask", "token_type_ids"})
            and all(item.type == "tensor(int64)" for item in session.get_inputs())
            and session.get_providers() == ["CPUExecutionProvider"], f"ONNX inputs: {path}")
    return session


def interface(session):
    return {"inputs": [{"name": item.name, "dtype": item.type, "shape": item.shape} for item in session.get_inputs()],
            "outputs": [{"name": item.name, "dtype": item.type, "shape": item.shape} for item in session.get_outputs()],
            "providers": session.get_providers()}


def run_tokens(session, batch, output):
    names = [item.name for item in session.get_inputs()]
    hidden, = session.run([output], {name: batch[name].numpy() for name in names})
    return hidden


def package_tokenizer(directory):
    from transformers import BertTokenizerFast

    config = read(directory / "tokenizer_config.json")
    special = read(directory / "special_tokens_map.json")
    names = ("unk_token", "sep_token", "pad_token", "cls_token", "mask_token")
    for name in names:
        pinned = special[name]
        require(config[name] == (pinned["content"] if isinstance(pinned, dict) else pinned),
                f"special-token mismatch: {directory.name}/{name}")
    require(config["tokenizer_class"] == "BertTokenizer" and config["model_max_length"] == 512, "tokenizer class/length")
    options = {name: config[name] for name in (*names, "do_lower_case", "model_max_length",
               "tokenize_chinese_chars", "strip_accents")}
    return BertTokenizerFast(vocab_file=str(directory / "vocab.txt"), tokenizer_file=str(directory / "tokenizer.json"),
                             **options)


def load_encoder(details, fallback, legacy, torch):
    path = ROOT / details["model"]
    if details["kind"] == "onnx":
        # The session takes verified model bytes without a filesystem location for external tensors.
        session = fallback.session_for(path)
        if details.get("strict_interface"):
            strict_interface(session)

        def embed(batch):
            return legacy.cls_vector(torch.from_numpy(fallback.run_tokens(session, batch, "last_hidden_state")))

        return embed, fallback.interface(session)
    if details["kind"] == "qint8":
        model = legacy.reopen_quantized()
        layers = [layer for layer in model.modules() if isinstance(layer, torch.ao.nn.quantized.dynamic.Linear)]
        require(len(layers) == 73 and all(layer.weight().dtype == torch.qint8
                and layer.weight().q_per_channel_axis() == 0 and not layer.weight().q_per_channel_zero_points().any()
                for layer in layers), "Unexpected dynamic qint8 packing")
        return partial(legacy.torch_vector, model), {"weights": "qint8 per output channel", "linear_layers": len(layers)}
    model, _ = legacy.load_bert(path.parent)
    return partial(legacy.torch_vector, model), {"depth": model.config.num_hidden_layers}


def bundle(pins, names, kind, **extra):
    files = {relative(path): pins[relative(path)] for path in names}
    return {"kind": kind, "model": relative(names[0]), "files": files,
            "bytes": sum(record["bytes"] for record in files.values()), **extra}


def make_untrained(work, job, pins, identity):
    from safetensors.numpy import load_file, save_file

    blocks = CANDIDATES[job] ["blocks"]
    directory = work / "cache" / f"untrained-{len(blocks)}"
    directory.mkdir(parents=True, exist_ok=True)
    source = load_file(str(TEACHER / "model.safetensors"))
    weights = {}
    renumber = {str(block): index for index, block in enumerate(blocks)}
    for name, array in source.items():
        if name.startswith("encoder.layer."):
            _, _, block, suffix = name.split(".", 3)
            if block in renumber:
                weights[f"encoder.layer.{renumber[block]}.{suffix}"] = array
        elif name not in ("embeddings.position_ids", "embeddings.token_type_ids"):
            weights[name] = array
    config = read(TEACHER / "config.json")
    config["num_hidden_layers"] = len(blocks)
    save(directory / "config.json", config)
    weights_file = directory / "model.safetensors"
    pending = weights_file.with_name(".model.safetensors.writing")
    save_file(weights, str(pending))
    pending.replace(weights_file)
    names = [weights_file, directory / "config.json", *(TEACHER / name for name in TOKENIZER)]
    for path in names[:2]:
        pin(pins, identity, path)
    return bundle(pins, names, "bert", blocks=blocks)


def stable_rank(scores):
    check(scores.ndim == 1 and scores.size > 0 and np.isfinite(scores).all(), "missing or nonfinite scores")
    return np.argsort(-scores, kind="stable")


def request(tokenizer, embed, index, query, keep_output):
    start = clock()
    _, raw, positions = query
    try:
        batch = tokenizer(PREFIX + raw, truncation="longest_first", max_length=512, return_tensors="pt")
        vector = embed(batch)[0]
        check(vector.shape == (DIMENSION,) and np.isfinite(vector).all(), "malformed query vector")
        scores = index[positions] @ vector
        ranks = stable_rank(scores)
    except Exception as error:
        return {**elapsed(start), "error": f"{type(error).__name__}: {error}"}
    row = elapsed(start)
    if keep_output:
        row.update(vector=vector.tolist(), scores=scores.tolist(), ranks=ranks.tolist())
    return row


# How questions and passages are selected from MIRACL.

class HashingReader(io.RawIOBase):
    """Hash the source bytes during their sole read, before decompression."""

    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.size = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        size = self.stream.readinto(buffer)
        self.digest.update(memoryview(buffer)[:size])
        self.size += size
        return size


def read_origin(path, expected, parser):
    require(stat.S_ISREG(path.lstat().st_mode) and path.resolve() == path, f"Invalid original: {path}")
    with path.open("rb", buffering=0) as origin:
        hashed = HashingReader(origin)
        with io.BufferedReader(hashed, buffer_size=1024 * 1024) as stream:
            if path.suffix == ".gz":
                with gzip.GzipFile(fileobj=stream, mode="rb") as lines:
                    result = parser(lines)
            else:
                result = parser(stream)
            observed = {"bytes": hashed.size, "sha256": hashed.digest.hexdigest()}
            require(stream.read(1) == b"" and all(observed[key] == expected[key] for key in observed),
                    f"Original fingerprint differs: {path}")
    return result, observed


def id_key(item):
    raw = item.encode("utf-8")
    return hashlib.sha256(raw).digest(), raw


def topics_for(lines, exclusion_sets):

    topics = []
    for lineno, line in enumerate(lines, 1):
        qid, question = line.decode("utf-8").removesuffix("\n").removesuffix("\r").split("\t", 1)
        text = normalize(question)
        require(qid and text, f"Empty topic field at line {lineno}")
        topics.append((qid, lineno, question, hash_id(text)))

    eligible, rejected, seen_text = {}, [], set()
    for qid, lineno, question, text_hash in sorted(topics, key=lambda row: row[0].encode("utf-8")):
        id_hash = hash_id(qid)
        reasons = [name for name, values in exclusion_sets.items()
                   if (id_hash if name.endswith("_id") else text_hash) in values]
        if not reasons:
            if qid in eligible:
                reasons.append("duplicate_id")
            if text_hash in seen_text:
                reasons.append("duplicate_text")
        if reasons:
            rejected.append({"line": lineno, "id": qid, "normalized_text_sha256": text_hash, "reasons": reasons})
        else:
            eligible[qid] = question
            seen_text.add(text_hash)
    return dict(sorted(eligible.items(), key=lambda row: id_key(row[0]))), rejected, len(topics)


def pools_for(lines, topics):
    pools = {qid: {} for qid in topics}
    counts = Counter(rows=0, outside_membership=0, identical_duplicates=0)
    for line in lines:
        counts["rows"] += 1
        qid, _, docid, grade = line.decode("utf-8").split()
        if qid not in pools:
            counts["outside_membership"] += 1
            continue
        value = int(grade)
        pool = pools[qid]
        require(value >= 0 and (docid not in pool or value == pool[docid]), f"Invalid grade: {qid}/{docid}")
        counts["identical_duplicates"] += int(docid in pool)
        pool[docid] = value
    return pools, dict(counts)


def corpus_rows(lines, needed, documents):
    count, before = 0, len(documents)
    for count, line in enumerate(lines, 1):
        row = json.loads(line)
        docid = row["docid"]
        if docid in needed:
            title, body = row["title"], row["text"]
            require(docid not in documents and isinstance(title, str) and isinstance(body, str),
                    f"Duplicate or malformed judged document: {docid}")
            documents[docid] = [docid, title, body]
    return {"rows": count, "joined_documents": len(documents) - before}


def join_inputs(topics, pools, documents):
    doc_ids = sorted(documents, key=id_key)
    positions = {docid: i for i, docid in enumerate(doc_ids)}
    queries, judgments, missing = [], [], []
    for qid, question in topics.items():
        ordered = sorted(pools[qid], key=id_key)
        missing_docs = [docid for docid in ordered if docid not in positions]
        if missing_docs or not ordered:
            missing.append({"query": qid, "missing_documents": missing_docs, "missing_pool": not ordered})
        rows = [] if missing_docs else [positions[docid] for docid in ordered]
        queries.append([qid, question, rows])
        judgments.append([qid, [pools[qid] [docid] for docid in ordered]])
    return queries, judgments, [documents[docid] for docid in doc_ids], missing


def prepare_test(fixed, exclusion_sets, identity, legacy, torch):
    start, started_utc = legacy.clock(), utc()
    observed = {}
    topics_name, qrels_name, *shard_names = fixed["origins"]
    origins = fixed["origins"]
    (topics, rejected, topic_rows), observed[topics_name] = read_origin(
        ROOT / topics_name, origins[topics_name], lambda lines: topics_for(lines, exclusion_sets))
    membership = {"topics_read": topic_rows, "eligible_questions": len(topics), "excluded_topics": rejected,
                  "exclusions_by_reason": dict(Counter(reason for row in rejected for reason in row["reasons"]))}
    save(MEMBERSHIP, membership)
    require(len(topics) >= MIN_QUESTIONS, f"Only {len(topics)} eligible topics")
    (pools, qrel_counts), observed[qrels_name] = read_origin(
        ROOT / qrels_name, origins[qrels_name], lambda lines: pools_for(lines, topics))
    needed = {docid for pool in pools.values() for docid in pool}
    print(f"Eligible topics: {len(topics)}/{topic_rows}, judged document IDs: {len(needed)}", flush=True)
    documents, shards = {}, []
    for i, name in enumerate(shard_names, 1):
        stats, observed[name] = read_origin(ROOT / name, origins[name],
                                            lambda lines: corpus_rows(lines, needed, documents))
        shards.append({"path": name, **stats})
        if i % 11 == 0:
            print(f"Corpus: {i}/66 shards verified, {len(documents)} distinct judged documents joined", flush=True)
    queries, judgments, joined, missing = join_inputs(topics, pools, documents)
    save(QUERIES, queries, compact=True)
    save(DOC_IDS, [row[0] for row in joined], compact=True)
    save(JUDGMENTS, judgments, compact=True)
    pre_encode = legacy.elapsed(start)

    index_start = legacy.clock()
    teacher, _ = legacy.load_bert(FAST.TEACHER)
    tokenizer = legacy.bert_tokenizer()
    with torch.inference_mode():
        matrix = legacy.encode_documents(tokenizer, teacher, joined)
    del teacher
    np.save(INDEX, matrix, allow_pickle=False)
    del matrix
    index = np.load(INDEX, mmap_mode="r", allow_pickle=False)
    require(index.dtype == np.float32 and index.shape == (len(joined), legacy.DIMENSION)
            and not index.flags.writeable and np.isfinite(index).all()
            and np.allclose(np.linalg.norm(index, axis=1), 1, rtol=0, atol=2e-6), "Saved FP32 index")
    index_elapsed = legacy.elapsed(index_start)
    size_hist = Counter(len(grades) for _, grades in judgments)
    summary = {"started_utc": started_utc, "finished_utc": utc(), "input_fingerprints": observed,
               **membership,
               "qrel_rows": qrel_counts, "judgments": sum(len(grades) for _, grades in judgments),
               "pool_size_histogram": {str(key): n for key, n in sorted(size_hist.items())},
               "positive_free_questions": sum(bool(grades) and not any(grades) for _, grades in judgments),
               "missing_input": missing, "shards": shards, "before_index": pre_encode,
               "index": {"documents": len(joined), "judged_document_ids": len(needed), "shape": list(index.shape),
                         "dtype": str(index.dtype), "document_batch_size": legacy.DOC_BATCH,
                         **index_elapsed,
                         "encoder_package_bytes": fixed["bundles"] ["teacher_fp32"] ["bytes"],
                         "vector_payload_bytes_per_document": legacy.DIMENSION * 4},
               "files": {relative(path): identity(path) for path in (QUERIES, DOC_IDS, JUDGMENTS, INDEX, MEMBERSHIP)}}
    save(PREPARATION, summary)
    print(f"Shared document index: {len(joined)} rows, {summary['index'] ['wall_ns'] / 1e9:.2f} s", flush=True)
    return index, queries, judgments, summary


def train_topic_hashes(path):
    """ID and normalized-text hashes of every MIRACL English train topic, in UTF-8 source ID order."""
    with path.open(encoding="utf-8") as stream:
        topics = [tuple(line.rstrip("\r\n").split("\t", 1)) for line in stream]
    rows = []
    for query_id, question in sorted(topics, key=lambda row: row[0].encode("utf-8")):
        normal = normalize(question)
        check(query_id and normal, "empty topic ID or normalized question")
        rows.append((hash_id(query_id), hash_id(normal)))
    return rows


def exclusions(train_topics):
    """Hashes that no scored question may match: MIRACL train questions and everything used in training."""
    mldr_ids, mldr_texts, counts = load_mldr(MLDR)
    require(counts == {"train": 8982, "diagnostic": 1018}, "MLDR exclusion counts")
    train = train_topic_hashes(train_topics)
    require(len(train) == 2863 and all(len(row) == 2 and all(FAST.SHA.fullmatch(value) for value in row)
                                     for row in train), "MIRACL train exclusion rows")
    train_ids, train_texts = map(set, zip(*train, strict=True))
    with SPANS.open(encoding="ascii") as stream:
        require(next(stream).encode("ascii") == FAST.SPAN_HEADER, "Span hash header")
        span_rows = [line.removesuffix("\n").split("\t") for line in stream]
    span_texts = {row[0] for row in span_rows}
    span_articles = {row[1] for row in span_rows}
    with SOURCES.open(encoding="ascii") as stream:
        require(next(stream) == "docid_sha256\tsource_line\tpositive_passage_index\n",
                "Span source map header")
        article_rows = [line.removesuffix("\n").split("\t") for line in stream]
    require(len(span_rows) == len(span_texts) == FAST.SPAN_COUNT
            and len(article_rows) == len(span_articles) == 8982
            and {row[0] for row in article_rows} == span_articles and not span_texts & mldr_texts,
            "Span or article-source membership differs")
    groups = {"miracl_train_id": train_ids, "miracl_train_text": train_texts,
              "mldr_id": mldr_ids, "mldr_text": mldr_texts, "span_text": span_texts}
    inventory = {"miracl_train_rows": len(train), "mldr_rows": sum(counts.values()),
                 "mldr_partitions": dict(counts), "span_rows": len(span_rows), "span_article_rows": len(article_rows)}
    return groups, inventory


# How time is measured: warmups, then timed passes with the method order rotated by question and pass.

def clock():
    return time.perf_counter_ns(), time.process_time_ns()


def elapsed(start):
    end = clock()
    return {name: b - a for name, a, b in zip(("wall_ns", "cpu_ns"), start, end)}


def schedule(sides, count, passes):
    for turn in range(passes):
        for i in range(count):
            for offset in range(len(sides)):
                yield turn, i, sides[(i + turn + offset) % len(sides)]


def measure_group(sides, queries, index, fallback, legacy, torch, timed):
    start = legacy.clock()
    tokenizer = legacy.bert_tokenizer()
    q_tokenizer = fallback.package_tokenizer(QDRANT / "bge") if "qdrant_bge" in sides else None
    encoders, startup, startup_errors = {}, {}, {}
    for side, details in sides.items():
        side_start = legacy.clock()
        try:
            encoders[side], interface = load_encoder(details, fallback, legacy, torch)
            startup[side] = {"interface": interface, **legacy.elapsed(side_start)}
        except Exception as error:
            startup_errors[side] = f"{type(error).__name__}: {error}"
            startup[side] = {"error": startup_errors[side], **legacy.elapsed(side_start)}

    def observe(i, side, keep):
        relative_ns = time.perf_counter_ns() - start[0]
        if side in startup_errors:
            return {"start_relative_ns": relative_ns, "error": startup_errors[side]}
        tok = q_tokenizer if side == "qdrant_bge" else tokenizer
        return {"start_relative_ns": relative_ns, **legacy.request(tok, encoders[side], index, queries[i], keep)}

    rows = {"startup": startup, "side_order": list(sides), "clock_origin": list(start)}
    with torch.inference_mode():
        if timed:
            rows["warmup"] = [[turn, i, side, observe(i, side, False)]
                              for turn, i, side in fallback.schedule(list(sides), WARMUP, 1)]
            rows["timing"] = [[turn, i, side, observe(i, side, False)]
                              for turn, i, side in fallback.schedule(list(sides), TIMED, PASSES)]
        rows["quality"] = [[i, side, observe(i, side, True)]
                           for _, i, side in fallback.schedule(list(sides), len(queries), 1)]
    rows["elapsed"] = legacy.elapsed(start)
    return rows


def scheduled_observations(rows, expected, stage, failures):
    actual = [tuple(row[:-1]) for row in rows]
    keys = set(actual)
    require(len(keys) == len(actual) and keys <= set(expected), f"Unexpected or duplicate {stage} observations")
    starts = [row[-1].get("start_relative_ns") for row in rows]
    if actual != [key for key in expected if key in keys] or not all(type(value) is int and value >= 0 for value in starts) \
            or any(a >= b for a, b in zip(starts, starts[1:])):
        failures.append({"stage": stage, "status": "failed", "error": "order or request starts differ from schedule"})
    return dict(zip(actual, (row[-1] for row in rows), strict=True))


def summarize_timing(raw, sides, judgments, fallback, legacy, failures):
    counts = {side: {"warmup_ok": 0, "warmup_scheduled": WARMUP,
                     "timing_ok": 0, "timing_scheduled": TIMED * PASSES} for side in sides}
    samples = {side: {name: np.zeros((TIMED, PASSES), dtype=np.int64) for name in CLOCKS} for side in sides}
    for stage, count, passes in (("warmup", WARMUP, 1), ("timing", TIMED, PASSES)):
        expected = list(fallback.schedule(sides, count, passes))
        observed = scheduled_observations(raw[stage], expected, stage, failures)
        for turn, i, side in expected:
            row = observed.get((turn, i, side))
            if row is None:
                status, error = "unmeasured", "missing scheduled request"
            elif "error" in row or any(type(row.get(name)) is not int or row[name] <= 0 for name in CLOCKS):
                status, error = "failed", row.get("error", "invalid elapsed clocks")
            else:
                counts[side] [f"{stage}_ok"] += 1
                if stage == "timing":
                    for clock in CLOCKS:
                        samples[side] [clock] [i, turn] = row[clock]
                continue
            failures.append({"stage": stage, "query": judgments[i] [0], "side": side, "pass": turn + 1,
                             "status": status, "error": error})
    summary = {}
    for side, clocks in samples.items():
        summary[side] = {}
        for name, values in clocks.items():
            present = values[values > 0]
            summary[side] [name] = legacy.timing_stats(present) if len(present) >= 2 else None
    return summary, samples, counts


def timing_stats(values):
    values = np.sort(values.reshape(-1))
    median = np.median(values)
    return {"count": len(values), "median_ns": float(median), "p95_ns": int(values[math.ceil(.95 * len(values)) - 1]),
            "mad_ns": float(np.median(np.abs(values - median))), "sd_ns": float(values.std(ddof=1)),
            "min_ns": int(values[0]), "max_ns": int(values[-1])}


# nDCG@10, the paired bootstrap and the preset limits.

def score_query(row, grades):
    if row is None or "error" in row:
        return 0.0, None, "missing output" if row is None else row["error"]
    try:
        check(bool(grades), "empty judged pool")
        scores = np.asarray(row["scores"], dtype=np.float32)
        vector = np.asarray(row["vector"], dtype=np.float32)
        check(scores.shape == (len(grades),) and vector.shape == (DIMENSION,) and
              np.isfinite(vector).all() and abs(np.linalg.norm(vector) - 1) < 2e-6,
              "bad scores or query vector")
        ranks = stable_rank(scores)
        check(row["ranks"] == ranks.tolist(), "saved rank order differs from stable score order")
        gain = np.exp2(np.asarray(grades, dtype=np.float64)) - 1
        discount = np.log2(np.arange(2, min(10, len(grades)) + 2))
        ideal = np.sum(np.sort(gain)[::-1] [:10] / discount)
        result = float(np.sum(gain[ranks[:10]] / discount) / ideal) if ideal else 0.0
        return result, vector.astype(np.float64), None
    except (ValueError, KeyError, TypeError) as error:
        return 0.0, None, str(error)


def draws(n):
    return np.random.default_rng(SEED).integers(0, n, size=(DRAWS, n))


def interval(samples):
    return {"se": float(np.std(samples, ddof=1)), "ci95": np.percentile(samples, [2.5, 97.5], method="linear").tolist()}


def mean_ci(values, indices):
    return {"estimate": float(values.mean()), **interval(values[indices].mean(axis=1))}


def ratio_ci(numerator, denominator, indices):
    result = []
    for part in np.array_split(indices, 20):
        size = len(part)
        a = np.median(numerator[part].reshape(size, -1), axis=1)
        b = np.median(denominator[part].reshape(size, -1), axis=1)
        result.extend(a / b)
    return {"estimate": float(np.median(numerator) / np.median(denominator)), **interval(result)}


def quality_results(raw, sides, judgments, fallback, legacy, failures):
    require(raw["side_order"] == sides, "Quality sides differ from the schedule")
    expected = [(i, side) for _, i, side in fallback.schedule(sides, len(judgments), 1)]
    observed = scheduled_observations(raw["quality"], expected, "quality", failures)
    scores = {side: np.zeros(len(judgments)) for side in sides}
    cosines = {side: [None] * len(judgments) for side in sides}
    counts = Counter()
    scored = []
    for i, (qid, labels) in enumerate(judgments):
        values, vectors = {}, {}
        for side in sides:
            row = observed.get((i, side))
            value, vector, error = legacy.score_query(row, labels)
            status = "unmeasured" if row is None else "failed" if vector is None else "ok"
            if status == "ok":
                counts[side] += 1
            else:
                failures.append({"stage": "quality", "query": qid, "side": side, "status": status,
                                 "error": error or "invalid score observation"})
            scores[side] [i] = value
            vectors[side] = vector
            values[side] = {"ndcg_at_10": value, "status": status}
        teacher = vectors.get("teacher_fp32")
        if "teacher_fp32" in sides:
            for side, vector in vectors.items():
                if teacher is not None and vector is not None:
                    cosines[side] [i] = float(teacher @ vector / (np.linalg.norm(teacher) * np.linalg.norm(vector)))
                values[side] ["cosine_to_teacher"] = cosines[side] [i]
        scored.append([qid, len(labels), values])
    summary = {}
    for side in sides:
        present = [value for value in cosines[side] if value is not None]
        summary[side] = {"mean_ndcg_at_10": float(scores[side].mean()), "denominator": len(judgments),
                         "quality_ok": counts[side], "cosine_to_teacher_mean": float(np.mean(present)) if present else None,
                         "cosine_count": len(present)}
    return summary, scored, scores, cosines


def gate_checks(comparisons, timing, sizes, side, gain, complete, thresholds):
    gates = {"complete": complete,
             "cosine_gain": gain is not None and gain["estimate"] >= thresholds["cosine_gain_min"],
             "cosine_lower": gain is not None and gain["ci95"] [0] > thresholds["cosine_lower_strictly_above"]}
    ratios = {}
    for reference in REFERENCES:
        result = comparisons[reference]
        speed = result["control_over_student_median"] ["wall_ns"]
        student_time, ref_time = timing[side] ["wall_ns"], timing[reference] ["wall_ns"]
        p95 = student_time["p95_ns"] / ref_time["p95_ns"] if student_time and ref_time else None
        size = sizes[side] / sizes[reference]
        delta = result["ndcg_delta"]
        gates[reference] = {
            "wall_median_ratio": speed is not None and speed["estimate"] >= thresholds["wall_median_ratio_min"],
            "wall_ratio_lower": speed is not None and speed["ci95"] [0] > thresholds["wall_ratio_lower_strictly_above"],
            "wall_p95": p95 is not None and p95 <= thresholds["wall_p95_ratio_max"],
            "bundle_ratio": size <= thresholds["bundle_ratio_max"],
            "ndcg_delta": delta["estimate"] >= thresholds["ndcg_delta_min"],
            "ndcg_lower": delta["ci95"] [0] >= thresholds["ndcg_lower_min"],
        }
        ratios[reference] = {"bundle_ratio": size, "wall_p95_ratio": p95}
    passed = gates["complete"] and gates["cosine_gain"] and gates["cosine_lower"] and all(
        all(gates[reference].values()) for reference in REFERENCES)
    return {"gates": gates, "ratios": ratios, "cosine_gain_vs_untrained": gain, "pass": passed}


def aggregate(fixed, group, judgments, prep, fallback, legacy):
    sides = list(fixed["bundles"])
    failures = [{"stage": "input", "status": "failed", **row} for row in prep["missing_input"]]
    quality, scored, scores, cosines = FAST.quality_results(group, sides, judgments, fallback, legacy, failures)
    timing, samples, counts = FAST.summarize_timing(group, sides, judgments, fallback, legacy, failures)
    sizes = {side: bundle["bytes"] for side, bundle in fixed["bundles"].items()}
    q_draws, t_draws = legacy.draws(len(judgments)), legacy.draws(FAST.TIMED)
    comparisons = {}
    for side in sides:
        if side == CANDIDATE:
            continue
        comparisons[side] = {
            "ndcg_delta": legacy.mean_ci(scores[CANDIDATE] - scores[side], q_draws),
            "control_over_student_median": {
                clock: legacy.ratio_ci(samples[side] [clock], samples[CANDIDATE] [clock], t_draws)
                if samples[side] [clock].all() and samples[CANDIDATE] [clock].all() else None for clock in FAST.CLOCKS},
        }
    trained, untrained = cosines[CANDIDATE], cosines[UNTRAINED]
    gain = (legacy.mean_ci(np.asarray(trained) - np.asarray(untrained), q_draws)
            if all(value is not None for value in (*trained, *untrained)) else None)
    gates = FAST.gate_checks(comparisons, timing, sizes, CANDIDATE, gain, not failures, fixed["gates"])
    better = {}
    for side in comparisons:
        axis = []
        candidate_time, control_time = (timing[name] ["wall_ns"] for name in (CANDIDATE, side))
        if candidate_time and control_time and control_time["median_ns"] < candidate_time["median_ns"]:
            axis.append("lower wall median")
        if sizes[side] < sizes[CANDIDATE]:
            axis.append("fewer query bytes")
        if quality[side] ["mean_ndcg_at_10"] > quality[CANDIDATE] ["mean_ndcg_at_10"]:
            axis.append("higher mean nDCG@10")
        if axis:
            better[side] = axis
    return {"candidate": CANDIDATE, **gates, "thresholds": fixed["gates"], "comparisons": comparisons,
            "better_controls": better, "side_order": sides, "counts": counts, "failures": failures,
            "quality": quality, "timing": timing, "bundle_bytes": sizes, "startup": group["startup"],
            "measurement_elapsed": group["elapsed"], "questions": len(judgments),
            "judgments": prep["judgments"], "documents": prep["index"] ["documents"],
            "positive_free_questions": prep["positive_free_questions"], "index": prep["index"]}, scored


def main():
    global ROOT, TEACHER, QDRANT, INT8, INDEX, QUERIES, DOC_IDS, JUDGMENTS, MEMBERSHIP, PREPARATION
    global MLDR, SPANS, SOURCES
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", default=os.environ.get("WORK_DIR"), required="WORK_DIR" not in os.environ,
                        help="folder with the public files, the released model and the training hash tables "
                             "(default: the WORK_DIR environment variable)")
    ROOT = Path(parser.parse_args().work).resolve()
    TEACHER, QDRANT, student = ROOT / "teacher", ROOT / "qdrant", ROOT / "student"
    training = ROOT / "output/internal"
    MLDR, SPANS, SOURCES = (training / name for name in ("query-hashes.tsv", "span-hashes.tsv", "span-sources.tsv"))
    out, cache = ROOT / "evaluation", ROOT / "evaluation/cache"
    cache.mkdir(parents=True, exist_ok=True)
    INT8 = cache / "teacher-qint8.safetensors"
    INDEX, QUERIES, DOC_IDS = (cache / name for name in
                               ("teacher-documents.npy", "queries.json", "document-ids.json"))
    JUDGMENTS, MEMBERSHIP, PREPARATION = (out / name for name in
                                          ("judgments.json", "membership.json", "preparation.json"))
    environment = runtime()

    public = read(HERE / "inputs.json")
    teacher_files = read(HERE / "sources.json")["teacher"] ["files"]
    expected = {**{f"teacher/{name}": teacher_files[name] for name in (*CONFIG, "model.safetensors")},
                **public["models"], **public["training_tables"],
                TRAIN_TOPICS: public["exclusion_topics"] [TRAIN_TOPICS]}
    for name, record in expected.items():
        require(identity(ROOT / name) == record, f"Not the pinned public file: {name}")

    torch = runtime_torch()
    teacher, _ = load_bert(TEACHER)
    quantized_package(teacher)
    del teacher
    pins = {}
    teacher_paths = [TEACHER / name for name in CONFIG]
    methods = {
        "publisher_onnx": ([TEACHER / "onnx/model.onnx", *teacher_paths], "onnx", {}),
        "teacher_fp32": ([TEACHER / "model.safetensors", *teacher_paths], "bert", {}),
        "qdrant_bge": ([QDRANT / "bge" / name for name in ("model_optimized.onnx", *CONFIG, "ort_config.json")],
                       "onnx", {}),
        "dynamic_qint8": ([INT8, *teacher_paths], "qint8", {}),
        CANDIDATE: ([student / "model.onnx", *(student / name for name in CONFIG)], "onnx",
                    {"strict_interface": True, "depth": 6, "epoch": 14, "job": JOB}),
    }
    bundles = {}
    for side, (paths, kind, extra) in methods.items():
        for path in paths:
            pin(pins, identity, path)
        bundles[side] = bundle(pins, paths, kind, **extra)
    bundles[UNTRAINED] = make_untrained(out, JOB, pins, identity)
    require(tuple(bundles) == TEST_SIDES, "Method order")

    fixed = {"origins": public["data"], "bundles": bundles, "gates": GATES}
    groups, exclusion_counts = exclusions(ROOT / TRAIN_TOPICS)
    start = clock()
    index, queries, judgments, prep = prepare_test(fixed, groups, identity, SELF, torch)
    started = utc()
    group = measure_group(fixed["bundles"], queries, index, SELF, SELF, torch, True)
    save(out / "raw.json", {"started_utc": started, "finished_utc": utc(), "observations": group}, compact=True)
    result, scored = aggregate(fixed, group, judgments, prep, SELF, SELF)
    save(out / "scored.json", scored, compact=True)
    save(out / "test.json", {**result, "environment": environment, "exclusion_sources": exclusion_counts,
                             "completed_utc": utc(), "attempt_elapsed": elapsed(start)})
    print(f"Official English dev complete: pass={result['pass']}, failures={len(result['failures'])}, "
          f"queries={result['questions']}, judgments={result['judgments']}, documents={result['documents']}", flush=True)


if __name__ == "__main__":
    main()

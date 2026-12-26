"""Distill an English BGE base query encoder.

Writes to $WORK_DIR/train/6-blocks/production, which must already exist. SMOKE=1 runs one update on
made-up questions on the CPU and writes to .../smoke instead. sources.json is read from this folder.
"""

from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
from tempfile import TemporaryDirectory
import time
import unicodedata

START = time.monotonic()
os.environ.update(
    HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    HF_HUB_DISABLE_XET="1",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    TOKENIZERS_PARALLELISM="false",
    OMP_NUM_THREADS="1" if os.environ.get("SMOKE") == "1" else "4",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)

import huggingface_hub
from huggingface_hub import HfApi, hf_hub_download
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import safetensors
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
import transformers
from transformers import BertConfig, BertModel, BertTokenizerFast


BLOCKS = (0, 2, 4, 7, 9, 11)
WIDTH = 768
PAIR_WEIGHT = 10
PREFIX = "Represent this sentence for searching relevant passages: "
TOKENIZER_FILES = ("tokenizer_config.json", "tokenizer.json", "vocab.txt", "special_tokens_map.json")
MAX_LENGTH = 512
INPUT_HASHES = {
    "internal/query-hashes.tsv": "e2bf7b47be04cacc32c094dee5f195e2309317f8febac60d8cb8b0547afebb3b",
    "internal/span-hashes.tsv": "b6de01933ab55fe1b98da5ca3534c21f8652e246e056c33738bd61eefd071bc6",
    "internal/span-sources.tsv": "82dd43333effeb850ef3b5c6b58542511a4c3f389ffce298fcae1a70563dd675",
}
SPAN_COUNT = 105706
QUESTION_REPEATS = 5
BATCH_SIZE = 64
UPDATES_PER_EPOCH = 2354
LR_MULTIPLIERS = (1,) * 10 + (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)
MILESTONES = (10, 14, 18)
SEED = 20261215
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
GRADIENT_CAP = 1.0
TRAINING_SECONDS = 50 * 60
PRODUCTION_SECONDS = 58 * 60
SMOKE_SECONDS = 8 * 60 + 45
HF_HUB_VERSION = "0.36.2"
ONNX_INPUTS = ("input_ids", "attention_mask", "token_type_ids")
ONNX_OUTPUT = "last_hidden_state"
ONNX_OPSET = 17
FP32_ERROR_LIMIT = 1e-4
QUINT8_COSINE_LIMIT = 0.98
OUTPUT_LIMIT = 512 * 1024**2
LOG_FILES = ("_stdout.log", "_stderr.log")
RUN_RESERVE = 128 * 1024


class JobError(Exception):
    """An execution failure whose message contains no source data."""


class DiagnosticError(Exception):
    """An exported artifact failed a graph or reload check."""


class TrainingCutoff(Exception):
    pass


class JobDeadline(Exception):
    pass


@dataclass(frozen=True)
class Question:
    text: str
    id_hash: str
    text_hash: str
    diagnostic: bool


@dataclass(frozen=True)
class Span:
    text: str
    text_hash: str
    doc_hash: str
    start: int
    size: int


def identity(path):
    with path.open("rb") as file:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(file, "sha256").hexdigest()}


def download(source, filename, expected, cache, repo_type):
    try:
        path = Path(hf_hub_download(repo_id=source["repo"], revision=source["revision"],
                                    filename=filename, repo_type=repo_type, token=False,
                                    cache_dir=cache, etag_timeout=10))
    except JobDeadline:
        raise
    except Exception as error:
        raise JobError(f"download {source['repo']}/{filename}: {type(error).__name__}") from None
    if path.parents[len(Path(filename).parts) - 1].name != source["revision"]:
        raise JobError(f"download snapshot revision differs for {filename}")
    actual = identity(path)
    if actual["bytes"] != expected["bytes"]:
        raise JobError(f"download size differs for {filename}")
    if "lfs_sha256" in expected:
        if actual["sha256"] != expected["lfs_sha256"]:
            raise JobError(f"download LFS SHA-256 differs for {filename}")
    else:
        blob = hashlib.sha1(f"blob {actual['bytes']}\0".encode() + path.read_bytes()).hexdigest()
        if blob != expected["git_blob"]:
            raise JobError(f"download Git blob differs for {filename}")
    return path, actual | expected


def acquire_teacher(source, cache, out, run):
    try:
        info = HfApi().model_info(source["repo"], revision=source["revision"], token=False,
                                  timeout=30, files_metadata=True)
    except JobDeadline:
        raise
    except Exception as error:
        raise JobError(f"teacher model metadata: {type(error).__name__}") from None
    if (info.id != source["repo"] or info.sha != source["revision"] or info.private is not False
            or info.gated is not False or info.disabled is not False or not info.card_data
            or info.card_data.get("license") != source["license"] or "license:mit" not in info.tags
            or ((info.config) or {}).get("model_type") != "bert"
            or info.config.get("architectures") != ["BertModel"]):
        raise JobError("teacher metadata does not confirm the public MIT BERT revision")
    siblings = {file.rfilename: file for file in info.siblings}
    run["teacher_metadata"] = {
        "repo": info.id, "revision": info.sha, "private": info.private, "gated": info.gated,
        "disabled": info.disabled, "license": info.card_data.get("license"), "architecture": "BertModel",
        "notice_paths": sorted(name for name in siblings if Path(name).name.upper().startswith(
            ("LICENSE", "LICENCE", "NOTICE", "COPYING"))),
    }
    paths = {}
    for name, expected in source["files"].items():
        file = siblings.get(name)
        if file is None:
            raise JobError(f"teacher metadata missing {name}")
        observed = {"bytes": file.size, "git_blob": file.blob_id}
        if file.lfs is not None:
            if file.lfs.size != file.size:
                raise JobError(f"teacher metadata LFS size differs for {name}")
            observed["lfs_sha256"] = file.lfs.sha256
        if observed != expected:
            raise JobError(f"teacher metadata differs from saved blobs for {name}")
        paths[name], run["verified_teacher_files"] [name] = download(
            source, name, observed, cache, "model")
        save_run(out, run)
    return paths


def verify_teacher_card(paths):
    card = paths["README.md"].read_text(encoding="utf-8")
    header, separator, body = card.removeprefix("---\n").partition("\n---\n")
    if (not card.startswith("---\n") or not separator
            or not re.search(r"^license:[ \t]*mit[ \t]*$", header, re.MULTILINE)):
        raise JobError("teacher card lacks the MIT declaration")
    rows = [row for row in body.splitlines() if "[BAAI/bge-base-en-v1.5]" in row]
    if (not any(f"`{PREFIX}`" in row for row in rows)
            or not any(re.search(r"\|\s*768\s*\|\s*512\s*\|", row) for row in rows)
            or "released models can be used for commercial purposes free of charge" not in body):
        raise JobError("teacher card lacks the fixed family declarations")
    pooling = json.loads(paths["1_Pooling/config.json"].read_bytes())
    if (pooling["word_embedding_dimension"] != WIDTH
            or {key for key in pooling if key.startswith("pooling_mode_") and pooling[key]}
                != {"pooling_mode_cls_token"}
            or json.loads(paths["sentence_bert_config.json"].read_bytes())["max_seq_length"] != MAX_LENGTH):
        raise JobError("teacher configuration does not match the registered pooling or sequence limit")
    config = BertConfig.from_json_file(str(paths["config.json"]))
    if (config.model_type, config.architectures, config.hidden_size, config.num_hidden_layers,
            config.intermediate_size, config.num_attention_heads, config.max_position_embeddings,
            config.vocab_size, config.type_vocab_size) != (
                "bert", ["BertModel"], WIDTH, 12, 3072, 12, MAX_LENGTH, 30522, 2):
        raise JobError("teacher configuration does not match the BGE base BERT shape")
    return config

def text_digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def smoke_rows():
    for i in range(16):
        # Row zero and diagnostic row two share an article.
        article = 2 if i == 0 else i
        body = " ".join(f"imaginary{article}word{word}" for word in range(80))
        yield json.dumps({"query_id": f"r8-example-{i:02}", "query": f"Where is fictional room {i}?",
                          "positive_passages": [{"docid": f"made-up-{article}", "text": body}]})


def read_data(lines, counts):
    seen_ids, seen_texts = set(), set()
    questions, articles, diagnostic_articles = [], {}, set()
    for line_number, line in enumerate(lines, 1):
        counts["rows"] += 1
        row = json.loads(line)
        query_id, text = row["query_id"], row["query"]
        if not isinstance(query_id, str) or not query_id.strip() or not isinstance(text, str):
            raise JobError("invalid question fields in the pinned input")
        normalized = normalize_text(text)
        if not normalized:
            raise JobError("empty normalized question in the pinned input")
        id_hash, text_hash = text_digest(query_id), text_digest(normalized)
        repeated_id, repeated_text = id_hash in seen_ids, text_hash in seen_texts
        seen_ids.add(id_hash)
        seen_texts.add(text_hash)
        diagnostic = int(id_hash, 16) % 10 == 0
        duplicate = repeated_id or repeated_text
        if duplicate:
            reason = "both" if repeated_id and repeated_text else "id" if repeated_id else "text"
            counts[f"duplicate_{reason}"] += 1
        else:
            questions.append(Question(text, id_hash, text_hash, diagnostic))
            counts["diagnostic" if diagnostic else "train"] += 1

        # Even a duplicate row can identify a source article for a diagnostic ID.
        if diagnostic or not duplicate:
            for position, passage in enumerate(row["positive_passages"]):
                docid, body = passage["docid"], passage["text"]
                if not isinstance(docid, str) or not docid.strip() or not isinstance(body, str):
                    raise JobError("invalid positive passage fields in the pinned input")
                doc_hash = text_digest(docid)
                if diagnostic:
                    diagnostic_articles.add(doc_hash)
                else:
                    articles.setdefault(doc_hash, (body, line_number, position))
    counts["diagnostic_article_ids"] = len(diagnostic_articles)
    counts["train_article_ids_excluded"] = len(articles.keys() & diagnostic_articles)
    for doc_hash in diagnostic_articles:
        articles.pop(doc_hash, None)
    counts["eligible_article_ids"] = len(articles)
    return questions, articles


def article_spans(doc_hash, text):
    words = text.split()
    # Visit the middle 16-word window, then the middles of both halves, and so on.
    windows = deque([(0, (len(words) + 8) // 16)])
    seed = int(doc_hash[:16], 16)
    while windows:
        left, right = windows.popleft()
        if left >= right:
            continue
        window = (left + right) // 2
        windows.extend(((left, window), (window + 1, right)))
        base = window * 16
        available = min(16, len(words) - base)
        size = 8 + (seed + 17 * window) % (available - 7)
        start = base + (seed // 257 + 29 * window) % (available - size + 1)
        text = " ".join(words[start:start + size])
        yield Span(text, text_digest(normalize_text(text)), doc_hash, start, size)


def select_spans(questions, articles, limit, counts):
    question_hashes = {row.text_hash for row in questions}
    seen = set()
    spans = []
    active = deque(article_spans(doc, articles[doc] [0]) for doc in sorted(articles))
    while active and len(spans) < limit:
        candidates = active.popleft()
        for span in candidates:
            if span.text_hash in question_hashes:
                counts["span_matches_question"] += 1
            elif span.text_hash in seen:
                counts["duplicate_span"] += 1
            else:
                seen.add(span.text_hash)
                spans.append(span)
                active.append(candidates)
                break
    counts["spans"] = len(spans)
    counts["used_article_ids"] = len({span.doc_hash for span in spans})
    return spans


def load_teacher(paths, config):
    teacher = BertModel(config)
    state = load_file(paths["model.safetensors"], device="cpu")
    for name in ("position_ids", "token_type_ids"):
        key = f"embeddings.{name}"
        if key in state:
            saved = state.pop(key)
            current = getattr(teacher.embeddings, name)
            if saved.dtype != current.dtype or not torch.equal(saved, current):
                raise JobError(f"legacy buffer differs: {key}")
    teacher.load_state_dict(state, strict=True)
    return teacher.requires_grad_(False).eval()


def init_student(teacher):
    config = deepcopy(teacher.config)
    config.num_hidden_layers = len(BLOCKS)
    student = BertModel(config)
    student.embeddings.load_state_dict(teacher.embeddings.state_dict(), strict=True)
    student.embeddings.requires_grad_(False)
    for layer, index in zip(student.encoder.layer, BLOCKS, strict=True):
        layer.load_state_dict(teacher.encoder.layer[index].state_dict(), strict=True)
    student.pooler.load_state_dict(teacher.pooler.state_dict(), strict=True)
    student.pooler.requires_grad_(False)
    return student.eval()


def normalize_cls(hidden):
    return F.normalize(hidden[:, 0].float(), p=2, dim=1)


def encode_inputs(tokenizer, texts):
    lengths = np.empty(len(texts), dtype=np.int64)
    codes = np.full((len(texts), MAX_LENGTH), tokenizer.pad_token_id, dtype=np.int32)
    for first in range(0, len(texts), 1024):
        batch = tokenizer([PREFIX + text for text in texts[first:first + 1024]],
                          truncation="longest_first", max_length=MAX_LENGTH,
                          add_special_tokens=True, return_attention_mask=False,
                          return_token_type_ids=False)["input_ids"]
        for row, ids in enumerate(batch, first):
            lengths[row] = len(ids)
            codes[row, :len(ids)] = ids
    return torch.from_numpy(np.ascontiguousarray(codes[:, :lengths.max()])), lengths


def make_batches(codes, lengths, device):
    ids = codes.to(device)
    sizes = torch.from_numpy(lengths).to(device)
    positions = torch.arange(ids.shape[1], device=device)

    def batch(rows, indices):
        width = int(lengths[rows].max())
        input_ids = ids[indices, :width].long()
        mask = (positions[:width] < sizes[indices, None]).long()
        return {"input_ids": input_ids, "attention_mask": mask, "token_type_ids": torch.zeros_like(input_ids)}

    return batch


def teacher_cache(teacher, batches, lengths, device, cutoff):
    # Allocate regular tensors so targets can participate in student autograd.
    cached = torch.empty((len(lengths), teacher.config.hidden_size), dtype=torch.float32, device=device)
    order = np.argsort(lengths, kind="stable")
    with torch.inference_mode():
        for start in range(0, len(order), BATCH_SIZE):
            check_cutoff(cutoff)
            rows = order[start:start + BATCH_SIZE]
            indices = torch.as_tensor(rows, device=device)
            cached[indices] = normalize_cls(teacher(**batches(rows, indices)).last_hidden_state)
    if not torch.isfinite(cached).all():
        raise JobError("nonfinite teacher encoding")
    return cached


def distillation_loss(student, teacher, off_diagonal):
    loss = (1 - F.cosine_similarity(student, teacher)).mean()
    size = student.shape[0]
    if PAIR_WEIGHT and size > 1:
        error = (student - teacher) @ teacher.T
        pair = (error * off_diagonal[:size, :size]).square().sum() / (size * (size - 1))
        loss = loss + PAIR_WEIGHT * pair
    return loss


def save_run(out, run):
    run["wall_seconds"] = time.monotonic() - START
    run["completed_epochs"] = len(run["epochs"])
    run["payload_bytes"] = sum(item["bytes"] for item in run["files"].values())
    run["return_files"] = [*sorted(run["files"]), "run.json", *LOG_FILES]
    data = json.dumps(run, indent=2, allow_nan=False) + "\n"
    if len(data.encode()) > RUN_RESERVE:
        raise JobError("run.json exceeds its reserved space")
    pending = out / "run.json.tmp"
    try:
        pending.write_text(data, encoding="utf-8")
        pending.replace(out / "run.json")
    finally:
        pending.unlink(missing_ok=True)


def stage(out, run, name):
    run["stage"] = name
    run["stage_started_seconds"] [name] = time.monotonic() - START
    save_run(out, run)


def publish(out, run, name, source):
    asset = identity(source)
    other_bytes = sum(value["bytes"] for key, value in run["files"].items() if key != name)
    if other_bytes + asset["bytes"] + RUN_RESERVE + 2 * 1024**2 > OUTPUT_LIMIT:
        raise JobError("return payload exceeds the byte limit")
    path = out / name
    pending = path.with_suffix(".tmp")
    try:
        shutil.copyfile(source, pending)
        pending.replace(path)
        run["files"] [name] = asset
    finally:
        pending.unlink(missing_ok=True)


def check_cutoff(cutoff):
    if time.monotonic() >= cutoff:
        raise TrainingCutoff


def deadline(_signum, _frame):
    raise JobDeadline


def write_hashes(out, run, questions, articles, spans):
    query_path = out / "internal/query-hashes.tsv"
    with query_path.open("w", encoding="utf-8", newline="\n") as file:
        file.write("split\tid_sha256\tnormalized_query_sha256\n")
        for row in questions:
            split = "diagnostic" if row.diagnostic else "train"
            file.write(f"{split}\t{row.id_hash}\t{row.text_hash}\n")
    run["files"] ["internal/query-hashes.tsv"] = identity(query_path)
    for name, header, rows in (
        ("internal/span-hashes.tsv", "normalized_text_sha256\tdocid_sha256\tstart_word\tword_count",
         ((span.text_hash, span.doc_hash, span.start, span.size) for span in spans)),
        ("internal/span-sources.tsv", "docid_sha256\tsource_line\tpositive_passage_index",
         ((doc, *articles[doc] [1:]) for doc in sorted({span.doc_hash for span in spans}))),
    ):
        path = out / name
        with path.open("w", encoding="utf-8", newline="\n") as file:
            file.write(header + "\n")
            for row in rows:
                file.write("\t".join(map(str, row)) + "\n")
        run["files"] [name] = identity(path)


class LastHiddenState(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).last_hidden_state


def checked_graph(path):
    graph = onnx.load(path, load_external_data=False)
    if any(onnx.external_data_helper.uses_external_data(tensor) for tensor in graph.graph.initializer):
        raise DiagnosticError("ONNX graph uses external weights")
    if [item.version for item in graph.opset_import if not item.domain] != [ONNX_OPSET]:
        raise DiagnosticError("unexpected ONNX default-domain opset")
    try:
        onnx.checker.check_model(graph)
    except onnx.checker.ValidationError:
        raise DiagnosticError("ONNX checker rejected the graph") from None
    return graph.graph


def gather_weights(graph, initializers):
    return {
        node.name: (tuple(node.input),
                    hashlib.sha256(initializers[node.input[0]].SerializeToString()).hexdigest())
        for node in graph.node
        if node.op_type == "Gather" and node.input[0] in initializers
        and initializers[node.input[0]].data_type == onnx.TensorProto.FLOAT
    }


def quantization_targets(graph, record):
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    targets = {
        node.name: (node.input[1], tuple(initializers[node.input[1]].dims))
        for node in graph.node
        if node.op_type == "MatMul" and node.input[1] in initializers
        and initializers[node.input[1]].data_type == onnx.TensorProto.FLOAT
    }
    gathers = gather_weights(graph, initializers)
    record.update(targeted=len(targets), fp32_constant_gathers=len(gathers), converted=0)
    if len(targets) != 6 * len(BLOCKS) or "" in targets or not gathers:
        raise DiagnosticError("unexpected float MatMul or Gather targets")
    return targets, gathers


def verify_quantization(graph, targets, gathers, record):
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    integer_matmuls = {node.name: node.input[1] for node in graph.node if node.op_type == "MatMulInteger"}
    for name, (weight, shape) in targets.items():
        quantized = initializers.get(weight + "_quantized")
        scale = initializers.get(weight + "_scale")
        zero = initializers.get(weight + "_zero_point")
        if (integer_matmuls.get(name + "_quant") == weight + "_quantized"
                and quantized is not None and tuple(quantized.dims) == shape
                and quantized.data_type == onnx.TensorProto.UINT8
                and scale is not None and tuple(scale.dims) == (shape[-1],)
                and scale.data_type == onnx.TensorProto.FLOAT
                and zero is not None and tuple(zero.dims) == (shape[-1],)
                and zero.data_type == onnx.TensorProto.UINT8):
            record["converted"] += 1
    record["fp32_gathers_unchanged"] = gather_weights(graph, initializers) == gathers
    if (record["converted"] != len(targets) or len(integer_matmuls) != len(targets)
            or not record["fp32_gathers_unchanged"]):
        raise DiagnosticError("QUInt8 conversion differs from the constant MatMul targets")


def open_session(path):
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    try:
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    except JobDeadline:
        raise
    except Exception as error:
        raise DiagnosticError(f"ORT CPU reload failed: {type(error).__name__}") from None
    inputs = [(value.name, value.type, value.shape) for value in session.get_inputs()]
    outputs = [(value.name, value.type, value.shape) for value in session.get_outputs()]
    if (inputs != [(name, "tensor(int64)", ["batch", "sequence"]) for name in ONNX_INPUTS]
            or outputs != [(ONNX_OUTPUT, "tensor(float)", ["batch", "sequence", WIDTH])]):
        raise DiagnosticError("unexpected dynamic ONNX input or output signature")
    return session


def vectors(hidden, shape):
    if hidden.shape != (*shape, WIDTH):
        raise DiagnosticError("unexpected last_hidden_state shape")
    normalized = normalize_cls(hidden)
    finite = torch.isfinite(hidden).all(dim=2).all(dim=1) & torch.isfinite(normalized).all(dim=1)
    unit = (torch.linalg.vector_norm(normalized, dim=1) - 1).abs() <= 1e-5
    return normalized, finite & unit


def metrics(reference, actual):
    reference_vectors, reference_valid = reference
    actual_vectors, actual_valid = actual
    valid = reference_valid & actual_valid
    a, b = reference_vectors[valid], actual_vectors[valid]
    return {
        "rows": len(valid), "invalid_rows": len(valid) - valid.sum().item(),
        "max_absolute_difference": (a - b).abs().max().item() if len(a) else None,
        "mean_cosine": F.cosine_similarity(a, b).mean().item() if len(a) else None,
    }


def evaluate(session, batches, record, encoder=None, references=None):
    actual, expected = [], []
    for args in batches:
        feed = {name: value.numpy() for name, value in zip(ONNX_INPUTS, args, strict=True)}
        try:
            output = session.run([ONNX_OUTPUT], feed)[0]
        except JobDeadline:
            raise
        except Exception as error:
            raise DiagnosticError(f"ORT CPU inference failed: {type(error).__name__}") from None
        actual.append(vectors(torch.from_numpy(output), args[0].shape))
        if encoder is not None:
            with torch.inference_mode():
                expected.append(vectors(encoder(*args), args[0].shape))
    reference = expected if encoder is not None else references
    record["fixtures"] = {
        name: metrics(reference[i], actual[i])
        for i, name in enumerate(("short", "mixed", "boundary_512"))
    }

    def combine(items):
        return tuple(torch.cat(parts) for parts in zip(*items[3:], strict=True))

    baseline, observed = combine(reference), combine(actual)
    record["diagnostic"] = metrics(baseline, observed)
    groups = [*record["fixtures"].values(), record["diagnostic"]]
    record["invalid_rows"] = sum(item["invalid_rows"] for item in groups)
    return actual, baseline[0], observed[0]


def save_diagnostics(out, run, work, arrays):
    path = work / "diagnostics.safetensors"
    save_file(arrays, path)
    publish(out, run, "internal/diagnostics.safetensors", path)


def export(out, run, work, checkpoint, config, diagnostic_batches):
    run["diagnostics"] = {"fp32": {"eligible": False}, "quint8": {"eligible": False}}
    fp32, quint8 = (run["diagnostics"] [key] for key in ("fp32", "quint8"))
    stage(out, run, "export_fp32")
    config = deepcopy(config)
    config._attn_implementation = "eager"
    model = BertModel(config).eval().requires_grad_(False)
    model.load_state_dict(load_file(checkpoint, device="cpu"), strict=True)
    encoder = LastHiddenState(model).eval()
    generator = torch.Generator().manual_seed(SEED)
    batches = []
    fixture_lengths = ((7,), (33, 15, 7), (MAX_LENGTH, 19))
    for lengths in fixture_lengths:
        width = max(lengths)
        ids = torch.randint(config.vocab_size, (len(lengths), width), generator=generator)
        mask = (torch.arange(width) < torch.tensor(lengths)[:, None]).long()
        ids.masked_fill_(mask == 0, config.pad_token_id)
        types = ((torch.arange(width) >= width // 2) * mask).long()
        batches.append((ids, mask, types))
    batches.extend(diagnostic_batches)
    run["fixture_token_lengths"] = fixture_lengths

    fp32_path, quint8_path = work / "model.onnx", work / "model-u8.onnx"
    axes = {name: {0: "batch", 1: "sequence"} for name in (*ONNX_INPUTS, ONNX_OUTPUT)}
    with torch.inference_mode():
        torch.onnx.export(encoder, batches[1], str(fp32_path), opset_version=ONNX_OPSET,
                          input_names=list(ONNX_INPUTS), output_names=[ONNX_OUTPUT],
                          dynamic_axes=axes, dynamo=False)
    try:
        stage(out, run, "validate_fp32")
        graph = checked_graph(fp32_path)
        fp32["checker"] = "passed"
        session = open_session(fp32_path)
        fp32["cpu_reload"] = "passed"
        references, native_vectors, fp32_vectors = evaluate(session, batches, fp32, encoder=encoder)
        del session, encoder, model
        groups = [*fp32["fixtures"].values(), fp32["diagnostic"]]
        fp32["max_absolute_difference"] = max(
            (item["max_absolute_difference"] for item in groups
             if item["max_absolute_difference"] is not None), default=None)
        fp32["eligible"] = (fp32["invalid_rows"] == 0
                            and fp32["max_absolute_difference"] <= FP32_ERROR_LIMIT)
        fp32.update(status="passed" if fp32["eligible"] else "diagnostic_failed",
                    reason=None if fp32["eligible"] else "FP32 coordinate error or invalid vectors")
    except DiagnosticError as error:
        fp32.update(status="diagnostic_failed", reason=str(error))
        quint8.update(status="skipped", reason="FP32 reference could not be validated")
        return

    fp32_name = "onnx/model.onnx"
    arrays = {"trained": native_vectors, "fp32": fp32_vectors}
    save_diagnostics(out, run, work, arrays)
    publish(out, run, fp32_name, fp32_path)
    save_run(out, run)

    try:
        stage(out, run, "export_quint8")
        counts = quint8["conversion"] = {}
        targets, gathers = quantization_targets(graph, counts)
        del graph
        quantize_dynamic(
            str(fp32_path), str(quint8_path), op_types_to_quantize=["MatMul"],
            nodes_to_quantize=list(targets), per_channel=True, reduce_range=False,
            weight_type=QuantType.QUInt8, use_external_data_format=False,
            extra_options={"MatMulConstBOnly": True},
        )
        stage(out, run, "validate_quint8")
        graph = checked_graph(quint8_path)
        quint8["checker"] = "passed"
        verify_quantization(graph, targets, gathers, counts)
        del graph
        session = open_session(quint8_path)
        quint8["cpu_reload"] = "passed"
        _, _, quantized_vectors = evaluate(session, batches, quint8, references=references)
        quint8["eligible"] = (fp32["eligible"] and quint8["invalid_rows"] == 0
                              and quint8["diagnostic"] ["mean_cosine"] >= QUINT8_COSINE_LIMIT)
        if quint8["eligible"]:
            quint8.update(status="passed", reason=None)
        else:
            reasons = []
            if not fp32["eligible"]:
                reasons.append("FP32 reference is ineligible")
            if quint8["invalid_rows"]:
                reasons.append("invalid vectors")
            mean_cosine = quint8["diagnostic"] ["mean_cosine"]
            if mean_cosine is None or mean_cosine < QUINT8_COSINE_LIMIT:
                reasons.append("diagnostic cosine below threshold or unavailable")
            quint8.update(status="diagnostic_failed", reason="; ".join(reasons))
        arrays["u8"] = quantized_vectors
        save_diagnostics(out, run, work, arrays)
        publish(out, run, "onnx/model-u8.onnx", quint8_path)
    except DiagnosticError as error:
        quint8.update(eligible=False, status="diagnostic_failed", reason=str(error))


def fit(out, run, work, student, batches, targets, questions, cutoff):
    smoke = run["mode"] == "smoke"
    device = torch.device(run["device"])
    train_rows = np.array([i for i, row in enumerate(questions) if not row.diagnostic], dtype=np.int64)
    span_rows = np.arange(len(questions), len(targets), dtype=np.int64)
    eligible = np.concatenate((np.tile(train_rows, run["settings"] ["question_repeats"]), span_rows))
    expected_updates = run["settings"] ["updates_per_epoch"]
    if len(eligible) != run["settings"] ["rows_per_epoch"]:
        raise JobError("unexpected number of training rows")
    student.to(device)
    parameters = list(student.encoder.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    shuffle = torch.Generator().manual_seed(SEED)
    off_diagonal = ~torch.eye(BATCH_SIZE, dtype=torch.bool, device=device)
    stage(out, run, "training")
    checkpoint = work / "latest.safetensors"
    for epoch, multiplier in enumerate(run["settings"] ["lr_multipliers"], 1):
        if time.monotonic() >= cutoff:
            break
        epoch_start = time.monotonic()
        learning_rate = LEARNING_RATE * multiplier
        optimizer.param_groups[0] ["lr"] = learning_rate
        ordered = eligible[torch.randperm(len(eligible), generator=shuffle).numpy()]
        loss_sum = torch.zeros((), device=device)
        processed = 0
        for start in range(0, len(ordered), BATCH_SIZE):
            if time.monotonic() >= cutoff:
                break
            rows = ordered[start:start + BATCH_SIZE]
            indices = torch.as_tensor(rows, device=device)
            optimizer.zero_grad(set_to_none=True)
            actual = normalize_cls(student(**batches(rows, indices)).last_hidden_state)
            loss = distillation_loss(actual, targets[indices], off_diagonal)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, GRADIENT_CAP, error_if_nonfinite=True)
            optimizer.step()
            run["updates"] += 1
            processed += len(rows)
            loss_sum += loss.detach() * len(rows)
        mean_loss = loss_sum.item() / processed if processed else None
        if mean_loss is not None and not np.isfinite(mean_loss):
            raise JobError("nonfinite training loss")
        epoch_end = time.monotonic()
        record = {"epoch": epoch, "rows": processed, "updates": run["updates"],
                  "learning_rate": learning_rate, "mean_loss": mean_loss,
                  "wall_seconds": epoch_end - epoch_start}
        if processed != len(ordered):
            run["partial_epoch"] = record
            break
        if run["updates"] != epoch * expected_updates:
            raise JobError("completed epoch disagrees with actual update count")
        run["epochs"].append(record)
        if epoch in run["settings"] ["milestones"]:
            stage(out, run, f"save_milestone_{epoch}")
            pending = work / "pending.safetensors"
            save_file({key: value.cpu() for key, value in student.state_dict().items()}, pending)
            pending.replace(checkpoint)
            milestone = {"epoch": epoch, "updates": run["updates"], "completed_seconds": epoch_end - START}
            run["milestones_completed"].append(milestone)
            run["selected_milestone"] = milestone
            stage(out, run, f"training_after_epoch_{epoch}")
        save_run(out, run)
    if len(run["epochs"]) == run["settings"] ["target_epochs"]:
        run["training_stop_reason"] = "one_smoke_update_completed" if smoke else "scheduled_epochs_completed"
    else:
        run["training_stop_reason"] = "training_wall_time_limit"
    run["training_stopped_seconds"] = time.monotonic() - START
    save_run(out, run)
    return checkpoint


def run_job(out, run, work, sources, smoke):
    cutoff = START + (SMOKE_SECONDS if smoke else TRAINING_SECONDS)
    cache = work / "hub"
    stage(out, run, "teacher_acquisition")
    paths = acquire_teacher(sources["teacher"], cache, out, run)
    config = verify_teacher_card(paths)
    run["teacher_metadata"].update(card_checked=True, hidden_size=WIDTH,
                                   sequence_limit=MAX_LENGTH, pooling="CLS")
    check_cutoff(cutoff)
    stage(out, run, "preprocessing" if smoke else "data_acquisition")
    counts = Counter()
    run["counts"] = counts
    if smoke:
        questions, articles = read_data(smoke_rows(), counts)
    else:
        source = sources["mldr_train"]
        expected = {"bytes": source["bytes"], "git_blob": source["git_blob"], "lfs_sha256": source["sha256"]}
        data, run["verified_mldr_train"] = download(source, source["filename"], expected, cache, "dataset")
        check_cutoff(cutoff)
        stage(out, run, "preprocessing")
        with gzip.open(data, "rt", encoding="utf-8") as lines:
            questions, articles = read_data(lines, counts)
    spans = select_spans(questions, articles, run["settings"] ["span_target"], counts)
    write_hashes(out, run, questions, articles, spans)
    del articles
    if not counts["train"] or not counts["diagnostic"] or len(spans) != run["settings"] ["span_target"]:
        raise JobError("question split or short span reservoir is incomplete")
    if not smoke:
        if (counts["train"], counts["diagnostic"]) != (8982, 1018):
            raise JobError("MLDR question split differs from the fixed split")
        for name, digest in INPUT_HASHES.items():
            if run["files"] [name] ["sha256"] != digest:
                raise JobError(f"fixed training TSV differs: {name}")
        run["training_tsvs_verified"] = True
    check_cutoff(cutoff)

    stage(out, run, "tokenization")
    tokenizer = BertTokenizerFast.from_pretrained(
        str(paths["tokenizer.json"].parent), local_files_only=True, token=False)
    texts = [row.text for row in questions] + [span.text for span in spans]
    codes, lengths = encode_inputs(tokenizer, texts)
    del texts, spans
    run["max_observed_tokens"] = int(lengths.max())
    check_cutoff(cutoff)
    teacher = load_teacher(paths, config)
    student = init_student(teacher)

    if smoke:
        run["settings"] ["rows_per_epoch"] = counts["train"] + counts["spans"]
    device = torch.device(run["device"])
    batches = make_batches(codes, lengths, device)
    stage(out, run, "teacher_vectors")
    targets = teacher_cache(teacher.to(device), batches, lengths, device, cutoff)
    run["teacher_rows"] = len(targets)
    del teacher
    checkpoint = fit(out, run, work, student, batches, targets, questions, cutoff)
    if run["selected_milestone"] is None:
        return
    del student, targets, batches

    model_config = work / "config.json"
    config.num_hidden_layers = len(BLOCKS)
    config.to_json_file(model_config)
    publish(out, run, "model/config.json", model_config)
    for name in TOKENIZER_FILES:
        publish(out, run, f"model/{name}", paths[name])
    diagnostic = np.array([i for i, row in enumerate(questions) if row.diagnostic], dtype=np.int64)
    batches = make_batches(codes, lengths, torch.device("cpu"))
    diagnostic_batches = []
    for start in range(0, len(diagnostic), BATCH_SIZE):
        rows = diagnostic[start:start + BATCH_SIZE]
        batch = batches(rows, torch.as_tensor(rows))
        diagnostic_batches.append(tuple(batch[name] for name in ONNX_INPUTS))
    export(out, run, work, checkpoint, config, diagnostic_batches)


def main():
    input_dir = Path(__file__).resolve().parent
    smoke = os.environ.get("SMOKE") == "1"
    out = (Path(os.environ.get("WORK_DIR", "work")).resolve() / "train" / f"{len(BLOCKS)}-blocks"
           / ("smoke" if smoke else "production"))
    sources = json.loads((input_dir / "sources.json").read_text(encoding="utf-8"))
    hard_seconds = SMOKE_SECONDS if smoke else PRODUCTION_SECONDS
    milestones = (1,) if smoke else MILESTONES
    target_epochs = 1 if smoke else len(LR_MULTIPLIERS)
    updates_per_epoch = 1 if smoke else UPDATES_PER_EPOCH
    run = {
        "mode": "smoke" if smoke else "production", "status": "running", "stage": "setup",
        "stage_started_seconds": {"setup": 0}, "device": "cpu" if smoke else "cuda",
        "hard_deadline_seconds": hard_seconds, "training_cutoff_seconds": None if smoke else TRAINING_SECONDS,
        "inputs": {name: identity(input_dir / name) for name in ("train.py", "sources.json")},
        "sources": {"teacher": sources["teacher"]} if smoke else sources,
        "verified_teacher_files": {},
        "settings": {
            "blocks": BLOCKS, "dtype": "float32", "pooling": "normalized CLS", "eval_mode": True,
            "prefix": PREFIX, "max_length": MAX_LENGTH, "hidden_size": WIDTH, "seed": SEED,
            "batch_size": BATCH_SIZE, "pair_weight": PAIR_WEIGHT, "weight_decay": WEIGHT_DECAY,
            "learning_rate": LEARNING_RATE, "gradient_norm_cap": GRADIENT_CAP,
            "question_repeats": 1 if smoke else QUESTION_REPEATS, "span_target": 24 if smoke else SPAN_COUNT,
            "rows_per_epoch": None if smoke else 150616, "updates_per_epoch": updates_per_epoch,
            "target_epochs": target_epochs, "target_updates": target_epochs * updates_per_epoch,
            "lr_multipliers": LR_MULTIPLIERS[:target_epochs], "milestones": milestones,
            "onnx_opset": ONNX_OPSET, "fp32_max_error": FP32_ERROR_LIMIT,
            "quint8_min_mean_cosine": QUINT8_COSINE_LIMIT, "quantized_ops": ["constant-weight MatMul"],
            "quantization_per_channel": True, "quantization_reduce_range": False,
            "ort_provider": "CPUExecutionProvider", "ort_execution_mode": "sequential",
            "ort_graph_optimization": "ORT_ENABLE_ALL", "ort_intra_threads": 1, "ort_inter_threads": 1,
        },
        "environment": {
            "python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
            "huggingface_hub": huggingface_hub.__version__, "safetensors": safetensors.__version__,
            "numpy": np.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
        },
        "updates": 0, "epochs": [], "milestones_completed": [], "selected_milestone": None,
        "files": {}, "diagnostics": {},
        "evaluation": "not run", "use_scope": "internal",
    }
    for name in ("model", "internal", "onnx"):
        (out / name).mkdir()
    save_run(out, run)
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, hard_seconds - (time.monotonic() - START)))

    exit_code = 0
    try:
        if sys.version_info[:2] != (3, 12) or not sys.flags.isolated:
            raise JobError("requires Python 3.12 isolated mode")
        if (torch.__version__.split("+")[0], transformers.__version__, huggingface_hub.__version__,
                onnx.__version__, ort.__version__, safetensors.__version__, np.__version__) != (
                "2.4.1", "4.45.2", HF_HUB_VERSION, "1.16.2", "1.19.2", "0.4.5", "1.26.4"):
            raise JobError("unexpected package versions")
        torch.set_num_threads(1 if smoke else 4)
        torch.set_num_interop_threads(1)
        torch.manual_seed(SEED)
        if not smoke:
            if not torch.cuda.is_available():
                raise JobError("production requires CUDA")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            run["environment"] ["cuda_device"] = torch.cuda.get_device_name(0)
        with TemporaryDirectory(prefix="query-distill-", dir="/tmp") as pending:
            run_job(out, run, Path(pending), sources, smoke)
    except TrainingCutoff:
        run.update(training_stop_reason="training_wall_time_limit",
                   training_stopped_seconds=time.monotonic() - START)
    except Exception as error:
        reason = "job_deadline" if isinstance(error, JobDeadline) else "execution_failure"
        failure = str(error) if isinstance(error, JobError) else type(error).__name__
        run.update(failure=failure, failure_stage=run["stage"])
        if run["diagnostics"].get("fp32", {}).get("eligible") and "onnx/model.onnx" in run["files"]:
            run["diagnostics"] ["quint8"].update(eligible=False, status=reason, reason=failure)
            run.update(status="fp32_only", stop_reason=reason)
        else:
            run.update(status="failed", stop_reason=reason)
            exit_code = 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    if run["status"] == "running":
        fp32 = run["diagnostics"].get("fp32", {})
        quint8 = run["diagnostics"].get("quint8", {})
        if run["selected_milestone"] is None:
            run.update(status="no_milestone", stop_reason=run["training_stop_reason"])
        elif not fp32["eligible"]:
            run.update(status="diagnostic_failed", stop_reason=fp32["reason"])
        elif not quint8["eligible"]:
            run.update(status="fp32_only", stop_reason=quint8["reason"])
        else:
            reason = run["training_stop_reason"]
            status = "time_limited" if reason == "training_wall_time_limit" else "completed"
            run.update(status="smoke_completed" if smoke else status, stop_reason=reason)
        run["stage"] = "finished"
    completed = {item["epoch"] for item in run["milestones_completed"]}
    run["missed_milestones"] = [
        {"epoch": epoch, "reason": run.get("training_stop_reason", run["stop_reason"])}
        for epoch in milestones if epoch not in completed
    ]
    run["eligibility"] = {
        label: not smoke and run["diagnostics"].get(label, {}).get("eligible", False) and name in run["files"]
        for label, name in (("fp32", "onnx/model.onnx"), ("quint8", "onnx/model-u8.onnx"))
    }
    run["exit_code"] = exit_code
    save_run(out, run)
    print(json.dumps({key: run[key] for key in ("mode", "status", "stage", "updates", "stop_reason")}))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

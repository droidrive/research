"""Distill and quantize a MiniLM query encoder."""

import argparse
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
from tempfile import TemporaryDirectory
import time
import unicodedata

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", default=os.environ.get("WORK_DIR"), required="WORK_DIR" not in os.environ,
                        help="working directory with input and output folders")
    args = parser.parse_args()

START_WALL = time.monotonic()
START_CPU = time.process_time()
os.environ.update(
    HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    HF_HUB_DISABLE_XET="1",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    TOKENIZERS_PARALLELISM="false",
)

import huggingface_hub
from huggingface_hub import hf_hub_download
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
import transformers
from transformers import BertConfig, BertModel, BertTokenizerFast


BLOCKS = (0, 1, 3, 5)
TOKENIZER_FILES = ("tokenizer_config.json", "tokenizer.json", "vocab.txt", "special_tokens_map.json")
MAX_LENGTH = 256
CONTENT_LENGTH = MAX_LENGTH - 2
HIDDEN_SIZE = 384
MLDR_SPLIT_COUNTS = (8982, 1018)
SPAN_COUNT = 105706
SOURCE_MANIFEST_SHA256 = "94fec29fd1ebfa67e6a83ff251d6cba32d6d5b9909b67d8ff3a29eaee35f4367"
MLDR_TABLE_HASHES = {
    "internal/query-hashes.tsv": "e2bf7b47be04cacc32c094dee5f195e2309317f8febac60d8cb8b0547afebb3b",
    "internal/span-hashes.tsv": "b6de01933ab55fe1b98da5ca3534c21f8652e246e056c33738bd61eefd071bc6",
    "internal/span-sources.tsv": "82dd43333effeb850ef3b5c6b58542511a4c3f389ffce298fcae1a70563dd675",
}
QUESTION_REPEATS = 5
BATCH_SIZE = 64
UPDATES_PER_EPOCH = 2354
LR_MULTIPLIERS = (1,) * 10 + (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)
CHECKPOINTS = (10, 14, 18)
SEED = 20261215
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
GRADIENT_CAP = 1.0
PAIR_WEIGHT = 10
TRAINING_SECONDS = 38 * 60
PRODUCTION_SECONDS = 43 * 60
SMOKE_SECONDS = 8 * 60
PAYLOAD_LIMIT = 509 * 1024**2  # Leave 2 MiB for run logs and 1 MiB for run.json.
HF_HUB_VERSION = "0.36.2"
ONNX_INPUTS = ("input_ids", "attention_mask", "token_type_ids")
ONNX_OUTPUT = "last_hidden_state"
ONNX_OPSET = 17
ONNX_MAX_ERROR = 1e-4
U8_MIN_MEAN_COSINE = 0.98
QUANT_OPS = ("MatMul", "Gather")


class JobError(Exception):
    """A failure whose message contains no source data."""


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


def text_digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def download(source, filename, expected, cache):
    try:
        path = Path(hf_hub_download(
            repo_id=source["repo"], revision=source["revision"], filename=filename,
            repo_type="dataset" if "filename" in source else "model", token=False, cache_dir=cache,
        ))
    except JobDeadline:
        raise
    except Exception as error:
        raise JobError(f"download {source['repo']}/{filename}: {type(error).__name__}") from None
    if path.parents[len(Path(filename).parts) - 1].name != source["revision"]:
        raise JobError(f"revision mismatch for {source['repo']}/{filename}")
    if identity(path) != {key: expected[key] for key in ("bytes", "sha256")}:
        raise JobError(f"size or SHA-256 mismatch for {source['repo']}/{filename}")
    return path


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


def load_teacher(paths):
    teacher = BertModel(BertConfig.from_json_file(str(paths["config.json"]))).float()
    state = load_file(paths["model.safetensors"], device="cpu")
    positions = state.pop("embeddings.position_ids")
    if positions.dtype != torch.int64 or not torch.equal(positions, teacher.embeddings.position_ids):
        raise JobError("stored position IDs differ from built-in BERT")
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


def load_tokenizer(directory):
    return BertTokenizerFast(
        tokenizer_file=str(directory / "tokenizer.json"),
        vocab_file=str(directory / "vocab.txt"),
        model_max_length=MAX_LENGTH,
        **json.loads((directory / "special_tokens_map.json").read_bytes()),
    )


def normalize_mean(hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1)
    pooled = (hidden.float() * mask).sum(1) / mask.sum(1)
    return F.normalize(pooled, p=2, dim=1)


def vectors(model, batch):
    return normalize_mean(model(**batch).last_hidden_state, batch["attention_mask"])


def encode_inputs(tokenizer, texts):
    lengths = np.empty(len(texts), dtype=np.int64)
    codes = np.full((len(texts), MAX_LENGTH), tokenizer.pad_token_id, dtype=np.int32)
    for first in range(0, len(texts), 1024):
        batch = tokenizer(
            texts[first:first + 1024], add_special_tokens=False, truncation=True,
            max_length=CONTENT_LENGTH, return_attention_mask=False, return_token_type_ids=False,
        )["input_ids"]
        for row, content in enumerate(batch, first):
            tokens = [tokenizer.cls_token_id, *content, tokenizer.sep_token_id]
            lengths[row] = len(tokens)
            codes[row, :len(tokens)] = tokens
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


def vectors(model, batch):
    return normalize_mean(model(**batch).last_hidden_state, batch["attention_mask"])


def teacher_cache(teacher, batches, lengths, device, cutoff):
    # Training autograd needs regular tensors for the targets.
    cached = torch.empty((len(lengths), HIDDEN_SIZE), dtype=torch.float32, device=device)
    order = np.argsort(lengths, kind="stable")
    with torch.inference_mode():
        for first in range(0, len(order), BATCH_SIZE):
            check_cutoff(cutoff)
            rows = order[first:first + BATCH_SIZE]
            indices = torch.as_tensor(rows, device=device)
            cached[indices] = vectors(teacher, batches(rows, indices))
    if not torch.isfinite(cached).all():
        raise JobError("nonfinite teacher vectors")
    return cached


def distillation_loss(student, teacher, off_diagonal):
    loss = (1 - F.cosine_similarity(student, teacher)).mean()
    size = student.shape[0]
    if size > 1:
        error = (student - teacher) @ teacher.T
        pair = (error * off_diagonal[:size, :size]).square().sum() / (size * (size - 1))
        loss = loss + PAIR_WEIGHT * pair
    return loss


def check_cutoff(cutoff):
    if time.monotonic() >= cutoff:
        raise TrainingCutoff


def deadline(_signum, _frame):
    raise JobDeadline


def save_run(work, out, run):
    run["wall_seconds"] = time.monotonic() - START_WALL
    run["process_cpu_seconds"] = time.process_time() - START_CPU
    run["completed_epochs"] = len(run["epochs"])
    run["payload_bytes"] = sum(item["bytes"] for item in run["files"].values())
    run["payload_files"] = len(run["files"])
    record = work / "run.json"
    record.write_text(json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    record.replace(out / "run.json")


def stage(work, out, run, name):
    run["stage"] = name
    run["stage_started_seconds"] [name] = {
        "wall": time.monotonic() - START_WALL, "process_cpu": time.process_time() - START_CPU,
    }
    save_run(work, out, run)


def publish(out, run, paths, cutoff, checkpoint=None):
    inventory = {name: identity(path) for name, path in paths.items()}
    if run["payload_bytes"] + sum(item["bytes"] for item in inventory.values()) > PAYLOAD_LIMIT:
        raise JobError("return exceeds the payload budget")
    try:
        for name, path in paths.items():
            check_cutoff(cutoff)
            path.replace(out / name)
        check_cutoff(cutoff)
        run["files"].update(inventory)
        if checkpoint is not None:
            run["checkpoints"].append(checkpoint)
            checkpoint["status"] = "verified"
    except Exception:
        for name in paths:
            (out / name).unlink(missing_ok=True)
            run["files"].pop(name, None)
        if checkpoint is not None:
            if checkpoint in run["checkpoints"]:
                run["checkpoints"].remove(checkpoint)
            checkpoint["status"] = "running"
        raise


def write_hashes(work, questions, articles, spans):
    tables = {
        "internal/query-hashes.tsv": (
            "split\tid_sha256\tnormalized_query_sha256",
            (("diagnostic" if q.diagnostic else "train", q.id_hash, q.text_hash) for q in questions),
        ),
        "internal/span-hashes.tsv": (
            "normalized_text_sha256\tdocid_sha256\tstart_word\tword_count",
            ((s.text_hash, s.doc_hash, s.start, s.size) for s in spans),
        ),
        "internal/span-sources.tsv": (
            "docid_sha256\tsource_line\tpositive_passage_index",
            ((doc, *articles[doc] [1:]) for doc in sorted({s.doc_hash for s in spans})),
        ),
    }
    paths = {}
    for name, (header, rows) in tables.items():
        path = work / Path(name).name
        with path.open("w", encoding="ascii", newline="\n") as file:
            file.write(header + "\n")
            for row in rows:
                file.write("\t".join(map(str, row)) + "\n")
        paths[name] = path
    return paths


class LastHiddenState(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).last_hidden_state


def checked_graph(path):
    model = onnx.load(path, load_external_data=False)
    if any(onnx.external_data_helper.uses_external_data(tensor) for tensor in model.graph.initializer):
        raise JobError("ONNX graph uses external weights")
    if [opset.version for opset in model.opset_import if opset.domain == ""] != [ONNX_OPSET]:
        raise JobError("unexpected ONNX default-domain opset")
    onnx.checker.check_model(model)
    return model.graph


def quantization_targets(graph):
    float_weights = {tensor.name for tensor in graph.initializer if tensor.data_type == onnx.TensorProto.FLOAT}
    targets = {op: [] for op in QUANT_OPS}
    for node in graph.node:
        if node.op_type in targets:
            weight = node.input[1 if node.op_type == "MatMul" else 0]
            if weight in float_weights:
                targets[node.op_type].append((node.name, weight, node.input[1]))
    names = [name for group in targets.values() for name, _, _ in group]
    if not all(targets.values()) or "" in names or len(names) != len(set(names)):
        raise JobError("missing or ambiguous floating-point MatMul or Gather targets")
    return targets, names


def verify_quantization(graph, targets, counts):
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    integer_matmuls = {node.name: node for node in graph.node if node.op_type == "MatMulInteger"}
    gather_inputs = {tuple(node.input) for node in graph.node if node.op_type == "Gather"}
    for op, group in targets.items():
        for name, weight, second_input in group:
            quantized = weight + "_quantized"
            if op == "MatMul":
                replacement = integer_matmuls.get(name + "_quant")
                used = replacement is not None and replacement.input[1] == quantized
            else:
                used = (quantized, second_input) in gather_inputs
            tensor = initializers.get(quantized)
            scale = initializers.get(weight + "_scale")
            zero = initializers.get(weight + "_zero_point")
            if (used and tensor is not None and tensor.data_type == onnx.TensorProto.UINT8
                    and scale is not None and not scale.dims and scale.data_type == onnx.TensorProto.FLOAT
                    and zero is not None and not zero.dims and zero.data_type == onnx.TensorProto.UINT8):
                counts[op] ["converted"] += 1
    if any(count["converted"] != count["targeted"] for count in counts.values()):
        raise JobError("incomplete QUInt8 MatMul or Gather conversion")


def open_session(path, options):
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = [(value.name, value.type, value.shape) for value in session.get_inputs()]
    outputs = [(value.name, value.type, value.shape) for value in session.get_outputs()]
    if inputs != [(name, "tensor(int64)", ["batch", "sequence"]) for name in ONNX_INPUTS]:
        raise JobError("unexpected ONNX inputs")
    if outputs != [(ONNX_OUTPUT, "tensor(float)", ["batch", "sequence", HIDDEN_SIZE])]:
        raise JobError("unexpected ONNX output")
    return session


def compare_outputs(encoder, sessions, batch):
    feed = {name: batch[name].numpy() for name in ONNX_INPUTS}
    mask = batch["attention_mask"]
    shape = (*mask.shape, HIDDEN_SIZE)
    with torch.inference_mode():
        hidden = [encoder(**batch)]
        hidden.extend(torch.from_numpy(session.run([ONNX_OUTPUT], feed)[0]) for session in sessions)
        if any(value.shape != shape or not torch.isfinite(value).all() for value in hidden):
            raise JobError("unexpected or nonfinite checkpoint hidden state")
        pooled = tuple(normalize_mean(value, mask) for value in hidden)
        if not all(torch.isfinite(value).all() for value in pooled):
            raise JobError("nonfinite normalized checkpoint vectors")
    return pooled


def drift(trained, fp32, u8):
    cosine = F.cosine_similarity(fp32, u8)
    return {
        "rows": len(trained), "finite": True,
        "fp32_max_absolute_error": (fp32 - trained).abs().max().item(),
        "u8_fp32_mean_cosine": cosine.double().mean().item(),
        "u8_fp32_min_cosine": cosine.min().item(),
        "u8_fp32_max_absolute_drift": (u8 - fp32).abs().max().item(),
    }


def save_checkpoint(work, out, run, epoch, student, tokenizer, batches, diagnostic, cutoff):
    record = {"epoch": epoch, "updates": run["updates"], "status": "running"}
    run["checkpoint_attempts"] [str(epoch)] = record
    name = f"epoch-{epoch}"
    stage(work, out, run, f"{name}_export")
    check_cutoff(cutoff)
    config = deepcopy(student.config)
    config._attn_implementation = "eager"
    model = BertModel(config).float().eval().requires_grad_(False)
    model.load_state_dict(student.state_dict(), strict=True)
    encoder = LastHiddenState(model).eval()

    def fixture(texts):
        codes, lengths = encode_inputs(tokenizer, texts)
        indices = np.arange(len(texts), dtype=np.int64)
        return make_batches(codes, lengths, torch.device("cpu"))(indices, torch.from_numpy(indices))

    short = "Toy train?"
    mixed = (short, "Why does the toy train stop at the moon?", "Paper flowers.")
    boundary = (short, "cloud " * 253, "cloud " * 254, "cloud " * 300)
    with TemporaryDirectory(dir=work) as scratch:
        fp32_path = Path(scratch) / f"{name}.onnx"
        u8_path = Path(scratch) / f"{name}-u8.onnx"
        arrays_path = Path(scratch) / f"{name}.safetensors"
        inputs = fixture(mixed)
        axes = {key: {0: "batch", 1: "sequence"} for key in (*ONNX_INPUTS, ONNX_OUTPUT)}
        with torch.inference_mode():
            torch.onnx.export(
                encoder, tuple(inputs[key] for key in ONNX_INPUTS), str(fp32_path),
                opset_version=ONNX_OPSET, input_names=list(ONNX_INPUTS),
                output_names=[ONNX_OUTPUT], dynamic_axes=axes, dynamo=False,
            )
        check_cutoff(cutoff)
        targets, names = quantization_targets(checked_graph(fp32_path))
        record["fp32_checker"] = "passed"
        counts = record["quantization"] = {
            op: {"targeted": len(group), "converted": 0} for op, group in targets.items()
        }
        stage(work, out, run, f"{name}_quantize")
        quantize_dynamic(
            str(fp32_path), str(u8_path), op_types_to_quantize=list(QUANT_OPS),
            nodes_to_quantize=names, per_channel=False, reduce_range=False,
            weight_type=QuantType.QUInt8, use_external_data_format=False,
            extra_options={"MatMulConstBOnly": True},
        )
        check_cutoff(cutoff)
        quantized = checked_graph(u8_path)
        record["u8_checker"] = "passed"
        verify_quantization(quantized, targets, counts)
        del quantized

        stage(work, out, run, f"{name}_ort_reload")
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        sessions = [open_session(path, options) for path in (fp32_path, u8_path)]
        record["ort_reload"] = "passed"

        stage(work, out, run, f"{name}_synthetic")
        record["synthetic"] = {}
        for label, texts in (("short", (short,)), ("mixed", mixed), ("boundary", boundary)):
            check_cutoff(cutoff)
            batch = fixture(texts)
            unmasked = batch["attention_mask"].sum(dim=1).tolist()
            if label == "boundary":
                ids = batch["input_ids"]
                if (unmasked != [unmasked[0], 255, 256, 256] or unmasked[0] >= 255
                        or not torch.equal(ids[2], ids[3])
                        or not torch.all(ids[:, 0] == tokenizer.cls_token_id)
                        or not torch.all(ids[torch.arange(len(unmasked)), torch.tensor(unmasked) - 1]
                                         == tokenizer.sep_token_id)
                        or batch["token_type_ids"].any()):
                    raise JobError("tokenization fixture did not match the 256-token boundary")
            metrics = drift(*compare_outputs(encoder, sessions, batch))
            record["synthetic"] [label] = {"unmasked_tokens": unmasked, **metrics}
            if metrics["fp32_max_absolute_error"] > ONNX_MAX_ERROR:
                raise JobError("FP32 ONNX exceeded the synthetic error limit")

        stage(work, out, run, f"{name}_diagnostic")
        parts = []
        for first in range(0, len(diagnostic), BATCH_SIZE):
            check_cutoff(cutoff)
            rows = diagnostic[first:first + BATCH_SIZE]
            parts.append(compare_outputs(encoder, sessions, batches(rows, torch.from_numpy(rows))))
        keys = ("trained", "fp32", "u8")
        arrays = {key: torch.cat(values) for key, values in zip(keys, zip(*parts, strict=True), strict=True)}
        metrics = record["diagnostic"] = drift(*(arrays[key] for key in keys))
        if metrics["fp32_max_absolute_error"] > ONNX_MAX_ERROR:
            raise JobError("FP32 ONNX exceeded the diagnostic coordinate error limit")
        if metrics["u8_fp32_mean_cosine"] < U8_MIN_MEAN_COSINE:
            raise JobError("QUInt8 ONNX fell below the diagnostic mean cosine limit")
        save_file(arrays, arrays_path)
        reloaded = load_file(arrays_path, device="cpu")
        if any(not torch.equal(value, reloaded[key]) for key, value in arrays.items()):
            raise JobError("reopened diagnostic arrays differ")
        record["arrays_reload"] = "passed"

        stage(work, out, run, f"{name}_commit")
        publish(out, run, {
            f"onnx/{fp32_path.name}": fp32_path, f"onnx/{u8_path.name}": u8_path,
            f"internal/{arrays_path.name}": arrays_path,
        }, cutoff, checkpoint=record)
        save_run(work, out, run)


def train(work, out, run, sources, smoke, cutoff):
    stage(work, out, run, "teacher_acquisition")
    teacher_source = sources["teacher"]
    teacher_paths = {}
    for name, expected in teacher_source["files"].items():
        check_cutoff(cutoff)
        teacher_paths[name] = download(teacher_source, name, expected, work / "hub")
        run["verified_source_files"] [name] = expected
    stage(work, out, run, "teacher_load")
    teacher = load_teacher(teacher_paths)
    student = init_student(teacher)
    tokenizer = load_tokenizer(teacher_paths["tokenizer.json"].parent)
    config_path = work / "config.json"
    student.config.to_json_file(config_path)
    model_paths = {"model/config.json": config_path}
    for name in TOKENIZER_FILES:
        path = work / name
        shutil.copyfile(teacher_paths[name], path)
        model_paths[f"model/{name}"] = path

    counts = run["counts"] = Counter()
    if smoke:
        stage(work, out, run, "preprocessing")
        questions, articles = read_data(smoke_rows(), counts)
    else:
        stage(work, out, run, "mldr_acquisition")
        source = sources["mldr_train"]
        with TemporaryDirectory(dir=work) as mldr_cache:
            data = download(source, source["filename"], source, mldr_cache)
            run["verified_source_files"] [source["filename"]] = {
                key: source[key] for key in ("bytes", "sha256")
            }
            check_cutoff(cutoff)
            stage(work, out, run, "preprocessing")
            with gzip.open(data, "rt", encoding="utf-8") as lines:
                questions, articles = read_data(lines, counts)

    settings = run["settings"]
    spans = select_spans(questions, articles, settings["span_target"], counts)
    if not counts["train"] or not counts["diagnostic"] or len(spans) != settings["span_target"]:
        raise JobError("empty split or short span reservoir")
    hash_paths = write_hashes(work, questions, articles, spans)
    del articles
    if not smoke:
        if (counts["train"], counts["diagnostic"]) != MLDR_SPLIT_COUNTS:
            raise JobError("MLDR question split counts differ from the registration")
        for name, digest in MLDR_TABLE_HASHES.items():
            if identity(hash_paths[name])["sha256"] != digest:
                raise JobError(f"pinned MLDR extraction differs: {name}")
    publish(out, run, {**model_paths, **hash_paths}, cutoff)

    stage(work, out, run, "tokenization")
    codes, lengths = encode_inputs(tokenizer, [q.text for q in questions] + [s.text for s in spans])
    device = torch.device(run["device"])
    batches = make_batches(codes, lengths, device)
    training = np.array([i for i, q in enumerate(questions) if not q.diagnostic], dtype=np.int64)
    diagnostic = np.array([i for i, q in enumerate(questions) if q.diagnostic], dtype=np.int64)
    eligible = np.concatenate((np.tile(training, settings["question_repeats"]),
                               np.arange(len(questions), len(lengths), dtype=np.int64)))
    del questions, spans
    expected_updates = settings["updates_per_epoch"]
    if math.ceil(len(eligible) / BATCH_SIZE) != expected_updates:
        raise JobError("unexpected number of batches per epoch")

    stage(work, out, run, "teacher_vectors")
    targets = teacher_cache(teacher.to(device), batches, lengths, device, cutoff)
    run["teacher_rows"] = len(targets)
    del teacher

    cpu_batches = make_batches(codes, lengths, torch.device("cpu"))
    student.to(device)
    parameters = list(student.encoder.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    shuffle = torch.Generator().manual_seed(SEED)
    off_diagonal = ~torch.eye(BATCH_SIZE, dtype=torch.bool, device=device)
    for epoch, multiplier in enumerate(settings["lr_multipliers"], 1):
        stage(work, out, run, f"training_epoch_{epoch}")
        check_cutoff(cutoff)
        epoch_wall, epoch_cpu = time.monotonic(), time.process_time()
        learning_rate = LEARNING_RATE * multiplier
        optimizer.param_groups[0] ["lr"] = learning_rate
        ordered = eligible[torch.randperm(len(eligible), generator=shuffle).numpy()]
        loss_sum = torch.zeros((), device=device)
        history = run["partial_epoch"] = {"epoch": epoch, "rows": 0, "updates": run["updates"],
                                          "learning_rate": learning_rate}
        for start in range(0, len(ordered), BATCH_SIZE):
            if time.monotonic() >= cutoff:
                break
            rows = ordered[start:start + BATCH_SIZE]
            indices = torch.as_tensor(rows, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = distillation_loss(vectors(student, batches(rows, indices)), targets[indices], off_diagonal)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, GRADIENT_CAP, error_if_nonfinite=True)
            optimizer.step()
            run["updates"] += 1
            history["rows"] += len(rows)
            history["updates"] = run["updates"]
            loss_sum += loss.detach() * len(rows)

        processed = history["rows"]
        mean_loss = loss_sum.item() / processed if processed else None
        if mean_loss is not None and not math.isfinite(mean_loss):
            raise JobError("nonfinite training loss")
        history.update(mean_loss=mean_loss, wall_seconds=time.monotonic() - epoch_wall,
                       process_cpu_seconds=time.process_time() - epoch_cpu)
        if processed != len(ordered):
            raise TrainingCutoff
        if run["updates"] != epoch * expected_updates:
            raise JobError("unexpected actual update count")
        run["epochs"].append(run.pop("partial_epoch"))
        if epoch in settings["checkpoint_epochs"]:
            save_checkpoint(work, out, run, epoch, student, tokenizer, cpu_batches, diagnostic, cutoff)


def main():
    root = Path(args.work)
    out = root / "output"
    input_dir = root / "input"
    smoke = os.environ.get("SMOKE") == "1"
    hard_seconds = SMOKE_SECONDS if smoke else PRODUCTION_SECONDS
    cutoff = START_WALL + (SMOKE_SECONDS if smoke else TRAINING_SECONDS)
    run = {
        "mode": "smoke" if smoke else "production", "status": "running", "stage": "setup",
        "stage_started_seconds": {"setup": {"wall": 0, "process_cpu": 0}},
        "device": "cpu" if smoke else "cuda",
        "hard_deadline_seconds": hard_seconds, "training_cutoff_seconds": None if smoke else TRAINING_SECONDS,
        "settings": {
            "blocks": BLOCKS, "seed": SEED, "prefix": "", "max_length": MAX_LENGTH,
            "pooling": "attention_mask_mean_including_special_tokens", "normalization": "l2_fp32",
            "segment_ids": 0, "batch_size": BATCH_SIZE, "pair_weight": PAIR_WEIGHT,
            "lr_multipliers": LR_MULTIPLIERS[:1] if smoke else LR_MULTIPLIERS,
            "checkpoint_epochs": (1,) if smoke else CHECKPOINTS,
            "question_repeats": 1 if smoke else QUESTION_REPEATS,
            "span_target": 24 if smoke else SPAN_COUNT,
            "updates_per_epoch": 1 if smoke else UPDATES_PER_EPOCH,
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "gradient_norm_cap": GRADIENT_CAP, "dtype": "float32", "dropout": False,
            "torch_intra_threads": 1 if smoke else 4, "torch_inter_threads": 1,
            "onnx_opset": ONNX_OPSET, "onnx_max_error": ONNX_MAX_ERROR,
            "quantization_type": "QUInt8", "quantization_ops": QUANT_OPS,
            "quantization_per_channel": False, "quantization_reduce_range": False,
            "u8_min_mean_cosine": U8_MIN_MEAN_COSINE,
            "ort_provider": "CPUExecutionProvider", "ort_execution_mode": "sequential",
            "ort_optimization": "ORT_ENABLE_ALL", "ort_intra_threads": 1, "ort_inter_threads": 1,
        },
        "span_provenance": {
            "source": "fictional rows" if smoke else "English Wikipedia via MLDR English train",
            "source_map": "one-based source line and zero-based positive_passages index",
            "changes": "select contiguous 8–16 words and join with spaces; normalize only for hashing",
        },
        "environment": {
            "torch": torch.__version__, "transformers": transformers.__version__,
            "huggingface_hub": huggingface_hub.__version__, "numpy": np.__version__,
            "onnx": onnx.__version__, "onnxruntime": ort.__version__,
        },
        "updates": 0, "epochs": [], "checkpoints": [], "checkpoint_attempts": {},
        "inputs": {}, "files": {}, "verified_source_files": {},
    }
    exit_code = 0
    with TemporaryDirectory(prefix="training-", dir=root) as temp:
        work = Path(temp)
        for name in ("model", "internal", "onnx"):
            (out / name).mkdir()
        save_run(work, out, run)
        signal.signal(signal.SIGALRM, deadline)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, hard_seconds - (time.monotonic() - START_WALL)))
        try:
            run["inputs"] = {name: identity(input_dir / name) for name in ("job.json", "train.py", "sources.json")}
            if run["inputs"] ["sources.json"] ["sha256"] != SOURCE_MANIFEST_SHA256:
                raise JobError("unexpected source manifest SHA-256")
            sources = json.loads((input_dir / "sources.json").read_bytes())
            run["sources"] = {"teacher": sources["teacher"]} if smoke else sources
            if huggingface_hub.__version__ != HF_HUB_VERSION:
                raise JobError(f"huggingface_hub must be {HF_HUB_VERSION}")
            if (torch.__version__.split("+")[0], transformers.__version__, onnx.__version__, ort.__version__) != (
                    "2.4.1", "4.45.2", "1.16.2", "1.19.2"):
                raise JobError("unexpected torch, transformers, onnx or onnxruntime version")
            torch.set_num_threads(run["settings"] ["torch_intra_threads"])
            torch.set_num_interop_threads(run["settings"] ["torch_inter_threads"])
            torch.manual_seed(SEED)
            if not smoke:
                if not torch.cuda.is_available():
                    raise JobError("production requires CUDA")
                torch.backends.cuda.matmul.allow_tf32 = False
                run["environment"] ["cuda_device"] = torch.cuda.get_device_name(0)
            train(work, out, run, sources, smoke, cutoff)
        except TrainingCutoff:
            if not smoke and run["checkpoints"]:
                run.update(status="time_limited", stop_reason="training_wall_time_limit")
            else:
                run.update(status="failed", stop_reason="time_limit_without_completed_checkpoint")
                exit_code = 1
        except JobDeadline:
            run.update(status="timeout", stop_reason="job_deadline")
            exit_code = 124
        except Exception as error:
            run.update(status="failed", stop_reason="execution_failure",
                       failure=str(error) if isinstance(error, JobError) else type(error).__name__)
            exit_code = 1
        else:
            run.update(status="smoke_completed" if smoke else "completed",
                       stop_reason="scheduled_epochs_completed")
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            run["stopped_at_seconds"] = time.monotonic() - START_WALL
            run["stopped_stage"] = run["stage"]
            if exit_code == 0:
                run["stage"] = "finished"
            saved = {item["epoch"] for item in run["checkpoints"]}
            run["missing_checkpoints"] = [
                {"epoch": epoch, "reason": run["stop_reason"]}
                for epoch in run["settings"] ["checkpoint_epochs"] if epoch not in saved
            ]
            for attempt in run["checkpoint_attempts"].values():
                if attempt["status"] == "running":
                    attempt.update(status="incomplete", reason=run["stop_reason"], stage=run["stopped_stage"])
            save_run(work, out, run)
    print(json.dumps({name: run[name] for name in ("mode", "status", "stage", "updates", "stop_reason")}))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

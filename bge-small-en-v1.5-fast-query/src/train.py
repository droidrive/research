"""Distill the fixed BGE query encoder."""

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
import safetensors
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
import transformers
from transformers import BertConfig, BertModel, BertTokenizerFast


VARIANT = "six-layer"
BLOCKS = (0, 2, 4, 7, 9, 11)
PAIR_WEIGHT = 10
PREFIX = "Represent this sentence for searching relevant passages: "
TOKENIZER_FILES = ("tokenizer_config.json", "tokenizer.json", "vocab.txt", "special_tokens_map.json")
MAX_LENGTH = 512
MLDR_SPLIT_COUNTS = (8982, 1018)
MLDR_HASH_TABLE_SHA256 = "e2bf7b47be04cacc32c094dee5f195e2309317f8febac60d8cb8b0547afebb3b"
SPAN_COUNT = 105706
QUESTION_REPEATS = 5
BATCH_SIZE = 64
UPDATES_PER_EPOCH = 2354
LR_MULTIPLIERS = (1,) * 10 + (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)
CHECKPOINTS = (10, 14, 18)
SEED = 20261215
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
GRADIENT_CAP = 1.0
TRAINING_SECONDS = 38 * 60
PRODUCTION_SECONDS = 43 * 60
SMOKE_SECONDS = 8 * 60
HF_HUB_VERSION = "0.36.2"
ONNX_INPUTS = ("input_ids", "attention_mask", "token_type_ids")
ONNX_OUTPUT = "last_hidden_state"
ONNX_OPSET = 17
ONNX_MAX_ERROR = 1e-4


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
        yield json.dumps({"query_id": f"check-fixture-{i:02}", "query": f"Where is fictional room {i}?",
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
    teacher = BertModel(BertConfig.from_json_file(str(paths["config.json"])))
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
    run["wall_seconds"] = time.monotonic() - START_WALL
    run["process_cpu_seconds"] = time.process_time() - START_CPU
    run["completed_epochs"] = len(run["epochs"])
    run["payload_bytes"] = sum(item["bytes"] for item in run["files"].values())
    run["payload_files"] = len(run["files"])
    tmp = out / "run.json.tmp"
    tmp.write_text(json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out / "run.json")


def stage(out, run, name):
    run["stage"] = name
    run["stage_started_seconds"] [name] = {"wall": time.monotonic() - START_WALL,
                                          "process_cpu": time.process_time() - START_CPU}
    save_run(out, run)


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


def save_checkpoint(out, run, work, epoch, student, batches, diagnostic, cutoff):
    stage(out, run, f"epoch_{epoch}_onnx_export")
    check_cutoff(cutoff)
    config = deepcopy(student.config)
    config._attn_implementation = "eager"
    model = BertModel(config).float().eval().requires_grad_(False)
    model.load_state_dict(student.state_dict(), strict=True)
    encoder = LastHiddenState(model).eval()
    generator = torch.Generator().manual_seed(SEED)

    def fixture(lengths):
        width = max(lengths)
        ids = torch.randint(config.vocab_size, (len(lengths), width), generator=generator)
        mask = (torch.arange(width) < torch.tensor(lengths)[:, None]).long()
        ids.masked_fill_(mask == 0, config.pad_token_id)
        types = ((torch.arange(width) >= width // 2) * mask).long()
        return ids, mask, types

    with TemporaryDirectory(dir=work) as pending:
        graph_path = Path(pending) / f"epoch-{epoch}.onnx"
        vector_path = Path(pending) / f"epoch-{epoch}.safetensors"
        axes = {name: {0: "batch", 1: "sequence"} for name in (*ONNX_INPUTS, ONNX_OUTPUT)}
        with torch.inference_mode():
            torch.onnx.export(encoder, fixture((16, 7)), str(graph_path), opset_version=ONNX_OPSET,
                              input_names=list(ONNX_INPUTS), output_names=[ONNX_OUTPUT],
                              dynamic_axes=axes, dynamo=False)
        check_cutoff(cutoff)
        stage(out, run, f"epoch_{epoch}_onnx_checker")
        graph = onnx.load(graph_path, load_external_data=False)
        if any(onnx.external_data_helper.uses_external_data(tensor) for tensor in graph.graph.initializer):
            raise JobError("ONNX graph uses external weights")
        onnx.checker.check_model(graph)
        del graph
        check_cutoff(cutoff)

        stage(out, run, f"epoch_{epoch}_onnx_reload")
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(graph_path), sess_options=options, providers=["CPUExecutionProvider"])
        inputs = [(value.name, value.type, value.shape) for value in session.get_inputs()]
        outputs = [(value.name, value.type, value.shape) for value in session.get_outputs()]
        if inputs != [(name, "tensor(int64)", ["batch", "sequence"]) for name in ONNX_INPUTS]:
            raise JobError("unexpected ONNX inputs")
        if outputs != [(ONNX_OUTPUT, "tensor(float)", ["batch", "sequence", 384])]:
            raise JobError("unexpected ONNX output")

        def compare(args):
            feed = {name: value.numpy() for name, value in zip(ONNX_INPUTS, args, strict=True)}
            actual = torch.from_numpy(session.run([ONNX_OUTPUT], feed)[0])
            with torch.inference_mode():
                expected = encoder(*args)
                shape = (*args[0].shape, config.hidden_size)
                if actual.shape != shape or expected.shape != shape:
                    raise JobError("unexpected hidden state shape")
                if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
                    raise JobError("nonfinite ONNX or PyTorch hidden state")
                trained, reopened = normalize_cls(expected), normalize_cls(actual)
                error = (trained - reopened).abs().max().item()
                if error > ONNX_MAX_ERROR:
                    raise JobError(f"ONNX normalized CLS maximum error {error} exceeds {ONNX_MAX_ERROR}")
                return trained, reopened, error

        stage(out, run, f"epoch_{epoch}_onnx_synthetic")
        fixtures = []
        for lengths in ((7,), (33, 15, 7), (MAX_LENGTH, 19)):
            check_cutoff(cutoff)
            _, _, error = compare(fixture(lengths))
            fixtures.append({"lengths": lengths, "max_absolute_difference": error})
        stage(out, run, f"epoch_{epoch}_onnx_diagnostic")
        trained, reopened, maximum = [], [], 0.0
        for start in range(0, len(diagnostic), BATCH_SIZE):
            check_cutoff(cutoff)
            rows = diagnostic[start:start + BATCH_SIZE]
            batch = batches(rows, torch.as_tensor(rows))
            expected, actual, error = compare(tuple(batch[name] for name in ONNX_INPUTS))
            trained.append(expected)
            reopened.append(actual)
            maximum = max(maximum, error)
        save_file({"trained": torch.cat(trained), "ort": torch.cat(reopened)}, vector_path)

        stage(out, run, f"epoch_{epoch}_checkpoint_commit")
        paths = {f"onnx/{graph_path.name}": graph_path, f"internal/{vector_path.name}": vector_path}
        inventory = {name: identity(path) for name, path in paths.items()}
        try:
            for name, path in paths.items():
                check_cutoff(cutoff)
                shutil.copyfile(path, out / name)
            check_cutoff(cutoff)
        except Exception:
            for name in paths:
                (out / name).unlink(missing_ok=True)
            raise
        run["files"].update(inventory)
        run["checkpoints"].append({
            "epoch": epoch, "updates": run["updates"], "checker": "passed", "ort_reload": "passed",
            "diagnostic_rows": len(diagnostic), "max_absolute_difference": maximum, "synthetic": fixtures,
        })
        save_run(out, run)


def train(out, run, work, sources, smoke):
    cutoff = START_WALL + (SMOKE_SECONDS if smoke else TRAINING_SECONDS)
    stage(out, run, "teacher_download")
    cache = work / "hub"
    teacher_paths = {
        name: download(sources["teacher"], name, expected, cache)
        for name, expected in sources["teacher"] ["files"].items()
    }
    run["verified_teacher_files"] = list(teacher_paths)
    stage(out, run, "teacher_load")
    teacher = load_teacher(teacher_paths)
    student = init_student(teacher)
    tokenizer = BertTokenizerFast.from_pretrained(str(teacher_paths["tokenizer.json"].parent),
                                                  local_files_only=True)
    config_path = out / "model/config.json"
    student.config.to_json_file(config_path)
    run["files"] ["model/config.json"] = identity(config_path)
    for name in TOKENIZER_FILES:
        target = out / "model" / name
        shutil.copyfile(teacher_paths[name], target)
        run["files"] [f"model/{name}"] = identity(target)

    counts = Counter(dict.fromkeys(("rows", "train", "diagnostic", "duplicate_id", "duplicate_text",
                                    "duplicate_both", "span_matches_question", "duplicate_span"), 0))
    run["counts"] = counts
    if smoke:
        stage(out, run, "preprocessing")
        questions, articles = read_data(smoke_rows(), counts)
    else:
        stage(out, run, "data_acquisition")
        source = sources["mldr_train"]
        data = download(source, source["filename"], source, cache)
        run["verified_mldr_train"] = True
        stage(out, run, "preprocessing")
        with gzip.open(data, "rt", encoding="utf-8") as lines:
            questions, articles = read_data(lines, counts)
    target_spans = run["settings"] ["span_target"]
    spans = select_spans(questions, articles, target_spans, counts)
    write_hashes(out, run, questions, articles, spans)
    del articles
    if not counts["train"] or not counts["diagnostic"]:
        raise JobError("empty training or diagnostic split")
    if not smoke and ((counts["train"], counts["diagnostic"]) != MLDR_SPLIT_COUNTS
                      or run["files"] ["internal/query-hashes.tsv"] ["sha256"] != MLDR_HASH_TABLE_SHA256):
        raise JobError("MLDR question split or ordered hash table differs from the fixed split")
    if len(spans) != target_spans:
        raise JobError(f"short span reservoir exhausted at {len(spans)} of {target_spans}")

    check_cutoff(cutoff)
    stage(out, run, "tokenization")
    texts = [row.text for row in questions] + [span.text for span in spans]
    codes, lengths = encode_inputs(tokenizer, texts)
    del texts, spans
    device = torch.device(run["device"])
    batches = make_batches(codes, lengths, device)
    stage(out, run, "teacher_vectors")
    targets = teacher_cache(teacher.to(device), batches, lengths, device, cutoff)
    run["teacher_rows"] = len(targets)
    del teacher
    training = np.array([i for i, row in enumerate(questions) if not row.diagnostic], dtype=np.int64)
    diagnostic = np.array([i for i, row in enumerate(questions) if row.diagnostic], dtype=np.int64)
    eligible = np.concatenate((np.tile(training, run["settings"] ["question_repeats"]),
                               np.arange(len(questions), len(targets), dtype=np.int64)))
    expected_updates = run["settings"] ["updates_per_epoch"]
    if math.ceil(len(eligible) / BATCH_SIZE) != expected_updates:
        raise JobError("unexpected number of batches per epoch")
    cpu_batches = make_batches(codes, lengths, torch.device("cpu"))
    stage(out, run, "training")
    student.to(device)
    parameters = list(student.encoder.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    shuffle = torch.Generator().manual_seed(SEED)
    off_diagonal = ~torch.eye(BATCH_SIZE, dtype=torch.bool, device=device)
    for epoch, multiplier in enumerate(run["settings"] ["lr_multipliers"], 1):
        check_cutoff(cutoff)
        epoch_wall, epoch_cpu = time.monotonic(), time.process_time()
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
        if mean_loss is not None and not math.isfinite(mean_loss):
            raise JobError("nonfinite training loss")
        epoch_record = {"epoch": epoch, "rows": processed, "updates": run["updates"],
                        "learning_rate": learning_rate, "mean_loss": mean_loss,
                        "wall_seconds": time.monotonic() - epoch_wall,
                        "process_cpu_seconds": time.process_time() - epoch_cpu}
        if processed != len(ordered):
            run["partial_epoch"] = epoch_record
            raise TrainingCutoff(time.monotonic() - START_WALL)
        if run["updates"] != epoch * expected_updates:
            raise JobError("checkpoint schedule disagrees with actual update count")
        run["epochs"].append(epoch_record)
        save_run(out, run)
        if epoch in run["settings"] ["checkpoint_epochs"]:
            save_checkpoint(out, run, work, epoch, student, cpu_batches, diagnostic, cutoff)
            stage(out, run, "training_after_epoch_" + str(epoch))


def check_cutoff(cutoff):
    now = time.monotonic()
    if now >= cutoff:
        raise TrainingCutoff(now - START_WALL)


def deadline(_signum, _frame):
    raise JobDeadline


def main():
    out = Path(os.environ["WORK_DIR"]) / "output"
    input_dir = Path(os.environ["WORK_DIR"]) / "input"
    smoke = os.environ.get("SMOKE") == "1"
    sources = json.loads((input_dir / "sources.json").read_text(encoding="utf-8"))
    hard_seconds = SMOKE_SECONDS if smoke else PRODUCTION_SECONDS
    run = {
        "mode": "smoke" if smoke else "production", "status": "running",
        "stage": "setup", "stage_started_seconds": {"setup": {"wall": 0, "process_cpu": 0}},
        "hard_deadline_seconds": hard_seconds, "training_cutoff_seconds": None if smoke else TRAINING_SECONDS,
        "device": "cpu" if smoke else "cuda",
        "inputs": {name: identity(input_dir / name) for name in ("job.json", "train.py", "sources.json")},
        "sources": {"teacher": sources["teacher"]} if smoke else sources,
        "settings": {
            "variant": VARIANT, "blocks": BLOCKS, "pair_weight": PAIR_WEIGHT,
            "seed": SEED, "prefix": PREFIX, "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE, "epochs": 1 if smoke else len(LR_MULTIPLIERS),
            "lr_multipliers": LR_MULTIPLIERS[:1] if smoke else LR_MULTIPLIERS,
            "checkpoint_epochs": (1,) if smoke else CHECKPOINTS,
            "question_repeats": 1 if smoke else QUESTION_REPEATS,
            "span_target": 24 if smoke else SPAN_COUNT,
            "updates_per_epoch": 1 if smoke else UPDATES_PER_EPOCH,
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "gradient_norm_cap": GRADIENT_CAP, "dtype": "float32", "dropout": False,
            "torch_intra_threads": 1 if smoke else 4, "torch_inter_threads": 1,
            "onnx_opset": ONNX_OPSET, "onnx_max_error": ONNX_MAX_ERROR,
            "ort_provider": "CPUExecutionProvider", "ort_execution_mode": "sequential",
            "ort_optimization": "ORT_ENABLE_ALL", "ort_intra_threads": 1, "ort_inter_threads": 1,
        },
        "span_provenance": {
            "source": "fictional rows" if smoke else "English Wikipedia via MLDR English train",
            "rule": "docid SHA-256 order, round-robin; disjoint 16-word windows in breadth-first midpoint order",
            "changes": "contiguous 8–16 words, whitespace joined; NFKC/casefold/whitespace for overlap hashes only",
            "attribution": "original article revisions, authors, notices and applicable terms unverified",
        },
        "environment": {
            "torch": torch.__version__, "transformers": transformers.__version__,
            "huggingface_hub": huggingface_hub.__version__, "safetensors": safetensors.__version__,
            "numpy": np.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
        },
        "updates": 0, "epochs": [], "checkpoints": [], "files": {},
    }
    if not smoke:
        run["verified_mldr_train"] = False
    for name in ("model", "internal", "onnx"):
        (out / name).mkdir()
    save_run(out, run)
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, hard_seconds - (time.monotonic() - START_WALL)))
    exit_code = 0
    try:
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
        with TemporaryDirectory(prefix="bge-training-", dir=out) as pending:
            train(out, run, Path(pending), sources, smoke)
    except TrainingCutoff as error:
        run["stopped_at_seconds"] = error.args[0]
        if smoke or not run["checkpoints"]:
            run.update(status="failed", stop_reason="time_limit_without_completed_checkpoint")
            exit_code = 1
        else:
            run.update(status="time_limited", stop_reason="training_wall_time_limit", stopped_stage=run["stage"],
                       stage="finished")
    except JobDeadline:
        run.update(status="timeout", stop_reason="job_deadline")
        exit_code = 124
    except Exception as error:
        run.update(status="failed", stop_reason="execution_failure",
                   failure=str(error) if isinstance(error, JobError) else type(error).__name__)
        exit_code = 1
    else:
        run.update(status="smoke_completed" if smoke else "completed", stage="finished",
                   stop_reason="scheduled_epochs_completed")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        run.setdefault("stopped_at_seconds", time.monotonic() - START_WALL)
        saved = {item["epoch"] for item in run["checkpoints"]}
        run["missing_checkpoints"] = [{"epoch": epoch, "reason": run["stop_reason"]}
                                      for epoch in run["settings"] ["checkpoint_epochs"] if epoch not in saved]
        save_run(out, run)
    print(json.dumps({key: run[key] for key in ("mode", "status", "stage", "updates", "stop_reason")}))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

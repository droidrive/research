"""Compare MiniLM query encoders on 910 held-out MIRACL questions: ranking quality and CPU time.

Usage: python3 -B src/evaluate.py --work FOLDER

FOLDER holds the public files listed in src/inputs.json and src/sources.json and the released model in
student/. Production training tables enable the overlap check. The original FP32 checkpoint is required
for the matched control. See the README.
"""

import argparse
import copy
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import unicodedata

import numpy as np

import index as fixed_index


# JOB holds the published source manifest; INDEX_CODE is the shared index implementation.
JOB = Path(__file__).resolve().parent
INDEX_CODE = JOB / "index.py"

# Settings fixed before the measurement.
TOKENIZER = ("tokenizer_config.json", "tokenizer.json", "vocab.txt", "special_tokens_map.json")
INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")
BLOCKS = (0, 1, 3, 5)
SELECTED = "epoch-18-u8"
CONTROLS = ("transformers", "publisher_fp32", "publisher_avx2", "untrained_four", "matched_fp32")
METRICS = ("ndcg10", "any10", "fraction10")
TIMED, REPEATS, WARMUPS, DRAWS, SEED = 64, 5, 3, 10_000, 314159
DISCOUNT = tuple(1 / math.log2(i + 2) for i in range(10))
DEV_DIGEST = "03783b1325d20f8155b4c69e2ddefb05cec51745bde53e4d2653de39597a3680"
TEST_DIGEST = "f042832c0d7be8b3cb49bc2858035dd2315a49abc95028a0d4f95b22a5d1ceb1"
TOPICS = "miracl-v1.0-en/topics/topics.miracl-v1.0-en-train.tsv"
QRELS = "miracl-v1.0-en/qrels/qrels.miracl-v1.0-en-train.tsv"
DOCID = re.compile(rb'(?<!\\)"docid"\s*:\s*"([^"\\]+)"')


# Files, hashes and the runtime record.

def sha(data):
    return hashlib.sha256(data).hexdigest()


def identity(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return {"sha256": digest, "bytes": stream.tell()}


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def tsv(path, header):
    with path.open(encoding="ascii", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        assert next(rows) == header, path
        return list(rows)


def digest_slice(rows):
    return sha("".join(f"{qid}\t{digest}\n" for qid, digest in rows).encode("ascii"))


def verified_bytes(path, pin):
    payload = Path(path).read_bytes()
    assert len(payload) == pin["bytes"] and sha(payload) == pin["sha256"], path
    if pin["git_blob"] is not None:
        header = f"blob {len(payload)}\0".encode("ascii")
        assert hashlib.sha1(header + payload).hexdigest() == pin["git_blob"], path
    return payload


def environment():
    import onnxruntime as ort
    import torch

    assert ort.__version__ == "1.19.2"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    settings = dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1")
    settings.update(dict.fromkeys(("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                                  "HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_DISABLE_TELEMETRY"), "1"))
    settings.update(TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    for name, value in settings.items():
        assert os.environ.get(name) == value, f"Set {name}={value!r} before running"
    packages = ("numpy", "torch", "transformers", "onnxruntime", "safetensors", "tokenizers", "huggingface-hub")
    system = os.uname()
    return {
        "python": sys.version, "system": [system.sysname, system.release, system.machine],
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "env": settings, "torch_threads": [torch.get_num_threads(), torch.get_num_interop_threads()],
        "ort": {"provider": "CPUExecutionProvider", "execution": "sequential", "optimization": "ORT_ENABLE_ALL",
                "intra": 1, "inter": 1},
    }


# How each method encodes a query. The document side is Encoder, prepare_documents and encode_documents
# in index.py.

class Encoder:
    def __init__(self, name, selected=None):
        import onnxruntime as ort
        import torch
        from safetensors.torch import load_file
        from transformers import BertConfig, BertModel, BertTokenizerFast

        self.tokenizer = BertTokenizerFast(
            tokenizer_file=str(MODEL / "tokenizer.json"), vocab_file=str(MODEL / "vocab.txt"),
            model_max_length=256, **read(MODEL / "special_tokens_map.json"))
        self.session = None
        if name in ("transformers", "untrained_four"):
            self.torch = torch
            teacher = BertModel(BertConfig(**read(MODEL / "config.json"))).cpu().float().eval()
            state = load_file(str(MODEL / "model.safetensors"), device="cpu")
            assert torch.equal(state.pop("embeddings.position_ids"), teacher.embeddings.position_ids)
            teacher.load_state_dict(state, strict=True)
            self.model = teacher
            if name == "untrained_four":
                self.model = copy.deepcopy(teacher)
                self.model.encoder.layer = torch.nn.ModuleList(
                    [copy.deepcopy(teacher.encoder.layer[i]) for i in BLOCKS])
                self.model.config.num_hidden_layers = len(BLOCKS)
                source = teacher.state_dict()
                for key, tensor in self.model.state_dict().items():
                    if key.startswith("encoder.layer."):
                        layer, rest = key.removeprefix("encoder.layer.").split(".", 1)
                        key = f"encoder.layer.{BLOCKS[int(layer)]}.{rest}"
                    assert torch.equal(tensor, source[key])
        else:
            key = selected.removesuffix("-u8") if name == "matched_fp32" else name
            options = ort.SessionOptions()
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(GRAPHS[key].read_bytes(), sess_options=options,
                                                providers=["CPUExecutionProvider"])
            assert self.session.get_providers() == ["CPUExecutionProvider"]
            inputs = self.session.get_inputs()
            outputs = self.session.get_outputs()
            assert tuple(v.name for v in inputs) == INPUT_NAMES and all(v.type == "tensor(int64)" for v in inputs)
            assert len(outputs) >= 1 and outputs[0].name == "last_hidden_state" and outputs[0].type == "tensor(float)"
            assert all(len(v.shape) == 2 for v in inputs)
            assert len(outputs[0].shape) == 3 and outputs[0].shape[-1] == 384
            assert all(not isinstance(dim, int) for v in inputs for dim in v.shape)
            assert all(not isinstance(dim, int) for dim in outputs[0].shape[:2])
            if key.startswith("epoch-"):
                assert all(v.shape == ["batch", "sequence"] for v in inputs)
                assert len(outputs) == 1 and outputs[0].shape == ["batch", "sequence", 384]
            self.interface = {"inputs": [(v.name, v.type, v.shape) for v in inputs],
                              "outputs": [(v.name, v.type, v.shape) for v in outputs]}

    def feed(self, texts):
        tok = self.tokenizer
        sequences = [
            [tok.cls_token_id, *tok.encode(text, add_special_tokens=False, truncation=False,
                                         padding=False, verbose=False)[:254], tok.sep_token_id]
            for text in texts
        ]
        batch = tok.pad({"input_ids": sequences}, padding=True, return_attention_mask=True, return_tensors="np")
        ids, mask = (batch[key].astype(np.int64, copy=False) for key in INPUT_NAMES[:2])
        return dict(zip(INPUT_NAMES, (ids, mask, np.zeros_like(ids))))

    def batch(self, feed, inspect=False):
        if self.session is not None:
            hidden = self.session.run(["last_hidden_state"], feed)[0]
        else:
            with self.torch.inference_mode():
                hidden = self.model(**{k: self.torch.from_numpy(v) for k, v in feed.items()}).last_hidden_state.numpy()
        mask = feed["attention_mask"]
        if inspect:
            assert hidden.dtype == np.float32 and hidden.shape == (*mask.shape, 384) and np.isfinite(hidden).all()
        pooled = (hidden * mask[:, :, None].astype(np.float32)).sum(axis=1) / mask.sum(axis=1)[:, None].astype(np.float32)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)

    def query(self, text):
        self.vector = self.batch(self.feed([text]))[0]
        return self.vector


def cosines(left, right):
    a, b = left.astype(np.float64), right.astype(np.float64)
    return np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


# How questions, passages and articles are selected from MIRACL.

def normalized_hash(text):
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def train_topic_hashes(path):
    """ID and normalized-text hashes of every MIRACL English train topic, in UTF-8 source ID order."""
    with path.open(encoding="utf-8") as stream:
        topics = [tuple(line.rstrip("\r\n").split("\t", 1)) for line in stream]
    return [(sha(query_id.encode("utf-8")), normalized_hash(question))
            for query_id, question in sorted(topics, key=lambda row: row[0].encode("utf-8"))]


def allocation(topics_path, training):
    miracl = train_topic_hashes(topics_path)
    if (training / "query-hashes.tsv").exists():  # written by src/train.py
        mldr = tsv(training / "query-hashes.tsv", ["split", "id_sha256", "normalized_query_sha256"])
        spans = tsv(training / "span-hashes.tsv",
                    ["normalized_text_sha256", "docid_sha256", "start_word", "word_count"])
        sources = tsv(training / "span-sources.tsv",
                      ["docid_sha256", "source_line", "positive_passage_index"])
        ids, texts, span_hashes = set(), set(), {row[0] for row in spans}
        diagnostics = 0
        for split, qid, digest in mldr:
            is_diagnostic = int(qid, 16) % 10 == 0
            assert split == ("diagnostic" if is_diagnostic else "train")
            diagnostics += is_diagnostic
            ids.add(qid)
            texts.add(digest)
        assert len(mldr) == len(ids) == len(texts) == 10_000 and diagnostics == 1018
        assert len(spans) == len(span_hashes) == 105_706 and not texts & span_hashes
        assert len(sources) == 8982 and [row[0] for row in sources] == sorted({row[1] for row in spans})
        assert all(1 <= int(line) <= 10_000 and int(position) >= 0 for _, line, position in sources)
        assert all(int(start) >= 0 and 8 <= int(words) <= 16 and int(start) % 16 + int(words) <= 16
                   for _, _, start, words in spans)
        assert len({(pid, int(start) // 16) for _, pid, start, _ in spans}) == len(spans)
        assert all(qid not in ids and digest not in texts and digest not in span_hashes for qid, digest in miracl)
        print("Training overlap check passed", flush=True)
    assert len(miracl) == len({qid for qid, _ in miracl}) == 2863
    seen_ids, seen_texts, available = set(), set(), []
    for qid, digest in miracl:
        if qid not in seen_ids and digest not in seen_texts:
            available.append((qid, digest))
        seen_ids.add(qid)
        seen_texts.add(digest)
    available.sort()
    assert len(available) == 2862
    assert digest_slice(available[:320]) == DEV_DIGEST
    assert digest_slice(available[1952:2862]) == TEST_DIGEST
    return available


def select_topics(lines, membership, normalized_hash):
    selected = {}
    for line in lines:
        raw_id, _, rest = line.partition(b"\t")
        qid = sha(raw_id)
        if qid not in membership:
            continue
        text = rest.rstrip(b"\r\n").decode("utf-8")
        assert qid not in selected and normalized_hash(text) == membership[qid], qid
        selected[qid] = text
    assert selected.keys() == membership.keys(), "Missing selected topics"
    return [(qid, selected[qid]) for qid in membership]


def parent_and_ordinal(passage):
    parent, ordinal = passage.rsplit("#", 1)
    assert parent and ordinal.isascii() and ordinal.isdecimal() and str(int(ordinal)) == ordinal, passage
    return parent, int(ordinal)


def select_labels(lines, membership):
    pools = {qid: {} for qid in membership}
    for line in lines:
        raw_id, _, rest = line.partition(b"\t")
        qid = sha(raw_id)
        if qid not in pools:
            continue
        _, raw_passage, raw_grade = rest.rstrip(b"\r\n").split(b"\t")
        passage, grade = raw_passage.decode("utf-8"), int(raw_grade)
        assert passage and grade >= 0, qid
        assert pools[qid].setdefault(passage, grade) == grade, (qid, passage)
    assert all(pools.values()), "Missing selected judgment pool"
    positives = [{pid for pid, grade in pool.items() if grade > 0} for pool in pools.values()]
    labels = [sorted({parent_and_ordinal(pid)[0] for pid in pids}, key=str.encode) for pids in positives]
    return labels, set().union(*positives), sum(map(len, pools.values()))


def collect_passages(lines, joined):
    count = 0
    for count, line in enumerate(lines, 1):
        match = DOCID.search(line)
        assert match is not None, count
        raw_id = match[1]
        raw_parent, separator, _ = raw_id.rpartition(b"#")
        assert separator, count
        if raw_parent not in joined:
            continue
        pid = raw_id.decode("utf-8")
        _, ordinal = parent_and_ordinal(pid)
        item = json.loads(line)
        assert item["docid"] == pid and ordinal not in joined[raw_parent], pid
        title, body = item["title"], item["text"]
        assert isinstance(title, str) and isinstance(body, str), pid
        joined[raw_parent] [ordinal] = (title, body)
    return count


def join_articles(joined, positive):
    for pid in positive:
        parent, ordinal = parent_and_ordinal(pid)
        assert ordinal in joined[parent.encode("utf-8")], pid
    articles = []
    for parent, parts in sorted(joined.items()):
        assert parts and sorted(parts) == list(range(len(parts))), parent
        title = parts[0] [0]
        assert all(p[0] == title for p in parts.values()), parent
        articles.append((parent.decode("utf-8"), " ".join([title, *(parts[k] [1] for k in range(len(parts)))])))
    return articles


def extract(pins, membership, normalized_hash):
    start = time.perf_counter()
    paths = iter(pins)
    t, q = next(paths), next(paths)
    assert t.endswith(TOPICS) and q.endswith(QRELS)
    queries = select_topics(io.BytesIO(verified_bytes(t, pins[t])), membership, normalized_hash)
    labels, positive, judgments = select_labels(io.BytesIO(verified_bytes(q, pins[q])), membership)
    joined = {pid.encode("utf-8"): {} for row in labels for pid in row}
    shards = []
    for n, path in enumerate(paths):
        assert path.endswith(f"/docs-{n}.jsonl.gz"), path
        compressed = verified_bytes(path, pins[path])
        with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
            count = collect_passages(stream, joined)
        shards.append({"shard": n, "rows": count, "pin": pins[path]})
        if (n + 1) % 11 == 0:
            print("CORPUS", n + 1, "of 66 shards verified and scanned", flush=True)
    articles = join_articles(joined, positive)
    audit = {
        "questions": len(queries), "judgments": judgments, "positive_passages": len(positive),
        "articles": len(articles), "joined_passages": sum(map(len, joined.values())),
        "zero_positive": sum(not row for row in labels), "missing": 0,
        "ordered_question_hashes_sha256": digest_slice(membership.items()),
        "topics": pins[t], "qrels": pins[q], "shards": shards, "wall_seconds": time.perf_counter() - start,
    }
    return queries, labels, articles, audit


# Document index, ranking, timing, nDCG@10, the paired bootstrap and the preset limits.

def build_holdout(fixed, teacher_path, articles, path):
    from transformers import BertModel
    from safetensors.torch import load_file
    assert BertModel and load_file
    start = clocks()
    encoder = fixed.Encoder(teacher_path)
    startup = elapsed(start)
    start = clocks()
    ids, offsets, starts, windows, token_counts = fixed.prepare_documents(encoder, articles)
    windowing = elapsed(start)
    print("INDEX", len(ids), "articles", len(windows), "windows. Encoding once.", flush=True)
    start = clocks()
    vectors = fixed.encode_documents(encoder, windows)
    encoding = elapsed(start)
    start = clocks()
    fixed.write_index(path, fixed.serialize("int4", ids, offsets, starts, vectors))
    build = elapsed(start)
    start = clocks()
    index = fixed.Index.open(path)
    reopening = elapsed(start)
    assert index.method == "int4" and index.ids == ids
    assert np.array_equal(index.offsets, offsets) and np.array_equal(index.starts, starts)
    print("INDEX", "built and reopened", flush=True)
    return index, {"document_encoder_startup": startup, "windowing": windowing, "encoding": encoding,
                   "serialize_and_write": build, "shared_index_open": reopening,
                   "articles": len(ids), "windows": len(windows), "document_tokens": sum(token_counts),
                   "index": identity(path), "resident_vector_bytes": index.vectors.nbytes}


def score_rows(ids, labels, order):
    values = np.zeros((len(labels), 3))
    for q, (positive, ranking) in enumerate(zip(labels, order, strict=True)):
        if not positive or ranking[0] < 0:
            continue
        hits = [DISCOUNT[i] for i, pos in enumerate(ranking[:10]) if ids[pos] in positive]
        values[q] = sum(hits) / sum(DISCOUNT[:len(positive)]), bool(hits), len(hits) / len(positive)
    return values


def rank(scope, backend, index, queries, name, selected=None):
    encoder = backend.Encoder(name, selected)
    n, docs, windows = len(queries), len(index.ids), len(index.vectors)
    vectors = np.full((n, 384), np.nan, np.float32)
    window_scores = np.full((n, windows), np.nan, np.float32)
    document_scores = np.full((n, docs), np.nan, np.float32)
    order = np.full((n, docs), -1, np.int32)
    errors = []
    for q, (_, text) in enumerate(queries):
        try:
            w, d, o = index.score_query(encoder, text)
            vector = encoder.vector
            assert np.isfinite(vector).all() and abs(np.linalg.norm(vector) - 1) < 1e-5
            vectors[q], window_scores[q], document_scores[q], order[q] = vector, w, d, o
        except Exception as error:
            errors.append({"method": name, "query": q, "stage": "quality",
                           "error_type": type(error).__name__})
    path = OUT / f"{scope}-{name}.npz"
    np.savez_compressed(path, vectors=vectors, windows=window_scores, documents=document_scores, order=order)
    print(scope.upper(), "RANK", name, "scheduled", n, "failed", len(errors), flush=True)
    return order, errors


def clocks():
    return time.perf_counter_ns(), time.process_time_ns()


def elapsed(start):
    wall, cpu = clocks()
    return {"wall_ns": wall - start[0], "cpu_ns": cpu - start[1]}


def measure(scope, backend, fixed, index, queries, methods, selected, reopen=None):
    from transformers import BertModel
    from safetensors.torch import load_file

    assert BertModel and load_file
    encoders, indexes, startup = {}, {}, {}
    for method in methods:
        start = clocks()
        encoders[method] = backend.Encoder(method, selected)
        startup[method] = {"encoder": elapsed(start)}
        if reopen is not None:
            start = clocks()
            indexes[method] = fixed.Index.open(reopen)
            startup[method] ["index"] = elapsed(start)
        else:
            indexes[method] = index
    rows = []

    def request(method, q, cycle):
        qid, question = queries[q]
        row = {"method": method, "query": q, "query_id": qid, "pass": cycle, "sequence": len(rows)}
        start = clocks()
        try:
            indexes[method].score_query(encoders[method], question)
        except Exception as error:
            row["error_type"] = type(error).__name__
        row.update(elapsed(start))
        rows.append(row)

    for q in range(WARMUPS):
        for method in methods:
            request(method, q, None)
    for cycle in range(REPEATS):
        for q in range(TIMED):
            shift = (cycle + q) % len(methods)
            for method in methods[shift:] + methods[:shift]:
                request(method, q, cycle)
        print(scope.upper(), "TIMING", cycle + 1, "of", REPEATS, flush=True)
    return {"rows": rows, "startup": startup}


def interval(values):
    return {"se": float(values.std(ddof=1)), "ci95": np.percentile(values, [2.5, 97.5]).tolist()}


def mean_stat(values, draws):
    return {"mean": float(values.mean()), **interval(values[draws].mean(axis=1))}


def timing_stat(values):
    median = float(np.median(values))
    flat = np.sort(values.ravel())
    return {
        "median_ns": median, "p95_ns": int(flat[math.ceil(.95 * flat.size) - 1]),
        "min_ns": int(flat[0]), "max_ns": int(flat[-1]), "mad_ns": float(np.median(abs(values - median))),
        "sample_sd_ns": float(values.std(ddof=1)), "pass_medians_ns": np.median(values, axis=0).tolist(),
    }


def package(backend, name, selected):
    """Bytes of the files one query method needs: graph or weights, config, tokenizer and the two code files."""
    config = MODEL / "config.json"
    if name in ("transformers", "untrained_four"):
        weights = MODEL / "model.safetensors"
    elif name in ("publisher_fp32", "publisher_avx2"):
        weights = GRAPHS[name]
    else:
        config = STUDENT / "config.json"
        weights = GRAPHS[selected.removesuffix("-u8")] if name == "matched_fp32" else GRAPHS[name]
    paths = [weights, config, *(MODEL / f for f in TOKENIZER), Path(__file__).resolve(), INDEX_CODE]
    files = {str(path): path.stat().st_size for path in paths}
    return {"files": files, "bytes": sum(files.values())}


def summarize(scope, backend, index, index_path, labels, methods, scored, selected, ranking_errors, timing):
    n = len(labels)
    quality, values, vectors, orders = {}, {}, {}, {}
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    time_draws = np.random.default_rng(SEED).integers(TIMED, size=(DRAWS, TIMED))
    artifacts = {}
    for name in scored:
        path = OUT / f"{scope}-{name}.npz"
        artifacts[path.name] = identity(path)
        with np.load(path, allow_pickle=False) as rows:
            vectors[name], orders[name] = rows["vectors"], rows["order"]
        values[name] = score_rows(index.ids, labels, orders[name])
        quality[name] = {metric: mean_stat(values[name] [:, i], draws) for i, metric in enumerate(METRICS)}
        quality[name].update(scheduled=n, completed=int((orders[name] [:, 0] >= 0).sum()))
    times, speed = {}, {}
    errors = ranking_errors + [r for r in timing["rows"] if "error_type" in r]
    for name in methods:
        requested = [r for r in timing["rows"] if r["method"] == name]
        measured = [r for r in requested if r["pass"] is not None]
        times[name] = {k: np.array([r[f"{k}_ns"] for r in measured]).reshape(REPEATS, TIMED).T
                       for k in ("wall", "cpu")}
        speed[name] = {k: timing_stat(v) for k, v in times[name].items()}
        speed[name].update(scheduled=len(measured), completed=sum("error_type" not in r for r in measured),
                           warmups_completed=sum(r["pass"] is None and "error_type" not in r for r in requested),
                           startup=timing["startup"] [name])
    comparisons = {}
    for name in methods[1:]:
        comp = {"quality_delta": {metric: mean_stat(values[selected] [:, i] - values[name] [:, i], draws)
                                  for i, metric in enumerate(METRICS)}}
        for k in ("wall", "cpu"):
            control, candidate = times[name] [k], times[selected] [k]
            comp[f"{k}_ratio"] = {
                "ratio": float(np.median(control) / np.median(candidate)),
                **interval(np.median(control[time_draws], axis=(1, 2)) /
                           np.median(candidate[time_draws], axis=(1, 2))),
            }
        a, b = orders[selected], orders[name]
        valid = (a[:, 0] >= 0) & (b[:, 0] >= 0)
        overlap = np.zeros(n, int)
        overlap[valid] = [len(set(x[:10]) & set(y[:10])) for x, y in zip(a[valid], b[valid], strict=True)]
        comp["rank_changes"] = {
            "scheduled": n, "valid_pairs": int(valid.sum()),
            "top1_changed": int((valid & (a[:, 0] != b[:, 0])).sum()),
            "top10_order_changed": int((valid & np.any(a[:, :10] != b[:, :10], axis=1)).sum()),
            "top10_set_changed": int((valid & (overlap < min(10, len(index.ids)))).sum()),
            "full_order_changed": int((valid & np.any(a != b, axis=1)).sum()),
            "mean_top10_overlap_scheduled": float(overlap.mean()),
        }
        comparisons[name] = comp
    teacher, candidate, untrained = (vectors[name] for name in ("transformers", selected, "untrained_four"))
    valid = np.isfinite(teacher).all(axis=1) & np.isfinite(candidate).all(axis=1) & np.isfinite(untrained).all(axis=1)
    c, u = np.zeros(n), np.zeros(n)
    c[valid] = backend.cosines(candidate[valid], teacher[valid])
    u[valid] = backend.cosines(untrained[valid], teacher[valid])
    cosine = {"gain": mean_stat(c - u, draws), "candidate": mean_stat(c, draws), "untrained": mean_stat(u, draws),
              "scheduled": n, "valid_pairs": int(valid.sum())}
    packages = {name: package(backend, name, selected) for name in scored}
    storage = {
        "query_packages": packages,
        "candidate_over_publisher_fp32": packages[selected] ["bytes"] / packages["publisher_fp32"] ["bytes"],
        "candidate_over_publisher_avx2": packages[selected] ["bytes"] / packages["publisher_avx2"] ["bytes"],
        "index_bytes": index_path.stat().st_size, "resident_vector_bytes": index.vectors.nbytes,
        "document_model_assets_bytes": sum(v["bytes"] for v in read(backend.JOB / "sources.json")["teacher"] ["files"].values()),
    }
    gates = {
        "no_failures": not errors,
        "all_scheduled_calls_complete": (
            all(row["scheduled"] == row["completed"] == n for row in quality.values()) and
            all(row["scheduled"] == row["completed"] == TIMED * REPEATS and row["warmups_completed"] == WARMUPS
                for row in speed.values())),
        "query_size_at_most_94_percent_of_fp32": storage["candidate_over_publisher_fp32"] <= .94,
        "teacher_cosine_gain_ge_0_010": cosine["gain"] ["mean"] >= .010,
        "teacher_cosine_gain_ci_lower_gt_zero": cosine["gain"] ["ci95"] [0] > 0,
    }
    for name in ("publisher_fp32", "publisher_avx2"):
        ratio = comparisons[name] ["wall_ratio"]
        gates[f"{name}_wall_median_ratio_ge_1_10"] = ratio["ratio"] >= 1.10
        gates[f"{name}_ratio_ci_lower_gt_one"] = ratio["ci95"] [0] > 1
        gates[f"{name}_p95_at_least_candidate"] = speed[selected] ["wall"] ["p95_ns"] <= speed[name] ["wall"] ["p95_ns"]
    for name in ("transformers", "publisher_fp32", "publisher_avx2"):
        delta = comparisons[name] ["quality_delta"] ["ndcg10"]
        gates[f"{name}_ndcg_delta_ge_minus_0_010"] = delta["mean"] >= -.010
        gates[f"{name}_ndcg_delta_ci_lower_ge_minus_0_025"] = delta["ci95"] [0] >= -.025
    assert len(gates) == 17
    better = {
        "faster_wall_median": [m for m in methods[1:] if speed[m] ["wall"] ["median_ns"] < speed[selected] ["wall"] ["median_ns"]],
        "lower_wall_p95": [m for m in methods[1:] if speed[m] ["wall"] ["p95_ns"] < speed[selected] ["wall"] ["p95_ns"]],
        "smaller": [m for m in methods[1:] if packages[m] ["bytes"] < packages[selected] ["bytes"]],
        **{f"higher_{k}": [m for m in methods[1:] if quality[m] [k] ["mean"] > quality[selected] [k] ["mean"]]
           for k in METRICS},
    }
    return {"scope": scope, "selected": selected, "methods": methods, "scored": scored, "gates": gates,
            "passed": all(gates.values()), "questions": n, "articles": len(index.ids), "windows": len(index.vectors),
            "quality": quality, "timing": speed, "comparisons": comparisons,
            "cosine_to_teacher": cosine, "storage": storage, "better_controls": better,
            "errors": errors, "rank_files": artifacts}


def holdout(backend, fixed, work, environment):
    available = allocation(work / "miracl" / TOPICS, work / "output/internal")
    membership = dict(available[1952:2862])
    assert len(membership) == 910 and digest_slice(membership.items()) == TEST_DIGEST
    inputs = {str(work / name): pin | {"git_blob": None} for name, pin in read(JOB / "inputs.json")["data"].items()}
    fp32 = GRAPHS["epoch-18"]
    matched = fp32.is_file() and identity(fp32) == {
        "bytes": 76147654,
        "sha256": "06e9cdcef50dd738adf5f901ef96a75602e8758adf5d314ae4f06e82d3c9c296",
    }
    methods = (SELECTED, *CONTROLS) if matched else (SELECTED, *CONTROLS[:-1])

    queries, labels, articles, preparation = extract(inputs, membership, backend.normalized_hash)
    save(CACHE / "test-preparation.json", preparation)
    save(CACHE / "test-scope.json", {"question_hashes": list(membership.items()), "labels": labels})
    index_path = OUT / "test-int4.idx"
    index, build = build_holdout(fixed, backend.MODEL, articles, index_path)
    assert set(index.ids) == set().union(*map(set, labels))
    del articles
    save(OUT / "test-build.json", build)
    errors = []
    for name in methods:
        _, failures = rank("test", backend, index, queries, name, SELECTED)
        errors.extend(failures)
    timing = measure("test", backend, fixed, index, queries, methods, SELECTED)
    save(OUT / "test-timing.json", timing)
    result = summarize("test", backend, index, index_path, labels, methods, methods, SELECTED, errors, timing)
    result.update(build=build, environment=environment, completed_utc=utc_now())
    save(OUT / "test.json", result)
    print("TEST", "passed", result["passed"], "gates", sum(result["gates"].values()), "of", len(result["gates"]), flush=True)


def main():
    global MODEL, STUDENT, OUT, CACHE, GRAPHS
    if not __debug__:
        raise RuntimeError("Evaluation requires assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", default=os.environ.get("WORK_DIR"), required="WORK_DIR" not in os.environ,
                        help="folder with the public files and the released model "
                             "(default: the WORK_DIR environment variable)")
    work = Path(parser.parse_args().work).resolve()
    MODEL, STUDENT = work / "teacher", work / "student"
    OUT, CACHE = work / "evaluation", work / "evaluation/cache"
    CACHE.mkdir(parents=True, exist_ok=True)
    GRAPHS = {"publisher_fp32": MODEL / "onnx/model.onnx",
              "publisher_avx2": MODEL / "onnx/model_quint8_avx2.onnx",
              SELECTED: STUDENT / "model.onnx", "epoch-18": work / "output/onnx/epoch-18.onnx"}
    teacher_files = read(JOB / "sources.json")["teacher"] ["files"]
    expected = {**{f"teacher/{name}": teacher_files[name] for name in ("config.json", "model.safetensors", *TOKENIZER)},
                **read(JOB / "inputs.json")["models"]}
    for name, record in expected.items():
        assert identity(work / name) == record, f"Not the pinned public file: {name}"
    holdout(sys.modules[__name__], fixed_index, work, environment())


if __name__ == "__main__":
    main()

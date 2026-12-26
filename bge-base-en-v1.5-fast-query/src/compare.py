"""Audit, pin, measure and aggregate the registered BGE base development run."""

import argparse
from collections import Counter
from hashlib import sha1
from importlib.metadata import version
from itertools import combinations
import json
import math
import os
import platform
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load_file as load_arrays
from safetensors.torch import save_file, load_file
import torch
from transformers import AddedToken, BertConfig, BertModel, BertTokenizerFast

from prepare import (AIM, ASSETS, CACHE, DATA_SHA, DIM, OLD, OUT, PREFIX, REVISION, ROOT, CODE_DIR,
                     TEACHER, TOKEN_ARGS, TOKENS, bert, check, clocks, data, digest, elapsed,
                     identity, read, text_digest, tokenizer, torch_threads, vectors, write)

QDRANT_REV = "199291fdd1aa89faf9c20b722dc72ad5e17aa0d0"
QDRANT = ASSETS / "qdrant"
WEIGHTS = TEACHER / "model.safetensors"
PREP = OUT / "prepare.json"
INDEX = CACHE / "documents.npy"
AUDIT = OUT / "audit.json"
PLAN = AIM / "plan.json"
RAW = OUT / "observations.jsonl"
STARTUP = OUT / "startup.json"
RESULT = AIM / "dev.json"
TERMS = ("LICENSE", "LICENSE.md", "LICENSE.txt", "NOTICE", "NOTICE.md", "NOTICE.txt")
CONFIG = ("config.json", *TOKENS)
GRAPH_NAMES = ("input_ids", "attention_mask", "token_type_ids")
PUBLIC = ("teacher_fp32", "publisher_onnx", "qdrant")
ORDER = (*PUBLIC, "untrained_6", "student_6", "untrained_8", "student_8", "dynamic_qint8")
JOBS = {
    6: ("six", (0, 2, 4, 7, 9, 11)),
    8: ("eight", (0, 1, 3, 4, 6, 7, 9, 11)),
}
TSVS = {
    "query-hashes.tsv": "e2bf7b47be04cacc32c094dee5f195e2309317f8febac60d8cb8b0547afebb3b",
    "span-hashes.tsv": "b6de01933ab55fe1b98da5ca3534c21f8652e246e056c33738bd61eefd071bc6",
    "span-sources.tsv": "82dd43333effeb850ef3b5c6b58542511a4c3f389ffce298fcae1a70563dd675",
}
PUBLISHED = {
    "teacher": ("BAAI/bge-base-en-v1.5", REVISION,
                ("model.safetensors", "onnx/model.onnx", "1_Pooling/config.json", "modules.json")),
    "qdrant": ("Qdrant/bge-base-en-v1.5-onnx-Q", QDRANT_REV,
               ("model_optimized.onnx", "ort_config.json")),
}
PACKAGE_LFS = {
    "model.safetensors": "c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7",
    "onnx/model.onnx": "9bc579acdba21c253c62a9bf866891355a63ffa3442b52c8a37d75b2ccb91848",
    "model_optimized.onnx": "4e556722bc4f65716c544c8a931f1e90fb3f866e5741fd93a96f051d673339c7",
}
LIMITS = {"teacher_fp32": 1.25, "publisher_onnx": 1.25, "qdrant": 1.10}
WARM, TIMED, PASSES, DRAWS, SEED = 3, 128, 5, 10000, 314159


def rel(path):
    return os.path.relpath(path, ROOT)


def pin(pins, path, expected=None):
    check(not path.is_symlink(), f"symlink at {rel(path)}")
    actual = identity(path)
    if expected is not None:
        check(actual == expected, f"identity mismatch at {rel(path)}")
    pins[rel(path)] = actual
    return actual


def exception(error):
    return f"{type(error).__name__}: {error}"


def catalog(payload, repo, revision):
    check((payload["id"], payload["sha"], payload["private"], payload["gated"], payload["disabled"])
          == (repo, revision, False, False, False)
          and payload["cardData"] ["license"] == "mit" and "license:mit" in payload["tags"],
          f"{repo} catalog identity or declaration")
    return {source["rfilename"]: source for source in payload["siblings"]}


def public_assets(pins):
    report = {"records": {}, "catalogs": {}}
    for name, (repo, revision, extras) in PUBLISHED.items():
        directory = ASSETS / name
        api_path = directory / "api.json"
        api = {}
        api_error = None
        try:
            api = catalog(read(api_path), repo, revision)
        except (OSError, KeyError, ValueError) as error:
            api_error = exception(error)
        report["catalogs"] [name] = {"repo": repo, "revision": revision, "license_declaration": "mit",
                                     "local": rel(api_path), "api_error": api_error}
        for filename in ("api.json", "README.md", *CONFIG, *TERMS, *extras):
            key = f"{name}/{filename}"
            path = directory / filename
            record = {}
            report["records"] [key] = record
            try:
                if filename in TERMS and filename not in api and not api_error:
                    check(not path.exists() and not path.is_symlink(),
                          f"{key}: unexpected notice file")
                    record["verified"] = "unlisted and absent"
                    continue
                actual = pin(pins, path)
                record.update(actual)
                if filename == "api.json":
                    check(not api_error, api_error)
                else:
                    check(not api_error and filename in api, f"{key}: catalog missing")
                    a = api[filename]
                    check(actual["bytes"] == a["size"], f"{key}: catalog mismatch")
                    if filename in PACKAGE_LFS:
                        check(a["lfs"] ["size"] == actual["bytes"]
                              and a["lfs"] ["sha256"] == actual["sha256"] == PACKAGE_LFS[filename],
                              f"{key}: LFS SHA-256")
                    else:
                        payload = path.read_bytes()
                        blob = sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
                        check(blob == a["blobId"], f"{key}: Git blob")
                if filename == "README.md":
                    check("license: mit" in path.read_text(encoding="utf-8").split("---", 2)[1],
                          f"{key}: model card license")
                record["verified"] = "local bytes verified"
            except (OSError, KeyError, ValueError) as error:
                record["verified"] = exception(error)
    return report


def diagnostic(path, run):
    arrays = load_arrays(str(path / "internal/diagnostics.safetensors"))
    native, exported = arrays["trained"], arrays["fp32"]
    saved = run["diagnostics"] ["fp32"] ["diagnostic"]
    check(set(arrays) == {"trained", "fp32"} and native.shape == exported.shape == (saved["rows"], DIM),
          f"{rel(path)} diagnostic axes")
    for name, array in arrays.items():
        check(array.dtype == np.float32
              and np.allclose(np.linalg.norm(array, axis=1), 1, rtol=0, atol=2e-6), f"invalid {name} diagnostics")
    max_diff = float(np.abs(native - exported).max())
    mean_cos = float(np.sum(native * exported, axis=1).mean())
    check(max_diff == saved["max_absolute_difference"]
          and abs(mean_cos - saved["mean_cosine"]) <= 2e-7, f"{rel(path)} diagnostic metrics")
    return {"rows": len(native), "max_absolute_difference": max_diff, "mean_cosine": mean_cos}


def audit_job(depth, pins, assets):
    name, blocks = JOBS[depth]
    base = ROOT / "train" / f"{depth}-blocks"
    inputs = {file: pin(pins, base / file) for file in ("train.py", "sources.json")}
    source = read(base / "sources.json")
    check(f"BLOCKS = {blocks}" in (base / "train.py").read_text(encoding="utf-8").splitlines(), f"{name} blocks")
    result = {}
    for mode in ("smoke", "production"):
        path = base / mode
        run_json = path / "run.json"
        pin(pins, run_json)
        run = read(run_json)
        expected_names = {f"internal/{filename}" for filename in TSVS} | {
            *(f"model/{filename}" for filename in CONFIG), "onnx/model.onnx", "internal/diagnostics.safetensors"}
        check(set(run["files"]) == expected_names
              and set(run["return_files"]) == expected_names | {"run.json", "_stdout.log", "_stderr.log"}
              and run["payload_bytes"] == sum(item["bytes"] for item in run["files"].values()),
              f"{name} {mode} payload names and total")
        for file, expected in run["files"].items():
            pin(pins, path / file, expected)
        updates = 1 if mode == "smoke" else 42372
        expected_sources = source if mode == "production" else {"teacher": source["teacher"]}
        check(run["mode"] == mode and run["exit_code"] == 0
              and run["stage"] == "finished" and run["status"] == "fp32_only" and run["evaluation"] == "not run"
              and run["updates"] == updates and run["inputs"] == inputs and run["sources"] == expected_sources,
              f"{name} {mode} input/report mismatch")
        if mode == "production":
            check(run["completed_epochs"] == 18
                  and [row["updates"] for row in run["epochs"]] == [2354 * i for i in range(1, 19)]
                  and [row["epoch"] for row in run["milestones_completed"]] == [10, 14, 18]
                  and run["selected_milestone"] == run["milestones_completed"] [-1]
                  and run["selected_milestone"] ["updates"] == updates and not run["missed_milestones"],
                  f"{name} production progress")
            for file, sha in TSVS.items():
                check(run["files"] [f"internal/{file}"] ["sha256"] == sha, f"{name} production {file}")
            check(run["verified_mldr_train"] ["sha256"] == source["mldr_train"] ["sha256"]
                  and run["verified_mldr_train"] ["bytes"] == source["mldr_train"] ["bytes"]
                  and run["counts"] ["train"] == 8982 and run["counts"] ["diagnostic"] == 1018
                  and run["counts"] ["spans"] == 105706 and run["training_tsvs_verified"], f"{name} training evidence")
        for file, verified in run["verified_teacher_files"].items():
            expected = source["teacher"] ["files"] [file]
            check(verified["bytes"] == expected["bytes"] and verified["git_blob"] == expected["git_blob"]
                  and ("lfs_sha256" not in expected or verified["sha256"] == expected["lfs_sha256"]),
                  f"{name} training teacher {file}")
            if file != "sentence_bert_config.json":
                asset = assets["records"] [f"teacher/{file}"]
                check(verified["sha256"] == asset["sha256"], f"{name} teacher local bytes {file}")
        check(source["teacher"] ["revision"] == REVISION and run["settings"] ["blocks"] == list(blocks)
              and run["settings"] ["prefix"] == PREFIX and run["settings"] ["max_length"] == 512
              and run["settings"] ["dtype"] == "float32", f"{name} training settings")
        for file in TOKENS:
            check(run["files"] [f"model/{file}"] ["sha256"] == assets["records"] [f"teacher/{file}"] ["sha256"],
                  f"{name} tokenizer {file}")
        config = read(path / "model/config.json")
        check(config["model_type"] == "bert" and config["num_hidden_layers"] == depth
              and config["hidden_size"] == DIM and config["max_position_embeddings"] == 512, f"{name} config")
        fp32, u8 = (run["diagnostics"] [key] for key in ("fp32", "quint8"))
        check(run["eligibility"] == {"fp32": mode == "production", "quint8": False}
              and fp32["eligible"] and fp32["checker"] == fp32["cpu_reload"] == "passed"
              and fp32["invalid_rows"] == 0 and fp32["max_absolute_difference"] <= 1e-4
              and u8["checker"] == "passed" and not u8["eligible"]
              and u8["conversion"] == {"targeted": depth * 6, "converted": depth * 6,
                                        "fp32_constant_gathers": 3, "fp32_gathers_unchanged": False},
              f"{name} {mode} saved eligibility")
        result[mode] = {
            "path": rel(path), "exit": run["exit_code"], "diagnostics": run["diagnostics"],
            "diagnostic_recalculation": diagnostic(path, run), "selected": run["selected_milestone"],
            "updates": updates, "payload_bytes": run["payload_bytes"], "wall_seconds": run["wall_seconds"],
            "epochs": run["completed_epochs"], "eligibility": run["eligibility"],
        }
    return result


def membership(pins, queries, job):
    train_dir = ROOT / job["production"] ["path"] / "internal"
    rows = lambda path: [line.split("\t") for line in path.read_text(encoding="ascii").splitlines()[1:]]
    query_rows = rows(train_dir / "query-hashes.tsv")
    span_rows = rows(train_dir / "span-hashes.tsv")
    miracl = rows(OLD / "cache/miracl-train-hashes.tsv")
    mldr_ids, mldr_texts = ({row[i] for row in query_rows} for i in (1, 2))
    spans = {row[0] for row in span_rows}
    seen_ids, seen_texts = set(), set()
    first = []
    hits = Counter()
    for key, text in miracl:
        hits.update({"id": int(key in mldr_ids), "text": int(text in mldr_texts), "span": int(text in spans)})
        if key not in seen_ids and text not in seen_texts:
            first.append((key, text))
            seen_ids.add(key)
            seen_texts.add(text)
    selected = sorted(first)[:512]
    check(len(miracl) == 2863 and len(first) == 2862 and
          len(query_rows) == len(mldr_ids) == len(mldr_texts) == 10000
          and len(span_rows) == len(spans) == 105706 and not any(hits.values())
          and selected == [(key, text_digest(raw)) for key, raw, _ in queries], "MLDR overlap or MIRACL split")
    return {"topics": len(miracl), "deduplicated": len(first), "selected": len(selected), "hits": dict(hits),
            "mldr_questions": len(query_rows), "mldr_spans": len(span_rows), "sha256": DATA_SHA,
            "judgments": 5248, "passages": 5058}


def environment():
    packages = {name: version(name) for name in ("numpy", "torch", "transformers", "tokenizers",
                                                "safetensors", "onnxruntime")}
    check(packages["onnxruntime"] == "1.19.2", "required ONNX Runtime version")
    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN",
            "HF_HUB_DISABLE_TELEMETRY", "TOKENIZERS_PARALLELISM", "CUDA_VISIBLE_DEVICES",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    env = {name: os.environ.get(name) for name in keys}
    check(list(env.values()) == ["1", "1", "1", "1", "false", "", "1", "1", "1"], "offline CPU environment")
    return {"packages": packages, "python": platform.python_version(), "uname": list(os.uname()),
            "affinity": sorted(os.sched_getaffinity(0)), "env": env}


def make_plan():
    check(not PLAN.exists() and not RAW.exists(), "development plan/observations already exist")
    start = clocks()
    pins = {}
    context = environment()
    queries, _, _, prepared = data()
    for name, expected in prepared.items():
        pin(pins, OLD / "cache" / name, expected)
    for path in (CODE_DIR / "prepare.py", CODE_DIR / "compare.py"):
        pin(pins, path)
    assets = public_assets(pins)
    runs = {str(depth): audit_job(depth, pins, assets) for depth in JOBS}
    proof = membership(pins, queries, runs["6"])
    pool = read(TEACHER / "1_Pooling/config.json")
    check(pool["word_embedding_dimension"] == DIM and pool["pooling_mode_cls_token"]
          and all(not pool[name] for name in pool if name.startswith("pooling_mode_") and name != "pooling_mode_cls_token"),
          "teacher CLS pooling declaration")
    audit = {"assets": assets, "runs": runs, "membership": proof, "pins": pins, "audit_time": elapsed(start)}
    write(AUDIT, audit)
    plan = {
        "scope": "MIRACL English train development bge_dev [0,512) only",
        "audited_inputs": identity(AUDIT), "runtime": context, "order": ORDER,
        "pytorch": "CPU one intra and inter thread, FP32 BERT SDPA eval/inference, FBGEMM dynamic per-output-channel qint8 Linear",
        "onnxruntime": "1.19.2 CPUExecutionProvider, ORT_SEQUENTIAL, one intra and inter thread, ORT_ENABLE_ALL",
        "model_paths": {
            "teacher_fp32": rel(WEIGHTS), "publisher_onnx": rel(TEACHER / "onnx/model.onnx"),
            "qdrant": rel(QDRANT / "model_optimized.onnx"),
            **{f"student_{depth}": f"{runs[str(depth)] ['production'] ['path']}/onnx/model.onnx" for depth in JOBS},
            **{f"untrained_{depth}": {"weights": rel(WEIGHTS), "blocks": JOBS[depth] [1]} for depth in JOBS},
            "dynamic_qint8": {"weights": rel(WEIGHTS), "config": "per_channel_dynamic_qconfig"},
        },
        "preprocessing": {"prefix": PREFIX, "question_limit": 512, "document_recipe": "title + ASCII space + body",
                          "normalization": "FP32 final hidden state CLS / L2 norm",
                          "ranking": "all judged candidate rows only, descending FP32 dot product, stable ties"},
        "document_index": {"path": rel(INDEX), "builder": rel(CODE_DIR / "prepare.py"),
                           "membership": proof, "expected_shape": [5058, 768]},
        "fixtures": {"short": ["What is clay?"], "mixed": ["Hi.", "Where do birds migrate in winter? " * 8, "é 東京."],
                     "boundary": ["word " * 501, "word " * 502, "word " * 540, "Tiny."],
                     "official_max_normalized_coordinate_error": 1e-4,
                     "qdrant": "Require same WordPiece inputs, token types and masks on fixtures and all development queries, "
                               "FP32 finite last_hidden_state CLS with correct axes and unit norms; report drift without a new quality gate."},
        "timing": {"warmups": WARM, "questions": TIMED, "passes": PASSES,
                   "rotation": "(question + pass + position) modulo 8",
                   "order": "startup, compatibility, warm first three, timed, then separate untimed quality pass",
                   "wall": "perf_counter_ns raw query through final ranks",
                   "encoding": "same wall start through normalized embedding",
                   "cpu": "process_time_ns raw query through final ranks",
                   "queries": "alone, ascending query ID hash within each pass"},
        "statistics": {"draws": DRAWS, "seed": SEED, "rng": "numpy.default_rng",
                       "grouping": "paired questions; carry all repeats in each sample",
                       "interval": "linear percentiles 2.5/97.5", "se": "sample standard deviation",
                       "dispersion": "wall, encoding and CPU median, nearest-rank p95, MAD, sample SD"},
        "packages": "actual offline bytes, config + four tokenizer files + graph/weights + same two runtime source files; "
                    "exclude libraries, data and audit/plans; count no extra pooling assets for embedded CLS code",
        "failure": "Retain all scheduled rows. Zero nDCG for absent or invalid quality observations. "
                   "Unavailable timing stays null, incomplete schedule or any failure blocks selection. "
                   "An incompatible required control may have partial observations without an eligible result.",
        "gates": {"wall_min_ratio": LIMITS, "wall_lower_strict": 1, "wall_p95_increase_max": 0,
                  "size_max_ratio_vs_each_official": 0.85, "ndcg_mean_min": -0.010, "ndcg_lower_min": -0.025,
                  "cosine_gain_min": 0.010, "cosine_lower_strict": 0,
                  "selection": "fastest pooled wall median, then higher mean nDCG, smaller depth, FP32"},
    }
    write(PLAN, plan)
    print(f"pinned development plan {identity(PLAN)['sha256']}", flush=True)


def ort_encoder(path, student):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # A byte-backed session also prevents resolving any relative external weight file.
    session = ort.InferenceSession(path.read_bytes(), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    names = {item.name for item in inputs}
    outputs = session.get_outputs()
    by_name = {item.name: item for item in outputs}
    check(session.get_providers() == ["CPUExecutionProvider"]
          and {"input_ids", "attention_mask"} <= names <= set(GRAPH_NAMES)
          and all(item.type == "tensor(int64)" and len(item.shape) == 2 for item in inputs)
          and "last_hidden_state" in by_name and by_name["last_hidden_state"].type == "tensor(float)"
          and len(by_name["last_hidden_state"].shape) == 3,
          f"unsupported graph signature {rel(path)}: {[(i.name, i.type, i.shape) for i in (*inputs, *outputs)]}")
    if student:
        check(names == set(GRAPH_NAMES) and all(not isinstance(dim, int) for item in inputs for dim in item.shape),
              f"student graph axes {rel(path)}")

    def run(batch):
        return session.run(["last_hidden_state"], {name: batch[name] for name in names})[0]

    return run, {
        "inputs": {item.name: [item.type, item.shape] for item in inputs},
        "outputs": {item.name: [item.type, item.shape] for item in outputs},
        "provider": session.get_providers(), "producer": session.get_modelmeta().producer_name,
    }


def torch_encode(model, batch):
    return model(**{name: torch.from_numpy(batch[name]) for name in GRAPH_NAMES}).last_hidden_state.numpy()


def model_signature():
    return {"inputs": {name: ["tensor(int64)", ["batch", "sequence"]] for name in GRAPH_NAMES},
            "outputs": {"last_hidden_state": ["tensor(float)", ["batch", "sequence", DIM]]}}


def save_weights(path, model):
    pending = path.with_suffix(".tmp")
    save_file(model, str(pending))
    os.replace(pending, path)


def quantize_teacher(teacher, path):
    torch.backends.quantized.engine = "fbgemm"
    qconfig = torch.ao.quantization.per_channel_dynamic_qconfig
    model = torch.ao.quantization.quantize_dynamic(teacher, {torch.nn.Linear: qconfig}, inplace=False)
    names = [name for name, layer in teacher.named_modules() if isinstance(layer, torch.nn.Linear)]
    state = {name: t.contiguous() for name, t in model.state_dict().items()
             if not name.startswith(tuple(f"{stem}." for stem in names))}
    for name in names:
        layer = model.get_submodule(name)
        weight = layer.weight()
        check(isinstance(layer, torch.ao.nn.quantized.dynamic.Linear) and weight.dtype == torch.qint8
              and weight.q_per_channel_axis() == 0 and len(weight.q_per_channel_scales()) == layer.out_features
              and not weight.q_per_channel_zero_points().any(), f"invalid qint8 Linear {name}")
        prefix = f"quantized.{name}."
        for suffix, value in (("weight", weight.int_repr()), ("scales", weight.q_per_channel_scales()),
                              ("zero_points", weight.q_per_channel_zero_points()), ("bias", layer.bias().detach())):
            state[prefix + suffix] = value.contiguous()
    save_weights(path, state)
    return model, len(names)


def reopen_qint8(path):
    config = BertConfig(**read(TEACHER / "config.json"), attn_implementation="sdpa")
    model = BertModel(config)
    state = load_file(str(path), device="cpu")
    linears = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, torch.nn.Linear)]
    packed = {name: value for name, value in state.items() if name.startswith("quantized.")}
    restored = model.load_state_dict({name: t for name, t in state.items() if name not in packed}, strict=False)
    check(not restored.unexpected_keys and set(restored.missing_keys) ==
          {f"{name}.{param}" for name, _ in linears for param in ("weight", "bias")}, "qint8 restored keys")
    for name, layer in linears:
        prefix = f"quantized.{name}."
        packed_weight = torch._make_per_channel_quantized_tensor(
            packed.pop(prefix + "weight"), packed.pop(prefix + "scales"), packed.pop(prefix + "zero_points"), 0)
        quantized = torch.ao.nn.quantized.dynamic.Linear(layer.in_features, layer.out_features, dtype=torch.qint8)
        quantized.set_weight_bias(packed_weight, packed.pop(prefix + "bias"))
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child, quantized)
    check(not packed, "unused qint8 package tensors")
    return model.eval()


def token_batch(tok, texts, padding=False):
    return tok(texts, **TOKEN_ARGS, padding=padding, return_tensors="np")


def qdrant_tokenizer(directory):
    options = read(directory / TOKENS[0])
    special = read(directory / TOKENS[3])
    check(options.pop("tokenizer_class") == "BertTokenizer"
          and all(options[key] == value["content"] for key, value in special.items()), "Qdrant special tokens")
    options["added_tokens_decoder"] = {int(key): AddedToken(**value)
                                       for key, value in options["added_tokens_decoder"].items()}
    tok = BertTokenizerFast(vocab_file=str(directory / TOKENS[2]),
                            tokenizer_file=str(directory / TOKENS[1]), **options)
    check(tok.vocab_size == 30522 and tok.padding_side == tok.truncation_side == "right",
          "Qdrant WordPiece configuration")
    return tok


def package(directory, weights):
    files = (weights, *(directory / file for file in CONFIG), CODE_DIR / "compare.py", CODE_DIR / "prepare.py")
    sizes = {rel(path): path.stat().st_size for path in files}
    return {"bytes": sum(sizes.values()), "files": sizes, "weight_identity": identity(weights)}


def load_side(side, path, audit, plan, report, teacher):
    start = clocks()
    reported_assets = audit["assets"] ["records"]
    if side in PUBLIC:
        provider = "qdrant" if side == "qdrant" else "teacher"
        directory = ASSETS / provider
        needed = (*CONFIG, str((ROOT / path).relative_to(directory)), "api.json", "README.md")
        check(all(reported_assets[f"{provider}/{name}"] ["verified"] == "local bytes verified" for name in needed),
              f"{side} required local assets not verified")
    elif side.startswith("student"):
        directory = (ROOT / path).parents[1] / "model"
    elif side.startswith("untrained"):
        depth = int(side[-1])
        directory = (ROOT / plan["model_paths"] [f"student_{depth}"]).parents[1] / "model"
    else:
        directory = TEACHER
    tok = qdrant_tokenizer(directory) if side == "qdrant" else tokenizer(directory)
    report["tokenizer"] = elapsed(start)
    start = clocks()
    model = None
    if side == "teacher_fp32":
        weights = WEIGHTS
        model = bert(directory, weights)
    elif side.startswith("untrained"):
        weights = CACHE / f"{side}.safetensors"
        untrained = bert(TEACHER, WEIGHTS, path["blocks"])
        save_weights(weights, {key: t.detach().contiguous() for key, t in untrained.state_dict().items()})
        del untrained
        report["construct_and_save"] = elapsed(start)
        start = clocks()
        model = bert(directory, weights)
    elif side == "dynamic_qint8":
        check(teacher is not None, "dynamic qint8 teacher unavailable")
        weights = CACHE / "teacher-qint8.safetensors"
        original, count = quantize_teacher(teacher, weights)
        report["construct_and_save"] = elapsed(start)
        start = clocks()
        model = reopen_qint8(weights)
        report["qint8"] = {"engine": "fbgemm", "linears": count, "weights": "qint8, output axis 0",
                          "activations": "dynamic quint8"}
        report["model_load"] = elapsed(start)
        batch = token_batch(tok, PREFIX + plan["fixtures"] ["boundary"] [2])
        check(np.array_equal(torch_encode(original, batch), torch_encode(model, batch)),
              "qint8 package round-trip logits")
        report["qint8"] ["reloaded_boundary_hidden_state_equal"] = True
    else:
        weights = ROOT / path
        run, signature = ort_encoder(weights, side.startswith("student"))
    if model is not None:
        def run(batch):
            return torch_encode(model, batch)
        signature = model_signature()
    if "model_load" not in report:
        report["model_load"] = elapsed(start)
    report["signature"] = signature
    report["package"] = package(directory, weights)
    return tok, run, model


def validate_side(side, tok, run, teacher_tok, teacher_run, fixtures, questions):
    result = {}
    for key in ("short", "mixed", "boundary"):
        texts = [PREFIX + item for item in fixtures[key]]
        reference = token_batch(teacher_tok, texts, padding=True)
        inputs = token_batch(tok, texts, padding=True)
        check(all(np.array_equal(reference[name], inputs[name]) for name in GRAPH_NAMES), f"{side} {key} tokenizer")
        lengths = inputs["attention_mask"].sum(axis=1).tolist()
        if key == "boundary":
            check(lengths[:3] == [511, 512, 512], f"unexpected 512-token fixture lengths {lengths}")
        hidden = run(inputs)
        check(hidden.shape[:2] == inputs["input_ids"].shape, f"{side} {key} hidden state axes")
        actual = vectors(hidden)
        expected = vectors(teacher_run(reference))
        norms = np.linalg.norm(actual, axis=1)
        check(np.allclose(norms, 1, rtol=0, atol=2e-6), f"{side} {key} normalized vectors")
        result[key] = {
            "lengths": lengths, "input_shape": list(inputs["input_ids"].shape), "input_fields_equal": list(GRAPH_NAMES),
            "input_sha256": {name: digest(inputs[name].tobytes().hex()) for name in GRAPH_NAMES},
            "hidden_shape": list(hidden.shape), "hidden_dtype": str(hidden.dtype),
            "cls_l2_minmax": [float(x) for x in (norms.min(), norms.max())],
            "normalized_max_abs_vs_teacher": float(np.abs(expected - actual).max()),
            "normalized_cosines_vs_teacher": np.sum(expected * actual, axis=1).tolist(),
        }
    if side == "publisher_onnx":
        check(max(value["normalized_max_abs_vs_teacher"] for value in result.values())
              <= fixtures["official_max_normalized_coordinate_error"], "publisher FP32 fixture output mismatch")
    texts = [PREFIX + raw for _, raw, _ in questions]
    expected = teacher_tok(texts, **TOKEN_ARGS)
    actual = tok(texts, **TOKEN_ARGS)
    check(all(expected[name] == actual[name] for name in GRAPH_NAMES), f"{side} development tokenizer")
    result["development_tokenizer_equal"] = len(texts)
    return result


def request(query, index, tok, run, keep_vector):
    start = clocks()
    _, raw, indices = query
    result = {}
    try:
        batch = token_batch(tok, PREFIX + raw)
        vector = vectors(run(batch))[0]
        result["encode_ns"] = perf_counter_ns() - start[0]
        scores = index[indices] @ vector
        check(scores.shape == (len(indices),) and np.isfinite(scores).all(), "invalid candidate scores")
        rank = np.argsort(-scores, kind="stable")
        result.update(elapsed(start))
        result.update(scores=scores.tolist(), ranks=rank.tolist())
        if keep_vector:
            result["vector"] = vector.tolist()
    except Exception as error:
        result.update(elapsed(start), error=exception(error))
    return result


def layout():
    for phase, repetitions, count in (("warmup", 1, WARM), ("timed", PASSES, TIMED), ("quality", 1, 512)):
        for repeat in range(repetitions):
            for q in range(count):
                origin = (q + repeat) % len(ORDER)
                yield phase, repeat, q, ORDER[origin:] + ORDER[:origin]


def infer():
    check(not RAW.exists(), "existing comparison observations must be preserved")
    start = clocks()
    plan, audit, prepared = read(PLAN), read(AUDIT), read(PREP)
    check(plan["audited_inputs"] == identity(AUDIT) and environment() == plan["runtime"], "audit or runtime differs")
    for path, expected in audit["pins"].items():
        check(identity(ROOT / path) == expected, f"audit pin changed: {path}")
    check(identity(INDEX) == prepared["index"] and prepared["spec"] ["membership"] == DATA_SHA
          and prepared["spec"] ["builder"] == identity(CODE_DIR / "prepare.py"), "document index preparation changed")
    questions, _, _, _ = data()
    torch_threads()
    startup = {"plan": identity(PLAN), "index": identity(INDEX), "preflight_verification": elapsed(start),
               "sides": {}, "document_encoder": package(TEACHER, WEIGHTS)}
    methods, teacher = {}, None
    with torch.inference_mode():
        for side in ORDER:
            row = startup["sides"] [side] = {}
            try:
                tok, run, model = load_side(side, plan["model_paths"] [side], audit, plan, row, teacher)
                if side == "teacher_fp32":
                    teacher = model
                    teacher_tok, teacher_run = tok, run
                stage = clocks()
                verify_tok, verify_run = (teacher_tok, teacher_run) if teacher is not None else (tok, run)
                row["fixtures"] = validate_side(side, tok, run, verify_tok, verify_run, plan["fixtures"], questions)
                row["fixture_time"] = elapsed(stage)
                row["teacher_comparison_available"] = teacher is not None
                stage = clocks()
                index = np.load(INDEX, mmap_mode="r", allow_pickle=False)
                check(index.shape == (5058, DIM) and index.dtype == np.float32 and not index.flags.writeable,
                      "index shape, dtype or mmap mode")
                row["index_open"] = elapsed(stage)
                methods[side] = tok, run, index
            except Exception as error:
                row["error"] = exception(error)
            write(STARTUP, startup)
            print(f"startup {side}: {row.get('error', 'passed')}", flush=True)
        with RAW.open("x", encoding="utf-8") as handle:
            for phase, repeat, q, sides in layout():
                observations = []
                for side in sides:
                    if side in methods:
                        tok, run, index = methods[side]
                        results = request(questions[q], index, tok, run, phase == "quality")
                    else:
                        results = {"error": startup["sides"] [side] ["error"]}
                    observations.append({"phase": phase, "repeat": repeat, "q": q, "side": side, **results})
                for observation in observations:
                    handle.write(json.dumps(observation, separators=(",", ":"), allow_nan=False) + "\n")
                handle.flush()
                if q == 0:
                    os.fsync(handle.fileno())
                    print(f"request phase {phase} pass {repeat + 1}", flush=True)
            os.fsync(handle.fileno())
    startup["comparison_total"] = elapsed(start)
    write(STARTUP, startup)


def quality_score(grades, ranks):
    gains = np.exp2(grades) - 1
    discounts = np.log2(np.arange(2, min(len(grades), 10) + 2))
    ideal = np.sum(np.sort(gains)[::-1] [:10] / discounts)
    return float(np.sum(gains[ranks[:10]] / discounts) / ideal) if ideal else 0.0


def timing_stats(values):
    valid = np.sort(values[np.isfinite(values)] / 1e6)
    if not valid.size:
        return None
    median = float(np.median(valid))
    return {"count": len(valid), "median_ms": median,
            "p95_ms": float(valid[math.ceil(0.95 * len(valid)) - 1]),
            "mad_ms": float(np.median(np.abs(valid - median))),
            "sd_ms": float(valid.std(ddof=1)) if len(valid) > 1 else None}


def interval(samples):
    return {"ci95": np.percentile(samples, [2.5, 97.5], method="linear").tolist(),
            "se": float(samples.std(ddof=1))}


def paired_mean(values, draws):
    return {"mean": float(values.mean()), **interval(values[draws].mean(axis=1))}


def bootstrap_timing(values, draws):
    if not np.isfinite(values).all():
        return None
    return np.concatenate([np.median(values[chunk].reshape(len(chunk), -1), axis=1)
                           for chunk in np.array_split(draws, 100)])


def aggregate():
    plan, startup, prepared = read(PLAN), read(STARTUP), read(PREP)
    check(startup["plan"] == identity(PLAN) and startup["index"] == prepared["index"], "observation inputs differ")
    questions, _, judgments, _ = data()
    sides = {side: {"quality": np.zeros(512), "vectors": np.full((512, DIM), np.nan, np.float32),
                    "timing": {key: np.full((TIMED, PASSES), np.nan)
                               for key in ("wall_ns", "encode_ns", "cpu_ns")}, "valid": Counter()}
             for side in ORDER}
    expected = {(phase, repeat, q, side) for phase, repeat, q, group in layout() for side in group}
    seen, observed_order, failures = set(), [], []
    with RAW.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
                phase, repeat, q, side = key = tuple(row[field] for field in ("phase", "repeat", "q", "side"))
                check(key in expected and key not in seen, "duplicate or off-schedule observation")
                seen.add(key)
                observed_order.append(key)
                check("error" not in row, row.get("error"))
                ranks = row["ranks"]
                scores = np.asarray(row["scores"], dtype=np.float32)
                check(scores.shape == (len(questions[q] [2]),) and np.isfinite(scores).all()
                      and np.array_equal(np.argsort(-scores, kind="stable"), ranks), "invalid ranking or scores")
                check(all(type(row[k]) is int and row[k] > 0 for k in ("wall_ns", "encode_ns", "cpu_ns"))
                      and row["wall_ns"] >= row["encode_ns"], "invalid clocks")
                target = sides[side]
                if phase == "quality":
                    vector = np.asarray(row["vector"], dtype=np.float32)
                    check(vector.shape == (DIM,) and abs(np.linalg.norm(vector) - 1) <= 2e-6, "invalid quality vector")
                    target["vectors"] [q] = vector
                    target["quality"] [q] = quality_score(judgments[q] [1], ranks)
                if phase == "timed":
                    for record, times in target["timing"].items():
                        times[q, repeat] = row[record]
                target["valid"] [phase] += 1
            except (KeyError, TypeError, ValueError, IndexError) as error:
                failures.append({"line": line_number, "error": exception(error)})
    for phase, repeat, q, side in sorted(expected - seen):
        failures.append({"phase": phase, "repeat": repeat, "q": q, "side": side, "error": "missing observation"})
    expected_order = [(phase, repeat, q, side) for phase, repeat, q, group in layout() for side in group]
    if observed_order != expected_order or "comparison_total" not in startup:
        failures.append({"error": "comparison observation order or completion record missing"})
    q_draws = np.random.default_rng(SEED).integers(0, 512, size=(DRAWS, 512))
    t_draws = np.random.default_rng(SEED).integers(0, TIMED, size=(DRAWS, TIMED))
    sizes, summary, boot_timing, cosines = {}, {}, {}, {}
    for side, group in sides.items():
        sizes[side] = startup["sides"] [side].get("package", {}).get("bytes")
        summary[side] = {"package_bytes": sizes[side], "valid": dict(group["valid"]),
                         "failed": {key: count - group["valid"] [key] for key, count in
                                    (("warmup", WARM), ("timed", TIMED * PASSES), ("quality", 512))},
                         "ndcg_mean": float(group["quality"].mean()), "quality_denominator": 512,
                         "measured": bool(group["valid"] ["quality"]),
                         "timing": {key: timing_stats(values) for key, values in group["timing"].items()}}
        boot_timing[side] = {key: bootstrap_timing(group["timing"] [key], t_draws)
                             for key in ("wall_ns", "encode_ns")}
        similarity = np.einsum("ij,ij->i", group["vectors"].astype(np.float64),
                               sides["teacher_fp32"] ["vectors"].astype(np.float64))
        cosines[side] = np.nan_to_num(similarity, nan=0.0)
        summary[side] ["mean_cosine_to_teacher"] = (
            float(cosines[side].mean()) if np.isfinite(similarity).any() else None)
    pairwise = {}
    for first, second in combinations(ORDER, 2):
        a, b = summary[first], summary[second]
        comparison = {"ndcg_second_minus_first": (
            paired_mean(sides[second] ["quality"] - sides[first] ["quality"], q_draws)
            if a["measured"] and b["measured"] else None)}
        for key in ("wall_ns", "encode_ns"):
            x, y = (boot_timing[side] [key] for side in (first, second))
            comparison[f"{key}_ratio_first_over_second"] = None if x is None or y is None else {
                "ratio": a["timing"] [key] ["median_ms"] / b["timing"] [key] ["median_ms"], **interval(x / y)}
        pairwise[f"{first}/{second}"] = comparison
    candidates = {}
    for depth in JOBS:
        side, untrained = f"student_{depth}", f"untrained_{depth}"
        a = summary[side]
        compared = {base: pairwise[f"{base}/{side}"] for base in PUBLIC}
        cosine = (paired_mean(cosines[side] - cosines[untrained], q_draws)
                  if a["mean_cosine_to_teacher"] is not None
                  and summary[untrained] ["mean_cosine_to_teacher"] is not None else None)
        gates = {"complete": not failures, "same_depth_cosine_gain_at_least_0.010": None if cosine is None else
                 cosine["mean"] >= 0.010, "same_depth_cosine_lower_above_zero": None if cosine is None else
                 cosine["ci95"] [0] > 0}
        size_ratios = {}
        for base, result in compared.items():
            speed = result["wall_ns_ratio_first_over_second"]
            quality = result["ndcg_second_minus_first"]
            b = summary[base]
            size_ratios[base] = sizes[side] / sizes[base] if sizes[side] and sizes[base] else None
            gates[base] = {
                "speed_ratio_at_least_registered_minimum": None if speed is None else speed["ratio"] >= LIMITS[base],
                "speed_ci_lower_above_one": None if speed is None else speed["ci95"] [0] > 1,
                "p95_no_increase": None if speed is None else
                a["timing"] ["wall_ns"] ["p95_ms"] <= b["timing"] ["wall_ns"] ["p95_ms"],
                "ndcg_delta_at_least_minus_0.010": None if quality is None else quality["mean"] >= -0.010,
                "ndcg_ci_lower_at_least_minus_0.025": None if quality is None else quality["ci95"] [0] >= -0.025,
            }
            if base != "qdrant":
                ratio = size_ratios[base]
                gates[base] ["package_at_most_85_percent"] = None if ratio is None else ratio <= 0.85
        flags = [*list(gates.values())[:3], *(value for base in PUBLIC for value in gates[base].values())]
        timing = a["timing"] ["wall_ns"]
        alternatives = {}
        for other, b in summary.items():
            if other == side:
                continue
            other_timing = b["timing"] ["wall_ns"]
            alternatives[other] = {
                "faster": bool(timing and other_timing and other_timing["median_ms"] < timing["median_ms"]),
                "smaller": bool(sizes[side] and sizes[other] and sizes[other] < sizes[side]),
                "higher_ndcg": bool(a["measured"] and b["measured"] and b["ndcg_mean"] > a["ndcg_mean"]),
            }
        candidates[side] = {
            "depth": depth, "passed": all(value is True for value in flags), "gates": gates,
            "package_ratios": size_ratios, "cosine_gain": cosine,
            "untrained_ranking_and_speed": pairwise[f"{untrained}/{side}"], "alternatives": alternatives,
        }
    eligible = [side for side, row in candidates.items() if row["passed"]]
    chosen = min(eligible, key=lambda side: (summary[side] ["timing"] ["wall_ns"] ["median_ms"],
                                              -summary[side] ["ndcg_mean"], candidates[side] ["depth"])) if eligible else None
    write(RESULT, {
        "scope": plan["scope"], "plan": identity(PLAN), "raw": identity(RAW), "startup": identity(STARTUP),
        "document_index": prepared, "method_order": ORDER, "observations": len(seen),
        "expected_observations": len(expected), "failures": failures, "sides": summary, "pairwise": pairwise,
        "candidates": candidates, "selected_for_development": chosen, "holdout_access": False,
    })
    print(f"observations {len(seen)}/{len(expected)}, failures {len(failures)}, development selection {chosen}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "infer", "aggregate"))
    args = parser.parse_args()
    if args.command == "plan":
        make_plan()
    elif args.command == "infer":
        infer()
    else:
        aggregate()

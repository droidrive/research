"""Freeze and consume the BGE base reservation, then run the matched comparison."""

import argparse
from datetime import datetime, timedelta, timezone
import io
import json
import math
import os
import shutil
import stat

import numpy as np
import torch

import inputs
from evaluate import DEV_PREP, DEV_RESULT, base, builder, schedule, selftest
from inputs import AIM, CACHE, OUT, ROOT, CODE_DIR, TEST_SHA, check, identity, read
from recheck import TEST_INDEX, TEST_ORDER, TEST_POOLS, TEST_PREP, TEST_RESULT, replay, summarize


def time_check(deadline):
    if datetime.now(timezone.utc) >= deadline:
        raise TimeoutError("test stopped at the reporting time reserve")


def feasibility(pins, deadline):
    previous = read(DEV_PREP)
    comparison = read(OUT / "dev-startup.json")["comparison_total"] ["wall_ns"] / 1e9
    corpus_bytes = sum(row["bytes"] for row in pins.values() if row["revision"] == inputs.CORPUS_REV)
    seconds = {
        "verified_scan": max(180, math.ceil(corpus_bytes / (20 * 1024 * 1024))),
        "teacher_document_index": math.ceil(previous["build"] ["wall_ns"] / 1e9 * (640 / 512) * 1.12),
        "all_five_paths": max(840, math.ceil(comparison * 1.12)),
        "verification": 60,
        "report": 180,
    }
    remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
    return {"checked_at": inputs.utc_now(), "deadline_utc": deadline.isoformat(), "remaining_seconds": remaining,
            "estimate_seconds": seconds, "total_estimate_seconds": sum(seconds.values()),
            "dev_document_build_seconds": previous["build"] ["wall_ns"] / 1e9,
            "dev_comparison_seconds": comparison, "corpus_compressed_bytes": corpus_bytes,
            "basis": "Scan budget uses at least 180 s or 20 MiB/s compressed. Document budget scales observed "
                     "development build time by question count and adds 12%. Comparison budget scales the observed "
                     "eight-way run and keeps at least 840 s for the five paths. Candidate pool size and passage "
                     "lengths are unknown before consumption."}


def freeze(deadline):
    inputs.check_unopened()
    selftest()
    dev = read(DEV_RESULT)
    proof = read(OUT / "dev-recheck.json")
    check(dev["selected_for_development"] == "student_6" and dev["candidates"] ["student_6"] ["passed"]
          and not dev["failures"] and dev["observations"] == dev["expected_observations"] == 9240
          and not dev["holdout_access"] and proof["result"] == identity(DEV_RESULT)
          and proof["valid_quality_rows"] == 4096 and proof["failures"] == 0,
          "complete development reproduction and saved-data validation required")
    old_plan = read(AIM / "plan.json")
    plan, audit = read(OUT / "plan.json"), read(OUT / "audit.json")
    runtime = base.environment()
    check(runtime == old_plan["runtime"] == plan["runtime"], "registered offline one-thread CPU runtime")
    check(plan["audited_inputs"] == identity(OUT / "audit.json"), "development audit identity")
    for name, expected in audit["pins"].items():
        check(identity(ROOT / name) == expected, f"frozen registered input changed: {name}")
    start = read(OUT / "dev-startup.json")
    check(dev["startup"] == identity(OUT / "dev-startup.json") and dev["raw"] == identity(OUT / "dev-observations.jsonl"),
          "development controls and observations")
    untrained = identity(CACHE / "untrained_6.safetensors")
    check(untrained == start["sides"] ["untrained_6"] ["package"] ["weight_identity"], "matched untrained control weights")
    _, rows, proof_of_allocation = inputs.allocation(base)
    check(len(rows) == 640 and inputs.digest_rows(rows) == TEST_SHA, "reserved allocation")
    catalog, raw = inputs.source_pins()
    for path, pin in raw.items():
        attrs = (ROOT / path).lstat()
        check(stat.S_ISREG(attrs.st_mode) and attrs.st_size == pin["bytes"], f"raw input metadata: {path}")
    check(shutil.disk_usage(CACHE).free > 3 * 1024**3, "available artifact storage")
    forecast = feasibility(raw, deadline)
    base.write(OUT / "test-feasibility.json", forecast)
    print(f"test forecast {forecast['total_estimate_seconds']} s, remaining {forecast['remaining_seconds']:.0f} s", flush=True)
    if forecast["remaining_seconds"] < forecast["total_estimate_seconds"]:
        print("time budget precludes consumption", flush=True)
        return None

    plan_files = (CODE_DIR / "inputs.py", CODE_DIR / "evaluate.py", CODE_DIR / "holdout.py", CODE_DIR / "recheck.py",
                  OUT / "plan.json", OUT / "audit.json", OUT / "dev-recheck.json", DEV_RESULT)
    fixed = {
        "scope": "BGE base MIRACL English train reserved test slice [512,1152), judged passages",
        "frozen_at": inputs.utc_now(), "allocation_sha256": TEST_SHA, "allocation": [512, 1152],
        "allocation_proof": proof_of_allocation, "questions": 640, "runtime": runtime,
        "selected": "student_6", "order": list(TEST_ORDER), "revision": builder.REVISION,
        "qdrant_revision": base.QDRANT_REV,
        "model_paths": {side: plan["model_paths"] [side] for side in TEST_ORDER},
        "evaluators_and_plans": {base.rel(path): identity(path) for path in plan_files},
        "audited_model_and_training_inputs": audit["pins"], "untrained_6_identity": untrained,
        "dataset_metadata": catalog, "raw_pins": raw, "preprocessing": plan["preprocessing"],
        "fixtures": plan["fixtures"], "timing": {**plan["timing"], "rotation": "(question + pass + position) modulo 5"},
        "statistics": plan["statistics"], "packages": plan["packages"], "gates": plan["gates"],
        "document_builder": {"model": base.rel(base.WEIGHTS), "dim": base.DIM, "fp32": True,
                             "batch": builder.BATCH, "sort": "token length and document row"},
        "feasibility": forecast,
    }
    return fixed, audit, dict(rows)


def build_test_index(documents, deadline):
    start = base.clocks()
    tok = builder.tokenizer()
    encoded = tok([title + " " + body for _, title, body in documents], **base.TOKEN_ARGS)
    lengths = [len(row) for row in encoded["input_ids"]]
    order = sorted(range(len(documents)), key=lambda i: (lengths[i], i))
    tokenizer_time = base.elapsed(start)
    start = base.clocks()
    teacher = builder.bert(builder.TEACHER, base.WEIGHTS)
    check(teacher.config.num_hidden_layers == 12 and teacher.config.hidden_size == base.DIM, "test document encoder shape")
    load = base.elapsed(start)
    matrix = np.empty((len(documents), base.DIM), np.float32)
    ranges = []
    with torch.inference_mode():
        for begin in range(0, len(order), builder.RANGE):
            time_check(deadline)
            end = min(begin + builder.RANGE, len(order))
            span = base.clocks()
            for lo in range(begin, end, builder.BATCH):
                rows = order[lo:min(lo + builder.BATCH, end)]
                batch = tok.pad({name: [values[row] for row in rows] for name, values in encoded.items()},
                                padding=True, return_tensors="pt")
                matrix[rows] = base.vectors(teacher(**batch).last_hidden_state.numpy())
            ranges.append({"position": [begin, end], "token_lengths": [lengths[order[begin]], lengths[order[end - 1]]],
                           "duration": base.elapsed(span)})
            if len(ranges) % 8 == 0 or end == len(order):
                print(f"test document embeddings: {end}/{len(order)}", flush=True)
    del teacher
    start = base.clocks()
    builder.write_array(TEST_INDEX, matrix)
    reopen = np.load(TEST_INDEX, mmap_mode="r", allow_pickle=False)
    norm_error = float(np.max(np.abs(np.linalg.norm(reopen, axis=1) - 1)))
    check(np.array_equal(reopen, matrix) and norm_error <= 2e-6, "test index reopen and unit L2 normalization")
    return {"spec": {"shape": [len(order), base.DIM], "revision": builder.REVISION, "membership": TEST_SHA,
                     "batch": builder.BATCH, "range": builder.RANGE, "limit": builder.MAX_LENGTH,
                     "order_sha256": base.digest(",".join(map(str, order))),
                     "doc_id_hashes_sha256": base.digest("".join(base.digest(key) + "\n" for key, _, _ in documents)),
                     "norm_error": norm_error},
            "index": identity(TEST_INDEX), "ranges": ranges, "tokenize": tokenizer_time, "model_load": load,
            "save_and_verify": base.elapsed(start),
            "build": {key: sum(row["duration"] [key] for row in ranges) for key in ("wall_ns", "cpu_ns")}}


def measure(questions, fixed, audit, prepared, deadline):
    base.CACHE = CACHE / "test-controls"
    base.CACHE.mkdir()
    raw, startup_path = OUT / "test-observations.jsonl", OUT / "test-startup.json"
    start = base.clocks()
    startup = {"plan": identity(inputs.FREEZE), "index": identity(TEST_INDEX), "sides": {},
               "document_encoder": base.package(builder.TEACHER, base.WEIGHTS)}
    check(startup["index"] == prepared["index"], "frozen test matrix changed")
    methods, teacher = {}, None
    with torch.inference_mode():
        for side in TEST_ORDER:
            time_check(deadline)
            row = startup["sides"] [side] = {}
            try:
                tok, run, model = base.load_side(side, fixed["model_paths"] [side], audit, fixed, row, teacher)
                for name in row["package"] ["files"]:
                    expected = fixed["audited_model_and_training_inputs"].get(name)
                    if expected is not None:
                        check(identity(ROOT / name) == expected, f"test runtime input changed: {name}")
                if side == "teacher_fp32":
                    teacher, teacher_tok, teacher_run = model, tok, run
                if side == "untrained_6":
                    check(row["package"] ["weight_identity"] == fixed["untrained_6_identity"],
                          "untrained test weight identity")
                fixture_start = base.clocks()
                verify_tok, verify_run = (teacher_tok, teacher_run) if teacher is not None else (tok, run)
                report = base.validate_side(side, tok, run, verify_tok, verify_run, fixed["fixtures"], questions)
                report["test_tokenizer_equal"] = report.pop("development_tokenizer_equal")
                row["fixtures"], row["fixture_time"] = report, base.elapsed(fixture_start)
                index_start = base.clocks()
                index = np.load(TEST_INDEX, mmap_mode="r", allow_pickle=False)
                check(index.shape == tuple(prepared["spec"] ["shape"]) and index.dtype == np.float32
                      and not index.flags.writeable, "test matrix memory map")
                row["index_open"] = base.elapsed(index_start)
                methods[side] = tok, run, index
            except Exception as error:
                row["error"] = base.exception(error)
            base.write(startup_path, startup)
            print(f"test startup {side}: {row.get('error', 'passed')}", flush=True)
        with raw.open("x", encoding="utf-8") as handle:
            for phase, repeat, q, sides in schedule(TEST_ORDER, len(questions)):
                time_check(deadline)
                for side in sides:
                    if side in methods:
                        tok, run, index = methods[side]
                        observation = base.request(questions[q], index, tok, run, phase == "quality")
                    else:
                        observation = {"error": startup["sides"] [side] ["error"]}
                    row = {"phase": phase, "repeat": repeat, "q": q, "side": side, **observation}
                    handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                handle.flush()
                if q == 0:
                    os.fsync(handle.fileno())
                    print(f"test phase {phase} pass {repeat + 1}", flush=True)
            os.fsync(handle.fileno())
    startup["comparison_total"] = base.elapsed(start)
    base.write(startup_path, startup)


def run(deadline):
    ready = freeze(deadline)
    if ready is None:
        return
    fixed, audit, membership = ready
    active_until = deadline - timedelta(seconds=fixed["feasibility"] ["estimate_seconds"] ["report"])
    time_check(active_until)
    receipt = inputs.frozen_receipt(inputs.FREEZE, inputs.RECEIPT, fixed)
    print("durable freeze and consumption verified", flush=True)
    stage = "source extraction"
    try:
        start = base.clocks()
        docs, joined, topic_path, extraction = inputs.extract_passages(
            receipt, fixed["raw_pins"], membership)
        extraction["wall_and_cpu"] = base.elapsed(start)
        extraction["allocation_sha256"] = TEST_SHA
        base.write(OUT / "test-extraction.json", extraction)
        stage = "teacher document index"
        time_check(active_until)
        check(identity(base.WEIGHTS) == fixed["audited_model_and_training_inputs"] [base.rel(base.WEIGHTS)],
              "document encoder weights changed after freeze")
        builder.torch_threads()
        prepared = build_test_index(docs, active_until)
        del docs
        base.write(TEST_PREP, prepared)
        stage = "test questions"
        check(identity(TEST_INDEX) == prepared["index"], "saved matrix before test question access")
        topic_pin = fixed["raw_pins"] [topic_path]
        rows = inputs.select_topics(io.BytesIO(inputs.verified_bytes(ROOT / topic_path, topic_pin)),
                                   membership, base.text_digest)
        questions, pools = [], []
        for key, text, labels in zip(membership, rows, joined):
            slots, grades = map(list, zip(*labels))
            questions.append((key, text, slots))
            pools.append((key, slots, grades))
        base.write(TEST_POOLS, {"allocation_sha256": TEST_SHA, "pools": pools})
        prepared.update({"pool_file": identity(TEST_POOLS), "topics": topic_pin, "topics_verified_at": inputs.utc_now()})
        base.write(TEST_PREP, prepared)
        stage = "comparison"
        measure(questions, fixed, audit, prepared, active_until)
        stage = "saved-observation aggregation"
        summary, checks = summarize("test")
        check(checks["observations"] == summary["observations"], "test observation replay count")
        base.write(TEST_RESULT, {**summary, "scope": fixed["scope"], "freeze": identity(inputs.FREEZE),
                                 "consumption": identity(inputs.RECEIPT), "document_index": prepared,
                                 "source_extraction": identity(OUT / "test-extraction.json"),
                                 "raw": identity(OUT / "test-observations.jsonl"),
                                 "startup": identity(OUT / "test-startup.json"), "finished_at": inputs.utc_now()})
        stage = "saved-observation recheck"
        replay("test")
        print(f"test passed candidate: {summary['passed_candidate']}", flush=True)
    except Exception as error:
        result = read(TEST_RESULT) if TEST_RESULT.exists() else {}
        base.write(TEST_RESULT, {**result, "passed_candidate": None, "interrupted_stage": stage,
                                 "error": base.exception(error), "freeze": identity(inputs.FREEZE),
                                 "consumption": identity(inputs.RECEIPT), "ended_at": inputs.utc_now()})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline-utc", required=True, type=datetime.fromisoformat)
    deadline = parser.parse_args().deadline_utc
    check(deadline.tzinfo is not None and deadline.utcoffset() == timedelta(0), "UTC reporting deadline")
    run(deadline)

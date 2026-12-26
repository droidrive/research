"""Independently replay BGE base development and evaluate the reserved split."""

import argparse
from collections import Counter
from datetime import datetime
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import inputs
from inputs import AIM, CACHE, DEV_SHA, HERE, OUT, ROOT, CODE_DIR, check, identity, read
import compare as base
import prepare as builder
import numpy as np
import torch

SCRATCH = ROOT / "scratch"
DEV_RESULT = HERE / "dev.json"
DEV_INDEX = CACHE / "documents.npy"
DEV_PREP = OUT / "prepare.json"
DEV_ORDER = base.ORDER


def schedule(order, n):
    for phase, passes, count in (("warmup", 1, base.WARM), ("timed", base.PASSES, base.TIMED), ("quality", 1, n)):
        for repeat in range(passes):
            for q in range(count):
                offset = (q + repeat) % len(order)
                yield phase, repeat, q, order[offset:] + order[:offset]


def selftest():
    def rejects(action, error=ValueError):
        try:
            action()
        except error:
            return
        raise AssertionError(f"fixture should raise {error.__name__}")

    key, other = inputs.sha(b"yes"), inputs.sha(b"second")
    membership = {key: base.text_digest("  QUERY here  "), other: base.text_digest("Answer?")}
    topics = [b"outside\t\xff\n", b"second\tAnswer?\n", b"yes\t  QUERY here  \n"]
    labels = [b"outside\tinvalid grade\xff\n", b"yes\t0\t2#0\t1\n", b"yes\t0\t1#2\t0\n",
              b"second\t0\t2#0\t2\n", b"yes\t0\t1#2\t0\n"]
    assert inputs.select_topics(topics, membership, base.text_digest) == ["  QUERY here  ", "Answer?"]
    rejects(lambda: inputs.select_topics(topics[:-1], membership, base.text_digest))
    pools, dup = inputs.select_labels(labels, membership)
    assert dup == 1
    rejects(lambda: inputs.select_labels(labels + [b"yes\t0\t2#0\t2\n"], membership))
    found = {}
    passages = [b'{"docid":"1#2","title":"One","text":"First"}\n',
                b'{"docid":"1#0","text":unknown\xff}\n',
                b'{"docid":"2#0","title":"Two","text":"Second"}\n']
    assert inputs.collect_passages(passages, {b"1#2", b"2#0"}, found) == 3
    docs, judgments = inputs.join_pools(pools, found)
    assert [p[0] for p in docs] == sorted(["1#2", "2#0"], key=base.digest)
    assert [[(docs[i] [0], g) for i, g in pool] for pool in judgments] == [
        [(p[0], {"1#2": 0, "2#0": 1}[p[0]]) for p in docs], [("2#0", 2)]]
    rejects(lambda: inputs.join_pools(pools, {}))
    assert [title + " " + text for _, title, text in docs] == ["One First", "Two Second"] [::
        1 if docs[0] [0] == "1#2" else -1]
    marks = []
    hidden = np.ones((1, 1, base.DIM), dtype=np.float32)
    index = np.repeat(base.vectors(hidden), 2, axis=0)
    with patch.object(base, "token_batch", side_effect=lambda _, raw: marks.append(raw)):
        result = base.request((key, "  QUERY here  ", [0, 1]), index, None, lambda _: hidden, True)
        failed = base.request((key, "bad", [0, 1]), index, None, lambda _: hidden * np.nan, True)
    assert marks[0] == "Represent this sentence for searching relevant passages:   QUERY here  "
    assert result["ranks"] == [0, 1] and result["scores"] [0] == result["scores"] [1]
    assert result["wall_ns"] >= result["encode_ns"] > 0 and result["cpu_ns"] > 0
    assert "nonfinite" in failed["error"] and "ranks" not in failed
    assert base.quality_score(np.array([0, 0]), [0, 1]) == 0
    layout = list(schedule(("a", "b", "c"), 640))
    assert layout[:4] == [("warmup", 0, 0, ("a", "b", "c")), ("warmup", 0, 1, ("b", "c", "a")),
                          ("warmup", 0, 2, ("c", "a", "b")), ("timed", 0, 0, ("a", "b", "c"))]
    assert layout[131] == ("timed", 1, 0, ("b", "c", "a")) and layout[-1] [:3] == ("quality", 0, 639)
    with TemporaryDirectory(dir=SCRATCH / "tmp") as path:
        freeze, receipt = Path(path) / "freeze.json", Path(path) / "consumed.json"
        with patch.object(inputs.os, "fsync", wraps=os.fsync) as sync:
            value = inputs.frozen_receipt(freeze, receipt, {"scope": "fictional", "allocation_sha256": "fictional"})
            assert sync.call_count == 4
        assert read(receipt) == value and value["freeze"] == identity(freeze)
        before = identity(receipt)
        rejects(lambda: inputs.create_durable(receipt, {}), FileExistsError)
        rejects(lambda: inputs.frozen_receipt(freeze, receipt, {}), FileExistsError)
        assert identity(receipt) == before
    print("fictional filtering, joining, prefix, timestamps, ties, invalid vectors, rotation and durable exclusion passed",
          flush=True)


def verify_dev_index(audit):
    start = base.clocks()
    old_path = AIM / "cache/documents.npy"
    old_prep = AIM / "out/prepare.json"
    old_progress = AIM / "cache/document-progress.json"
    prepared, progress = read(old_prep), read(old_progress)
    spec = prepared["spec"]
    questions, docs, _, pins = builder.data()
    dev, _, allocation = inputs.allocation(base)
    check(dev == [(key, base.text_digest(raw)) for key, raw, _ in questions], "independent dev hash membership")
    check(prepared["progress"] == identity(old_progress) and spec == progress["spec"]
          and prepared["index"] == progress["index"] == identity(old_path), "registered document index lineage")
    check(spec["builder"] == identity(CODE_DIR / "prepare.py") and spec["inputs"] == pins
          and spec["teacher"] == {name: audit["pins"] [base.rel(builder.TEACHER / name)]
                                for name in ("model.safetensors", *base.CONFIG)}
          and spec["revision"] == builder.REVISION and spec["membership"] == DEV_SHA
          and spec["shape"] == [5058, base.DIM] and spec["batch"] == builder.BATCH
          and spec["range"] == builder.RANGE and spec["max_length"] == builder.MAX_LENGTH, "index build specification")
    tok = builder.tokenizer()
    encoded = tok([title + " " + text for _, title, text in docs], **base.TOKEN_ARGS)
    lengths = [len(row) for row in encoded["input_ids"]]
    order = sorted(range(len(docs)), key=lambda i: (lengths[i], i))
    check(spec["order_sha256"] == base.digest(",".join(map(str, order))), "document row length order")
    matrix = np.load(old_path, mmap_mode="r", allow_pickle=False)
    norms = np.linalg.norm(matrix, axis=1)
    check(matrix.shape == (5058, base.DIM) and matrix.dtype == np.float32
          and np.allclose(norms, 1, rtol=0, atol=2e-6), "document matrix normalization")
    ranges = progress["ranges"]
    range_keys = []
    for start_row in range(0, len(order), builder.RANGE):
        end_row = min(start_row + builder.RANGE, len(order))
        key = f"{start_row:04d}-{end_row:04d}"
        range_keys.append(key)
        path = AIM / f"cache/document-range-{key}.npy"
        rows = order[start_row:end_row]
        check(key in ranges and identity(path) == ranges[key] ["file"]
              and ranges[key] ["lengths"] == [lengths[rows[0]], lengths[rows[-1]]], "range provenance")
        part = np.load(path, allow_pickle=False)
        check(part.dtype == np.float32 and np.array_equal(part, matrix[rows]), "range to matrix row mapping")
    check(range_keys == sorted(ranges) and len(range_keys) == prepared["completed_ranges"]
          and [min(lengths), max(lengths)] == prepared["tokens"]
          and prepared["build"] == {field: sum(row["build"] [field] for row in ranges.values())
                                    for field in ("wall_ns", "cpu_ns")}, "completed range coverage and build totals")
    torch.set_num_threads(1)
    teacher = builder.bert(builder.TEACHER, base.WEIGHTS)
    sampled = []
    with torch.inference_mode():
        for offset in (0, (len(order) // 2) // builder.BATCH * builder.BATCH, len(order) // builder.BATCH * builder.BATCH):
            rows = order[offset:offset + builder.BATCH]
            batch = tok.pad({key: [values[row] for row in rows] for key, values in encoded.items()},
                            padding=True, return_tensors="pt")
            output = base.vectors(teacher(**batch).last_hidden_state.numpy())
            difference = float(np.max(np.abs(matrix[rows] - output)))
            check(difference <= 1e-6, "re-encoded development matrix rows")
            sampled.append({"offset": offset, "rows": len(rows), "max_abs": difference})
    del teacher
    with old_path.open("rb") as src, DEV_INDEX.open("xb") as dst:
        shutil.copyfileobj(src, dst)
        dst.flush()
        os.fsync(dst.fileno())
    check(identity(DEV_INDEX) == prepared["index"], "exclusive output document index copy")
    proof = {"source": base.rel(old_path), "source_prepare": identity(old_prep),
             "source_progress": identity(old_progress), "max_norm_error": float(np.max(np.abs(norms - 1))),
             "reencoded_ranges": sampled, "elapsed": base.elapsed(start), "allocation": allocation}
    base.write(DEV_PREP, {**prepared, "independent_verification": proof})
    print(f"development index {len(docs)} rows, {len(range_keys)} saved ranges, re-encoded rows {sum(x['rows'] for x in sampled)}", flush=True)


def dev_setup():
    inputs.check_unopened()
    old = read(AIM / "plan.json")
    check(old["audited_inputs"] == identity(AIM / "out/audit.json"), "prior development identities")
    check(base.environment() == old["runtime"], "development runtime differs from fixed prior environment")
    base.CACHE, base.OUT = CACHE, OUT
    base.PREP, base.INDEX = DEV_PREP, DEV_INDEX
    base.AUDIT, base.PLAN = OUT / "audit.json", OUT / "plan.json"
    base.RAW, base.STARTUP, base.RESULT = OUT / "dev-observations.jsonl", OUT / "dev-startup.json", DEV_RESULT
    return old


def development():
    old = dev_setup()
    start = base.clocks()
    selftest()
    base.make_plan()
    fresh = read(base.PLAN)
    check(all(fresh[key] == old[key] for key in ("runtime", "order", "preprocessing", "fixtures", "model_paths",
                                                "timing", "statistics", "gates", "packages")), "prior registered protocol")
    audit = read(base.AUDIT)
    verify_dev_index(audit)
    base.infer()
    base.aggregate()
    base.write(OUT / "dev-run.json", {"elapsed": base.elapsed(start), "finished_at": inputs.utc_now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("selftest", "dev"))
    args = parser.parse_args()
    {"selftest": selftest, "dev": development}[args.command] ()


if __name__ == "__main__":
    main()

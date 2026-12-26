"""Verify the development index and prepare the one reserved passage pool."""

from collections import Counter
from datetime import datetime, timezone
import gzip
from hashlib import file_digest, sha1, sha256
import io
import json
import os
from pathlib import Path
import re

CODE_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("WORK_DIR", "work")).resolve()
HERE, AIM = ROOT / "independent", ROOT / "development"
CACHE, OUT = HERE / "cache", HERE / "out"
FREEZE, RECEIPT = HERE / "freeze.json", HERE / "consumed.json"
TRAIN_REV = "5be20db9509754dadad47689368639fcec739c00"
CORPUS_REV = "d921ec7e349ce0d28daf30b2da9da5ee698bef0d"
DEV_SHA = "cce13db25427255b2064d9be32dcc1d8a4e8ff181dad155953e2ebc8eb0d55ab"
TEST_SHA = "9f8a66328f881420b274a3dd64b63656b446dbca6e46b9ff4ccd548d0b302116"
TOPICS = "miracl-v1.0-en/topics/topics.miracl-v1.0-en-train.tsv"
QRELS = "miracl-v1.0-en/qrels/qrels.miracl-v1.0-en-train.tsv"
TRAIN_SHA = {
    TOPICS: "bf468c592e1e72ac447705b1bebac4bab2a4923ac997f69f5b125992a72a8ce9",
    QRELS: "d4fbfb2d0a49541b93c3ff7cfd3d9fcf5973d887b8f7b5bf385f0d2921ca205e",
}
DOCID = re.compile(rb'(?<!\\)"docid"\s*:\s*"([^"\\]+)"')
HEX = re.compile(r"[a-f0-9]{64}\Z")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return sha256(raw).hexdigest()


def identity(path):
    with path.open("rb") as handle:
        return {"bytes": path.stat().st_size, "sha256": file_digest(handle, "sha256").hexdigest()}


def read(path):
    return json.loads(path.read_bytes())


def create_durable(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, allow_nan=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest_rows(rows):
    return sha("".join(f"{key}\t{value}\n" for key, value in rows).encode("ascii"))


def hash_rows(path, header):
    with path.open(encoding="ascii") as handle:
        check(next(handle).rstrip("\n").split("\t") == header, "hash table header")
        return [line.rstrip("\n").split("\t") for line in handle]


def allocation(base):
    miracl_path = ROOT / "inputs/cache/miracl-train-hashes.tsv"
    mirrors = []
    for depth, (name, _) in base.JOBS.items():
        internal = ROOT / f"train/{depth}-blocks/production/internal"
        mirrors.append(internal)
        for item, expected in base.TSVS.items():
            check(identity(internal / item)["sha256"] == expected, f"production hash table {name}/{item}")
    queries = hash_rows(mirrors[0] / "query-hashes.tsv", ["split", "id_sha256", "normalized_query_sha256"])
    spans = hash_rows(mirrors[0] / "span-hashes.tsv",
                      ["normalized_text_sha256", "docid_sha256", "start_word", "word_count"])
    miracl = hash_rows(miracl_path, ["id_sha256", "normalized_query_sha256"])
    check(all(HEX.fullmatch(key) and HEX.fullmatch(text)
              and phase == ("diagnostic" if int(key, 16) % 10 == 0 else "train")
              for phase, key, text in queries), "MLDR question hash fields")
    check(Counter(row[0] for row in queries) == {"train": 8982, "diagnostic": 1018}, "MLDR question counts")
    mldr_ids = {row[1] for row in queries}
    mldr_texts = {row[2] for row in queries}
    span_texts = {row[0] for row in spans}
    check(len(mldr_ids) == len(mldr_texts) == len(queries) == 10000
          and len(span_texts) == len(spans) == 105706 and all(map(HEX.fullmatch, span_texts)), "MLDR hash axes")
    check(len(miracl) == 2863 and all(HEX.fullmatch(k) and HEX.fullmatch(t) for k, t in miracl), "MIRACL hash axes")
    ids, texts, eligible, hits = set(), set(), [], Counter({"id": 0, "text": 0, "span": 0})
    for key, value in miracl:
        matches = key in mldr_ids, value in mldr_texts, value in span_texts
        hits.update(dict(zip(("id", "text", "span"), map(int, matches))))
        if any(matches):
            continue
        if key not in ids and value not in texts:
            eligible.append((key, value))
        ids.add(key)
        texts.add(value)
    eligible.sort()
    check(not any(hits.values()) and len(eligible) == 2862, "MIRACL hash exclusion or deduplication")
    dev, test = eligible[:512], eligible[512:1152]
    check(digest_rows(dev) == DEV_SHA and digest_rows(test) == TEST_SHA
          and len(test) == 640, "registered membership order")
    return dev, test, {"raw_hash_rows": len(miracl), "eligible_hash_rows": len(eligible), "hits": dict(hits),
                       "development_sha256": DEV_SHA, "test_sha256": TEST_SHA}


def source_pins():
    provenance = ROOT / "miracl/catalog"
    catalogs = {}
    metadata = {}
    for stem, repo, rev in (("miracl", "miracl/miracl", TRAIN_REV),
                            ("miracl-doc", "miracl/miracl-corpus", CORPUS_REV)):
        path = provenance / f"{stem}.json"
        value = read(path)
        check((value["id"], value["sha"]) == (repo, rev)
              and value["cardData"] ["license"] == ["apache-2.0"], "MIRACL repository identity")
        catalogs[rev] = {row["rfilename"]: row for row in value["siblings"]}
        metadata[str(path.relative_to(ROOT))] = identity(path)
        note = provenance / f"{stem}.README.md"
        metadata[str(note.relative_to(ROOT))] = identity(note)
    pins = {}
    root = ROOT / "miracl"
    assets = [("topics-qrels/", name, TRAIN_REV) for name in (TOPICS, QRELS)]
    assets += [("corpus/", f"miracl-corpus-v1.0-en/docs-{n}.jsonl.gz", CORPUS_REV) for n in range(66)]
    for prefix, name, rev in assets:
        ref = catalogs[rev] [name]
        if rev == TRAIN_REV:
            row = {"bytes": ref["size"], "sha256": TRAIN_SHA[name], "revision": rev, "git_blob": ref["blobId"]}
        else:
            row = {"bytes": ref["lfs"] ["size"], "sha256": ref["lfs"] ["sha256"], "revision": rev, "git_blob": None}
        pins[str((root / (prefix + name)).relative_to(ROOT))] = row
    check(len(pins) == 68, "MIRACL source file count")
    pin_bytes = json.dumps(list(pins.values()), sort_keys=True, separators=(",", ":")).encode("ascii")
    check(sha(pin_bytes) == "c29fbe9566a1c185347c8c0618c64852c3b62c4fba8f707373f4d26f4ecfd9fd",
          "MIRACL source identities differ from the frozen benchmark")
    return metadata, pins


def verified_bytes(path, pin):
    check(not path.is_symlink(), "raw input symlink")
    payload = path.read_bytes()
    check(len(payload) == pin["bytes"] and sha(payload) == pin["sha256"], f"raw input size/SHA-256: {path.name}")
    if pin["git_blob"] is not None:
        check(sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest() == pin["git_blob"],
              f"raw input Git blob: {path.name}")
    return payload


def select_topics(lines, membership, normalized_hash):
    found = {}
    for line in lines:
        raw_id, _, rest = line.partition(b"\t")
        key = sha(raw_id)
        if key in membership:
            raw = rest.rstrip(b"\r\n").decode("utf-8")
            check(key not in found and raw and normalized_hash(raw) == membership[key], "selected topic hash or duplicate")
            found[key] = raw
    check(found.keys() == membership.keys(), "selected topics missing")
    return [found[key] for key in membership]


def select_labels(lines, membership):
    pools = {key: {} for key in membership}
    duplicates = 0
    for line in lines:
        raw_id, _, rest = line.partition(b"\t")
        key = sha(raw_id)
        if key not in pools:
            continue
        _, passage, raw_grade = rest.rstrip(b"\r\n").split(b"\t")
        grade = int(raw_grade)
        check(passage and grade >= 0, "invalid selected judgment")
        duplicates += int(passage in pools[key])
        check(pools[key].setdefault(passage, grade) == grade, "conflicting selected judgments")
    check(all(pools.values()), "missing selected judgment pool")
    return pools, duplicates


def collect_passages(lines, needed, found):
    count = 0
    for count, line in enumerate(lines, 1):
        match = DOCID.search(line)
        check(match is not None, "corpus row has no passage ID")
        key = match[1]
        if key not in needed:
            continue
        item = json.loads(line)
        check(key not in found and item["docid"].encode() == key
              and isinstance(item["title"], str) and isinstance(item["text"], str), "invalid selected passage")
        found[key] = (item["title"], item["text"])
    return count


def join_pools(pools, found):
    needed = set().union(*pools.values())
    check(found.keys() == needed, "missing judged passages")
    axis = sorted(needed, key=lambda key: (sha(key), key))
    row_of = {key: i for i, key in enumerate(axis)}
    docs = [(key.decode("utf-8"), *found[key]) for key in axis]
    joined = [[(row, grade) for row, grade in sorted((row_of[key], grade) for key, grade in pool.items())]
              for pool in pools.values()]
    return docs, joined


def check_unopened():
    check(not any(os.path.lexists(path) for path in (FREEZE, RECEIPT, HERE / "test.json")),
          "an independent freeze, consumption or test record already exists")


def frozen_receipt(freeze, receipt, record):
    create_durable(freeze, record)
    stamp = {"created_at": utc_now(), "freeze": identity(freeze), "allocation_sha256": record["allocation_sha256"],
             "scope": record["scope"], "attempts": 1}
    create_durable(receipt, stamp)
    check(read(receipt) == stamp, "durable receipt read-back")
    return stamp


def extract_passages(receipt, pins, membership):
    check(read(RECEIPT) == receipt and receipt["freeze"] == identity(FREEZE)
          and receipt["allocation_sha256"] == digest_rows(membership.items()) == TEST_SHA,
          "passage extraction requires the durable receipt and permitted membership")
    paths = iter(pins)
    topics, qrels = next(paths), next(paths)
    check(topics.endswith(TOPICS) and qrels.endswith(QRELS), "source pin order")
    pools, duplicates = select_labels(io.BytesIO(verified_bytes(ROOT / qrels, pins[qrels])), membership)
    needed = set().union(*pools.values())
    found, shards = {}, []
    for n, name in enumerate(paths):
        check(name.endswith(f"/docs-{n}.jsonl.gz"), "corpus shard order")
        before = len(found)
        with gzip.GzipFile(fileobj=io.BytesIO(verified_bytes(ROOT / name, pins[name]))) as handle:
            count = collect_passages(handle, needed, found)
        shards.append({"path": name, **pins[name], "rows": count, "joined": len(found) - before})
        if (n + 1) % 11 == 0:
            print(f"corpus verified and scanned: {n + 1}/66", flush=True)
    check(len(shards) == 66, "incomplete corpus scan")
    docs, joined = join_pools(pools, found)
    histogram = Counter(map(len, joined))
    audit = {"qrels": pins[qrels], "shards": shards, "passages": len(docs),
             "judgments": sum(map(len, joined)), "identical_judgment_duplicates": duplicates,
             "pool_histogram": {str(key): value for key, value in sorted(histogram.items())},
             "zero_positive": sum(not any(grade for _, grade in pool) for pool in joined)}
    return docs, joined, topics, audit

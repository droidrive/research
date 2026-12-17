#!/usr/bin/env python3
"""Lane B2: build the sealed test set T2 from shards 3-5 of nebius/SWE-agent-trajectories.

Spec: research/ideas/PUSH2-2026-12-17.md section B ("T2").

Rule (fixed before any row of shards 3-5 was read; only instance_id is used to decide):
  * repository = instance_id without the trailing '-<number>'
    (the frozen first-part function research/ideas/2/src/split.py:repo_of).
  * A trajectory is kept iff its repository is NOT a dev repository of the first
    part (side "dev" in <vault 2>/split.json). Repositories on the first part's
    test side and repositories never seen in the first part are both kept.
  * Columns = the first part's columns (all original fields + row_key, repo,
    shard, shard_row), built by the frozen split.py:augment(); key format
    "{instance_id}|{model_name}|{shard}:{row}" unchanged (row = 0-based row
    index inside the source shard file).
  * Row order: shard 3, 4, 5; original row order inside a shard.

The first part (research/ideas/2/src, lean, out) is frozen: its modules are only
imported (python -B, so no bytecode is written next to them).
The parquet files are untrusted downloaded data: they are only read as data.

Outputs (vault, default $VAULT_ROOT/2b):
  sealed/t2.parquet   the test rows (sealed: opened once by the test worker)
  SEAL_t2.json        sha256 of inputs/outputs, counts, resolved rate,
                      repositories, overlap with the first part's test side
  t2_split.json       repository -> kept/excluded, the T2 row keys (for the
                      test worker's pre-check)
  raw/SOURCES_t2.json download record (url, sha256, bytes, time, hub etag check)
  raw/SOURCES.json    same record merged under key "t2" (the raw/ folder is
                      shared with the T3 worker, so an existing file is merged,
                      never replaced)

Run with:
  OMP_NUM_THREADS=2 nice -n 19 research/ideas/.venv/bin/python -B -I \
      research/ideas/2b/src/build_t2.py
"""

import argparse
import collections
import csv
import datetime
import glob
import hashlib
import json
import os
import re
import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
LANE2B_DIR = os.path.dirname(HERE)
IDEAS_DIR = os.path.dirname(LANE2B_DIR)
FROZEN_SRC = os.path.join(IDEAS_DIR, "2", "src")
sys.path.insert(0, FROZEN_SRC)
import split as frozen_split  # noqa: E402  (frozen first-part module, read-only)

DATASET = frozen_split.DATASET
KEY_FORMAT = frozen_split.KEY_FORMAT
ROW_GROUP_SIZE = frozen_split.ROW_GROUP_SIZE
SHARDS = (3, 4, 5)
URL_FORMAT = ("nebius/SWE-agent-trajectories on Hugging Face, resolve/main/data/"
              "train-{shard:05d}-of-00012.parquet")

DEFAULT_VAULT = os.path.join(os.path.abspath(os.environ.get("VAULT_ROOT", "vault")), "2b")
DEFAULT_PRIOR_VAULT = os.path.join(os.path.abspath(os.environ.get("VAULT_ROOT", "vault")), "2")
DEFAULT_WORK = os.path.join(LANE2B_DIR, "work", "b2-data-swe")
DEV_PARQUET = os.path.join(IDEAS_DIR, "2", "data", "dev", "trajs.parquet")

# Recorded in the first part's SEAL.json (checked, not trusted blindly).
FIRST_PART_SPLIT_PY_SHA = "d177de86cd857d1655fbc9f7e630949f69d59acf345cc50b8ad4387800ca2cde"
FIRST_PART_SPLIT_JSON_SHA = "90d9228580260d338cf15026401be76a8ef54765748622a555c7f1bc11b62cca"
HUB_REVISION = "68195a1450865274106246d0d0296a1d6807b88e"


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")


def read_headers(path):
    """First response of the redirect chain: x-repo-commit, x-linked-etag, x-linked-size."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if line.upper().startswith("HTTP/") and out:
                break  # stop at the second response (CDN)
            if ":" in line:
                k, v = line.split(":", 1)
                k = k.strip().lower()
                if k in ("x-repo-commit", "x-linked-etag", "x-linked-size"):
                    out[k] = v.strip().strip('"')
    return out


def sources_record(vault, work):
    fetch_log = {}
    log_path = os.path.join(work, "fetch_t2.tsv")
    if os.path.exists(log_path):
        with open(log_path, newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                fetch_log[int(row["shard"])] = row
    files = []
    for shard in SHARDS:
        name = f"train-{shard:05d}-of-00012.parquet"
        path = os.path.join(vault, "raw", name)
        sha = frozen_split.sha256_file(path)
        hdr = read_headers(os.path.join(work, f"headers-{shard}.txt"))
        log = fetch_log.get(shard, {})
        files.append({
            "file": name,
            "shard": shard,
            "url": URL_FORMAT.format(shard=shard),
            "path": path,
            "resolved_revision": hdr.get("x-repo-commit"),
            "sha256": sha,
            "sha256_hub_x_linked_etag": hdr.get("x-linked-etag"),
            "sha256_matches_hub": hdr.get("x-linked-etag") == sha,
            "bytes": os.path.getsize(path),
            "bytes_hub_x_linked_size": int(hdr["x-linked-size"]) if "x-linked-size" in hdr else None,
            "http_code": log.get("http_code"),
            "download_started": log.get("started"),
            "download_finished": log.get("finished"),
        })
    return {
        "dataset": DATASET,
        "dataset_page": "nebius/SWE-agent-trajectories on Hugging Face",
        "license": "CC-BY-4.0 (README also notes: model outputs are subject to the Llama 3.1 License; "
                   "per-repo licenses listed in nebius/SWE-bench-extra)",
        "hub_revision_expected": HUB_REVISION,
        "robots_txt": "Hugging Face robots.txt checked 2026-12-17 16:30 JST: 'User-agent: * / Allow: /'",
        "access": "public anonymous HTTPS download, no token (research/ideas/2b/src/fetch_t2.sh)",
        "purpose": "T2 sealed test set of Lane B2 (research/ideas/PUSH2-2026-12-17.md section B)",
        "files": files,
    }


def write_json(path, doc, indent=2):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=indent, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def merge_sources_json(path, record):
    """raw/ is shared with the T3 worker (raw/openhands/). If SOURCES.json is absent or
    is our own earlier record, write the record at top level (same shape as the first
    part's SOURCES.json). If another worker's record is there, keep it and add ours
    under key "t2"."""
    if os.path.exists(path):
        with open(path) as f:
            try:
                doc = json.load(f)
            except json.JSONDecodeError:
                sys.exit(f"{path} exists but is not JSON: not touching it")
        if not isinstance(doc, dict):
            sys.exit(f"{path} exists but is not a JSON object: not touching it")
        if doc.get("dataset") != DATASET or doc.get("purpose") != record["purpose"]:
            doc["t2"] = record  # other top-level keys (another worker's record) are kept as they are
            write_json(path, doc)
            return
    write_json(path, record)


def main():
    pa.set_cpu_count(int(os.environ.get("OMP_NUM_THREADS", "2")))
    pa.set_io_thread_count(2)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vault", default=DEFAULT_VAULT)
    ap.add_argument("--prior-vault", default=DEFAULT_PRIOR_VAULT)
    ap.add_argument("--work", default=DEFAULT_WORK)
    ap.add_argument("--overwrite", action="store_true", help="allow replacing an existing t2.parquet")
    args = ap.parse_args()

    raw_dir = os.path.join(args.vault, "raw")
    sealed_dir = os.path.join(args.vault, "sealed")
    t2_path = os.path.join(sealed_dir, "t2.parquet")
    seal_path = os.path.join(args.vault, "SEAL_t2.json")
    t2_split_path = os.path.join(args.vault, "t2_split.json")
    prior_split_path = os.path.join(args.prior_vault, "split.json")
    if os.path.exists(t2_path) and not args.overwrite:
        sys.exit(f"{t2_path} exists: pass --overwrite to rebuild")

    # Frozen inputs of the first part: check they are the sealed versions.
    split_py_path = os.path.abspath(frozen_split.__file__)
    split_py_sha = frozen_split.sha256_file(split_py_path)
    prior_sha = frozen_split.sha256_file(prior_split_path)
    assert split_py_sha == FIRST_PART_SPLIT_PY_SHA, "frozen split.py changed"
    assert prior_sha == FIRST_PART_SPLIT_JSON_SHA, "first-part split.json changed"
    with open(prior_split_path) as f:
        prior = json.load(f)
    assert prior["key_format"] == KEY_FORMAT
    prior_repos = prior["repos"]
    dev_repos = {r for r, s in prior_repos.items() if s == "dev"}
    test1_repos = {r for r, s in prior_repos.items() if s == "test"}
    test1_instances, dev1_instances = set(), set()
    for key, side in prior["rows"].items():
        (test1_instances if side == "test" else dev1_instances).add(key.split("|", 1)[0])
    del prior

    shards = []
    for shard in SHARDS:
        path = os.path.join(raw_dir, f"train-{shard:05d}-of-00012.parquet")
        assert frozen_split.shard_of(path) == shard
        shards.append((shard, path))

    # Pass 1: instance_id only -> repository of every row (same rule as the first part).
    repo_counts = collections.Counter()
    rows_per_shard = {}
    for shard, path in shards:
        ids = pq.read_table(path, columns=["instance_id"]).column("instance_id").to_pylist()
        rows_per_shard[shard] = len(ids)
        repo_counts.update(frozen_split.repo_of(i) for i in ids)  # raises on a malformed id
    # "dev" = excluded (dev repository of the first part); "test" = kept in T2.
    side_of = {r: ("dev" if r in dev_repos else "test") for r in repo_counts}

    # Reference schema: the first part's dev parquet (written with the same schema
    # object as its test parquet by split.py; the sealed test file is not opened).
    ref_schema = pq.read_schema(DEV_PARQUET).remove_metadata()

    # Pass 2: stream shard by shard, keep the non-dev rows.
    os.makedirs(sealed_dir, exist_ok=True)
    tmp = t2_path + ".tmp"
    writer = None
    excluded_rows = 0
    try:
        for shard, path in shards:
            table, is_dev = frozen_split.augment(pq.read_table(path), shard, side_of)
            kept = table.filter(pc.invert(is_dev))
            excluded_rows += table.num_rows - kept.num_rows
            if not kept.schema.remove_metadata().equals(ref_schema):
                sys.exit(f"shard {shard}: schema differs from the first part:\n{kept.schema}\nvs\n{ref_schema}")
            if writer is None:
                writer = pq.ParquetWriter(tmp, kept.schema, compression="zstd")
            writer.write_table(kept, row_group_size=ROW_GROUP_SIZE)
            del table, is_dev, kept
    finally:
        if writer is not None:
            writer.close()
    os.replace(tmp, t2_path)

    # Verify.
    t2 = frozen_split.side_stats(t2_path)
    total = sum(rows_per_shard.values())
    keys = t2["_keys"]
    t2_repos = t2["_repos"]
    assert t2["trajectories"] + excluded_rows == total, "row count mismatch"
    assert len(set(keys)) == len(keys), "duplicate row keys"
    assert not (t2_repos & dev_repos), "dev repository in T2"
    assert not (set(keys) & set(prior_split_rows_keys(prior_split_path))), "row key also in the first part"
    key_shard_re = re.compile(r"\|(\d+):(\d+)$")
    assert all(int(key_shard_re.search(k).group(1)) in SHARDS for k in keys)
    assert pq.read_schema(t2_path).remove_metadata().equals(ref_schema), "written schema differs"

    t2_tab = pq.read_table(t2_path, columns=["instance_id", "repo", "target"])
    t2_inst = t2_tab.column("instance_id").to_pylist()
    t2_repo_col = t2_tab.column("repo").to_pylist()
    t2_target = t2_tab.column("target").to_pylist()
    del t2_tab
    assert all(frozen_split.repo_of(i) == r for i, r in zip(t2_inst, t2_repo_col))
    assert not (set(t2_inst) & dev1_instances), "dev instance in T2"

    def group(pred):
        idx = [j for j, r in enumerate(t2_repo_col) if pred(r)]
        res = sum(1 for j in idx if t2_target[j] is True)
        return {"repos": len({t2_repo_col[j] for j in idx}), "trajectories": len(idx),
                "instances": len({t2_inst[j] for j in idx}), "resolved": res,
                "resolved_rate": round(res / len(idx), 6) if idx else None}

    overlap = {
        "repos_also_in_first_part_test_side": len(t2_repos & test1_repos),
        "repos_new_not_in_first_part": len(t2_repos - set(prior_repos)),
        "instances_also_in_first_part_test_side": len(set(t2_inst) & test1_instances),
        "instances_new": len(set(t2_inst) - test1_instances),
        "first_part_test_repos": len(test1_repos),
        "by_group": {
            "first_part_test_repos": group(lambda r: r in test1_repos),
            "new_repos": group(lambda r: r not in prior_repos),
        },
        "note": "counted from the first part's split.json (repository and row-key lists); "
                "the first part's sealed test parquet was not opened",
    }
    excluded = {
        "trajectories": excluded_rows,
        "dev_repos_present_in_shards_3_5": len({r for r in repo_counts if r in dev_repos}),
        "first_part_dev_repos": len(dev_repos),
    }

    sources = sources_record(args.vault, args.work)
    write_json(os.path.join(raw_dir, "SOURCES_t2.json"), sources)
    merge_sources_json(os.path.join(raw_dir, "SOURCES.json"), sources)

    created = now_iso()
    rule = {
        "unit": "repository = instance_id without the trailing '-<number>' (frozen split.py repo_of)",
        "keep": "repository is not a dev repository of the first part (side 'dev' in the first part's split.json)",
        "columns": "first part's columns: original fields + row_key, repo, shard, shard_row (frozen split.py augment)",
        "order": "shard 3, 4, 5; original row order inside a shard",
        "seal": "opened once by the independent test worker after the freeze (spec PUSH2 section B)",
    }
    sorted_keys = sorted(keys)
    keys_sha = hashlib.sha256("\n".join(sorted_keys).encode("utf-8")).hexdigest()
    split_doc = {
        "dataset": DATASET,
        "created": created,
        "rule": rule,
        "key_format": KEY_FORMAT,
        "prior_split": {"path": prior_split_path, "sha256": prior_sha},
        "repos": {r: ("excluded_dev" if s == "dev" else "t2") for r, s in sorted(side_of.items())},
        "rows": sorted_keys,
    }
    write_json(t2_split_path, split_doc, indent=None)

    t2_sha = frozen_split.sha256_file(t2_path)
    seal = {
        "dataset": DATASET,
        "name": "T2",
        "created": created,
        "rule": rule,
        "key_format": KEY_FORMAT,
        "hub_revision": HUB_REVISION,
        "sources": [{k: f[k] for k in ("file", "shard", "url", "sha256", "bytes", "sha256_matches_hub",
                                       "resolved_revision")} for f in sources["files"]],
        "source_rows": {"per_shard": {str(k): v for k, v in rows_per_shard.items()}, "total": total,
                        "repos": len(repo_counts)},
        "build_script": {"path": os.path.abspath(__file__), "sha256": frozen_split.sha256_file(os.path.abspath(__file__))},
        "fetch_script": {"path": os.path.join(HERE, "fetch_t2.sh"),
                         "sha256": frozen_split.sha256_file(os.path.join(HERE, "fetch_t2.sh"))},
        "frozen_split_py": {"path": split_py_path, "sha256": split_py_sha},
        "prior_split_json": {"path": prior_split_path, "sha256": prior_sha},
        "schema_reference": {"path": DEV_PARQUET, "equal": True,
                             "columns": ref_schema.names},
        "t2": dict(frozen_split.public(t2), path=t2_path, sha256=t2_sha, bytes=os.path.getsize(t2_path),
                   row_keys_sha256=keys_sha),
        "excluded_dev_repository_rows": excluded,
        "overlap_with_first_part": overlap,
        "t2_split_json": {"path": t2_split_path, "sha256": frozen_split.sha256_file(t2_split_path)},
    }
    write_json(seal_path, seal)

    print(f"source: shards={list(SHARDS)} rows={total} repos={len(repo_counts)}")
    print(f"excluded (first-part dev repos): rows={excluded_rows} repos={excluded['dev_repos_present_in_shards_3_5']}")
    print(f"T2: trajectories={t2['trajectories']} repos={t2['repos']} instances={t2['instances']} "
          f"resolved={t2['resolved']} unresolved={t2['unresolved']} target_null={t2['target_null']} "
          f"resolved_rate={t2['resolved_rate']}")
    print(f"overlap: repos_in_first_part_test={overlap['repos_also_in_first_part_test_side']} "
          f"repos_new={overlap['repos_new_not_in_first_part']} "
          f"instances_in_first_part_test={overlap['instances_also_in_first_part_test_side']} "
          f"instances_new={overlap['instances_new']}")
    print(f"sha256 t2.parquet={t2_sha} bytes={os.path.getsize(t2_path)}")
    print(f"sha256 SEAL_t2.json={frozen_split.sha256_file(seal_path)}")


def prior_split_rows_keys(path):
    with open(path) as f:
        return json.load(f)["rows"].keys()


if __name__ == "__main__":
    main()

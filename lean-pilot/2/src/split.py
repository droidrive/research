#!/usr/bin/env python3
"""Lane B: repository-level dev/test split of nebius/SWE-agent-trajectories.

Spec: research/ideas/PUSH-2026-12-17.md, sections 4.1 and 11.2.

Rules (fixed before looking at any test row):
  * Each trajectory belongs to a repository derived from its instance_id
    ("owner__repo-1234" -> "owner__repo"). All trajectories of a repository go
    to the same side, so the same issue (or any issue of the same repository)
    never appears on both sides.
  * Repositories are ordered by sha256(f"{repo}|{salt}") (hex digest,
    ascending). Walking that order, each repository is assigned to whichever
    side holds fewer trajectories so far (tie -> dev).
  * Row key = f"{instance_id}|{model_name}|{shard}:{row}", where shard is the
    shard number of the source file (train-0000{shard}-of-00012.parquet) and
    row is the 0-based row index inside that file.

Outputs:
  * dev rows (all original fields + row_key, repo, shard, shard_row) ->
    research/ideas/2/data/dev/trajs.parquet  (+ SPLIT_SUMMARY.json, counts)
  * test rows (same columns) -> <vault>/sealed/trajs_test.parquet
  * <vault>/split.json  : row key -> side, repo -> side, and the rule above
  * <vault>/SEAL.json   : sha256 of every input/output, counts and resolved
    rate per side, salt

Extending later (spec 11.2: widen the range before relaxing rules): pass
--prior-split <vault>/split.json. Repositories already assigned keep their
side; only new repositories are assigned by the greedy rule. Without it the
script refuses to overwrite an existing split.json (unless --overwrite), so a
repository seen in dev can never silently move to test.

The parquet files are untrusted downloaded data: they are only read as data.
Run with:  research/ideas/.venv/bin/python -I research/ideas/2/src/split.py
"""

import argparse
import collections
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

DEFAULT_SALT = "push-2026-12-17"
DEFAULT_VAULT = os.path.join(os.path.abspath(os.environ.get("VAULT_ROOT", "vault")), "2")
DATASET = "nebius/SWE-agent-trajectories"
KEY_FORMAT = "{instance_id}|{model_name}|{shard}:{row}"
ROW_GROUP_SIZE = 1000

LANE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DEV_DIR = os.path.join(LANE_DIR, "data", "dev")

INSTANCE_RE = re.compile(r"^(?P<repo>.+__.+)-(?P<num>\d+)$")
SHARD_RE = re.compile(r"train-(?P<shard>\d{5})-of-\d{5}\.parquet$")

FIELDS = {
    "instance_id": "issue the agent tried to solve: '<owner>__<repo>-<issue number>' "
                   "(SWE-bench-extra or SWE-bench dev split)",
    "model_name": "model that generated the agent actions",
    "target": "True if the final patch passed the linked PR tests (issue resolved). "
              "Scoring only: the detector must not read it.",
    "trajectory": "list of messages {role, text, system_prompt, mask, cutoff_date}; first entry is "
                  "the system prompt (role=system), then model reasoning+actions (role=ai) and "
                  "environment observations (role=user)",
    "exit_status": "how the agent run ended (submitted, submitted (exit_context), exit_context, "
                   "early_exit, submitted_no_patch, exit_format, exit_cost, ...)",
    "generated_patch": "final patch produced by the agent",
    "eval_logs": "test logs of the final-patch evaluation. Scoring only (future information).",
    "row_key": "added: " + KEY_FORMAT,
    "repo": "added: repository derived from instance_id (split unit)",
    "shard": "added: source shard number",
    "shard_row": "added: 0-based row index inside the source shard",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def repo_of(instance_id):
    m = INSTANCE_RE.match(instance_id or "")
    if not m:
        raise ValueError(f"instance_id does not look like owner__repo-NUM: {instance_id!r}")
    return m.group("repo")


def shard_of(path):
    m = SHARD_RE.search(os.path.basename(path))
    if not m:
        raise ValueError(f"unexpected shard file name: {path}")
    return int(m.group("shard"))


def repo_order_key(repo, salt):
    return hashlib.sha256(f"{repo}|{salt}".encode("utf-8")).hexdigest()


def assign_repos(repo_counts, salt, prior=None):
    """Greedy balance in salted-hash order. prior: {repo: side} kept as is."""
    prior = prior or {}
    ordered = sorted(repo_counts, key=lambda r: repo_order_key(r, salt))
    n = {"dev": 0, "test": 0}
    side_of = {}
    for r in ordered:
        if r in prior:
            side_of[r] = prior[r]
            n[prior[r]] += repo_counts[r]
    for r in ordered:
        if r in side_of:
            continue
        side = "dev" if n["dev"] <= n["test"] else "test"
        side_of[r] = side
        n[side] += repo_counts[r]
    return side_of


def augment(table, shard, side_of):
    ids = table.column("instance_id").to_pylist()
    models = table.column("model_name").to_pylist()
    repos = [repo_of(i) for i in ids]
    keys = [KEY_FORMAT.format(instance_id=i, model_name=m, shard=shard, row=r)
            for r, (i, m) in enumerate(zip(ids, models))]
    table = table.replace_schema_metadata(None)  # HF feature metadata would not list added columns
    table = table.append_column("row_key", pa.array(keys, pa.string()))
    table = table.append_column("repo", pa.array(repos, pa.string()))
    table = table.append_column("shard", pa.array([shard] * len(ids), pa.int16()))
    table = table.append_column("shard_row", pa.array(range(len(ids)), pa.int32()))
    is_dev = pa.array([side_of[r] == "dev" for r in repos], pa.bool_())
    return table, is_dev


def side_stats(path):
    t = pq.read_table(path, columns=["row_key", "repo", "instance_id", "model_name", "target", "exit_status"])
    target = t.column("target").to_pylist()
    resolved = sum(1 for x in target if x is True)
    n = t.num_rows
    return {
        "trajectories": n,
        "repos": len(set(t.column("repo").to_pylist())),
        "instances": len(set(t.column("instance_id").to_pylist())),
        "resolved": resolved,
        "unresolved": sum(1 for x in target if x is False),
        "target_null": sum(1 for x in target if x is None),
        "resolved_rate": round(resolved / n, 6) if n else None,
        "models": dict(collections.Counter(t.column("model_name").to_pylist())),
        "exit_status": dict(collections.Counter(t.column("exit_status").to_pylist()).most_common()),
        "_keys": t.column("row_key").to_pylist(),
        "_repos": set(t.column("repo").to_pylist()),
    }


def public(stats):
    return {k: v for k, v in stats.items() if not k.startswith("_")}


def main():
    # Shared machine (another mission measures timing): keep Arrow to 2 threads.
    pa.set_cpu_count(int(os.environ.get("OMP_NUM_THREADS", "2")))
    pa.set_io_thread_count(2)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("shards", nargs="*", help="source parquet shards (default: <vault>/raw/train-*.parquet)")
    ap.add_argument("--vault", default=DEFAULT_VAULT)
    ap.add_argument("--dev-dir", default=DEFAULT_DEV_DIR)
    ap.add_argument("--salt", default=DEFAULT_SALT)
    ap.add_argument("--prior-split", default=None, help="existing split.json whose repo sides are kept")
    ap.add_argument("--overwrite", action="store_true", help="allow replacing an existing split.json without --prior-split")
    args = ap.parse_args()

    shards = sorted(args.shards or glob.glob(os.path.join(args.vault, "raw", "train-*.parquet")), key=shard_of)
    if not shards:
        sys.exit("no shards found")
    split_path = os.path.join(args.vault, "split.json")
    seal_path = os.path.join(args.vault, "SEAL.json")
    sealed_dir = os.path.join(args.vault, "sealed")
    test_path = os.path.join(sealed_dir, "trajs_test.parquet")
    dev_path = os.path.join(args.dev_dir, "trajs.parquet")
    summary_path = os.path.join(args.dev_dir, "SPLIT_SUMMARY.json")
    if os.path.exists(split_path) and not args.prior_split and not args.overwrite:
        sys.exit(f"{split_path} exists: pass --prior-split {split_path} to extend, or --overwrite")

    prior = None
    if args.prior_split:
        with open(args.prior_split) as f:
            prior_doc = json.load(f)
        if prior_doc.get("salt") != args.salt:
            sys.exit("salt differs from the prior split")
        prior = prior_doc["repos"]

    # Pass 1: key columns only -> repository sizes -> assignment.
    repo_counts = collections.Counter()
    for path in shards:
        ids = pq.read_table(path, columns=["instance_id"]).column("instance_id").to_pylist()
        repo_counts.update(repo_of(i) for i in ids)
    side_of = assign_repos(repo_counts, args.salt, prior)

    # Pass 2: stream shard by shard into the two outputs (tmp files, then rename).
    os.makedirs(sealed_dir, exist_ok=True)
    os.makedirs(args.dev_dir, exist_ok=True)
    tmp_dev, tmp_test = dev_path + ".tmp", test_path + ".tmp"
    writers = {}
    row_side = {}
    try:
        for path in shards:
            shard = shard_of(path)
            table, is_dev = augment(pq.read_table(path), shard, side_of)
            if not writers:
                writers["dev"] = pq.ParquetWriter(tmp_dev, table.schema, compression="zstd")
                writers["test"] = pq.ParquetWriter(tmp_test, table.schema, compression="zstd")
            for key, dev in zip(table.column("row_key").to_pylist(), is_dev.to_pylist()):
                row_side[key] = "dev" if dev else "test"
            writers["dev"].write_table(table.filter(is_dev), row_group_size=ROW_GROUP_SIZE)
            writers["test"].write_table(table.filter(pc.invert(is_dev)), row_group_size=ROW_GROUP_SIZE)
            del table, is_dev
    finally:
        for w in writers.values():
            w.close()
    os.replace(tmp_dev, dev_path)
    os.replace(tmp_test, test_path)

    # Verify: every row on exactly one side, keys unique, repositories disjoint.
    dev, test = side_stats(dev_path), side_stats(test_path)
    total = sum(repo_counts.values())
    assert dev["trajectories"] + test["trajectories"] == total == len(row_side), "row count mismatch"
    assert len(set(dev["_keys"])) == dev["trajectories"] and len(set(test["_keys"])) == test["trajectories"], "duplicate keys"
    assert not (set(dev["_keys"]) & set(test["_keys"])), "key on both sides"
    assert not (dev["_repos"] & test["_repos"]), "repository on both sides"
    assert all(row_side[k] == "dev" for k in dev["_keys"]) and all(row_side[k] == "test" for k in test["_keys"])

    now = datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")
    rule = {
        "unit": "repository = instance_id without the trailing '-<number>'",
        "order": "sha256(f'{repo}|{salt}') hex digest, ascending",
        "assign": "each repository to the side with fewer trajectories so far; tie -> dev",
        "prior_split_kept": bool(prior),
    }
    split_doc = {
        "dataset": DATASET,
        "created": now,
        "salt": args.salt,
        "rule": rule,
        "key_format": KEY_FORMAT,
        "repos": dict(sorted(side_of.items())),
        "rows": row_side,
    }
    with open(split_path, "w") as f:
        json.dump(split_doc, f, ensure_ascii=False)

    sources = [{"file": os.path.basename(p), "shard": shard_of(p), "sha256": sha256_file(p)} for p in shards]
    dev_sha, test_sha = sha256_file(dev_path), sha256_file(test_path)
    seal = {
        "dataset": DATASET,
        "created": now,
        "salt": args.salt,
        "rule": rule,
        "key_format": KEY_FORMAT,
        "sources": sources,
        "split_py": {"path": os.path.abspath(__file__), "sha256": sha256_file(os.path.abspath(__file__))},
        "split_json": {"path": split_path, "sha256": sha256_file(split_path)},
        "dev": dict(public(dev), path=dev_path, sha256=dev_sha),
        "test": dict(public(test), path=test_path, sha256=test_sha),
        "total": {"trajectories": total, "repos": len(repo_counts)},
    }
    with open(seal_path, "w") as f:
        json.dump(seal, f, indent=2, ensure_ascii=False)

    summary = {
        "dataset": DATASET,
        "created": now,
        "source_shards": sources,
        "key_format": KEY_FORMAT,
        "rule": rule,
        "fields": FIELDS,
        "dev": dict(public(dev), path=dev_path, sha256=dev_sha),
        "test_sealed": {"trajectories": test["trajectories"], "repos": test["repos"], "instances": test["instances"],
                        "note": "sealed in the vault; opened only by the independent test worker after freeze (spec section 7)"},
        "total": {"trajectories": total, "repos": len(repo_counts)},
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    for name, s in (("dev", dev), ("test", test)):
        print(f"{name}: trajectories={s['trajectories']} repos={s['repos']} instances={s['instances']} "
              f"resolved={s['resolved']} resolved_rate={s['resolved_rate']}")
    print(f"total: trajectories={total} repos={len(repo_counts)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Lane B2, test set T3: repository-level split of
nebius/SWE-rebench-openhands-trajectories (OpenHands v0.54.0 + Qwen3-Coder-480B).

Spec: research/ideas/PUSH2-2026-12-17.md section B (T3), with the first push's
rules (research/ideas/PUSH-2026-12-17.md sections 1 and 13: no deletion, no
overwriting of a seal by accident, light CPU).

Rule (fixed before any trajectory content is read; only the id columns are
read to build it):
  * Split unit: the `repo` field. The script checks that `repo` equals the
    instance_id prefix with '__' -> '/', that every instance has one repo and
    that trajectory_id is unique; it stops if any check fails.
  * Repositories are ordered by sha256(f"{repo}|{salt}") hex digest, ascending
    (salt "push2-2026-12-17"; tie -> repo name). Walking that order, a
    repository goes to OH-dev while OH-dev holds fewer than 20% of all
    trajectories (the repository that crosses the 20% line goes to OH-dev);
    every later repository goes to OH-test. Whole repositories only.
  * Row key = trajectory_id. One column is added: src_row = 0-based row index
    in the source parquet. All original columns are kept as they are.

Outputs:
  * OH-dev  -> research/ideas/2b/data/oh_dev.parquet
               (developers use it only to adapt the reader to the format)
  * OH-test -> <vault>/sealed/t3.parquet (sealed; opened once by the test run)
  * <vault>/raw/openhands/SOURCES.json : download record, sha256 vs the Hub
  * <vault>/split_t3.json : repo -> side, ordered repo list, rule
  * <vault>/SEAL_t3.json  : sha256 of inputs/outputs, counts per side
  * research/ideas/2b/data/oh_dev_SUMMARY.json : dev-side counts only

The parquet is untrusted downloaded data: it is only read as data.
Run: nice -n 19 research/ideas/.venv/bin/python -B -I research/ideas/2b/src/build_t3.py
"""

import argparse
import collections
import datetime
import fractions
import hashlib
import json
import os
import re
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")

import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

pa.set_cpu_count(2)
pa.set_io_thread_count(2)

DATASET = "nebius/SWE-rebench-openhands-trajectories"
DATASET_PAGE = DATASET + " on Hugging Face"
SALT = "push2-2026-12-17"
DEV_FRACTION = "0.2"
VAULT = os.path.join(os.path.abspath(os.environ.get("VAULT_ROOT", "vault")), "2b")
RAW_DIR = os.path.join(VAULT, "raw", "openhands")
LANE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV_OUT = os.path.join(LANE_DIR, "data", "oh_dev.parquet")
DEV_SUMMARY = os.path.join(LANE_DIR, "data", "oh_dev_SUMMARY.json")
TEST_OUT = os.path.join(VAULT, "sealed", "t3.parquet")
SPLIT_JSON = os.path.join(VAULT, "split_t3.json")
SEAL_JSON = os.path.join(VAULT, "SEAL_t3.json")
SOURCES_JSON = os.path.join(RAW_DIR, "SOURCES.json")
HUB_API_JSON = os.path.join(LANE_DIR, "work", "t3", "hub_api_dataset.json")
DL_START = os.path.join(LANE_DIR, "work", "oh_dl_start.txt")
DL_END = os.path.join(LANE_DIR, "work", "oh_dl_end.txt")
PART1_DEV = os.path.join(os.path.dirname(LANE_DIR), "2", "data", "dev", "trajs.parquet")
ROW_GROUP_SIZE = 1024
ID_COLUMNS = ["trajectory_id", "instance_id", "repo", "resolved", "exit_status",
              "gen_tests_correct", "pred_passes_gen_tests"]
INSTANCE_RE = re.compile(r"^(?P<prefix>.+)-(?P<num>\d+)$")

FIELDS = {
    "trajectory_id": "unique id of one collected trajectory (row key)",
    "instance_id": "GitHub issue: '<owner>__<repo>-<issue number>' (nebius/SWE-rebench)",
    "repo": "repository '<owner>/<repo>' (split unit)",
    "trajectory": "list of messages {role, content, name, tool_call_id, tool_calls}. "
                  "roles: system (prompt), user (task / environment text), assistant "
                  "(content + tool_calls [{id, type, function {name, arguments}}]; arguments "
                  "is a JSON string), tool (content = observation, name = tool, "
                  "tool_call_id links to the assistant call)",
    "tools": "tool definitions given to the agent (JSON schema as nested structs). "
             "Not listed in the README table.",
    "model_patch": "final diff produced by the agent. Future information for a step-wise "
                   "detector: scoring/analysis only.",
    "exit_status": "'submit' when the agent ended with its finish action, otherwise the "
                   "OpenHands error text (e.g. maximum iteration, AgentStuckInLoopError = "
                   "OpenHands' own stuck detector fired during collection)",
    "resolved": "1 if the final patch resolved the issue, 0 otherwise. Scoring only.",
    "gen_tests_correct": "agent-written tests that fail before / pass after the golden patch "
                         "(null if none). Scoring/analysis only.",
    "pred_passes_gen_tests": "agent-written tests passed by the agent's own patch (null if "
                             "none). README calls it pred_passes_gen_test. Scoring/analysis only.",
    "src_row": "added: 0-based row index in the source trajectories.parquet",
}


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def repo_order_key(repo, salt):
    return hashlib.sha256(f"{repo}|{salt}".encode("utf-8")).hexdigest()


def assign_repos(repo_counts, salt, frac):
    """Prefix of the salted-hash order goes to dev while dev < frac * total."""
    total = sum(repo_counts.values())
    ordered = sorted(repo_counts, key=lambda r: (repo_order_key(r, salt), r))
    side_of = {}
    n_dev = 0
    for r in ordered:
        if n_dev < frac * total:
            side_of[r] = "dev"
            n_dev += repo_counts[r]
        else:
            side_of[r] = "test"
    return ordered, side_of


def write_json(path, obj):
    tmp = path + ".partial"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, path)


def read_text(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def sources_record(parquet_path):
    hub = {}
    if os.path.exists(HUB_API_JSON):
        with open(HUB_API_JSON, encoding="utf-8") as f:
            hub = json.load(f)
    siblings = {s.get("rfilename"): s for s in hub.get("siblings", [])}
    rev = hub.get("sha")
    files = []
    for name in ["trajectories.parquet", "README.md", "LICENSE"]:
        path = os.path.join(RAW_DIR, name)
        sib = siblings.get(name, {})
        lfs = sib.get("lfs") or {}
        local_sha = sha256_file(path)
        entry = {
            "file": name,
            "path": path,
            "url": f"{DATASET_PAGE}/resolve/{rev}/{name}",
            "bytes": os.path.getsize(path),
            "hub_size": sib.get("size"),
            "sha256": local_sha,
        }
        if lfs.get("sha256"):
            entry["sha256_hub_lfs"] = lfs["sha256"]
            entry["sha256_matches_hub"] = lfs["sha256"] == local_sha
        entry["size_matches_hub"] = sib.get("size") == entry["bytes"]
        files.append(entry)
    return {
        "dataset": DATASET,
        "dataset_page": DATASET_PAGE,
        "license": "CC-BY-4.0 (dataset card and LICENSE file: Creative Commons Attribution 4.0 "
                   "International). Trajectories were generated with Qwen/Qwen3-Coder-480B-A35B-"
                   "Instruct and OpenHands v0.54.0; per-repository licenses are not listed in "
                   "the card. Check before publishing derived material.",
        "hub_revision": rev,
        "hub_last_modified": hub.get("lastModified"),
        "hub_record": HUB_API_JSON,
        "head_check": "HEAD on resolve/main/trajectories.parquet (2026-12-17 16:29 JST): "
                      "x-linked-size 2079503354 (< 5 GB limit), x-repo-commit = hub_revision",
        "robots_txt": "Hugging Face robots.txt checked 2026-12-17: "
                      "'User-agent: * / Allow: /'",
        "access": "public anonymous HTTPS download, no token, URL pinned to hub_revision",
        "download_started": read_text(DL_START),
        "download_finished": read_text(DL_END),
        "files": files,
        "note": "files were first saved to raw/ and moved (renamed, unchanged) to raw/openhands/ "
                "at 16:32 so that the T2 worker's README.md cannot overwrite them",
    }


def side_stats(path, side_of, side):
    t = pq.read_table(path, columns=ID_COLUMNS + ["src_row"], use_threads=False)
    repos = t.column("repo").to_pylist()
    bad_side = sum(1 for r in repos if side_of.get(r) != side)
    resolved = t.column("resolved").to_pylist()
    n = t.num_rows
    n_res = sum(1 for x in resolved if x == 1)
    n_unres = sum(1 for x in resolved if x == 0)
    exit_counts = collections.Counter(t.column("exit_status").to_pylist())
    stats = {
        "trajectories": n,
        "repos": len(set(repos)),
        "instances": len(set(t.column("instance_id").to_pylist())),
        "resolved": n_res,
        "unresolved": n_unres,
        "resolved_other": n - n_res - n_unres,
        "resolved_rate": round(n_res / n, 6) if n else None,
        "gen_tests_correct_nonnull": n - t.column("gen_tests_correct").null_count,
        "exit_status": dict(exit_counts.most_common()),
        "rows_on_wrong_side": bad_side,
    }
    keys = t.column("trajectory_id").to_pylist()
    src_rows = t.column("src_row").to_pylist()
    return stats, set(keys), set(src_rows), set(repos)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing existing outputs (refused by default to protect the seal)")
    args = ap.parse_args()

    raw = os.path.join(RAW_DIR, "trajectories.parquet")
    outs = [DEV_OUT, TEST_OUT, SPLIT_JSON, SEAL_JSON]
    existing = [p for p in outs if os.path.exists(p)]
    if existing and not args.overwrite:
        sys.exit(f"refusing to overwrite existing outputs: {existing} (use --overwrite)")

    started = now()
    sources = sources_record(raw)
    write_json(SOURCES_JSON, sources)
    pq_entry = sources["files"] [0]
    if not pq_entry.get("sha256_matches_hub"):
        sys.exit("trajectories.parquet sha256 does not match the Hub LFS sha256")

    # 1. Rule inputs: id columns only.
    ids = pq.read_table(raw, columns=["trajectory_id", "instance_id", "repo"], use_threads=False)
    tid = ids.column("trajectory_id").to_pylist()
    iid = ids.column("instance_id").to_pylist()
    repo = ids.column("repo").to_pylist()
    n_total = len(tid)
    checks = {
        "trajectory_id_unique": len(set(tid)) == n_total,
        "no_null_ids": all(x is not None for x in tid + iid + repo),
        "repo_equals_instance_prefix": True,
        "one_repo_per_instance": True,
    }
    inst_repo = {}
    for i, r in zip(iid, repo):
        m = INSTANCE_RE.match(i or "")
        if not m or m.group("prefix") != (r or "").replace("/", "__"):
            checks["repo_equals_instance_prefix"] = False
        if inst_repo.setdefault(i, r) != r:
            checks["one_repo_per_instance"] = False
    if not all(checks.values()):
        sys.exit(f"id checks failed: {checks}")

    repo_counts = collections.Counter(repo)
    frac = fractions.Fraction(DEV_FRACTION)
    ordered, side_of = assign_repos(repo_counts, SALT, frac)
    del ids, tid, iid

    # 2. Stream row groups into the two sides.
    pf = pq.ParquetFile(raw)
    schema = pf.schema_arrow.remove_metadata().append(pa.field("src_row", pa.int32()))
    writers = {}
    tmp_paths = {"dev": DEV_OUT + ".partial", "test": TEST_OUT + ".partial"}
    for side, p in tmp_paths.items():
        os.makedirs(os.path.dirname(p), exist_ok=True)
        writers[side] = pq.ParquetWriter(p, schema, compression="zstd", compression_level=3)
    offset = 0
    written = {"dev": 0, "test": 0}
    for g in range(pf.metadata.num_row_groups):
        tbl = pf.read_row_group(g, use_threads=False).replace_schema_metadata(None)
        n = tbl.num_rows
        tbl = tbl.append_column("src_row", pa.array(range(offset, offset + n), pa.int32()))
        is_dev = pa.array([side_of[r] == "dev" for r in tbl.column("repo").to_pylist()], pa.bool_())
        for side, mask in (("dev", is_dev), ("test", pc.invert(is_dev))):
            part = tbl.filter(mask)
            if part.num_rows:
                if not part.schema.equals(schema):
                    part = part.cast(schema)
                writers[side].write_table(part, row_group_size=ROW_GROUP_SIZE)
                written[side] += part.num_rows
            del part
        offset += n
        del tbl, is_dev
        print(f"row group {g + 1}/{pf.metadata.num_row_groups}: rows {offset}/{n_total}", flush=True)
    for w in writers.values():
        w.close()
    os.replace(tmp_paths["dev"], DEV_OUT)
    os.replace(tmp_paths["test"], TEST_OUT)

    # 3. Read back and check the partition.
    dev_stats, dev_keys, dev_rows, dev_repos = side_stats(DEV_OUT, side_of, "dev")
    test_stats, test_keys, test_rows, test_repos = side_stats(TEST_OUT, side_of, "test")
    all_keys = set(pq.read_table(raw, columns=["trajectory_id"]).column("trajectory_id").to_pylist())
    partition = {
        "keys_disjoint": not (dev_keys & test_keys),
        "repos_disjoint": not (dev_repos & test_repos),
        "keys_cover_source": (dev_keys | test_keys) == all_keys,
        "src_rows_cover_source": (dev_rows | test_rows) == set(range(n_total)),
        "counts_add_up": dev_stats["trajectories"] + test_stats["trajectories"] == n_total,
        "written_matches_readback": written == {"dev": dev_stats["trajectories"],
                                                "test": test_stats["trajectories"]},
        "no_row_on_wrong_side": dev_stats["rows_on_wrong_side"] == 0
                                and test_stats["rows_on_wrong_side"] == 0,
        "dev_at_least_fraction": dev_stats["trajectories"] >= frac * n_total,
    }
    if not all(partition.values()):
        sys.exit(f"partition checks failed: {partition}")

    # 4. Information only (does not change the split): repositories shared with
    #    the first push's SWE-agent dev half (the half used to choose settings).
    overlap = None
    if os.path.exists(PART1_DEV):
        p1 = set(pq.read_table(PART1_DEV, columns=["repo"]).column("repo").to_pylist())
        def shared(repos_side):
            return sorted(r for r in repos_side if r.replace("/", "__") in p1)
        sd, st = shared(dev_repos), shared(test_repos)
        overlap = {
            "part1_dev_parquet": PART1_DEV,
            "part1_dev_repos": len(p1),
            "match": "OH repo with '/' -> '__' equals the part-1 repo (instance_id prefix)",
            "oh_dev_repos_shared": len(sd),
            "oh_dev_trajectories_in_shared_repos": sum(repo_counts[r] for r in sd),
            "oh_test_repos_shared": len(st),
            "oh_test_trajectories_in_shared_repos": sum(repo_counts[r] for r in st),
            "oh_test_shared_repo_list": st,
        }

    finished = now()
    split_py = os.path.abspath(__file__)
    split = {
        "dataset": DATASET,
        "created": finished,
        "salt": SALT,
        "rule": {
            "unit": "repo field (checked: equals the instance_id prefix with '__' -> '/')",
            "order": "sha256(f'{repo}|{salt}') hex digest, ascending; tie -> repo name",
            "assign": f"walk the order; a repository goes to dev while dev holds fewer than "
                      f"{DEV_FRACTION} of all trajectories (the crossing repository goes to dev); "
                      f"all later repositories go to test",
        },
        "repo_order": [{"repo": r, "trajectories": repo_counts[r], "side": side_of[r]}
                       for r in ordered],
    }
    write_json(SPLIT_JSON, split)

    dev_summary = {
        "dataset": DATASET,
        "side": "OH-dev (reader-format adaptation only; not for choosing settings)",
        "path": DEV_OUT,
        "sha256": sha256_file(DEV_OUT),
        "bytes": os.path.getsize(DEV_OUT),
        "columns": {k: FIELDS[k] for k in [f.name for f in schema] if k in FIELDS},
        "counts": {k: v for k, v in dev_stats.items() if k != "rows_on_wrong_side"},
        "test_side_counts": {k: test_stats[k] for k in ("trajectories", "repos", "instances")},
        "seal": SEAL_JSON,
    }
    write_json(DEV_SUMMARY, dev_summary)

    seal = {
        "dataset": DATASET,
        "hub_revision": sources["hub_revision"],
        "started": started,
        "created": finished,
        "salt": SALT,
        "dev_fraction": DEV_FRACTION,
        "rule": split["rule"],
        "key": "trajectory_id (unique); added column src_row = row index in the source",
        "id_checks": checks,
        "partition_checks": partition,
        "sources": {"record": SOURCES_JSON, "sha256_sources_json": sha256_file(SOURCES_JSON),
                    "trajectories_parquet_sha256": pq_entry["sha256"],
                    "rows": n_total, "repos": len(repo_counts)},
        "build_t3_py": {"path": split_py, "sha256": sha256_file(split_py)},
        "split_json": {"path": SPLIT_JSON, "sha256": sha256_file(SPLIT_JSON)},
        "dev": dict(dev_stats, path=DEV_OUT, sha256=dev_summary["sha256"],
                    bytes=dev_summary["bytes"], summary=DEV_SUMMARY),
        "test": dict(test_stats, path=TEST_OUT, sha256=sha256_file(TEST_OUT),
                     bytes=os.path.getsize(TEST_OUT)),
        "total": {"trajectories": n_total, "repos": len(repo_counts),
                  "instances": dev_stats["instances"] + test_stats["instances"]},
        "info_overlap_with_part1_dev_repos": overlap,
        "fields": FIELDS,
        "parquet_write": {"compression": "zstd", "compression_level": 3,
                          "row_group_size": ROW_GROUP_SIZE, "pyarrow": pa.__version__},
    }
    write_json(SEAL_JSON, seal)
    print(json.dumps({
        "total": seal["total"],
        "dev": {k: dev_stats[k] for k in ("trajectories", "repos", "instances", "resolved", "unresolved")},
        "test": {k: test_stats[k] for k in ("trajectories", "repos", "instances")},
        "dev_bytes": seal["dev"] ["bytes"], "test_bytes": seal["test"] ["bytes"],
        "overlap_part1_dev": None if overlap is None else
        {k: v for k, v in overlap.items() if k.startswith("oh_") and not k.endswith("list")},
    }, indent=1))


if __name__ == "__main__":
    main()

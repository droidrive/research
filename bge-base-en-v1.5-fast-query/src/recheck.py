"""Recalculate quality, paired intervals and decisions from saved observations."""

import argparse
from collections import Counter
from itertools import combinations
import json
import math

import numpy as np

import inputs
from evaluate import DEV_INDEX, DEV_ORDER, DEV_PREP, DEV_RESULT, base, schedule
from inputs import CACHE, HERE, OUT, check, identity, read

TEST_ORDER = (*base.PUBLIC, "untrained_6", "student_6")
TEST_INDEX = CACHE / "test-documents.npy"
TEST_PREP = OUT / "test-prepare.json"
TEST_POOLS = CACHE / "test-pools.json"
TEST_RESULT = HERE / "test.json"
CLOCKS = ("wall_ns", "encode_ns", "cpu_ns")


def ndcg(grades, ranks):
    def dcg(values):
        return math.fsum(((1 << grade) - 1) / math.log2(position + 2)
                         for position, grade in enumerate(values[:10]))

    ideal = dcg(sorted(grades, reverse=True))
    return dcg([grades[row] for row in ranks]) / ideal if ideal else 0.0


def stats(samples):
    ordered = np.sort(samples[np.isfinite(samples)] / 1e6)
    if not len(ordered):
        return None
    middle = float(np.median(ordered))
    return {"count": len(ordered), "median_ms": middle,
            "p95_ms": float(ordered[math.ceil(0.95 * len(ordered)) - 1]),
            "mad_ms": float(np.median(np.abs(ordered - middle))),
            "sd_ms": float(np.std(ordered, ddof=1)) if len(ordered) > 1 else None}


def ci(samples):
    return {"ci95": np.quantile(samples, [0.025, 0.975], method="linear").tolist(),
            "se": float(np.std(samples, ddof=1))}


def gates(summary, pairwise, cosines, qdraw, failures, depth):
    student, untrained = f"student_{depth}", f"untrained_{depth}"
    tested = summary[student]
    cosine = None
    if all(summary[side] ["mean_cosine_to_teacher"] is not None for side in (student, untrained)):
        delta = cosines[student] - cosines[untrained]
        cosine = {"mean": float(delta.mean()), **ci(delta[qdraw].mean(axis=1))}
    checks = {"complete": not failures,
              "same_depth_cosine_gain_at_least_0.010": None if cosine is None else cosine["mean"] >= 0.010,
              "same_depth_cosine_lower_above_zero": None if cosine is None else cosine["ci95"] [0] > 0}
    ratios = {}
    for control in base.PUBLIC:
        other = summary[control]
        observed = pairwise[f"{control}/{student}"]
        speed = observed["wall_ns_ratio_first_over_second"]
        quality = observed["ndcg_second_minus_first"]
        a, b = tested["package_bytes"], other["package_bytes"]
        ratios[control] = a / b if a and b else None
        checks[control] = {
            "speed_ratio_at_least_registered_minimum": None if speed is None else speed["ratio"] >= base.LIMITS[control],
            "speed_ci_lower_above_one": None if speed is None else speed["ci95"] [0] > 1,
            "p95_no_increase": None if speed is None else
                tested["timing"] ["wall_ns"] ["p95_ms"] <= other["timing"] ["wall_ns"] ["p95_ms"],
            "ndcg_delta_at_least_minus_0.010": None if quality is None else quality["mean"] >= -0.010,
            "ndcg_ci_lower_at_least_minus_0.025": None if quality is None else quality["ci95"] [0] >= -0.025,
        }
        if control != "qdrant":
            ratio = ratios[control]
            checks[control] ["package_at_most_85_percent"] = None if ratio is None else ratio <= 0.85
    flags = [value for key, item in checks.items()
             for value in (item.values() if key in base.PUBLIC else (item,))]
    alternatives = {}
    for side, other in summary.items():
        if side == student:
            continue
        a, b = tested["timing"] ["wall_ns"], other["timing"] ["wall_ns"]
        s, t = tested["package_bytes"], other["package_bytes"]
        alternatives[side] = {
            "faster": bool(a and b and b["median_ms"] < a["median_ms"]),
            "smaller": bool(s and t and t < s),
            "higher_ndcg": bool(tested["measured"] and other["measured"] and other["ndcg_mean"] > tested["ndcg_mean"]),
        }
    return {"depth": depth, "passed": all(flag is True for flag in flags), "gates": checks, "package_ratios": ratios,
            "cosine_gain": cosine, "untrained_ranking_and_speed": pairwise[f"{untrained}/{student}"],
            "alternatives": alternatives}


def summarize(scope):
    if scope == "dev":
        questions, _, judgments, _ = base.data()
        rows = [(key, slots, grades) for (key, _, slots), (_, grades) in zip(questions, judgments)]
        order, n, index_path, prepared = DEV_ORDER, 512, DEV_INDEX, read(DEV_PREP)
        plan_path = OUT / "plan.json"
        allowed = (6, 8)
    else:
        rows = read(TEST_POOLS)["pools"]
        order, n, index_path, prepared = TEST_ORDER, 640, TEST_INDEX, read(TEST_PREP)
        plan_path = inputs.FREEZE
        allowed = (6,)
        check(identity(TEST_POOLS) == prepared["pool_file"], "saved test pool file identity")
    check(len(rows) == n and [row[0] for row in rows] == sorted({row[0] for row in rows}), "saved pool axis")
    raw_path, startup_path = OUT / f"{scope}-observations.jsonl", OUT / f"{scope}-startup.json"
    startup = read(startup_path)
    check(startup["plan"] == identity(plan_path) and startup["index"] == prepared["index"] == identity(index_path),
          "plan/index identity on read-back")
    index = np.load(index_path, mmap_mode="r", allow_pickle=False)
    norm_error = float(np.max(np.abs(np.linalg.norm(index, axis=1) - 1)))
    check(index.shape == tuple(prepared["spec"] ["shape"]) and index.dtype == np.float32
          and norm_error <= 2e-6, "saved index replay shape or normalization")
    for _, slots, grades in rows:
        check(slots == sorted(set(slots)) and len(slots) == len(grades) > 0
              and all(type(row) is int and 0 <= row < len(index) for row in slots)
              and all(type(grade) is int and grade >= 0 for grade in grades), "saved pool index/grade join")
    expected = [(phase, repeat, q, side) for phase, repeat, q, group in schedule(order, n) for side in group]
    expected_set = set(expected)
    data = {side: {"valid": Counter(), "ndcg": np.zeros(n), "vectors": np.full((n, base.DIM), np.nan, np.float32),
                   "timing": {clock: np.full((base.TIMED, base.PASSES), np.nan) for clock in CLOCKS}}
            for side in order}
    seen, observed, failures = set(), [], []
    max_score_error = 0.0
    with raw_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
                phase, repeat, q, side = key = tuple(row[field] for field in ("phase", "repeat", "q", "side"))
                check(key in expected_set and key not in seen, "duplicate or off-schedule observation")
                seen.add(key)
                observed.append(key)
                check("error" not in row, row.get("error"))
                scores = np.asarray(row["scores"], dtype=np.float32)
                slots, grades = rows[q] [1:]
                check(scores.shape == (len(slots),) and np.isfinite(scores).all(), "invalid ranking scores")
                ranks = sorted(range(len(slots)), key=lambda i: -float(scores[i]))
                check(ranks == row["ranks"], "stable rank replay")
                check(all(type(row[k]) is int and row[k] > 0 for k in CLOCKS)
                      and row["wall_ns"] >= row["encode_ns"], "invalid clocks")
                target = data[side]
                if phase == "quality":
                    vector = np.asarray(row["vector"], dtype=np.float32)
                    check(vector.shape == (base.DIM,) and abs(float(np.linalg.norm(vector)) - 1) <= 2e-6,
                          "invalid normalized query vector")
                    error = float(np.max(np.abs(index[slots] @ vector - scores)))
                    max_score_error = max(max_score_error, error)
                    check(error <= 2e-7, "query/document score replay")
                    target["vectors"] [q] = vector
                    target["ndcg"] [q] = ndcg(grades, ranks)
                if phase == "timed":
                    for clock, samples in target["timing"].items():
                        samples[q, repeat] = row[clock]
                target["valid"] [phase] += 1
            except (ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
                failures.append({"line": line_number, "error": base.exception(error)})
    for phase, repeat, q, side in sorted(expected_set - seen):
        failures.append({"phase": phase, "repeat": repeat, "q": q, "side": side, "error": "missing observation"})
    if observed != expected or "comparison_total" not in startup:
        failures.append({"error": "comparison observation order or completion record missing"})
    qdraw = np.random.default_rng(base.SEED).integers(0, n, size=(base.DRAWS, n))
    tdraw = np.random.default_rng(base.SEED).integers(0, base.TIMED, size=(base.DRAWS, base.TIMED))
    paired, summaries, boot, cosines = {}, {}, {}, {}
    phase_counts = {"warmup": base.WARM, "timed": base.TIMED * base.PASSES, "quality": n}
    teacher = data["teacher_fp32"] ["vectors"].astype(np.float64)
    for side, value in data.items():
        package = startup["sides"] [side].get("package")
        if package:
            check(package["bytes"] == sum(package["files"].values()), "package byte arithmetic")
        timing = value["timing"]
        measured = np.isfinite(value["vectors"]).all(axis=1) & np.isfinite(teacher).all(axis=1)
        cos = np.zeros(n)
        cos[measured] = np.sum(value["vectors"] [measured].astype(np.float64) * teacher[measured], axis=1)
        cosines[side] = cos
        summaries[side] = {
            "package_bytes": package["bytes"] if package else None, "valid": dict(value["valid"]),
            "failed": {phase: total - value["valid"] [phase] for phase, total in phase_counts.items()},
            "ndcg_mean": float(value["ndcg"].mean()), "quality_denominator": n,
            "measured": bool(value["valid"] ["quality"]),
            "timing": {key: stats(samples) for key, samples in timing.items()},
            "mean_cosine_to_teacher": float(cos.mean()) if measured.any() else None,
        }
        boot[side] = {}
        for clock in CLOCKS[:2]:
            samples = timing[clock]
            boot[side] [clock] = None if not np.isfinite(samples).all() else np.concatenate([
                np.median(samples[part].reshape(len(part), -1), axis=1) for part in np.array_split(tdraw, 100)])
    for first, second in combinations(order, 2):
        a, b = summaries[first], summaries[second]
        delta = data[second] ["ndcg"] - data[first] ["ndcg"]
        row = {"ndcg_second_minus_first": {"mean": float(delta.mean()), **ci(delta[qdraw].mean(axis=1))}
               if a["measured"] and b["measured"] else None}
        for clock in CLOCKS[:2]:
            x, y = boot[first] [clock], boot[second] [clock]
            row[f"{clock}_ratio_first_over_second"] = None if x is None or y is None else {
                "ratio": a["timing"] [clock] ["median_ms"] / b["timing"] [clock] ["median_ms"], **ci(x / y)}
        paired[f"{first}/{second}"] = row
    candidates = {f"student_{depth}": gates(summaries, paired, cosines, qdraw, failures, depth)
                  for depth in allowed}
    passing = [side for side in candidates if candidates[side] ["passed"]]
    chosen = min(passing, key=lambda side: (summaries[side] ["timing"] ["wall_ns"] ["median_ms"],
                                           -summaries[side] ["ndcg_mean"], candidates[side] ["depth"]), default=None)
    summary = {"method_order": list(order), "observations": len(seen), "expected_observations": len(expected),
               "failures": failures, "sides": summaries, "pairwise": paired, "candidates": candidates,
               "selected_for_development" if scope == "dev" else "passed_candidate": chosen}
    proof = {"observations": len(seen), "valid_quality_rows": sum(g["valid"] ["quality"] for g in data.values()),
             "max_score_absolute_error": max_score_error, "max_document_norm_error": norm_error,
             "pairwise_rows_checked": len(paired), "observed_order_complete": observed == expected}
    return summary, proof


def same(left, right, where):
    if isinstance(left, dict):
        check(left.keys() == right.keys(), f"summary keys: {where}")
        for key, value in left.items():
            same(value, right[key], f"{where}/{key}")
    elif isinstance(left, list):
        check(len(left) == len(right), f"summary length: {where}")
        for i, (a, b) in enumerate(zip(left, right)):
            same(a, b, f"{where}/{i}")
    elif isinstance(left, float):
        check(isinstance(right, (int, float)) and math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12),
              f"summary scalar: {where}")
    else:
        check(left == right, f"summary value: {where}")


def replay(scope):
    path = DEV_RESULT if scope == "dev" else TEST_RESULT
    calculated, proof = summarize(scope)
    saved = read(path)
    same(calculated, {key: saved[key] for key in calculated}, scope)
    proof.update({"result": identity(path), "failures": len(calculated["failures"])})
    base.write(OUT / f"{scope}-recheck.json", proof)
    print(f"{scope} recheck: {proof['observations']} observations, {proof['valid_quality_rows']} quality rows, "
          f"{proof['pairwise_rows_checked']} comparisons, {proof['failures']} failures", flush=True)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("dev", "test"))
    replay(parser.parse_args().scope)

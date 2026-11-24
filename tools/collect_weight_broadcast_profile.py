"""Validate complete trainer cohorts and summarize local framework timings."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

MARKER = "WEIGHT_BROADCAST_PROFILE_JSON"
TOP_LEVEL = ["cuda_drain", "cache_release", "sender.broadcast"]
PRE_BROADCAST = ["optimizer.step", "optimizer.zero_grad", "scheduler.step"]
MASTER_STAGES = [
    "sender.reset_step",
    "sender.publish_ready",
    "sender.wait_receiver_ready",
    "sender.publish_started",
    "sender.wait_master",
    "sender.transport",
    "sender.finish_cleanup",
]
WORKER_STAGES = ["sender.wait_master", "sender.transport"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def versions(value):
    first, last = value.split("-", 1)
    first, last = int(first), int(last)
    require(0 <= first <= last, "invalid version range")
    return set(range(first, last + 1))


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def interval(item):
    require(all(finite(item.get(key)) for key in ("start_s", "end_s", "duration_s")), "nonfinite interval")
    require(item["end_s"] >= item["start_s"] and item["duration_s"] >= 0, "negative interval")
    require(
        math.isclose(item["end_s"] - item["start_s"], item["duration_s"], rel_tol=1e-9, abs_tol=1e-7),
        "interval duration mismatch",
    )


def validate_record(record, ranks, expected_versions, transport, run_id):
    require(record.get("schema_version") == 2, "unsupported schema")
    require(record.get("component") == "integration.trainer_broadcast", "wrong component")
    require(record.get("role") == "trainer", "wrong role")
    require(record.get("clock") == "time.perf_counter", "wrong clock")
    require(record.get("status") == "completed", "failed or incomplete broadcast")
    require(record.get("transport") == transport and record.get("run_id") == run_id, "mixed run or transport")
    rank, version = record.get("rank"), record.get("version")
    require(type(rank) is int and 0 <= rank < ranks, "invalid rank")
    require(type(version) is int and version in expected_versions, "unexpected version")
    require(isinstance(record.get("hostname"), str) and record["hostname"], "missing hostname")
    require(type(record.get("pid")) is int and record["pid"] > 0, "invalid process identity")
    interval(record)
    require(record.get("broadcast_entry_s") == record["start_s"], "broadcast entry differs from timer start")
    preparation = record.get("pre_broadcast_spans")
    require(isinstance(preparation, list), "missing pre-broadcast spans")
    require([span.get("name") for span in preparation] == PRE_BROADCAST, "missing or reordered pre-broadcast stages")
    previous_end = None
    for span in preparation:
        interval(span)
        require(span["end_s"] <= record["start_s"], "pre-broadcast span overlaps broadcast")
        require(previous_end is None or previous_end <= span["start_s"], "overlapping pre-broadcast stages")
        previous_end = span["end_s"]
    metadata = record.get("process_metadata")
    require(isinstance(metadata, dict) and metadata.get("pid") == record["pid"], "missing process metadata")
    affinity = metadata.get("cpu_affinity")
    require(isinstance(affinity, list) and affinity, "missing CPU affinity")
    require(all(type(cpu) is int and cpu >= 0 for cpu in affinity), "invalid CPU affinity")
    require(affinity == sorted(set(affinity)), "invalid CPU affinity order")
    for key in ("torch_num_threads", "torch_num_interop_threads"):
        require(type(metadata.get(key)) is int and metadata[key] > 0, "invalid CPU thread count")
    require(metadata.get("sampled_once_after_broadcast") is True, "invalid metadata sampling scope")
    spans = record.get("spans")
    require(isinstance(spans, list), "missing spans")
    children = defaultdict(list)
    names = set()
    for index, span in enumerate(spans):
        require(type(span.get("span_id")) is int and span["span_id"] == index, "invalid span identity")
        parent_id = span.get("parent_span_id")
        require(parent_id is None or (type(parent_id) is int and 0 <= parent_id < index), "invalid parent")
        interval(span)
        parent = record if parent_id is None else spans[parent_id]
        require(parent["start_s"] <= span["start_s"] <= span["end_s"] <= parent["end_s"], "span outside parent")
        siblings = children[parent_id]
        require(not siblings or siblings[-1]["end_s"] <= span["start_s"], "overlapping sibling spans")
        siblings.append(span)
        name = span.get("name")
        require(isinstance(name, str) and name not in names, "duplicate or invalid stage")
        names.add(name)
    require([span["name"] for span in children[None]] == TOP_LEVEL, "missing or reordered framework stages")
    sender = next(span for span in spans if span["name"] == "sender.broadcast")
    required = MASTER_STAGES if rank == 0 else WORKER_STAGES
    require([span["name"] for span in children[sender["span_id"]]] == required, "missing or reordered sender stages")
    require(names == set(TOP_LEVEL + required), "unexpected nested stage")
    return rank, version


def stats(values):
    values = sorted(values)
    index = (len(values) - 1) * 0.95
    lower = math.floor(index)
    p95 = values[lower] + (values[math.ceil(index)] - values[lower]) * (index - lower)
    return dict(min_s=values[0], median_s=statistics.median(values), p95_s=p95, max_s=values[-1])


def collect(logs, output, *, ranks, expected_versions, warm_versions, transport, run_id):
    require(ranks > 0 and expected_versions and warm_versions <= expected_versions, "invalid cohort")
    require(warm_versions, "empty warm cohort")
    require(not output.exists(), "output already exists")
    paths = sorted(logs.glob("*.broadcast.log"))
    require(paths, "no framework profile files")
    identities, workers, values, sources = set(), defaultdict(set), defaultdict(list), []
    for path in paths:
        data = path.read_bytes()
        require(data.endswith(b"\n"), f"partial final record: {path}")
        for line in data.decode().splitlines():
            require(line.startswith(MARKER + " "), f"unexpected profile line: {path}")
            record = json.loads(line.removeprefix(MARKER + " "))
            rank, version = validate_record(record, ranks, expected_versions, transport, run_id)
            require((rank, version) not in identities, "duplicate rank/update record")
            identities.add((rank, version))
            workers[rank].add((record["hostname"], record["pid"]))
            values[version, "integration.trainer_broadcast"].append(record["duration_s"])
            if rank == 0:
                values[version, "integration.trainer_rank0_broadcast"].append(record["duration_s"])
            for span in record["spans"]:
                values[version, span["name"]].append(span["duration_s"])
            for span in record["pre_broadcast_spans"]:
                values[version, "pre_broadcast." + span["name"]].append(span["duration_s"])
        sources.append(dict(path=str(path.resolve()), bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    require(
        identities == {(rank, version) for rank in range(ranks) for version in expected_versions},
        "missing rank/update records",
    )
    require(all(len(worker) == 1 for worker in workers.values()), "worker changed during cohort")
    rows, warm = [], defaultdict(list)
    for (version, metric), samples in sorted(values.items()):
        expected = (
            1
            if metric in set(MASTER_STAGES) - set(WORKER_STAGES) or metric == "integration.trainer_rank0_broadcast"
            else ranks
        )
        require(len(samples) == expected, f"incomplete stage {metric}")
        row = dict(version=version, metric=metric, ranks=len(samples), **stats(samples))
        rows.append(row)
        if version in warm_versions:
            for rank_statistic in ("median_s", "max_s"):
                warm[metric, rank_statistic].append(row[rank_statistic])
    warm_rows = [
        dict(metric=metric, rank_statistic=statistic, updates=len(samples), **stats(samples))
        for (metric, statistic), samples in sorted(warm.items())
    ]
    require(all(row["updates"] == len(warm_versions) for row in warm_rows), "incomplete warm stage")
    output.mkdir(parents=True)
    for name, data in [("per-update.csv", rows), ("warm-summary.csv", warm_rows)]:
        with (output / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    validation = dict(
        status="PASS",
        run_id=run_id,
        transport=transport,
        ranks=ranks,
        versions=sorted(expected_versions),
        warm_versions=sorted(warm_versions),
        records=len(identities),
        inputs=sources,
        limits=[
            "Local trainer durations; no cross-host clock subtraction",
            "Existing time/broadcast_weights is rank 0, not maximum-rank duration",
            "Nested stages and independently aggregated rank statistics are nonadditive",
            "CUDA drain and transport wait include dependencies; neither is pure wire time",
            "pre_broadcast stages are excluded from time/broadcast_weights and all broadcast totals",
            "Optimizer timing is an opaque host call; no attribution to internal offload or individual kernels",
            "CPU affinity and thread settings are sampled once after the first broadcast, not each update",
        ],
    )
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    files = sorted(output.iterdir())
    (output / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in files)
    )
    return validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--versions", type=versions, required=True)
    parser.add_argument("--warm-versions", type=versions, required=True)
    parser.add_argument("--transport", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            collect(
                args.logs,
                args.output,
                ranks=args.ranks,
                expected_versions=args.versions,
                warm_versions=args.warm_versions,
                transport=args.transport,
                run_id=args.run_id,
            )
        )
    )

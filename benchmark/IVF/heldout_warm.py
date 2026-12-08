#!/usr/bin/env python3
"""Compare cold-start and same-process held-out-query warming of an existing IVF index."""
import argparse
import csv
import math
import os
from pathlib import Path
import random
import struct
import sys

from common import (
    affinity, digests, execute, finite, positive, query_truth_shapes, read_json,
    require, runtime_environment, values, write_json,
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--index-prefix", type=Path, required=True)
    p.add_argument("--query-file", type=Path, required=True)
    p.add_argument("--gt-file", type=Path, required=True)
    p.add_argument("--warmup-query-file", type=Path, required=True)
    p.add_argument("--data-type", choices=("uint8", "int8", "float"), default="uint8")
    p.add_argument("--nlist", type=positive, default=500000)
    p.add_argument("--nprobes", default="108,224")
    p.add_argument("--warmup-counts", default="0,10000")
    p.add_argument("--query-threads", type=positive, default=8)
    p.add_argument("--buffer-frames", type=positive, default=262144)
    p.add_argument("--memory-budget-gb", type=finite, default=96)
    p.add_argument("--repeats", type=positive, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout-s", type=finite, default=1800)
    p.add_argument("--cpus", help="Optional comma-separated CPU IDs, e.g. 0,1,2,3")
    p.add_argument("--drop-caches", action="store_true",
                   help="Linux: sync/drop_caches=3 before EACH process, including warm runs; requires sudo -n.")
    p.add_argument("--scope", required=True, help="Machine/drive label, e.g. r650_nvme")
    p.add_argument("--output", type=Path, required=True, help="New evidence directory; never overwritten.")
    return p


def matrix_shape(path, dtype):
    with path.open("rb") as stream:
        raw = stream.read(8)
    require(len(raw) == 8, f"Invalid vector header: {path}")
    rows, dim = struct.unpack("<II", raw)
    size = 4 if dtype == "float" else 1
    require(rows > 0 and dim > 0 and path.stat().st_size == 8 + rows * dim * size,
            f"Invalid vector shape/length: {path}")
    return rows, dim


def run_sweep(args):
    probes = values(args.nprobes, int, 1)
    counts = values(args.warmup_counts, int, 0)
    require(max(counts) <= 100000, "Warmup count exceeds 100000-query limit")
    require(max(probes) <= args.nlist, "nprobe exceeds nlist")
    require(len(probes) * len(counts) * args.repeats <= 4096, "More than 4096 trials")
    query_rows, dim = matrix_shape(args.query_file, args.data_type)
    warm_rows, warm_dim = matrix_shape(args.warmup_query_file, args.data_type)
    require(warm_dim == dim and max(counts) <= warm_rows, "Warmup shape/count mismatch")
    require(args.query_file.resolve() != args.warmup_query_file.resolve(),
            "Warmup and measured files must differ")
    query_truth_shapes(args.query_file, args.gt_file, args.data_type, dim, 10)
    require(args.driver.is_file() and os.access(args.driver, os.X_OK), "Missing executable driver")
    # All provenance reads happen BEFORE any trial's eviction. Native startup
    # still verifies/loads its immutable bundle after eviction in every arm.
    identities = digests({
        "driver": args.driver,
        "index_manifest": Path(str(args.index_prefix) + ".manifest"),
        "measured_queries": args.query_file,
        "measured_truth": args.gt_file,
        "warmup_queries": args.warmup_query_file,
        "orchestrator": Path(__file__).resolve(),
        "common": Path(__file__).with_name("common.py"),
    })
    cpu = affinity(args.cpus)
    schedule = [
        {"repeat": repeat, "nprobe": probe, "warmup_count": count}
        for repeat in range(1, args.repeats + 1) for probe in probes for count in counts
    ]
    # Pair conditions within each repeat/probe; alternate their order reproducibly.
    rng = random.Random(args.seed)
    for begin in range(0, len(schedule), len(counts)):
        block = schedule[begin:begin + len(counts)]
        rng.shuffle(block)
        schedule[begin:begin + len(counts)] = block
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "plan.json", {
        "kind": "ivf_heldout_application_warm",
        "settings": {key: str(value) if isinstance(value, Path) else value
                     for key, value in vars(args).items()},
        "identities": identities, "affinity": cpu,
        "runtime_environment": runtime_environment(), "schedule": schedule,
        "cache_policy": "evict_before_each_process" if args.drop_caches else "OS_cache_uncontrolled",
        "warming_policy": "same_index_and_buffer_pool_separate_worker_launch_no_reopen_no_preload",
        "warmup_source_provenance": "caller_supplied_file_distribution_and_training_exclusion_not_verified",
    })
    records = []
    for trial in schedule:
        probe, count = trial["nprobe"], trial["warmup_count"]
        work = args.output / f"r{trial['repeat']:02d}-np{probe}-warm{count}"
        work.mkdir()
        command = [
            str(args.driver.resolve()), "--validate_inputs", "0",
            "--index_prefix", str(args.index_prefix.resolve()),
            "--workload", "search_only", "--data_type", args.data_type,
            "--dim", str(dim), "--nlist", str(args.nlist),
            "--query_file", str(args.query_file.resolve()),
            "--gt_file", str(args.gt_file.resolve()),
            "--recall_at", "10", "--nprobe", str(probe),
            "--query_threads", str(args.query_threads),
            "--router_mode", "pca-refined", "--router_breadth", "128",
            "--router_rerank_factor", "3", "--rerank_factor", "3",
            "--buffer_frames", str(args.buffer_frames),
            "--memory_budget_gb", str(args.memory_budget_gb),
            "--warmup_queries", str(count),
            "--result_file", str((work / "result.json").resolve()),
        ]
        if count:
            command += ["--warmup_query_file", str(args.warmup_query_file.resolve())]
        write_json(work / "command.json", command)
        if args.drop_caches:
            execute(["sudo", "-n", "/bin/sh", "-c",
                     "sync && printf '3\\n' > /proc/sys/vm/drop_caches"],
                    work / "cache_drop.log", args.timeout_s, None)
        wall = execute(command, work / "run.log", args.timeout_s, args.cpus)
        record = read_json(work / "result.json")
        require(record.get("baseline") == "IVF" and record.get("phase") == "query"
                and record.get("workload") == "query", "Not an IVF query result")
        for key, expected in {
            "nlist": args.nlist, "nprobe": probe, "query_threads": args.query_threads,
            "query_count": query_rows, "explicit_warmup_query_count": count,
            "warmup_query_count_requested": count,
            "warmup_policy": "heldout_query_file_v1" if count else "none",
            "logical_fetch_stages": query_rows,
        }.items():
            require(record.get(key) == expected, f"Native result mismatch: {key}")
        require(math.isfinite(record["query_qps"]) and record["query_qps"] > 0
                and math.isfinite(record["recall"]) and 0 <= record["recall"] <= 100,
                "Invalid measured QPS/recall")
        for key in ("query_lat_p99_us", "heap_pages_read", "fetch_us_total",
                    "open_time_s", "warmup_time_s", "peak_process_rss_mb"):
            require(math.isfinite(record[key]) and record[key] >= 0,
                    f"Invalid measured metric: {key}")
        require(math.isfinite(record["query_time_s"]) and record["query_time_s"] > 0,
                "Invalid query timing")
        require(record["warmup_time_s"] > 0 if count else record["warmup_time_s"] == 0,
                "Warmup timing does not match the requested condition")
        records.append({
            "scope": args.scope, **trial,
            "cache_policy": "evict_before_process" if args.drop_caches else "uncontrolled",
            "qps": record["query_qps"], "recall_at_10": record["recall"] / 100,
            "p99_us": record["query_lat_p99_us"],
            "heap_pages_read": record["heap_pages_read"],
            "fetch_us_total": record["fetch_us_total"],
            "open_time_s": record["open_time_s"],
            "warmup_time_s": record["warmup_time_s"],
            "query_time_s": record["query_time_s"], "process_wall_s": wall,
            "peak_process_rss_mb": record["peak_process_rss_mb"],
            "result_file": str(work / "result.json"),
        })
        with (args.output / "results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(f"{args.scope}: nprobe={probe}, warmup={count}, "
              f"repeat={trial['repeat']}, QPS={record['query_qps']:.2f}", flush=True)
    return records


def main():
    args = parser().parse_args()
    require(sys.platform == "linux", "This experiment targets Linux")
    run_sweep(args)


if __name__ == "__main__":
    main()

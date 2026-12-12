#!/usr/bin/env python3
"""Prepare signed SPACEV100M inputs, then run SPFresh fully before IVF.

prepare downloads the original matrices when --source/--queries are omitted,
then prepares the full experiment directly; no pilot or test stage is required.
Compilation and installation remain operator actions. Run inside the operator's
resource scope. Completed native attempts can be rescored without replaying
epochs. Incomplete attempts are retained and retries start from the initial index.
SPFresh starts at fixed IRN 32; run --tune-spfresh opts into grid tuning.

Downloads use https://bigger-ann.s3.amazonaws.com/spacev-1b/ and resume .partial
files with curl. Existing final files are reused without hashing/redownloading.
Inputs must remain signed int8/100D: two little-endian uint32 header fields
(rows, dimensions), then row-major coordinates. See the local
docs/spacev100m-runbook.md for resumable downloads, installation and launch commands.
prepare samples disjoint 100M base/candidate pools, splits held-out queries,
writes the random-live replacement trace, and computes signed exact ground truth
and live-set recall thresholds; do not supply the public full-dataset GT.
"""

import argparse
import configparser
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import uuid

import numpy as np

from spacev_data import (
    exact_thresholds, gt_planes, header, live_masks, make_trace, materialize_pools,
    materialize_queries, matrix, neighbors, require, score,
)


PRESET = Path(__file__).with_name("spacev100m-preset.json")
DATASET_URL = "https://bigger-ann.s3.amazonaws.com/spacev-1b"
# SPTAG/SPFresh often log a failure and keep going (or exit 0), so the exit
# status alone misses them. Any of these lines fails the process immediately.
FATAL_LOG_MARKERS = ("Error in Put", "Too many open files", "Failed to load index",
                     "Selection ID NOT MATCH", "BuildSSDIndex Failed", "Cannot Load SSDIndex")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def replace_json(path, value):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write_json(temporary, value)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def task(root, name, operation, cleanup=False, *, recovered_attempt=None):
    directory = Path(root) / "tasks" / name
    done = directory / "done.json"
    if done.exists():
        return read_json(done)
    attempt = recovered_attempt or directory / ("attempt-" + uuid.uuid4().hex[:12])
    if recovered_attempt is None:
        attempt.mkdir(parents=True)
    state = "scoring_saved_attempt" if recovered_attempt else "running"
    print(json.dumps({"task": name, "state": state, "attempt": attempt.name}), file=sys.stderr, flush=True)
    try:
        result = operation(attempt)
        work = result.pop("_work", [])
        replace_json(done, result)
    except BaseException as error:
        failure = attempt / "failure.json"
        if not failure.exists():
            write_json(failure, {"error": str(error)})
        raise
    if cleanup:
        # Cleanup is best-effort after publication; failure here cannot lose results.
        for path in map(Path, work):
            try:
                if path.parent != attempt or path.name not in (
                        "work-index", "private.heap", "private.heap.pq.bin"):
                    raise ValueError("unexpected trial work path")
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
            except (OSError, ValueError) as error:
                print(f"{name}: cleanup of {path} failed: {error}", file=sys.stderr, flush=True)
    print(json.dumps({"task": name, "state": "done"}), file=sys.stderr, flush=True)
    return result


def kill_process(process):
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.kill()
    process.wait()


def evict_caches(config, directory):
    command = ["sh", "-c", "sync && printf '3\\n' > /proc/sys/vm/drop_caches"]
    if os.geteuid() != 0:
        command = ["sudo", "-n", *command]
    with (directory / "cache.log").open("xb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            require(process.wait(timeout=300) == 0, "post-READY cache eviction failed")
        except BaseException:
            kill_process(process)
            raise


def available_cpus():
    """Use the launcher's allowed CPUs, including taskset/cpuset restrictions."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return (getattr(os, "process_cpu_count", os.cpu_count)() or 1)


def build_allocation(config):
    """Resolve nproc in the construction allocation, not benchmark affinity."""
    affinity = (["taskset", "-c", config["build_cpus"]]
                if config.get("build_cpus") else [])
    env = os.environ.copy()
    # nproc honors these variables; inherited benchmark limits must not hide
    # CPUs explicitly allocated to construction.
    env.pop("OMP_NUM_THREADS", None)
    env.pop("OMP_THREAD_LIMIT", None)
    threads = int(subprocess.check_output(affinity + ["nproc"], env=env, text=True).strip())
    return affinity, threads


def run_process(command, directory, config, ready=False, blas_threads=1, worker_threads=None):
    """Continuously drain logs while waiting for READY or process completion."""
    resources = config["profile"]["resources"]
    # Query/update trajectories run to completion, including for old roots
    # that still contain native_timeout_s. Only startup and build/GT are timed.
    timeout = None if ready else resources["build_timeout_s"]
    env = os.environ.copy()
    threads = "1" if ready else str(
        available_cpus() if worker_threads is None else worker_threads)
    env.update(OMP_NUM_THREADS=threads, OMP_THREAD_LIMIT=threads,
               MKL_NUM_THREADS=str(blas_threads), OPENBLAS_NUM_THREADS=str(blas_threads))
    if worker_threads is not None:
        env.update(OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
    write_json(directory / "command.json", {"argv": list(map(str, command)), "timeout_s": timeout})
    process = subprocess.Popen(list(map(str, command)), stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", bufsize=1,
                               start_new_session=True, env=env)
    notifications = queue.Queue()

    def read_output():
        flagged = False
        try:
            with (directory / "stdout.log").open("x") as log:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    sys.stderr.write(line)
                    sys.stderr.flush()
                    if line.rstrip("\r\n") == "SPACEV_READY":
                        notifications.put(("ready", None))
                    marker = next((m for m in FATAL_LOG_MARKERS if m in line), None)
                    if marker and not flagged:
                        flagged = True
                        notifications.put(("error", RuntimeError(
                            f"process log reported '{marker}': {line.strip()[:300]}")))
            notifications.put(("eof", None))
        except BaseException as error:
            notifications.put(("error", error))

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    start, released = time.monotonic(), False

    def remaining():
        if ready and not released:
            return max(.001, start + resources["ready_timeout_s"] - time.monotonic())
        return None if timeout is None else max(.001, start + timeout - time.monotonic())

    try:
        while True:
            try:
                kind, error = notifications.get(timeout=remaining())
            except queue.Empty:
                raise TimeoutError("native READY deadline exceeded" if ready else
                                   "build/GT deadline exceeded")
            if kind == "error":
                raise error
            if kind == "eof":
                break
            require(ready and not released, "unexpected/duplicate SPACEV_READY")
            evict_caches(config, directory)
            process.stdin.write("START\n")
            process.stdin.flush()
            process.stdin.close()
            released = True
        code = process.wait(timeout=remaining())
        require(code == 0, f"native exit status {code}")
        require(not ready or released, "native exited without READY/START")
    except BaseException:
        kill_process(process)
        raise
    finally:
        reader.join(timeout=5)
        process.stdout.close()
        if not process.stdin.closed:
            process.stdin.close()


def tool_paths(args):
    ivf, sp, pq = args.ivf_build_dir.resolve(), args.spfresh_build_dir.resolve(), args.pq_build_dir.resolve()
    def pq_tool(name):
        return pq / name if (pq / name).is_file() else pq / "tests" / name
    return {"ivf_build": str(ivf / "tests/ivf_build"),
            "ivf_spacev": str(ivf / "tests/ivf_spacev"),
            "spfresh_spacev": str(sp / "bin/spfresh_spacev"),
            "ssdserving": str(sp / "bin/ssdserving"),
            "gt": str(args.gt_tool.resolve() if args.gt_tool else ivf / "tests/bufann_gt_computer"),
            "pq_pivots": str(pq_tool("build_pq_pivot_standalone")),
            "pq_codes": str(pq_tool("build_pq_codes_standalone"))}


def download_dataset(directory, name):
    """Keep large partial downloads resumable; never overwrite a final file."""
    path = Path(directory) / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        print(f"Downloading {name} to {path}", file=sys.stderr, flush=True)
        subprocess.run(["curl", "--fail", "--location", "--retry", "3",
                        "--continue-at", "-", "--output", str(partial),
                        f"{DATASET_URL}/{name}"], check=True)
        partial.rename(path)
    return path


def milestone_query_counts(workload):
    plan = workload.get("milestone_queries", {})
    require(isinstance(plan, dict), "milestone_queries must map epoch numbers to query counts")
    counts = {}
    for epoch, count in plan.items():
        require(isinstance(epoch, str) and re.fullmatch(r"[1-9][0-9]?|100", epoch)
                and type(count) is int and count > 0,
                "milestone_queries requires positive epochs and query counts")
        if int(epoch) <= workload["epochs"]:
            counts[int(epoch)] = count
    return dict(sorted(counts.items()))


def milestone_cohort(epoch):
    return f"milestone-{epoch:03d}"


def prepare_config(args):
    root = args.root.resolve()
    path = root / "experiment.json"
    config = read_json(path) if path.exists() else None
    profile = config["profile"] if config else read_json(PRESET)
    require(profile["dataset"]["base_count"] == profile["dataset"]["candidate_count"] == 100000000,
            "SpaceV100M requires two 100M pools")
    if config:
        require(args.gt_depth in (None, config["profile"]["gt_depth"]),
                "GT depth is frozen; use a fresh root with --inputs-from to deepen GT")
        for field in ("source", "queries"):
            value = getattr(args, field)
            require(value is None or str(value.resolve()) == config[field],
                    f"{field} differs from the prepared experiment")
        require(args.epochs in (None, config["profile"]["workload"]["epochs"]),
                "prepared horizon is frozen; use run --epochs to shorten execution")
        return config
    for field in ("ivf_build_dir", "spfresh_build_dir", "pq_build_dir"):
        require(getattr(args, field), f"--{field.replace('_', '-')} is required for a new root")
    tools = tool_paths(args)
    for tool in tools.values():
        require(Path(tool).is_file() and os.access(tool, os.X_OK), f"missing executable: {tool}")
    downloads = (args.download_dir or root.parent / "downloads").resolve()
    source = (args.source.resolve() if args.source else
              download_dataset(downloads, "base.1B.i8bin"))
    queries = (args.queries.resolve() if args.queries else
               download_dataset(downloads, "query.30K.i8bin"))
    n, dim = header(source)
    qn, qdim = header(queries)
    require(200000000 <= n <= 1999999998 and dim == qdim == 100 and qn >= 22000,
            "requires >=200M signed-int8 D100 source rows and >=22K independent queries")
    require(not os.path.samefile(source, queries), "queries must be independent of the source pool")
    root.parent.mkdir(parents=True, exist_ok=True)
    epochs = profile["workload"]["epochs"] if args.epochs is None else args.epochs
    require(1 <= epochs <= 100, "--epochs must be in [1,100]")
    profile["workload"]["epochs"] = epochs
    profile["workload"]["barriers"] = sorted(
        {b for b in profile["workload"]["barriers"] if b <= epochs} | {epochs})
    require(qn >= sum(profile["dataset"]["query_counts"].values())
            + sum(milestone_query_counts(profile["workload"]).values()),
            "not enough source query rows for all disjoint cohorts")
    profile["gt_depth"] = profile["gt_depth"] if args.gt_depth is None else args.gt_depth
    require(profile["gt_depth"] >= 10, "--gt-depth must be >=10")
    config = {"id": uuid.uuid4().hex[:12], "source": str(source), "queries": str(queries),
              "source_header": [n, dim], "query_header": [qn, qdim], "tools": tools,
              "profile": profile, "label": "spacev100m" if epochs == 100 else f"spacev100m-{epochs}-epochs"}
    if args.inputs_from:
        prior = args.inputs_from.resolve()
        old = read_json(prior / "experiment.json")
        require(old["source"] == str(source) and old["queries"] == str(queries)
                and old["profile"]["dataset"] == profile["dataset"], "shared inputs differ")
        config["inputs_from"] = str(prior)
    root.mkdir(exist_ok=True)
    write_json(path, config)
    return config


def build_ground_truth(attempt, shared, config):
    output = attempt / "union.gt.bin"
    # Use the full allowed CPU allocation for the single GT process.
    threads = available_cpus()
    run_process([config["tools"]["gt"], "--data_type", "int8",
                 "--base_file", Path(shared["inputs"]["path"]) / "combined.bin",
                 "--query_file", Path(shared["queries"]["path"]) / "all.bin",
                 "--K", config["profile"]["gt_depth"], "--gt_file", output,
                 "--num_threads", threads], attempt, config,
                blas_threads=threads, worker_threads=threads)
    return {"path": str(output)}


def prepare_milestones(root, config, shared, counts):
    identifier = hashlib.sha256(json.dumps(counts).encode("ascii")).hexdigest()[:12]

    def queries(attempt):
        output = attempt / "queries"
        used_rows = np.load(Path(shared["queries"]["path"]) / "source-rows.npy", allow_pickle=False)
        identity = materialize_queries(config["queries"], output,
                                       {milestone_cohort(e): n for e, n in counts.items()},
                                       config["profile"]["dataset"]["query_seed"], excluded_rows=used_rows)
        schedule = output / "schedule.tsv"
        with schedule.open("x", encoding="utf-8") as stream:
            for epoch in counts:
                path = (output / f"{milestone_cohort(epoch)}.bin").resolve()
                stream.write(f"{epoch}\t{json.dumps(str(path), ensure_ascii=False)}\n")
        return {"id": identifier, "path": str(output), "schedule": str(schedule),
                "identity": identity, "counts": {str(epoch): count for epoch, count in counts.items()}}

    cohorts = task(root, f"milestone-queries-{identifier}", queries)
    inputs = {**shared, "queries": cohorts}
    inputs["gt"] = task(root, f"milestone-gt-{identifier}",
                        lambda attempt: build_ground_truth(attempt, inputs, config))
    thresholds = task(root, f"milestone-thresholds-{identifier}",
                      lambda attempt: make_thresholds(attempt, inputs, config["profile"], milestones=counts))
    return {**cohorts, "thresholds": thresholds}


def prepare(root, config):
    profile = config["profile"]
    dataset, workload = profile["dataset"], profile["workload"]
    shared = {}
    # Older roots have no "order" and keep the uniform random pools and inserts.
    order = dataset.get("order", "uniform")
    prior = Path(config["inputs_from"]) if config.get("inputs_from") else None
    old = read_json(prior / "experiment.json") if prior else None
    trace_settings = {key: workload[key] for key in ("per_epoch", "epochs", "trace_seed")}
    for name in ("inputs", "queries", "trace"):
        if prior and (name != "trace" or all(old["profile"]["workload"].get(key) == value
                                             for key, value in trace_settings.items())):
            shared[name] = task(root, name, lambda _, name=name:
                                read_json(prior / "tasks" / name / "done.json"))
            continue
        def operation(attempt, name=name):
            output = attempt / name
            if name == "inputs":
                identity = materialize_pools(config["source"], output, dataset["base_count"],
                                             dataset["candidate_count"], dataset["sample_seed"],
                                             dataset["batch_rows"], order)
            elif name == "queries":
                identity = materialize_queries(config["queries"], output, dataset["query_counts"],
                                               dataset["query_seed"])
            else:
                identity = make_trace(output, dataset["base_count"], dataset["candidate_count"],
                                      workload["per_epoch"], workload["epochs"], workload["trace_seed"],
                                      order)
            return {"path": str(output), "identity": identity}
        shared[name] = task(root, name, operation)

    if (prior and old["profile"]["gt_depth"] == profile["gt_depth"]
            and (prior / "tasks/gt/done.json").exists()):
        shared["gt"] = task(root, "gt", lambda _: read_json(prior / "tasks/gt/done.json"))
    else:
        shared["gt"] = task(root, "gt", lambda attempt: build_ground_truth(attempt, shared, config))

    shared["thresholds"] = task(root, "thresholds",
                                lambda attempt: make_thresholds(attempt, shared, profile))
    counts = milestone_query_counts(workload)
    if counts:
        shared["milestones"] = prepare_milestones(root, config, shared, counts)
    return shared


def make_thresholds(attempt, shared, profile, known=None, *, milestones=None):
    """Reuse existing boundaries; a shortened run needs its own end boundary."""
    dataset, workload = profile["dataset"], profile["workload"]
    vectors = matrix(Path(shared["inputs"]["path"]) / "combined.bin")
    queries = matrix(Path(shared["queries"]["path"]) / "all.bin")
    ids, _ = gt_planes(shared["gt"]["path"], len(queries))
    paths = dict(known or {})
    last = max(milestones) if milestones is not None else workload["epochs"]
    for epoch, active in live_masks(shared["trace"]["path"], dataset["base_count"], len(vectors), last):
        if milestones is not None:
            cohorts = [milestone_cohort(epoch)] if epoch in milestones else []
        else:
            cohorts = ["tuning"] if epoch == 0 else []
            if epoch in workload["barriers"]:
                cohorts.append("replay")
            if epoch == workload["epochs"]:
                cohorts.append("end")
        for cohort in cohorts:
            key = f"{cohort}:{epoch}"
            if key in paths:
                continue
            info = shared["queries"]["identity"]["cohorts"][cohort]
            sl = slice(info["offset"], info["offset"] + info["count"])
            values = exact_thresholds(vectors, queries[sl], ids[sl], active)
            output = attempt / f"{cohort}-{epoch}.npy"
            np.save(output, values, allow_pickle=False)
            paths[key] = str(output)
    return paths


def run_horizon(config):
    """Shorten execution without rewriting the frozen inputs/trace or config."""
    epochs = config.get("run_epochs")
    if epochs is None:
        return config
    workload = config["profile"]["workload"]
    require(1 <= epochs <= workload["epochs"], "--epochs must be within the prepared horizon")
    if epochs == workload["epochs"]:
        return config
    result = copy.deepcopy(config)
    workload = result["profile"]["workload"]
    workload["epochs"] = epochs
    workload["barriers"] = sorted({b for b in workload["barriers"] if b <= epochs} | {0, epochs})
    result["label"] = f"spacev100m-{epochs}-epochs"
    return result


def ini_config():
    result = configparser.ConfigParser(interpolation=None)
    result.optionxform = str
    return result


def write_ini(path, config):
    with path.open("x") as stream:
        config.write(stream, space_around_delimiters=False)


def spfresh_build_ini(index, base, threads, exclude_head=True, posting_pages=4):
    config = ini_config()
    threads = str(threads)
    config.read_dict({
        "Base": {"ValueType": "Int8", "DistCalcMethod": "L2", "IndexAlgoType": "BKT",
                 "Dim": "100", "VectorPath": str(base), "VectorType": "DEFAULT",
                 "VectorSize": "100000000", "QueryPath": "", "QueryType": "DEFAULT",
                 "WarmupPath": "", "WarmupType": "DEFAULT", "TruthPath": "",
                 "TruthType": "DEFAULT", "GenerateTruth": "false",
                 "IndexDirectory": str(index), "HeadIndexFolder": "head_index",
                 "DeletedIDs": str(index / "DeletedIDs.bin")},
        "SelectHead": {"isExecute": "true", "TreeNumber": "1", "BKTKmeansK": "32",
                       "BKTLeafSize": "8", "SamplesNumber": "1000", "NumberOfThreads": threads,
                       "SelectThreshold": "12", "SplitFactor": "6", "SplitThreshold": "25", "Ratio": "0.1"},
        "BuildHead": {"isExecute": "true", "NeighborhoodSize": "32", "TPTNumber": "32",
                      "TPTLeafSize": "2000", "MaxCheck": "16324", "MaxCheckForRefineGraph": "16324",
                      "RefineIterations": "3", "NumberOfThreads": threads},
        "BuildSSDIndex": {"isExecute": "true", "BuildSsdIndex": "true", "InternalResultNum": "64",
                          "ReplicaCount": "8", "PostingPageLimit": str(posting_pages),
                          "UseDirectIO": "false", "NumberOfThreads": threads,
                          "MaxCheck": "4096", "TmpDir": str(index / "tmp"), "UseKV": "true",
                          "SsdInfoFile": str(index / "SsdInfoFile"), "SSDIndex": "SPTAGFullList.bin",
                           "LogFile": str(index / "ssd_build.log"), "ExcludeHead": str(exclude_head).lower(),
                          "KVPath": str(index / "KVDatabase")},
        "SearchSSDIndex": {"isExecute": "false"}})
    return config


def merge_spfresh_loader(build_ini, head_loader, output):
    build, head, merged = ini_config(), ini_config(), ini_config()
    build.read(build_ini)
    require(head.read(head_loader), "SPFresh did not produce head_index/indexloader.ini")
    merged["Index"] = {"IndexAlgoType": "SPANN", "ValueType": "Int8"}
    for section in ("Base", "SelectHead", "BuildHead", "BuildSSDIndex"):
        merged[section] = dict(build[section])
    for key, value in head["Index"].items():
        if key not in ("IndexAlgoType", "ValueType"):
            merged["BuildHead"][key] = value
    write_ini(output, merged)


def copy_spfresh(source, destination):
    source, destination = Path(source), Path(destination)
        # Copy-on-write where the filesystem supports it, otherwise a normal copy.
    # -L dereferences like copytree; a copied .spacev-trial marker is overwritten below.
    copied = subprocess.run(["cp", "-R", "-L", "--reflink=auto", f"{source}/.", str(destination)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    require(copied.returncode == 0, f"SPFresh trial copy failed: {copied.stderr.strip()[:500]}")
    for path in destination.rglob("*.ini"):
        path.write_text(path.read_text().replace(str(source), str(destination)))
    (destination / ".spacev-trial").write_text(str(destination.parent.resolve()) + "\n")
    return destination


def build_spfresh(root, config, shared, exclude_head=True, head_build=None):
    def operation(attempt):
        affinity, threads = build_allocation(config)
        index = attempt / "index"
        index.mkdir()
        (index / "tmp").mkdir()
        ini = index / "build.ini"
        # Older roots have no posting_page_limit and keep the original 4 pages.
        posting_pages = config["profile"]["spfresh"].get("posting_page_limit", 4)
        settings = spfresh_build_ini(index, Path(shared["inputs"]["path"]) / "base.bin",
                                     threads, exclude_head, posting_pages)
        if head_build is not None:
            # Use the exact same immutable routing graph, but build independent
            # postings: ExcludeHead changes which source rows go into the SSD.
            source = Path(head_build["index"])
            shutil.copytree(source / "head_index", index / "head_index")
            for path in (index / "head_index").rglob("*.ini"):
                path.write_text(path.read_text().replace(str(source), str(index)))
            settings["SelectHead"]["isExecute"] = "false"
            settings["BuildHead"]["isExecute"] = "false"
        write_ini(ini, settings)
        run_process(affinity + [config["tools"]["ssdserving"], ini], attempt, config,
                    worker_threads=threads)
        merge_spfresh_loader(ini, index / "head_index/indexloader.ini", index / "indexloader.ini")
        with (index / "SsdInfoFile").open("rb") as stream:
            postings, columns = struct.unpack("<II", stream.read(8))
        return {"index": str(index), "engine": "spfresh", "actual_postings": postings,
                "posting_page_limit": posting_pages,
                "posting_info_columns": columns, "target_head_ratio": .1,
                "build_threads": threads, "exclude_head": exclude_head,
                "head_index_from": head_build["index"] if head_build is not None else None}
    name = "spfresh-build" if exclude_head else "spfresh-build-excludehead-false"
    result = task(root, name, operation)
    # Older completed builds were always ExcludeHead=true. Preserve their
    # marker/artifacts while exposing that identity to new trial dispatch.
    require(result.get("exclude_head", True) == exclude_head, "SPFresh build ExcludeHead mismatch")
    return {**result, "exclude_head": exclude_head}


def ivf_build_settings(nlist, threads):
    return {"nlist": nlist, "sample_rate": 1, "max_reps": 10, "seed": 0,
            "build_threads": threads,
            "memory_budget_gb": 96, "page_size": 4096, "buffer_frames": 262144,
            "router_degree": 16, "construction_breadth": 200, "query_breadth": 128,
            "insert_breadth": 64, "router_seed": 100, "optimized_modes": 1, "refine_ef": 128,
            "pca_variance": .95, "routing_work_limit": 10000000000, "trainer_mode": "lv-plus",
            "init": "random_partition", "training_breadth": 64, "training_rerank_factor": 3,
            "training_refine_breadth": 128, "router_mode": "pca-refined", "router_rerank_factor": 3}


def build_pq(root, config, shared):
    def pivots(attempt):
        prefix = attempt / "pq64"
        run_process([config["tools"]["pq_pivots"], "int8",
                     Path(shared["inputs"]["path"]) / "base.bin", prefix, 64], attempt, config)
        return {"prefix": str(prefix)}
    pivot = task(root, "pq-pivots", pivots)
    def codes(attempt):
        source = Path(pivot["prefix"])
        for path in source.parent.glob(source.name + "*"):
            shutil.copyfile(path, attempt / path.name)
        prefix = attempt / "pq64"
        run_process([config["tools"]["pq_codes"], "int8",
                     Path(shared["inputs"]["path"]) / "combined.bin", prefix, 64, 200000000],
                    attempt, config)
        return {"prefix": str(prefix)}
    return task(root, "pq-codes", codes)


def build_ivf(root, config, shared, pq, nlist):
    def operation(attempt):
        # Construction has its own CPU allocation, independent of the smaller
        # affinity/worker counts used to measure queries and replacements.
        affinity, threads = build_allocation(config)
        prefix = attempt / "index"
        command = affinity + [config["tools"]["ivf_build"], "--validate_inputs", 0, "--data_type", "int8",
                   "--metric", "l2", "--dim", 100, "--base_count", 100000000,
                   "--data_file", Path(shared["inputs"]["path"]) / "combined.bin",
                   "--pq_prefix", pq["prefix"], "--index_prefix", prefix]
        for key, value in ivf_build_settings(nlist, threads).items():
            command.extend(("--" + key, value))
        run_process(command, attempt, config, worker_threads=threads)
        return {"index": str(prefix), "engine": "ivf", "nlist": nlist,
                "build_threads": threads}
    return task(root, f"ivf-{nlist}-build", operation)


def require_native_completion(native, mode):
    complete = read_json(native / "complete.json")
    require(isinstance(complete, dict) and complete.get("version") == 1 and complete.get("mode") == mode,
            "native run incomplete")


def collect_native(native, mode, static_cohort, shared, config, metadata):
    require_native_completion(native, mode)
    profile = config["profile"]
    dataset, workload = profile["dataset"], profile["workload"]
    milestones = shared.get("milestones", {})
    milestone_counts = milestones.get("counts", {})
    expected = []
    if mode == "static":
        expected.append(("query", "static", 0))
    else:
        if mode == "replay":
            expected.append(("query", "replay", 0))
        for epoch in range(1, workload["epochs"] + 1):
            expected.append(("mixed", None, epoch))
            if str(epoch) in milestone_counts:
                expected.append(("query", "milestone", epoch))
            if mode == "replay" and epoch in workload["barriers"]:
                expected.append(("query", "replay", epoch))
        expected.append(("query", "end", workload["epochs"]))
    events, issues = {}, []
    try:
        lines = (native / "events.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as error:
        lines = []
        issues.append(str(error))
    for line_number, line in enumerate(lines, 1):
        try:
            record = json.loads(line, parse_constant=lambda _: None)
            key = (record["kind"], record.get("cohort"), record["epoch"])
            require(key in expected and key not in events, "unexpected or duplicate event")
            events[key] = record
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            issues.append(f"event line {line_number}: {error}")
    if list(events) != [key for key in expected if key in events]:
        issues.append("native events out of order")

    records = []
    vectors, mask_epoch = None, -1
    for kind, native_cohort, epoch in expected:
        record = events.get((kind, native_cohort, epoch))
        if record is None:
            record = {"kind": kind, "cohort": native_cohort, "epoch": epoch,
                      "measurement_error": "missing native event"}
        if kind == "mixed":
            if not record.get("measurement_error") and (
                    record.get("insert_count") != workload["per_epoch"]
                    or record.get("delete_count") != workload["per_epoch"]
                    or record.get("live_count") != dataset["base_count"]):
                record["measurement_error"] = "native mutation counts mismatch"
        else:
            if native_cohort == "milestone":
                cohort = milestone_cohort(epoch)
            else:
                cohort = static_cohort if native_cohort == "static" else native_cohort
            record.update(scored_cohort=cohort, scoring_status="unavailable")
            try:
                if native_cohort == "milestone":
                    count = milestone_counts[str(epoch)]
                    query_dir, thresholds = milestones["path"], milestones["thresholds"]
                else:
                    count = dataset["query_counts"][cohort]
                    query_dir, thresholds = shared["queries"]["path"], shared["thresholds"]
                require(record.get("query_count") == count,
                        record.get("measurement_error", "query count mismatch"))
                if vectors is None:
                    trace = shared["trace"]["path"]
                    vectors = matrix(Path(shared["inputs"]["path"]) / "combined.bin")
                    masks = live_masks(trace, dataset["base_count"], len(vectors), workload["epochs"])
                while mask_epoch < epoch:
                    state = next(masks, None)
                    require(state is not None, f"live trace has no state at epoch {epoch}")
                    mask_epoch, active = state
                query = matrix(Path(query_dir) / f"{cohort}.bin")
                name = record["neighbors"]
                require(Path(name).name == name, "invalid neighbor artifact path")
                ids, distances = neighbors(native / name, len(query))
                threshold = np.load(thresholds[f"{cohort}:{epoch}"], allow_pickle=False)
                diagnostics = {}
                recall = score(vectors, query, ids, distances, threshold, active, diagnostics=diagnostics)
                record.update(diagnostics, recall_at_10=recall,
                              scoring_status="degraded" if any(diagnostics.values()) else "ok")
                if native_cohort in ("replay", "end", "milestone"):
                    record[native_cohort + "_recall_at_10"] = recall
            except Exception as error:
                # Keep measurements and other checkpoints even if this recall
                # cannot be computed. Missing evidence is not a recall of zero.
                record["scoring_error"] = f"{type(error).__name__}: {error}"
        record.update(metadata)
        record.update(experiment_id=config["id"], label=config["label"],
                      replacement_fraction=epoch * workload["per_epoch"] / dataset["base_count"])
        records.append(record)
    if issues:
        records[0]["collection_error"] = "; ".join(issues)
    return records


def query_workers(config):
    if config.get("table3_workers"):
        return 8
    return config["profile"].get("resources", {}).get("query_threads", 2)


def update_workers(config, engine, *, updates=True):
    # Table 3 specifies aggregate counts, not this adapter's pool allocation.
    insert, delete, append, reassign = (3, 1, 1, 2) if config.get("table3_workers") else (1, 1, 1, 1)
    if engine != "spfresh":
        # Keep one deletion worker and give the rest of the matched budget
        # to IVF's synchronous insertion path (it has no separate update pools).
        insert, append, reassign = insert + append + reassign, 0, 0
    elif updates:
        # ReassignAsync submits to the append/split pool. Keep static argv
        # stable for recovery; the index doesn't start either pool in static mode.
        append, reassign = append + reassign, 0
    return {"insert_threads": insert, "delete_threads": delete,
            "append_threads": append, "reassign_threads": reassign}


def trial_group(config, build, *, updates=False):
    engine = build["engine"]
    group = "spfresh" if engine == "spfresh" else f"ivf-{build['nlist']}"
    if engine == "spfresh" and not build.get("exclude_head", True):
        group += "-excludehead-false"
    workers = query_workers(config)
    if workers != 2:
        group += f"-{workers}search"
    pools = update_workers(config, engine, updates=updates)
    if engine == "spfresh" and (pools["append_threads"], pools["reassign_threads"]) != (1, 1):
        group += f"-a{pools['append_threads']}-r{pools['reassign_threads']}"
    return group


def trial_metadata(config, build, effort, phase, repeat, configuration_id, workers, pools, runtime_pages):
    spfresh = build["engine"] == "spfresh"
    foreground = pools["insert_threads"] + pools["delete_threads"]
    workload = config["profile"]["workload"]
    return {
        "engine": build["engine"], "nlist": build.get("nlist"), "effort": effort,
        "actual_postings": build.get("actual_postings"), "target_head_ratio": build.get("target_head_ratio"),
        "exclude_head": build.get("exclude_head", True) if spfresh else None,
        "query_threads": workers, **pools, "mutation_threads": foreground,
        "update_threads": sum(pools.values()),
        "reassign_pool": "shared" if spfresh and phase == "updates" and pools["reassign_threads"] == 0 else None,
        "worker_profile": "table3" if config.get("table3_workers") else "matched-default",
        "trajectory_epochs": workload["epochs"] if phase == "updates" else 0,
        "update_rate_target": float(workload.get("update_rate", 0)),
        "posting_page_limit": build.get("posting_page_limit", 4) if spfresh else None,
        "runtime_posting_page_limit": runtime_pages,
        "phase": phase, "repeat": repeat, "configuration_id": configuration_id,
    }


def finish_trial(attempt, mode, cohort, shared, config, metadata, *, recovered=False):
    native = attempt / "native"
    rows = collect_native(native, mode, cohort, shared, config, {**metadata, "artifacts": str(native)})
    result = {"rows": rows, "effort": metadata["effort"]}
    if recovered:
        result["recovered_from"] = str(attempt)
    try:
        replace_json(attempt / "metrics.json", rows)
    except OSError as error:
        # The task marker and CSV can still be writable if this attempt is not.
        rows.append({**metadata, "artifacts": str(native), "collection_error": f"metrics.json: {error}"})
    if any(row.get("scoring_status") == "unavailable" or row.get("measurement_error")
           or row.get("collection_error") for row in rows):
        print(f"{attempt.parent.name}: saved measurements with collection issues; see results.csv",
              file=sys.stderr, flush=True)
    else:
        names = ("work-index",) if metadata["engine"] == "spfresh" else ("private.heap", "private.heap.pq.bin")
        result["_work"] = [str(attempt / name) for name in names]
    return result


def completed_attempts(directory):
    attempts = (marker.parent.parent for marker in directory.glob("attempt-*/native/complete.json"))
    return sorted(attempts, key=lambda attempt: attempt.stat().st_mtime_ns, reverse=True)


def saved_argv(attempt):
    return read_json(attempt / "command.json")["argv"]


def trial(root, config, shared, build, effort, phase, repeat=0, cleanup=False, *, runtime_pages=None):
    engine = build["engine"]
    updates = phase == "updates"
    group = trial_group(config, build, updates=updates)
    workers = query_workers(config)
    mode = "replay" if updates else "static"
    cohort = "tuning" if phase == "tuning" else "replay"
    pools = update_workers(config, engine, updates=updates)
    foreground = pools["insert_threads"] + pools["delete_threads"]
    # Foreground allocation cannot affect static trials. Reuse their tuning,
    # but never reuse legacy 1+1 trajectories under the new matched budgets.
    worker_suffix = (f"-i{pools['insert_threads']}-d{pools['delete_threads']}"
                     if mode == "replay" and foreground != 2 else "")
    build_pages = build.get("posting_page_limit", 4) if engine == "spfresh" else None
    if runtime_pages is None:
        runtime_pages = build_pages
    runtime_suffix = f"-runpages{runtime_pages}" if runtime_pages != build_pages else ""
    profile = config["profile"]
    epochs = profile["workload"]["epochs"]
    milestones = shared.get("milestones", {})
    use_milestones = mode == "replay" and any(int(epoch) <= epochs for epoch in milestones.get("counts", {}))
    milestone_suffix = f"-milestones{milestones['id']}" if use_milestones else ""
    # The added queries can warm later epochs, so this is a separate trajectory.
    suffix = f"-{epochs}epochs" if mode == "replay" and epochs != 100 else ""
    settings_suffix = worker_suffix + runtime_suffix + milestone_suffix
    name = f"{group}-{effort}-{phase}-{repeat}{suffix}{settings_suffix}"
    directory = Path(root) / "tasks" / name
    metadata = trial_metadata(config, build, effort, phase, repeat, f"{group}-{effort}{settings_suffix}",
                              workers, pools, runtime_pages)
    update_rate = metadata["update_rate_target"]
    trace_schedule = Path(shared["trace"]["path"]) / "schedule.tsv"

    def command_for(attempt):
        index = attempt / "work-index" if engine == "spfresh" else build["index"]
        native = attempt / "native"
        schedule = attempt / "schedule.tsv" if mode == "replay" else trace_schedule
        command = [config["tools"][engine + "_spacev"], "--mode", mode, "--index", index,
                   "--source", Path(shared["inputs"]["path"]) / "combined.bin",
                   "--query", Path(shared["queries"]["path"]) / f"{cohort}.bin",
                   "--end-query", Path(shared["queries"]["path"]) / "end.bin",
                   "--schedule", schedule,
                   "--barriers", ",".join(map(str, profile["workload"]["barriers"])),
                   "--base-count", 100000000, "--effort", effort, "--output", native,
                   "--query-threads", workers,
                   "--insert-threads", pools["insert_threads"], "--delete-threads", pools["delete_threads"],
                   "--budget-gb", 90, "--buffer-frames", 262144,
                   # Fixed replacement rate for both engines (0 = unthrottled, as in
                   # older roots) and a progress line every progress_s seconds.
                   "--update-rate", update_rate,
                   "--progress-s", profile["resources"].get("progress_s", 60)]
        if use_milestones:
            command.extend(("--milestone-queries", milestones["schedule"]))
        if engine == "spfresh":
            command.extend(("--append-threads", pools["append_threads"],
                            "--reassign-threads", pools["reassign_threads"],
                            "--posting-pages", runtime_pages))
        return command

    recovered_attempt = None
    if not (directory / "done.json").exists():
        for attempt in completed_attempts(directory):
            try:
                if saved_argv(attempt) == list(map(str, command_for(attempt))):
                    require_native_completion(attempt / "native", mode)
                    recovered_attempt = attempt
                    break
            except (OSError, ValueError, KeyError) as error:
                print(f"{name}: cannot reuse saved attempt {attempt.name}: {error}", file=sys.stderr)

    def operation(attempt):
        if recovered_attempt is None:
            require(math.isfinite(update_rate) and update_rate >= 0, "workload.update_rate must be finite and >= 0")
            if engine == "spfresh":
                copy_spfresh(build["index"], attempt / "work-index")
            if mode == "replay":
                # Keep the saved full trace intact; native consumes its prefix.
                lines = trace_schedule.read_text().splitlines(keepends=True)
                (attempt / "schedule.tsv").write_text("".join(lines[:epochs]))
            run_process(command_for(attempt), attempt, config, ready=True)
        return finish_trial(attempt, mode, cohort, shared, config, metadata, recovered=recovered_attempt is not None)

    result = task(root, name, operation, cleanup, recovered_attempt=recovered_attempt)
    export_results(root)
    return result


def select_points(points, targets):
    selected, missed = {}, []
    measured = [(point, point["rows"][0]) for point in points if point.get("rows")]
    for target in targets:
        eligible = [(point, row["query_qps"]) for point, row in measured
                    if row.get("scoring_status") != "unavailable"
                    and isinstance(row.get("recall_at_10"), (int, float)) and row["recall_at_10"] >= target
                    and isinstance(row.get("query_qps"), (int, float)) and math.isfinite(row["query_qps"])]
        if eligible:
            best, _ = max(eligible, key=lambda point: point[1])
            selected.setdefault(best["effort"], []).append(target)
        else:
            missed.append(target)
    return {"selected": [{"effort": e, "targets": t} for e, t in selected.items()], "missed": missed}


def run_engine(root, config, shared, build, grid, cleanup):
    group = trial_group(config, build)
    spfresh = build["engine"] == "spfresh"
    update_page_limits = [None]
    if spfresh:
        build_pages = build.get("posting_page_limit", 4)
        settings = config["profile"].get("spfresh", {})
        default_runtime_pages = 5 if build_pages == 4 else build_pages
        update_page_limits = settings.get("runtime_posting_page_limits", [default_runtime_pages])
        require(isinstance(update_page_limits, list) and update_page_limits
                and all(type(pages) is int and build_pages <= pages <= 64 for pages in update_page_limits),
                f"SPFresh runtime posting-page limits must be a nonempty list of integers from {build_pages} to 64")
    if spfresh and not config.get("tune_spfresh"):
        # Prior tuning supplies a starting setting; validation measures its recall.
        selection = {"selected": [{"effort": 32}], "source": "fixed-initial"}
    else:
        points = [trial(root, config, shared, build, e, "tuning", cleanup=cleanup) for e in grid]
        selection = select_points(points, config["profile"]["selection"]["targets"])
        if selection["missed"]:
            print(f"{group}: missed recall targets {selection['missed']}", file=sys.stderr, flush=True)
    report = Path(root) / "tasks" / group / "selection.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(selection, separators=(",", ":")) + "\n")
    selected = selection["selected"]
    for repeat in range(1, config["profile"]["selection"]["validation_repeats"] + 1):
        for item in (selected if repeat % 2 else list(reversed(selected))):
            trial(root, config, shared, build, item["effort"], "validation", repeat, cleanup)
    for item in selected:
        for pages in dict.fromkeys(update_page_limits):
            trial(root, config, shared, build, item["effort"], "updates", cleanup=cleanup,
                  runtime_pages=pages)


def run_all(root, config, cleanup=False):
    effective = run_horizon(config)
    # Prepare against the original config so cached inputs remain valid for
    # resuming its full horizon later. Only missing shortened-run GT boundaries
    # are derived below; no union GT or index is rebuilt.
    shared = prepare(root, config)
    if effective is not config:
        known = shared["thresholds"]
        thresholds = task(root, f"thresholds-{effective['profile']['workload']['epochs']}epochs",
                          lambda attempt: make_thresholds(attempt, shared, effective["profile"], known))
        shared = {**shared, "thresholds": thresholds}
    config = effective
    sp = build_spfresh(root, config, shared)
    run_engine(root, config, shared, sp, config["profile"]["spfresh"]["irns"], cleanup)
    sp_including_head = build_spfresh(root, config, shared, exclude_head=False, head_build=sp)
    run_engine(root, config, shared, sp_including_head, config["profile"]["spfresh"]["irns"], cleanup)
    pq = build_pq(root, config, shared)
    for nlist, grid in config["profile"]["ivf"]["grids"].items():
        build = build_ivf(root, config, shared, pq, int(nlist))
        run_engine(root, config, shared, build, grid, cleanup)


def recover_attempt(root, config, attempt):
    """Reconstruct a legacy trial from its exact recorded launch and prepared inputs."""
    name = attempt.parent.name
    match = re.fullmatch(r"(spfresh[0-9a-z-]*|ivf-\d[0-9a-z-]*)-(\d+)-(tuning|validation|updates)-(\d+)"
                         r"(?:-(\d+)epochs)?((?:-[0-9a-z]+)*)", name)
    require(match is not None, f"unrecognized trial task: {name}")
    group, effort, phase, repeat, epochs, suffix = match.groups()
    argv = saved_argv(attempt)
    require(len(argv) % 2 == 1, "malformed saved native command")
    args = dict(zip(argv[1::2], argv[2::2]))
    mode = "replay" if phase == "updates" else "static"
    cohort = "tuning" if phase == "tuning" else "replay"
    require(args["--mode"] == mode and int(args["--effort"]) == int(effort)
            and Path(args["--output"]).resolve() == (attempt / "native").resolve(),
            "saved native command does not match trial")

    tasks = root / "tasks"
    shared = {key: read_json(tasks / key / "done.json") for key in ("inputs", "queries", "trace", "thresholds")}
    require(Path(args["--source"]).resolve() == (Path(shared["inputs"]["path"]) / "combined.bin").resolve()
            and Path(args["--query"]).resolve() == (Path(shared["queries"]["path"]) / f"{cohort}.bin").resolve(),
            "saved trial refers to different input or query artifacts")
    config = copy.deepcopy(config)
    workload = config["profile"]["workload"]
    if mode == "replay":
        schedule_epochs = len(Path(args["--schedule"]).read_text().splitlines())
        require(schedule_epochs == int(epochs or 100), "saved schedule does not match trial horizon")
        require(Path(args["--end-query"]).resolve() ==
                (Path(shared["queries"]["path"]) / "end.bin").resolve(), "saved end queries differ")
        workload["barriers"] = [int(epoch) for epoch in args["--barriers"].split(",") if epoch]
        if workload["epochs"] != schedule_epochs:
            workload["epochs"] = schedule_epochs
            config["label"] = "spacev100m" if schedule_epochs == 100 else f"spacev100m-{schedule_epochs}-epochs"
        shortened = tasks / f"thresholds-{schedule_epochs}epochs" / "done.json"
        if shortened.is_file():
            shared["thresholds"].update(read_json(shortened))
        if "--milestone-queries" in args:
            plan = re.search(r"-milestones([0-9a-f]{12})$", suffix)
            require(plan is not None, "missing milestone plan identity in task name")
            identifier = plan[1]
            cohorts = read_json(tasks / f"milestone-queries-{identifier}" / "done.json")
            require(Path(args["--milestone-queries"]).resolve() == Path(cohorts["schedule"]).resolve(),
                    "saved milestone query schedule differs")
            thresholds = read_json(tasks / f"milestone-thresholds-{identifier}" / "done.json")
            shared["milestones"] = {**cohorts, "thresholds": thresholds}
    workload["update_rate"] = float(args.get("--update-rate", 0))

    spfresh = group.startswith("spfresh")
    exclude_head = not group.startswith("spfresh-excludehead-false")
    build_name = ("spfresh-build" if exclude_head else "spfresh-build-excludehead-false") if spfresh else (
        f"ivf-{group.split('-')[1]}-build")
    build_marker = tasks / build_name / "done.json"
    build = read_json(build_marker) if build_marker.is_file() else {}
    if spfresh:
        build.update(engine="spfresh", exclude_head=exclude_head)
        runtime_pages = int(args.get("--posting-pages", build.get("posting_page_limit", 4)))
    else:
        build.update(engine="ivf", nlist=int(group.split("-")[1]))
        runtime_pages = None
    legacy_threads = int(args.get("--mutation-threads", 2)) // 2
    pools = {
        "insert_threads": int(args.get("--insert-threads", legacy_threads)),
        "delete_threads": int(args.get("--delete-threads", legacy_threads)),
        "append_threads": int(args.get("--append-threads", 1)) if spfresh else 0,
        "reassign_threads": int(args.get("--reassign-threads", 1)) if spfresh else 0,
    }
    workers = int(args.get("--query-threads", 2))
    config["table3_workers"] = workers == 8
    metadata = trial_metadata(config, build, int(effort), phase, int(repeat), f"{group}-{effort}{suffix}",
                              workers, pools, runtime_pages)
    return task(root, name, lambda _: finish_trial(attempt, mode, cohort, shared, config, metadata, recovered=True),
                recovered_attempt=attempt)


def recover_results(root, config, task_name=None):
    require(task_name is None or (Path(task_name).name == task_name and task_name not in (".", "..")),
            "--task must be a task directory name")
    tasks = root / "tasks"
    directories = [tasks / task_name] if task_name else sorted(tasks.glob("*"))
    recovered, errors = 0, []
    for directory in directories:
        if (directory / "done.json").exists():
            continue
        for attempt in completed_attempts(directory):
            try:
                recover_attempt(root, config, attempt)
                recovered += 1
                break
            except Exception as error:
                errors.append({"task": directory.name, "attempt": attempt.name, "error": str(error)})
    export_results(root)
    return recovered, errors


def export_results(root):
    rows, recovered_attempts = [], set()
    for done in sorted((Path(root) / "tasks").glob("*/done.json")):
        try:
            result = read_json(done)
            measurements = result.get("rows", [])
            require(isinstance(measurements, list) and all(isinstance(row, dict) for row in measurements),
                    "bad measurement rows")
            if result.get("recovered_from"):
                recovered_attempts.add(Path(result["recovered_from"]).resolve())
            rows.extend(measurements)
        except (OSError, ValueError, TypeError, AttributeError) as error:
            rows.append({"phase": done.parent.name, "collection_error": str(error), "artifacts": str(done)})
    for row in rows:
        if row.get("engine") == "spfresh":
            row.setdefault("exclude_head", True)  # All pre-split SPFresh trials used true.
            # Before the runtime grid, the loader used the build limit.
            row.setdefault("runtime_posting_page_limit", row.get("posting_page_limit", 4))
    for failure in sorted((Path(root) / "tasks").glob("*/attempt-*/failure.json")):
        try:
            error = read_json(failure)["error"]
        except (OSError, ValueError, KeyError, TypeError) as unreadable:
            error = f"Unreadable failure marker: {unreadable}"
        rows.append({"phase": failure.parent.parent.name, "failure": error,
                     "artifacts": str(failure.parent),
                     "failure_recovered": failure.parent.resolve() in recovered_attempts})
    fields = sorted({key for row in rows for key in row})
    temporary = Path(root) / "results.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, Path(root) / "results.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="download dataset, materialize inputs, trace and signed GT")
    run = commands.add_parser("run", help="SPFresh fully, then configured IVF grids; resume done tasks")
    recovery = commands.add_parser("recover", help="score saved completed native trials; run no native jobs")
    recovery.add_argument("--task", help="recover only this task directory name")
    for command in (prep, run, recovery):
        command.add_argument("--root", type=Path, required=True)
    for field in ("ivf-build-dir", "spfresh-build-dir", "pq-build-dir", "gt-tool",
                  "inputs-from"):
        prep.add_argument("--" + field, type=Path)
    prep.add_argument("--source", type=Path, help="existing signed-int8 base file; otherwise download it")
    prep.add_argument("--queries", type=Path, help="existing query file; otherwise download it")
    prep.add_argument("--download-dir", type=Path,
                      help="download cache; default <root parent>/downloads")
    prep.add_argument("--epochs", type=int, help="default 50; use 100 for the full paper horizon")
    prep.add_argument("--gt-depth", type=int, help="defaults to the preset")
    run.add_argument("--cleanup-work-indexes", action="store_true",
                     help="remove exact successful trial copies after scored done.json; retain failed copies")
    run.add_argument("--build-cpus", "--ivf-build-cpus", dest="build_cpus",
                     help="taskset CPU list for SPFresh/IVF construction; nproc runs in this allocation")
    run.add_argument("--epochs", type=int,
                     help="shorten to a prefix of the prepared horizon; reuse builds and tuning")
    run.add_argument("--table3-workers", action="store_true",
                     help="Table 3 aggregate allocation: 8 search and 7 total update workers per engine")
    run.add_argument("--tune-spfresh", action="store_true",
                     help="enable SPFresh IRN grid tuning; otherwise use fixed IRN 32")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            config = prepare_config(args)
            prepare(args.root.resolve(), config)
        elif args.command == "recover":
            root = args.root.resolve()
            recovered, errors = recover_results(root, read_json(root / "experiment.json"), args.task)
            print(json.dumps({"state": "done_with_issues" if errors else "done", "command": "recover",
                              "recovered": recovered, "errors": errors}))
            return 0
        else:
            config = read_json(args.root / "experiment.json")
            if args.build_cpus:
                config["build_cpus"] = args.build_cpus
            if args.epochs is not None:
                config["run_epochs"] = args.epochs
            if args.table3_workers:
                config["table3_workers"] = True
            if args.tune_spfresh:
                config["tune_spfresh"] = True
            try:
                run_all(args.root.resolve(), config, args.cleanup_work_indexes)
            finally:
                export_results(args.root)
        print(json.dumps({"state": "done", "command": args.command}))
        return 0
    except Exception as error:
        print(json.dumps({"state": "failed", "error": str(error)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

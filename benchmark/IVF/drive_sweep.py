#!/usr/bin/env python3
"""Prepare one Lindorm-inspired IVF index, then compare cold-start NVMe/SATA queries."""
import argparse
import csv
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import uuid

from common import digest, execute, flags, header, query_truth_shapes, read_json, require, write_json
from experiment import environment, validate_pq64
from harness import bundle_suffixes, component_digests
from settings import ROUTER_BACKEND_ID, build_settings, preparation_environment

REPO = Path(__file__).resolve().parents[2]
NLIST, THREADS, K = 500_000, 8, 10
FULL_COUNT, BASE_COUNT, QUERY_COUNT, DIM = 100_000_000, 90_000_000, 10_000, 128
PROBES = (64, 80, 96, 100, 104, 108, 112, 128, 144, 160,
          192, 208, 216, 220, 224, 228, 232, 240, 256, 288)
BUFFER_FRAMES, MEMORY_GB = 262144, 96
CACHE_POLICY = "sync_then_drop_caches_3_before_each_query_process"
CACHE_DROP_SCRIPT = "sync && printf '3\\n' > /proc/sys/vm/drop_caches"

PREPARE_SCRIPT = r"""
set -euo pipefail
REPO_DIR="$1"
WORK_DIR="$2"
DATASET=sift100m
source "$REPO_DIR/benchmark/datasets/_load.sh"
source "$REPO_DIR/benchmark/scripts/utils.sh"
mkdir -p "$WORK_DIR/data" "$WORK_DIR/groundtruth"
cp --reflink=never -- "$DATA_BIN" "$WORK_DIR/data/full.bin"
cp --reflink=never -- "$QUERY_BIN" "$WORK_DIR/data/query.bin"
if [[ -n "${IVF_GT_FILE:-}" ]]; then
    cp --reflink=never -L -- "$IVF_GT_FILE" "$WORK_DIR/groundtruth/truth.bin"
else
    if [[ ! -x "$IVF_BUILD_DIR/tests/bufann_gt_computer" ]]; then
        cmake --build "$IVF_BUILD_DIR" --target bufann_gt_computer -j"${IVF_BUILD_JOBS:-4}"
    fi
    GT_BIN_KCACHED="$(python3 "$REPO_DIR/benchmark/scripts/ensure_gt.py" \
        --base-file "$DATA_BIN" --query-file "$QUERY_BIN" \
        --full-count "$NPTS_FULL" --base-count "$NPTS_BASE" --query-only \
        --k-out 10 --expected-queries 10000 --num-threads "$IVF_BUILD_THREADS" \
        --cache-dir "$GT_ARTIFACT_DIR" --cached-gt "$GT_BIN_KCACHED" --generate)"
    export GT_BIN_KCACHED
    resolve_incremental_gt "$WORK_DIR/groundtruth/derived.link" 10 --base_trunc "$NPTS_BASE"
    cp --reflink=never -L -- "$WORK_DIR/groundtruth/derived.link" "$WORK_DIR/groundtruth/truth.bin"
    unlink "$WORK_DIR/groundtruth/derived.link"
fi
python3 "$REPO_DIR/benchmark/IVF/harness.py" prepare \
    --dataset sift100m --dtype uint8 --metric l2 --dim 128 \
    --full-count 100000000 --base-count 90000000 --workload query \
    --work-dir "$WORK_DIR" --recall-at 10 --pq-prefix "$IVF_PQ_PREFIX" \
    --query "$WORK_DIR/data/query.bin" --truth "$WORK_DIR/groundtruth/truth.bin" \
    --cache-root "$EVAL_CACHED"
mv -- "$WORK_DIR/prepared.json" "$WORK_DIR/build_prepared.json"
"""


def cache_drop_command():
    """Use the same explicit, noninteractive eviction policy as the SPFresh sweep."""
    require(sys.platform.startswith("linux"), "This comparison requires Linux")
    control = Path("/proc/sys/vm/drop_caches")
    require(control.is_file(), "Linux drop_caches control is unavailable")
    command = ["/bin/sh", "-c", CACHE_DROP_SCRIPT]
    if os.geteuid() == 0:
        require(os.access(control, os.W_OK), "Cache-drop control is not writable")
        return command
    permission = subprocess.run(["sudo", "-n", "-l", "--", *command],
                                capture_output=True, text=True, check=False)
    require(permission.returncode == 0,
            "Root or noninteractive sudo permission is required for cache eviction: "
            + permission.stderr.strip())
    return ["sudo", "-n", *command]


def drop_os_cache(command, log):
    with log.open("x") as stream:
        stream.write("Flushing writes and writing 3 to /proc/sys/vm/drop_caches\n")
        stream.flush()
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=300)
        stream.write("OS cache drop completed successfully\n")


def runtime_libraries(binary, env):
    """Resolve transitive dependencies in the original build environment."""
    clean = dict(env)
    for key in ("LD_PRELOAD", "LD_AUDIT"):
        clean.pop(key, None)
    result = subprocess.run(["ldd", str(binary)], env=clean, capture_output=True, text=True, check=False)
    output = result.stdout + result.stderr
    require(result.returncode == 0 or "not a dynamic executable" in output or "statically linked" in output,
            f"Cannot discover driver dependencies: {output.strip()}")
    require("not found" not in output, f"Missing driver dependency: {output.strip()}")
    libraries = []
    for line in output.splitlines():
        name = line.split("=>", 1)[-1].rsplit(" (", 1)[0].strip()
        if not name.startswith("/"):
            continue  # linux-vdso and static-binary diagnostics are not files.
        libraries.append(Path(name))
    return libraries


def bundle_runtime(work, binary, env):
    """Copy the driver and its shared-library dependencies, sequentially."""
    tools = work / "tools"
    tools.mkdir()
    shutil.copy2(binary, tools / "ivf_driver")
    libraries = tools / "lib"
    libraries.mkdir()
    identities = {}
    for source in runtime_libraries(binary, env):
        identity = digest(source)
        require(source.name not in identities or identities[source.name] == identity,
                f"Conflicting shared-library names: {source.name}")
        if source.name not in identities:
            shutil.copy2(source, libraries / source.name)
        identities[source.name] = identity
    write_json(tools / "runtime_manifest.json",
               dict(binary=digest(tools / "ivf_driver"), libraries=identities))


def validate_runtime(work):
    tools = work / "tools"
    record = read_json(tools / "runtime_manifest.json")
    for name, identity in {"ivf_driver": record["binary"],
                           **{"lib/" + key: value for key, value in record["libraries"].items()}}.items():
        path = tools / name
        require(not path.is_symlink() and path.resolve().is_relative_to(tools.resolve())
                and path.is_file() and digest(path) == identity,
                f"Missing or changed local runtime file: {path}")
    return record


def profile():
    return dict(dataset="sift100m", dtype="uint8", metric="l2", dim=DIM,
                full_count=FULL_COUNT, base_count=BASE_COUNT)


def validate_build(record, env):
    require(record.get("profile") == profile() and record.get("router_backend") == ROUTER_BACKEND_ID,
            "Expected a SIFT100M/90M uint8 IVF query preparation with the current router backend")
    expected = build_settings(env)
    # Different preparation worker counts do not change the frozen query policy.
    for key in expected.keys() - {"build_threads"}:
        require(record["settings"].get(key) == expected[key],
                f"Prepared IVF setting differs from the fixed comparison preset: {key}")


def preflight(work):
    marker = read_json(work / "prepared.json")
    require(marker["kind"] == "lindorm_ivf_drive_comparison" and marker["profile"] == profile()
            and marker["nlist"] == NLIST, "Incompatible drive-comparison preparation")
    header(work / "data/query.bin", "uint8", QUERY_COUNT, DIM)
    query_truth_shapes(work / "data/query.bin", work / "groundtruth/truth.bin", "uint8", DIM, K)
    prefix = work / "index/sift100m"
    require(digest(Path(str(prefix) + ".manifest")) == marker["manifest"],
            "Index manifest changed since preparation")
    require(set(marker["components"]) == {"sift100m" + suffix for suffix in bundle_suffixes(prefix)},
            "Prepared index component inventory differs")
    for name, identity in marker["components"].items():
        path = work / "index" / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == identity["bytes"],
                f"Missing or resized index component: {path}")
    for name, identity in marker["inputs"].items():
        path = work / name
        require(path.resolve().is_relative_to(work) and not path.is_symlink() and digest(path) == identity,
                f"Changed/nonlocal query input: {path}")
    require(not any(path.is_symlink() for path in work.rglob("*")),
            f"Prepared work tree must not contain symlinks: {work}")
    require(os.access(work / "tools/ivf_driver", os.X_OK), "Missing executable ivf_driver")
    validate_runtime(work)
    return marker


def prepare_nvme(work, env):
    if (work / "prepared.json").is_file():
        preflight(work)
        validate_build(read_json(work / "build_prepared.json"), env)
        return
    work.mkdir(parents=True, exist_ok=True)
    require(not any(work.iterdir()), f"Preserve incomplete/occupied preparation; choose a fresh workdir: {work}")
    binary = Path(env["IVF_DRIVER_BIN"])
    reuse = os.environ.get("IVF_PREPARED_DIR")
    if reuse:
        source = Path(reuse).expanduser().resolve()
        record = read_json(source / "prepared.json")
        validate_build(record, env)
        require(not (source / "mutation_prepared.json").exists(), "Reuse a query-only preparation")
        expected = component_digests(source / "index", "sift100m")
        require(digest(record["query"]) == record["query_identity"]
                and digest(record["truth"]) == record["truth_identity"], "Prepared query/GT changed")
        (work / "index").mkdir()
        for name in expected:
            shutil.copyfile(source / "index" / name, work / "index" / name)
        for directory, source_file, filename in (("data", record["query"], "query.bin"),
                                                 ("groundtruth", record["truth"], "truth.bin")):
            (work / directory).mkdir()
            shutil.copyfile(source_file, work / directory / filename)
        write_json(work / "build_prepared.json", record)
        require(component_digests(work / "index", "sift100m") == expected, "Copied index differs")
    else:
        if not (binary.is_file() and Path(env["IVF_BUILD_BIN"]).is_file()):
            execute(["bash", str(REPO / "benchmark/IVF/build.sh")],
                    work / "compile.log", 172800, None, env=env)
        validate_pq64(env["IVF_PQ_PREFIX"])
        threads = env["IVF_BUILD_THREADS"]
        prep_env = preparation_environment(dict(env, OMP_NUM_THREADS=threads,
                                                OMP_THREAD_LIMIT=threads, MKL_NUM_THREADS=threads))
        execute(["bash", "-c", PREPARE_SCRIPT, "ivf-prepare", str(REPO), str(work)],
                work / "prepare.log", 172800, None, env=prep_env)
        record = read_json(work / "build_prepared.json")
        validate_build(record, env)
    require(binary.is_file(), f"Missing query driver: {binary}; build benchmark/IVF/build.sh first")
    bundle_runtime(work, binary, env)
    components = component_digests(work / "index", "sift100m")
    require((work / "index/sift100m.pq.bin").is_file(), "Missing bundle-owned PQ pivots")
    write_json(work / "prepared.json",
               dict(kind="lindorm_ivf_drive_comparison", build_id=uuid.uuid4().hex, profile=profile(),
                    nlist=NLIST, settings=record["settings"], components=components,
                    manifest=digest(work / "index/sift100m.manifest"),
                    inputs={name: digest(work / name) for name in ("data/query.bin", "groundtruth/truth.bin")}))
    preflight(work)


def stage_sata(source, destination):
    marker = preflight(source)
    if (destination / "prepared.json").is_file():
        require(preflight(destination) == marker, "SATA tree belongs to a different preparation")
        require(validate_runtime(source) == validate_runtime(destination), "Runtime bundles differ")
        return
    destination.mkdir(parents=True, exist_ok=True)
    require(not any(destination.iterdir()), f"Preserve incomplete/occupied SATA tree: {destination}")
    # Only files actually needed for querying; no source vectors or external PQ are read at runtime.
    for directory in ("index", "groundtruth", "tools"):
        shutil.copytree(source / directory, destination / directory, symlinks=False)
    (destination / "data").mkdir()
    shutil.copyfile(source / "data/query.bin", destination / "data/query.bin")
    shutil.copyfile(source / "build_prepared.json", destination / "build_prepared.json")
    require(component_digests(destination / "index", "sift100m") == marker["components"],
            "SATA index copy differs")
    require(validate_runtime(source) == validate_runtime(destination), "SATA runtime copy differs")
    write_json(destination / "prepared.json", marker)
    preflight(destination)


def next_run(work):
    parent = work / "runs"
    parent.mkdir(exist_ok=True)
    number = 1
    while True:
        output = parent / f"run-{number:04d}"
        try:
            output.mkdir()
            return output
        except FileExistsError:
            number += 1


def query_command(work, folder, probe):
    return [str(work / "tools/ivf_driver")] + flags(dict(
        validate_inputs=0, data_type="uint8", metric="l2", dim=DIM, nlist=NLIST,
        index_prefix=work / "index/sift100m", workload="search_only",
        query_file=work / "data/query.bin", gt_file=work / "groundtruth/truth.bin", recall_at=K,
        nprobe=probe, query_threads=THREADS, rerank_factor=3, router_mode="pca-refined",
        router_rerank_factor=3, router_breadth=128, warmup_queries=0,
        buffer_frames=BUFFER_FRAMES, memory_budget_gb=MEMORY_GB,
        result_file=folder / "result.json", search_result_file=folder / "neighbors.bin"))


def measurement(path, probe):
    record = read_json(path)
    expected = dict(baseline="IVF", phase="query", workload="query", nlist=NLIST, nprobe=probe,
                    dim=DIM, base_count=BASE_COUNT, query_count=QUERY_COUNT, query_threads=THREADS,
                    recall_at=K, rerank_factor=3, router_mode="pca-refined", router_rerank_factor=3,
                    router_breadth=128, pq_chunks=64, buffer_pool_frames=BUFFER_FRAMES,
                    explicit_warmup_query_count=0, warmup_query_count_requested=0)
    require(all(record.get(key) == value for key, value in expected.items()),
            f"Native query count/settings mismatch: {path}")
    recall, qps, seconds = (float(record[key]) for key in ("recall", "query_qps", "query_time_s"))
    require(math.isfinite(recall) and 0 <= recall <= 100
            and math.isfinite(qps) and qps > 0 and math.isfinite(seconds) and seconds > 0
            and math.isclose(qps * seconds, QUERY_COUNT, rel_tol=1e-6),
            f"Invalid native recall/timing: {path}")
    return recall / 100, qps, seconds  # Native JSON remains unchanged, in percent.


def sweep(work, device, drop_command):
    marker = preflight(work)
    output = next_run(work)
    write_json(output / "settings.json", dict(
        device=device, hostname=platform.node(), platform=platform.platform(), nlist=NLIST,
        nprobes=PROBES, threads=THREADS, repeats=1, router_mode="pca-refined", router_breadth=128,
        router_rerank_factor=3, rerank_factor=3, warmup_queries=0, buffer_frames=BUFFER_FRAMES,
        memory_budget_gb=MEMORY_GB, build_id=marker["build_id"], work_dir=str(work),
        runtime_manifest=digest(work / "tools/runtime_manifest.json"), cache_policy=CACHE_POLICY,
        drop_caches=True, cache_drop_command=drop_command, heap_io="native_O_DIRECT",
        session_policy="immutable_native_query_no_private_heap_copy",
        startup_policy="native_full_bundle_verification_and_load_after_eviction",
        cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None))
    env = dict(os.environ, LD_LIBRARY_PATH=str(work / "tools/lib"),
               OMP_NUM_THREADS=str(THREADS), OMP_THREAD_LIMIT=str(THREADS), MKL_NUM_THREADS="1")
    for key in ("LD_PRELOAD", "LD_AUDIT"):
        env.pop(key, None)
    with (output / "results.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("device", "nlist", "nprobe", "router_breadth", "threads", "repeat",
                         "cache_policy", "recall_at_10", "qps", "query_time_s"))
        stream.flush()
        for probe in PROBES:
            folder = output / f"np{probe}"
            folder.mkdir()
            command = query_command(work, folder, probe)
            write_json(folder / "command.json", command)
            print(f"{device}, nprobe={probe}: {folder / 'run.log'}", flush=True)
            drop_os_cache(drop_command, folder / "cache_drop.log")
            execute(command, folder / "run.log", 1800, None, env=env, cwd=work)
            recall, qps, seconds = measurement(folder / "result.json", probe)
            neighbors = folder / "neighbors.bin"
            with neighbors.open("rb") as result:
                shape = struct.unpack("<II", result.read(8))
            require(shape == (QUERY_COUNT, K) and neighbors.stat().st_size == 8 + QUERY_COUNT * K * 8,
                    f"Invalid native neighbor export: {neighbors}")
            writer.writerow((device, NLIST, probe, 128, THREADS, 1, CACHE_POLICY, recall, qps, seconds))
            stream.flush()
    print(f"Saved {output / 'results.csv'}", flush=True)
    return output / "results.csv"


def run(args):
    nvme, sata = (path.expanduser().resolve() for path in (args.nvme_workdir, args.sata_workdir))
    require(nvme != sata and not nvme.is_relative_to(sata) and not sata.is_relative_to(nvme),
            "NVMe and SATA work directories must be separate and non-overlapping")
    drop_command = cache_drop_command()  # Check permission before expensive preparation.
    env = environment()  # Reuse the measured IVF preset, ignoring inherited tuning.
    env.update(IVF_NLIST=str(NLIST), IVF_BUILD_BIN=str(Path(env["IVF_BUILD_DIR"]) / "tests/ivf_build"),
               IVF_DRIVER_BIN=str(Path(env["IVF_BUILD_DIR"]) / "tests/ivf_driver"),
               EVAL_CACHE_NO_STORE="1")
    if os.environ.get("IVF_GT_FILE"):
        env["IVF_GT_FILE"] = str(Path(os.environ["IVF_GT_FILE"]).expanduser().resolve())
    prepare_nvme(nvme, env)
    stage_sata(nvme, sata)  # All copies and checks finish before any measurement.
    sweep(nvme, "nvme", drop_command)
    sweep(sata, "sata", drop_command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nvme_workdir", type=Path)
    parser.add_argument("sata_workdir", type=Path)
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, struct.error, subprocess.SubprocessError) as error:
        parser.exit(1, f"drive_sweep: {error}\n")


if __name__ == "__main__":
    main()

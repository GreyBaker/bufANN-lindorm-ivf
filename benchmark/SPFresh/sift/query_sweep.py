#!/usr/bin/env python3
"""Prepare once, then run a ratio-0.10 SPFresh sweep on NVMe and SATA."""
import argparse
import configparser
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import tie_aware_recall

TARGET_RATIO = 0.10
# Dense near the estimated 0.90/0.95 recall crossings; shared by both drives.
IRNS = (32, 40, 48, 50, 52, 54, 56, 64, 72, 80,
        88, 92, 94, 96, 98, 100, 104, 112, 120, 128)
THREADS, MAX_CHECK = 8, 16324
BASE_COUNT, QUERY_COUNT, DIM, K = 90_000_000, 10_000, 128, 10
REPO = Path(__file__).resolve().parents[3]
CACHE_POLICY = "sync_then_drop_caches_3_before_each_query_process"
CACHE_DROP_SCRIPT = "sync && printf '3\\n' > /proc/sys/vm/drop_caches"

# Reuse repository build/GT helpers, but not their ratio-blind index cache or
# symlinked input staging. All files consumed by queries are local real copies.
PREPARE_SCRIPT = r"""
set -euo pipefail
REPO_DIR="$1"
WORK_DIR="$2"
DATASET=sift100m
source "$REPO_DIR/benchmark/datasets/_load.sh"
source "$REPO_DIR/benchmark/SPFresh/common.sh"
ensure_dataset
export DATA_BIN QUERY_BIN GT_BIN_KCACHED GT_ARTIFACT_DIR
setup_build_env
mkdir -p "$WORK_DIR/data" "$WORK_DIR/groundtruth" "$WORK_DIR/tools"
[[ ! -e "$WORK_DIR/data/base.bin" ]] || error "preserve existing partial preparation; choose a fresh workdir"
write_bin_prefix "$DATA_BIN" "$WORK_DIR/data/base.bin" "$NPTS_BASE"
cp --reflink=never -- "$QUERY_BIN" "$WORK_DIR/data/query.bin"

# Create deep exact GT if absent, then check coverage before deriving prefix GT.
if [[ ! -f "$GT_BIN_KCACHED" ]]; then
    GT_DEEP_K=1000 bash "$REPO_DIR/benchmark/gen_deep_gt.sh" sift100m
fi
GT_BIN_KCACHED="$(python3 "$REPO_DIR/benchmark/scripts/ensure_gt.py" \
    --base-file "$DATA_BIN" --query-file "$QUERY_BIN" \
    --full-count "$NPTS_FULL" --base-count "$NPTS_BASE" --query-only \
    --k-out 10 --expected-queries 10000 --cache-dir "$GT_ARTIFACT_DIR" \
    --cached-gt "$GT_BIN_KCACHED")"
export GT_BIN_KCACHED
INCREMENTAL_GT_BIN="$WORK_DIR/tools/incremental_groundtruth"
resolve_incremental_gt "$WORK_DIR/groundtruth/derived.link" 10 --base_trunc "$NPTS_BASE"
cp --reflink=never -L -- "$WORK_DIR/groundtruth/derived.link" \
    "$WORK_DIR/groundtruth/sift100m_${NPTS_BASE}_gt10.bin"
unlink "$WORK_DIR/groundtruth/derived.link"

# Apply the measured paper profile after common.sh's defaults are loaded.
SPFRESH_SELECT_HEAD_RATIO=0.10
SPFRESH_BUILD_SSD_POSTING_PAGE_LIMIT=4
SPFRESH_BUILD_SSD_REPLICA_COUNT=8
SPFRESH_BUILD_SSD_INTERNAL_RESULT_NUM=64
SPFRESH_BUILD_SSD_MAX_CHECK=4096
spfresh_build_index_into "$WORK_DIR/index" "$WORK_DIR/data/base.bin"
cp --reflink=never -- "$(find_spfresh_binary "$BASELINE_REPO" ssdserving)" "$WORK_DIR/tools/ssdserving"
python3 - "$WORK_DIR/tools/runtime_env.json" <<'PY'
import json, os, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({"LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", "")}))
PY
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cache_drop_command():
    """Check permission without clearing caches during preparation."""
    require(sys.platform.startswith("linux"), "OS cache dropping requires Linux")
    control = Path("/proc/sys/vm/drop_caches")
    require(control.is_file(), "Linux drop_caches control is unavailable")
    command = ["/bin/sh", "-c", CACHE_DROP_SCRIPT]
    if os.geteuid() == 0:
        require(os.access(control, os.W_OK), f"Cache-drop control is not writable: {control}")
        return command
    permission = subprocess.run(["sudo", "-n", "-l", "--", *command],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                text=True, check=False)
    require(permission.returncode == 0,
            "OS cache dropping requires root or noninteractive sudo permission for "
            f"the cache-drop command: {permission.stderr.strip()}")
    return ["sudo", "-n", *command]


def drop_os_cache(command, log):
    """Flush writes, then evict Linux page cache, dentries and inodes."""
    with log.open("x") as stream:
        stream.write("Flushing writes and writing 3 to /proc/sys/vm/drop_caches\n")
        stream.flush()
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=300)
        stream.write("OS cache drop completed successfully\n")


def header(path):
    with path.open("rb") as source:
        return struct.unpack("<ii", source.read(8))


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_manifest(work):
    return work / "tools/runtime_manifest.json"


def validate_runtime(work):
    manifest = json.loads(runtime_manifest(work).read_text())
    require(file_digest(work / "tools/ssdserving") == manifest["binary_sha256"],
            f"Runtime executable differs from its bundle: {work}")
    for name, identity in manifest["libraries"].items():
        path = work / "tools/lib" / name
        require(Path(name).name == name and path.is_file() and not path.is_symlink()
                and path.resolve().is_relative_to(work)
                and file_digest(path) == identity,
                f"Missing or changed local runtime library: {path}")
    return manifest


def runtime_libraries(binary, env):
    """ldd reports transitive dependencies using the original build environment."""
    result = subprocess.run(["ldd", str(binary)], env=env, capture_output=True,
                            text=True, check=False)
    output = result.stdout + result.stderr
    if result.returncode:
        require("not a dynamic executable" in output or "statically linked" in output,
                f"Cannot discover runtime libraries for {binary}: {output.strip()}")
        return []
    libraries = []
    for line in output.splitlines():
        require("not found" not in line, f"Unresolved runtime dependency: {line.strip()}")
        library = line.split("=>", 1)[-1].rsplit(" (", 1)[0].strip()
        if library.startswith("/"):
            path = Path(library)
            require(path.is_file(), f"Runtime dependency is not a file: {path}")
            libraries.append(path)
    return libraries


def copy_runtime_library(source, destination):
    """Resume an incomplete bundle without replacing unrelated files."""
    if destination.exists() or destination.is_symlink():
        require(destination.is_file() and not destination.is_symlink()
                and file_digest(source) == file_digest(destination),
                f"Existing runtime library differs; preserve and inspect it: {destination}")
    else:
        shutil.copy2(source, destination)


def bundle_runtime(work):
    """Bundle shared libraries once; existing prepared indexes need no rebuild."""
    if runtime_manifest(work).is_file():
        validate_runtime(work)
        return
    binary = work / "tools/ssdserving"
    env = dict(os.environ, **json.loads((work / "tools/runtime_env.json").read_text()))
    env.pop("LD_PRELOAD", None)
    env.pop("LD_AUDIT", None)
    libraries = runtime_libraries(binary, env)
    directory = work / "tools/lib"
    require(not directory.is_symlink(), f"Runtime library directory must be local: {directory}")
    directory.mkdir(exist_ok=True)
    identities = {}
    for source in libraries:
        destination = directory / source.name
        copy_runtime_library(source, destination)
        identities[source.name] = file_digest(destination)
    manifest = dict(binary_sha256=file_digest(binary), libraries=identities)
    runtime_manifest(work).write_text(json.dumps(manifest, indent=2) + "\n")
    validate_runtime(work)


def stage_runtime(source, destination):
    """Add the runtime bundle to an already-copied SATA tree without recopying data."""
    manifest = validate_runtime(source)
    if runtime_manifest(destination).is_file():
        require(validate_runtime(destination) == manifest,
                f"Runtime bundles differ; preserve and inspect the work directories: {destination}")
        return
    require(file_digest(destination / "tools/ssdserving") == manifest["binary_sha256"],
            f"Prepared executables differ; preserve and inspect: {destination}")
    directory = destination / "tools/lib"
    require(not directory.is_symlink(), f"Runtime library directory must be local: {directory}")
    directory.mkdir(exist_ok=True)
    for name in manifest["libraries"]:
        copy_runtime_library(source / "tools/lib" / name, directory / name)
    shutil.copyfile(runtime_manifest(source), runtime_manifest(destination))
    validate_runtime(destination)


def truth_path(work):
    return work / f"groundtruth/sift100m_{BASE_COUNT}_gt{K}.bin"


def preflight(work):
    index = work / "index"
    build = configparser.ConfigParser(interpolation=None)
    require(build.read(index / "build.ini"), "Missing index/build.ini; use a prepared ratio-0.10 index")
    require(math.isclose(build.getfloat("SelectHead", "Ratio"), TARGET_RATIO),
            "Prepared index has the wrong target ratio")
    require(build.getint("BuildSSDIndex", "PostingPageLimit") == 4
            and build.getint("BuildSSDIndex", "ReplicaCount") == 8,
            "Expected the recorded ratio-0.10 profile: PostingPageLimit=4, ReplicaCount=8")
    require(build.get("Base", "ValueType") == "UInt8" and build.getint("Base", "Dim") == DIM
            and build.getint("Base", "VectorSize") == BASE_COUNT, "Wrong index dataset/type")
    require((index / "KVDatabase/CURRENT").is_file() and (index / "head_index").is_dir()
            and (index / "DeletedIDs.bin").is_file(), "Missing prepared index components")
    postings, cols = header(index / "SsdInfoFile")
    require(postings > 0 and cols == 1, "Invalid posting-count metadata")
    for path, rows in ((work / "data/base.bin", BASE_COUNT), (work / "data/query.bin", QUERY_COUNT)):
        require(header(path) == (rows, DIM) and path.stat().st_size == 8 + rows * DIM,
                f"Wrong uint8 vector shape/size: {path}")
    truth = truth_path(work)
    rows, cols = header(truth)
    # GT helpers may append a uint32 identity-tag plane after IDs and distances.
    require(rows == QUERY_COUNT and cols >= K
            and truth.stat().st_size in (8 + rows * cols * 8, 8 + rows * cols * 12),
            "Wrong ground-truth shape/size")
    binary = work / "tools/ssdserving"
    require(binary.is_file() and os.access(binary, os.X_OK), "Missing executable ssdserving binary")
    for path in (index, work / "data/base.bin", work / "data/query.bin", truth, binary):
        require(path.resolve().is_relative_to(work), f"Query input must stay within its work directory: {path}")
    return postings


def prepare_nvme(work):
    marker = work / "prepared.json"
    if marker.is_file():
        preflight(work)
        return
    work.mkdir(parents=True, exist_ok=True)
    log = work / "prepare.log"
    print(f"Preparing index, data and GT on NVMe: {log}", flush=True)
    with log.open("x") as stream:
        subprocess.run(["bash", "-c", PREPARE_SCRIPT, "spfresh-prepare", str(REPO), str(work)],
                       stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=172800)
    preflight(work)
    marker.write_text(json.dumps(dict(build_id=uuid.uuid4().hex, target_ratio=TARGET_RATIO), indent=2) + "\n")


def stage_sata(source, destination):
    """Copy the same prepared artifacts; never symlink back to the NVMe disk."""
    marker = destination / "prepared.json"
    if marker.is_file():
        require(json.loads(marker.read_text()) == json.loads((source / "prepared.json").read_text()),
                "SATA preparation belongs to a different build; choose a fresh SATA workdir")
        preflight(destination)
        stage_runtime(source, destination)
        return
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Copying prepared artifacts to SATA: {destination}", flush=True)
    for name in ("data", "groundtruth", "tools", "index"):
        shutil.copytree(source / name, destination / name, symlinks=False,
                        ignore=shutil.ignore_patterns("tmp") if name == "index" else None)
    # Saved build/head loaders can contain absolute paths to the first device.
    for path in (destination / "index").rglob("*.ini"):
        path.write_text(path.read_text().replace(str(source), str(destination)))
    preflight(destination)
    require(validate_runtime(destination) == validate_runtime(source), "Copied runtime bundle differs")
    shutil.copyfile(source / "prepared.json", marker)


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


def query_ini(work, truth, result, irn):
    index = work / "index"
    return f"""[Base]
ValueType=UInt8
DistCalcMethod=L2
IndexAlgoType=BKT
Dim={DIM}
VectorPath={work / 'data/base.bin'}
VectorType=DEFAULT
VectorSize={BASE_COUNT}
QueryPath={work / 'data/query.bin'}
QueryType=DEFAULT
TruthPath={truth}
TruthType=DEFAULT
WarmupPath=
GenerateTruth=false
IndexDirectory={index}
HeadIndexFolder=head_index
DeletedIDs={index / 'DeletedIDs.bin'}

[SelectHead]
isExecute=false
[BuildHead]
isExecute=false
[BuildSSDIndex]
isExecute=false
BuildSsdIndex=false
PostingPageLimit=4
UseKV=true
SsdInfoFile={index / 'SsdInfoFile'}
KVPath={index / 'KVDatabase'}
ExcludeHead=true
[SearchSSDIndex]
isExecute=true
ResultNum={K}
SearchInternalResultNum={irn}
SearchPostingPageLimit=4
SearchThreadNum={THREADS}
SearchTimes=1
MaxCheck={MAX_CHECK}
SearchResult={result}
Update=false
UseKV=true
UseDirectIO=false
SsdInfoFile={index / 'SsdInfoFile'}
KVPath={index / 'KVDatabase'}
ExcludeHead=true
"""


def sweep(work, device, drop_command):
    postings = preflight(work)
    validate_runtime(work)
    binary, truth, output = work / "tools/ssdserving", truth_path(work), next_run(work)
    policy = CACHE_POLICY
    settings = dict(device=device, hostname=platform.node(), platform=platform.platform(),
                    cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                    target_ratio=TARGET_RATIO, postings=postings, irns=IRNS, threads=THREADS,
                     max_check=MAX_CHECK, repeats=1, cache_policy=policy,
                     drop_caches=True, cache_drop_value=3, cache_drop_command=drop_command,
                    warmup_queries=0, use_direct_io=False, work_dir=str(work), binary=str(binary),
                    runtime_manifest_sha256=file_digest(runtime_manifest(work)),
                    build_id=json.loads((work / "prepared.json").read_text())["build_id"],
                    build_ini_sha256=hashlib.sha256((work / "index/build.ini").read_bytes()).hexdigest())
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    env = dict(os.environ)
    env.pop("LD_PRELOAD", None)
    env.pop("LD_AUDIT", None)
    env.update(LD_LIBRARY_PATH=str(work / "tools/lib"), OMP_NUM_THREADS=str(THREADS),
               OMP_THREAD_LIMIT=str(THREADS), MKL_NUM_THREADS="1")
    with (output / "results.csv").open("x", newline="") as source:
        writer = csv.writer(source)
        writer.writerow(("device", "target_ratio", "postings", "search_internal_result_num",
                         "threads", "repeat", "cache_policy", "recall_at_10", "qps", "query_time_s"))
        source.flush()
        for irn in IRNS:
            folder = output / f"irn{irn}"
            folder.mkdir()
            result, ini, log = folder / "neighbors.bin", folder / "query.ini", folder / "run.log"
            ini.write_text(query_ini(work, truth, result, irn))
            print(f"{device}, IRN={irn}: {log}", flush=True)
            with log.open("x") as stream:
                drop_os_cache(drop_command, folder / "cache_drop.log")
                subprocess.run([str(binary), str(ini)], stdout=stream, stderr=subprocess.STDOUT,
                               check=True, timeout=1800, env=env, cwd=work)
            log_text = log.read_text(errors="replace")
            require(not re.search(r"Error in (?:MultiGet|Get):|Failed to read file", log_text),
                    f"Native query reported a read error; refusing to record QPS: {log}")
            batches = re.findall(r"Finish sending in ([\d.eE+-]+) seconds, actuallQPS is "
                                 r"([\d.eE+-]+), query count (\d+)", log_text)
            require(len(batches) == 1, f"Expected exactly one timed batch: {log}")
            seconds, qps = map(float, batches[0][:2])
            require(int(batches[0][2]) == QUERY_COUNT and math.isfinite(qps) and qps > 0
                    and math.isfinite(seconds) and seconds > 0, f"Invalid timing/count: {log}")
            require(header(result) == (QUERY_COUNT, K)
                    and result.stat().st_size == 8 + QUERY_COUNT * K * 8, "Invalid query results")
            recall = tie_aware_recall(truth, result, K)  # Fraction, not percent.
            writer.writerow((device, TARGET_RATIO, postings, irn, THREADS, 1,
                             policy, recall, qps, seconds))
            source.flush()
    print(f"Saved {output / 'results.csv'}")
    return output / "results.csv"


def run(args):
    # These roots are supplied by the caller; do not infer or validate disk types.
    nvme, sata = (path.expanduser().resolve() for path in (args.nvme_workdir, args.sata_workdir))
    require(nvme != sata and not nvme.is_relative_to(sata) and not sata.is_relative_to(nvme),
            "NVMe and SATA work directories must be separate and non-overlapping")
    drop_command = cache_drop_command()
    prepare_nvme(nvme)
    bundle_runtime(nvme)
    stage_sata(nvme, sata)  # Finish all staging before either timed sweep.
    sweep(nvme, "nvme", drop_command)
    sweep(sata, "sata", drop_command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nvme_workdir", type=Path, help="NVMe preparation and runtime directory")
    parser.add_argument("sata_workdir", type=Path, help="SATA preparation and runtime directory")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, struct.error, configparser.Error, subprocess.SubprocessError) as error:
        parser.exit(1, f"query_sweep: {error}\n")


if __name__ == "__main__":
    main()

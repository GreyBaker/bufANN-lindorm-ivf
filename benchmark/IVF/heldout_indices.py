#!/usr/bin/env python3
"""Reuse or prepare the 500K-list SIFT100M index for the four-trial warmup experiment."""
import argparse
import json
import os
from pathlib import Path
import sys

from common import digest, execute, header, query_truth_shapes, read_json, require, write_json
from harness import bundle_suffixes
from settings import DEFAULT_ENV, ROUTER_BACKEND_ID, build_thread_count

REPO = Path(__file__).resolve().parents[2]
# This is deliberately independent of the posting-count experiment.
GRID = {500000: (108, 224)}


def bound_inputs(prefix):
    """Suggest the paired inputs of a normal/staged query tree, if still usable."""
    work = prefix.parent.parent
    queries = [work / "data/query.bin"]
    truths = [work / "groundtruth/sift100m_90000000_gt10.bin",
              work / "groundtruth/truth.bin"]
    metadata = work / "prepared.json"
    if metadata.is_file():
        try:
            prepared = read_json(metadata)
            # Keep the explicitly recorded pair ahead of layout fallbacks.
            if isinstance(prepared, dict) and prepared.get("query") and prepared.get("truth"):
                queries.insert(0, Path(prepared["query"]))
                truths.insert(0, Path(prepared["truth"]))
        except (OSError, ValueError):
            pass
    for query in queries:
        for truth in truths:
            if not query.is_file() or not truth.is_file():
                continue
            try:
                query_truth_shapes(query, truth, "uint8", 128, 10)
            except (OSError, ValueError):
                continue
            return {"query_file": str(query.resolve()), "gt_file": str(truth.resolve())}
    return {}


def inspect_index(prefix, nlist):
    """Cheap structural preflight; native opening still verifies all digests."""
    prefix = Path(prefix).resolve()
    manifest = Path(str(prefix) + ".manifest")
    require(manifest.is_file() and manifest.stat().st_size <= 16384,
            f"Missing/oversized manifest: {manifest}")
    lines = [line.split() for line in manifest.read_text().splitlines() if line.strip()]
    require(len(lines) >= 2, f"Incomplete manifest: {manifest}")
    require(lines[0] == [
        "IVFINDEX4", "l2", "global_nonresidual_pq8_external_unverified", ROUTER_BACKEND_ID
    ], f"Unsupported producer/format for current LV+ training: {manifest}")
    shape = lines[1]
    require(len(shape) == 10 and shape[0] == "uint8", f"Wrong shape: {manifest}")
    dim, lists, chunks, source, base, first, capacity, page, frames = map(int, shape[1:])
    require((dim, lists, chunks, base, first, page) == (128, nlist, 64, 90000000, 0, 4096)
            and source in (90000000, 100000000) and capacity >= base and frames >= 2,
            f"Not the requested SIFT100M/PQ64 index: {manifest}")

    def field(name):
        matches = [line[1:] for line in lines if line[0] == name]
        require(len(matches) == 1, f"Missing/duplicate {name}: {manifest}")
        return matches[0]

    training = field("training")
    require(len(training) == 5 and float(training[0]) == 1
            and int(training[1]) == 10 and int(training[2]) == 0,
            f"Expected full-base, ten-pass, seed-0 training: {manifest}")
    require(field("trainer") == ["lv-plus", "random_partition", "64"],
            f"Different trainer: {manifest}")
    search = field("training_search")
    require(len(search) == 3 and float(search[0]) == 3 and int(search[1]) == 128
            and search[2] == "pca95_refit_each_pass_initial_refinement",
            f"Different LV+ training search policy: {manifest}")
    require(field("optimized_modes") == ["1"], f"No optimized router: {manifest}")
    routing = field("native_routing")
    require(len(routing) == 7 and routing[0] == "pca-refined"
            and int(routing[1]) == 128 and float(routing[3]) == 0.95
            and float(routing[4]) == 3,
            f"Different PCA/refined router: {manifest}")
    for suffix in bundle_suffixes(prefix):
        component = Path(str(prefix) + suffix)
        require(component.is_file(), f"Incomplete bundle, missing {component}")
        if suffix != ".manifest":
            declared = field(suffix)
            require(len(declared) == 2 and int(declared[0]) > 0
                    and component.stat().st_size == int(declared[0]),
                    f"Component size mismatch: {component}")
    pivots = Path(str(prefix) + ".pq.bin")
    require(pivots.stat().st_size <= 16 << 20, f"Oversized PQ pivots: {pivots}")
    return {
        "index_prefix": str(prefix), "manifest_identity": digest(manifest),
        "pq_identity": digest(pivots), "build_threads": int(training[3]),
        "training": training,
        "source_identities": [line[1:] for line in lines if line[0] == "source"],
        "verification": "structure_and_sizes_only_native_checks_full_integrity_at_open",
        **bound_inputs(prefix),
    }


def discover(roots, overrides, prepare_root):
    """Roots have explicit priority; distinct builds in one root are ambiguous."""
    selected, rejected = {}, []
    for nlist, prefix in overrides.items():
        require(nlist in GRID, f"Unsupported explicit nlist: {nlist}")
        selected[nlist] = inspect_index(prefix, nlist)
    for root in roots:
        root = Path(root)
        require(root.is_dir(), f"Search root does not exist: {root}")
        candidates = {}
        for manifest in sorted(root.rglob("*.manifest")):
            if manifest.stat().st_size > 16384:
                continue
            try:
                lines = manifest.read_text().splitlines()
                shape = lines[1].split()
                nlist = int(shape[2])
            except (OSError, ValueError, IndexError, UnicodeError):
                continue
            if nlist not in GRID or nlist in selected:
                continue
            prefix = Path(str(manifest)[:-len(".manifest")])
            try:
                candidate = inspect_index(prefix, nlist)
            except (OSError, ValueError) as error:
                rejected.append({"nlist": nlist, "path": str(prefix), "reason": str(error)})
                continue
            candidates.setdefault(nlist, []).append(candidate)
        for nlist, choices in candidates.items():
            identities = {c["manifest_identity"]["sha256"] for c in choices}
            require(len(identities) == 1,
                    f"Multiple different nlist={nlist} builds under {root}; "
                    "select one explicitly with --index NLIST=PREFIX")
            selected[nlist] = choices[0]
    for nlist in GRID:
        if nlist not in selected:
            bad = [r for r in rejected if r["nlist"] == nlist]
            require(not bad, f"Existing nlist={nlist} candidates are incomplete/incompatible: "
                    f"{bad}; inspect them or restrict search roots, not silently rebuild")
            work = Path(prepare_root) / f"nlist-{nlist}/sift100m/IVF/query"
            require(not work.exists() and not work.is_symlink(),
                    f"Partial/occupied preparation: {work}; preserve it and choose a fresh --prepare-root")
    return selected, rejected


def prepare_missing(nlist, prepare_root, evidence, expected_pq):
    """Use existing workload preparation only for a genuinely absent nlist."""
    require(nlist == 500000, "The warmup experiment prepares only nlist=500000")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("IVF_") and key not in (
               "INSERT_POINTS", "DELETE_POINTS", "QUERY_POINTS", "UPDATE_QUERY_BATCH",
               "QUERY_RATIO", "INSERT_CAP", "DELETE_CAP", "EVAL_CACHE_NO_STORE")}
    env.update(DEFAULT_ENV)
    env["IVF_BUILD_THREADS"] = build_thread_count()
    threads = env["IVF_BUILD_THREADS"]
    for name in ("DATA_BIN", "QUERY_BIN", "IVF_PQ_PREFIX", "IVF_BUILD_DIR", "IVF_GT_FILE"):
        require(os.environ.get(name), f"Missing {name}, required only when preparing absent indices")
        env[name] = os.environ[name]
    require(digest(Path(env["IVF_PQ_PREFIX"] + "_pq_pivots.bin")) == expected_pq,
            "Shared PQ pivots differ from reused indices; supply the original pivots/codes")
    header(env["DATA_BIN"], "uint8", 100000000, 128)
    header(env["IVF_PQ_PREFIX"] + "_pq_compressed.bin", "uint8", 100000000, 64)
    query_truth_shapes(Path(env["QUERY_BIN"]), Path(env["IVF_GT_FILE"]), "uint8", 128, 10)
    env.update(DATASET="sift100m", RECALL_AT="10", IVF_NLIST=str(nlist),
               EVAL_TEMPFILES=str(Path(prepare_root).resolve() / f"nlist-{nlist}"),
               OMP_NUM_THREADS=threads, OMP_THREAD_LIMIT=threads, MKL_NUM_THREADS="1")
    env["BENCH_DATASETS_DIR"] = str(REPO / "benchmark/datasets")
    for name in ("EVAL_CACHED", "INCREMENTAL_GT_BIN"):
        if os.environ.get(name):
            env[name] = os.environ[name]
    execute(["bash", str(REPO / "benchmark/IVF/sift/query_prepare.sh")],
            evidence / f"nl{nlist}-prepare.log", 172800, None, env=env, cwd=REPO)
    prefix = Path(env["EVAL_TEMPFILES"]) / "sift100m/IVF/query/index/sift100m"
    return inspect_index(prefix, nlist)


def run(args):
    require(not args.output.exists() and not args.output.is_symlink(),
            f"Evidence already exists: {args.output}")
    overrides = {}
    for value in args.index:
        key, separator, prefix = value.partition("=")
        require(separator and int(key) not in overrides, "Invalid/duplicate --index NLIST=PREFIX")
        overrides[int(key)] = Path(prefix)
    # Always include the canonical preparation root, without requiring it to exist.
    roots = list(args.search_root)
    if args.prepare_root.is_dir() and args.prepare_root not in roots:
        roots.append(args.prepare_root)
    selected, rejected = discover(roots, overrides, args.prepare_root)
    identities = {r["pq_identity"]["sha256"] for r in selected.values()}
    require(len(identities) <= 1, "Reused indices have different PQ pivots; do not mix codebooks")
    plan = {
        "kind": "ivf_heldout_reuse_first_indices", "search_roots": [str(p) for p in roots],
        "rejected": rejected, "indices": [
            {"nlist": nlist, "nprobes": list(probes),
             "action": "reuse" if nlist in selected else "missing",
             **selected.get(nlist, {})}
            for nlist, probes in GRID.items()
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, plan)
    if args.prepare_missing:
        # All-reuse runs deliberately do not require raw vectors, PQ source codes,
        # preparation metadata, old builder binaries, or matching build workers.
        missing = [r for r in plan["indices"] if r["action"] == "missing"]
        if missing:
            if selected:
                expected_pq = next(iter(selected.values()))["pq_identity"]
            else:
                require(os.environ.get("IVF_PQ_PREFIX"), "Set IVF_PQ_PREFIX for a clean build")
                expected_pq = digest(os.environ["IVF_PQ_PREFIX"] + "_pq_pivots.bin")
            for record in missing:
                result = prepare_missing(record["nlist"], args.prepare_root,
                                         args.output.parent, expected_pq)
                require(result["pq_identity"] == expected_pq, "Prepared index PQ mismatch")
                record.update(result, action="prepared")
                # Rewrite only this invocation's exclusively claimed plan.
                args.output.write_text(json.dumps(plan, indent=2) + "\n")
    for record in plan["indices"]:
        print(f"{record['nlist']}: {record['action']} "
              f"{record.get('index_prefix', '')}", file=sys.stderr)
    if all(r["action"] != "missing" for r in plan["indices"]):
        for record in plan["indices"]:
            prefix = record["index_prefix"]
            require("\t" not in prefix and "\n" not in prefix, "Index path cannot contain tabs/newlines")
            print(f"{record['nlist']}\t{prefix}\t"
                  + ",".join(map(str, record["nprobes"])))
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--search-root", type=Path, action="append", default=[],
                   help="Existing index tree; repeat in priority order. Read-only recursive search.")
    p.add_argument("--index", action="append", default=[], help="Explicit NLIST=PREFIX selection")
    p.add_argument("--prepare-root", type=Path, required=True)
    p.add_argument("--prepare-missing", action="store_true",
                   help="Build the 500K-list index only if absent, using configured shared inputs")
    p.add_argument("--output", type=Path, required=True, help="Fresh JSON plan; TSV goes to stdout when complete")
    args = p.parse_args()
    try:
        run(args)
    except (OSError, ValueError) as error:
        p.exit(1, f"heldout_indices: {error}\n")


if __name__ == "__main__":
    main()

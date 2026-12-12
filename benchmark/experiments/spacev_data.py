"""Bounded-memory signed SPACEV input, live-set and exact recall helpers.

The helpers accept small dimensions/counts for fixture tests. The public experiment
endpoint fixes the real SPACEV profile; these are not alternative dataset labels.
"""

import hashlib
import json
import struct
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path, block_bytes=8 << 20):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(block_bytes), b""):
            h.update(block)
    return h.hexdigest()


def header(path, itemsize=1):
    path = Path(path)
    with path.open("rb") as stream:
        raw = stream.read(8)
    require(len(raw) == 8, f"truncated header: {path}")
    rows, dim = struct.unpack("<II", raw)
    require(rows > 0 and dim > 0, f"empty/invalid matrix: {path}")
    require(path.stat().st_size == 8 + rows * dim * itemsize,
            f"matrix size/header mismatch: {path}")
    return rows, dim


def matrix(path):
    rows, dim = header(path)
    return np.memmap(path, dtype=np.int8, mode="r", offset=8, shape=(rows, dim))


def new_matrix(path, rows, dim):
    with Path(path).open("xb") as stream:
        stream.write(struct.pack("<II", rows, dim))
        stream.truncate(8 + rows * dim)
    return np.memmap(path, dtype=np.int8, mode="r+", offset=8, shape=(rows, dim))


def write_ids(path, ids):
    ids = np.asarray(ids, dtype="<u4")
    with Path(path).open("xb") as stream:
        stream.write(struct.pack("<I", len(ids)))
        ids.tofile(stream)


def read_ids(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(4)
    require(len(raw) == 4, f"truncated ID count: {path}")
    count, = struct.unpack("<I", raw)
    require(Path(path).stat().st_size == 4 + count * 4, f"bad ID file: {path}")
    return np.fromfile(path, dtype="<u4", offset=4, count=count)


def sample_blocks(rng, start, size, count, batch_rows):
    """Allocate a uniform sample recursively, without allocating population IDs."""
    if size <= batch_rows:
        yield start, size, count
    else:
        # NumPy limits each hypergeometric color to <1e9; the 1.402B-row
        # original SPACEV header is supported by bisecting the population.
        left = size // 2
        nleft = int(rng.hypergeometric(left, size - left, count))
        yield from sample_blocks(rng, start, left, nleft, batch_rows)
        yield from sample_blocks(rng, start + left, size - left, count - nleft, batch_rows)


POOL_ORDERS = ("uniform", "sequential")


def materialize_pools(source_path, output, base_count, candidate_count, seed,
                      batch_rows=1_000_000, order="uniform"):
    """Disjoint base/candidate pools, written in source order with sequential I/O.

    order="uniform": hypergeometric allocation to source blocks is an exact uniform
    sample without replacement; a second hypergeometric split assigns the labels.
    order="sequential": the base is source rows [0, base_count) and the candidates
    are the next candidate_count rows, both in file order; seed is unused.
    Memory is O(batch_rows * dimension), not O(source row count).
    """
    require(order in POOL_ORDERS, f"unknown pool order: {order}")
    output = Path(output)
    output.mkdir()
    source = matrix(source_path)
    rows, dim = source.shape
    total = base_count + candidate_count
    # require(0 < total <= rows <= 1_999_999_998, "insufficient/oversized SPACEV source")
    require(base_count > 0 and candidate_count > 0, "empty pool")
    if order == "sequential":
        return _materialize_prefix(source, output, base_count, candidate_count, batch_rows)
    rng = np.random.default_rng(seed)
    base_map = np.lib.format.open_memmap(output / "base-source-rows.npy", mode="w+",
                                         dtype="<u4", shape=(base_count,))
    candidate_map = np.lib.format.open_memmap(output / "candidate-source-rows.npy",
                                              mode="w+", dtype="<u4",
                                              shape=(candidate_count,))
    combined = new_matrix(output / "combined.bin", total, dim)
    base = new_matrix(output / "base.bin", base_count, dim)
    remaining, remaining_base = total, base_count
    bi = ci = 0

    for start, size, take in sample_blocks(rng, 0, rows, total, batch_rows):
        local = np.sort(rng.choice(size, take, replace=False, shuffle=False))
        nb = (int(rng.hypergeometric(remaining_base, remaining - remaining_base, take))
              if remaining else 0)
        base_slots = rng.choice(take, nb, replace=False, shuffle=False)
        labels = np.zeros(take, dtype=bool)
        labels[base_slots] = True
        b_ids = (local[labels] + start).astype("<u4")
        c_ids = (local[~labels] + start).astype("<u4")
        # One source block at a time; never one random source read per vector.
        block = np.array(source[start:start + size])
        base[bi:bi + nb] = block[local[labels]]
        combined[bi:bi + nb] = block[local[labels]]
        nc = take - nb
        combined[base_count + ci:base_count + ci + nc] = block[local[~labels]]
        base_map[bi:bi + nb], candidate_map[ci:ci + nc] = b_ids, c_ids
        bi += nb
        ci += nc
        remaining -= take
        remaining_base -= nb
    require((bi, ci, remaining) == (base_count, candidate_count, 0), "sample accounting")
    for value in (base, combined, base_map, candidate_map):
        value.flush()
    record = {
        "algorithm": "PCG64_block_hypergeometric_labeled_split_v1",
        "numpy": np.__version__, "seed": seed, "batch_rows": batch_rows,
        "source_header": [rows, dim], "base_count": bi, "candidate_count": ci,
        "base_mapping_sha256": sha256(output / "base-source-rows.npy"),
        "candidate_mapping_sha256": sha256(output / "candidate-source-rows.npy"),
    }
    (output / "identity.json").write_text(json.dumps(record, sort_keys=True) + "\n")
    return record


def _materialize_prefix(source, output, base_count, candidate_count, batch_rows):
    rows, dim = source.shape
    total = base_count + candidate_count
    base_map = np.lib.format.open_memmap(output / "base-source-rows.npy", mode="w+",
                                         dtype="<u4", shape=(base_count,))
    candidate_map = np.lib.format.open_memmap(output / "candidate-source-rows.npy",
                                              mode="w+", dtype="<u4",
                                              shape=(candidate_count,))
    combined = new_matrix(output / "combined.bin", total, dim)
    base = new_matrix(output / "base.bin", base_count, dim)
    for start in range(0, total, batch_rows):
        stop = min(total, start + batch_rows)
        block = np.array(source[start:stop])
        combined[start:stop] = block
        if start < base_count:
            end = min(stop, base_count)
            base[start:end] = block[:end - start]
            base_map[start:end] = np.arange(start, end, dtype="<u4")
        if stop > base_count:
            first = max(start, base_count)
            candidate_map[first - base_count:stop - base_count] = np.arange(first, stop, dtype="<u4")
    for value in (base, combined, base_map, candidate_map):
        value.flush()
    record = {
        "algorithm": "source_prefix_in_order_v1", "numpy": np.__version__,
        "seed": None, "batch_rows": batch_rows,
        "source_header": [rows, dim], "base_count": base_count,
        "candidate_count": candidate_count,
        "base_mapping_sha256": sha256(output / "base-source-rows.npy"),
        "candidate_mapping_sha256": sha256(output / "candidate-source-rows.npy"),
    }
    (output / "identity.json").write_text(json.dumps(record, sort_keys=True) + "\n")
    return record


def materialize_queries(source_path, output, counts, seed, *, excluded_rows=None):
    output = Path(output)
    output.mkdir()
    source = matrix(source_path)
    total = sum(counts.values())
    rng = np.random.default_rng(seed)
    if excluded_rows is None:
        require(len(source) >= total, f"need at least {total} independent query rows")
        ids = rng.choice(len(source), total, replace=False)
    else:
        eligible = np.setdiff1d(np.arange(len(source)), excluded_rows)
        require(len(eligible) >= total, f"need at least {total} unused query rows for milestones")
        ids = rng.choice(eligible, total, replace=False)
    np.save(output / "source-rows.npy", ids.astype("<u4"), allow_pickle=False)
    all_queries = new_matrix(output / "all.bin", total, source.shape[1])
    offset = 0
    cohorts = {}
    for name, count in counts.items():
        data = new_matrix(output / f"{name}.bin", count, source.shape[1])
        data[:] = source[ids[offset:offset + count]]
        all_queries[offset:offset + count] = data
        data.flush()
        cohorts[name] = {"offset": offset, "count": count,
                         "sha256": sha256(output / f"{name}.bin")}
        offset += count
    all_queries.flush()
    record = {"seed": seed, "source_header": list(source.shape), "cohorts": cohorts,
              "rows_sha256": sha256(output / "source-rows.npy"),
              "all_sha256": sha256(output / "all.bin")}
    (output / "identity.json").write_text(json.dumps(record, sort_keys=True) + "\n")
    return record


def make_trace(output, base_count, candidate_count, per_epoch, epochs, seed,
               order="uniform"):
    """Deletes are uniform over live slots. Inserts take candidates in a seeded
    shuffle (order="uniform") or in source/file order (order="sequential")."""
    require(order in POOL_ORDERS, f"unknown insert order: {order}")
    output = Path(output)
    output.mkdir()
    require(0 < per_epoch <= base_count and per_epoch * epochs <= candidate_count,
            "trace exceeds available fresh candidates")
    rng = np.random.default_rng(seed)
    live = np.arange(base_count, dtype="<u4")
    candidates = np.arange(base_count, base_count + candidate_count, dtype="<u4")
    if order == "uniform":
        rng.shuffle(candidates)
    np.save(output / "candidate-order.npy", candidates, allow_pickle=False)
    records = [{"epoch": 0, "original_survivors": base_count}]
    with (output / "schedule.tsv").open("x", encoding="utf-8") as schedule:
        for epoch in range(1, epochs + 1):
            slots = rng.choice(base_count, per_epoch, replace=False, shuffle=False)
            deletes = live[slots].copy()
            inserts = candidates[(epoch - 1) * per_epoch:epoch * per_epoch]
            insert_path = (output / f"insert-{epoch:03}.u32").resolve()
            delete_path = (output / f"delete-{epoch:03}.u32").resolve()
            write_ids(insert_path, inserts)
            write_ids(delete_path, deletes)
            live[slots] = inserts
            schedule.write(f"{json.dumps(str(insert_path))}\t{json.dumps(str(delete_path))}\n")
            records.append({
                "epoch": epoch,
                "original_survivors": int(np.count_nonzero(live < base_count)),
                "insert_sha256": sha256(insert_path), "delete_sha256": sha256(delete_path),
            })
    record = {"seed": seed, "epochs": epochs, "per_epoch": per_epoch, "insert_order": order,
              "base_count": base_count, "candidate_count": candidate_count,
              "schedule_sha256": sha256(output / "schedule.tsv"), "rounds": records}
    (output / "identity.json").write_text(json.dumps(record, sort_keys=True) + "\n")
    return record


def live_masks(trace, base_count, total, epochs):
    """Yield each active mask; consumers must copy if retaining it."""
    active = np.zeros(total, dtype=bool)
    active[:base_count] = True
    seen = active.copy()
    yield 0, active
    for epoch in range(1, epochs + 1):
        deletes = read_ids(Path(trace) / f"delete-{epoch:03}.u32")
        inserts = read_ids(Path(trace) / f"insert-{epoch:03}.u32")
        require(len(deletes) == len(inserts), "unbalanced trace")
        require(np.all(deletes < total) and np.all(inserts < total), "trace ID bounds")
        require(len(np.unique(deletes)) == len(deletes)
                and len(np.unique(inserts)) == len(inserts), "duplicate trace IDs")
        require(np.all(active[deletes]) and not np.any(seen[inserts]),
                "deletion is not live or candidate ID reused")
        active[deletes] = False
        active[inserts] = seen[inserts] = True
        yield epoch, active


def gt_planes(path, query_count):
    path = Path(path)
    with path.open("rb") as stream:
        raw = stream.read(8)
    require(len(raw) == 8, "truncated GT")
    nq, depth = struct.unpack("<II", raw)
    require(nq == query_count and depth >= 10 and path.stat().st_size == 8 + nq * depth * 8,
            "GT format/count/depth mismatch")
    ids = np.memmap(path, dtype="<u4", mode="r", offset=8, shape=(nq, depth))
    distances = np.memmap(path, dtype="<f4", mode="r", offset=8 + nq * depth * 4,
                          shape=(nq, depth))
    return ids, distances


def exact_thresholds(vectors, queries, gt_ids, active, k=10):
    """Find the exact live k-boundary from a sufficiently deep full-union GT."""
    require(len(gt_ids) == len(queries), "GT query count mismatch")
    thresholds = np.empty(len(queries), dtype="<i8")
    for qi, query in enumerate(queries):
        ids = np.asarray(gt_ids[qi])
        # require(np.all(ids < len(vectors)), f"GT ID bounds query {qi}")
        require(len(np.unique(ids)) == len(ids), f"duplicate GT IDs query {qi}")
        survivors = ids[active[ids]]
        require(len(survivors) >= k,
                f"GT undercoverage query {qi}: {len(survivors)} live candidates; "
                "increase declared GT depth in a fresh experiment path (reuse frozen inputs)")
        delta = vectors[survivors].astype(np.int64) - query.astype(np.int64)
        distances = np.einsum("ij,ij->i", delta, delta)
        # Do not trust float distances or arbitrary membership in a truncated top10.
        thresholds[qi] = np.partition(distances, k - 1)[k - 1]
    return thresholds


def neighbors(path, query_count, k=10):
    path = Path(path)
    with path.open("rb") as stream:
        raw = stream.read(8)
    require(len(raw) == 8 and struct.unpack("<II", raw) == (query_count, k),
            "neighbor header/count mismatch")
    require(path.stat().st_size == 8 + query_count * k * 8, "neighbor file size mismatch")
    pairs = np.memmap(path, dtype=np.dtype([("id", "<u4"), ("distance", "<f4")]),
                      mode="r", offset=8, shape=(query_count, k))
    return pairs["id"], pairs["distance"]


def score(vectors, queries, returned_ids, returned_distances, thresholds, active, k=10, *, diagnostics=None):
    """Score unique live IDs against exact distances; invalid slots earn no credit."""
    require(returned_ids.shape == (len(queries), k)
             and returned_distances.shape == returned_ids.shape, "result shape mismatch")
    require(thresholds.shape == (len(queries),) and thresholds.dtype.kind in "iu",
            "threshold shape/type mismatch")
    hits = 0
    bad_padding = out_of_bounds = inactive = duplicates = bad_distance = 0
    for qi, query in enumerate(queries):
        ids = returned_ids[qi]
        reported = returned_distances[qi]
        pad = ids == 0xFFFFFFFF
        bad_padding += np.count_nonzero(pad & ~np.isposinf(reported))
        bounded = (ids >= 0) & (ids < len(vectors)) & ~pad
        out_of_bounds += np.count_nonzero(~pad & ~bounded)
        ids, reported = ids[bounded], reported[bounded]
        live = active[ids]
        inactive += np.count_nonzero(~live)
        ids, reported = ids[live], reported[live]
        ids, first = np.unique(ids, return_index=True)
        duplicates += len(reported) - len(ids)
        delta = vectors[ids].astype(np.int64) - query.astype(np.int64)
        exact = np.einsum("ij,ij->i", delta, delta)
        # Recall is based on the ID and its true distance, not the engine's distance.
        bad_distance += np.count_nonzero(reported[first] != exact)
        hits += np.count_nonzero(exact <= thresholds[qi])
    if diagnostics is not None:
        diagnostics.update(neighbor_bad_padding=int(bad_padding), neighbor_out_of_bounds=int(out_of_bounds),
                           neighbor_inactive=int(inactive), neighbor_duplicates=int(duplicates),
                           neighbor_distance_mismatches=int(bad_distance))
    return int(hits) / (len(queries) * k)

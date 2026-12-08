#!/usr/bin/env python3
"""Reuse held-out SIFT queries or acquire a seeded proxy beyond source row 100M."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct
import urllib.request

from common import positive, require

DIM = 128
START_ROW = 100_000_000
SOURCE_ROWS = 1_000_000_000
URL = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/base.1B.u8bin"


def matrix(path, minimum):
    with Path(path).open("rb") as stream:
        raw = stream.read(8)
        require(len(raw) == 8, f"Invalid query header: {path}")
        rows, dim = struct.unpack("<II", raw)
        require(dim == DIM and minimum <= rows <= 100000,
                f"Expected at least {minimum} uint8/128D rows, at most 100000: {path}")
        require(Path(path).stat().st_size == 8 + rows * DIM, f"Query length mismatch: {path}")
        return rows, stream.read()


def acquire(query, output, count=10000, pool_rows=1000000, seed=0):
    require(0 < count <= 100000 and count <= pool_rows <= 1000000,
            "Invalid held-out count/pool size")
    _, measured_bytes = matrix(query, 1)
    measured = {measured_bytes[i:i + DIM] for i in range(0, len(measured_bytes), DIM)}
    provenance = output.with_suffix(".provenance.json")
    if output.exists() or output.is_symlink():
        _, payload = matrix(output, count)
        require(all(payload[i:i + DIM] not in measured for i in range(0, count * DIM, DIM)),
                "Existing warmup queries overlap measured coordinates; preserve and replace explicitly")
        print(f"Reusing {output}; existing file provenance remains caller-owned")
        return output
    require(not provenance.exists() and not provenance.is_symlink(),
            f"Partial input evidence exists; preserve it: {provenance}")
    first, size = 8 + START_ROW * DIM, pool_rows * DIM
    url = URL + f"?heldout={START_ROW}-{START_ROW + pool_rows}"
    request = urllib.request.Request(url, headers={
        "Range": f"bytes={first}-{first + size - 1}", "Accept-Encoding": "identity",
    })
    with urllib.request.urlopen(request, timeout=120) as response:
        expected = f"bytes {first}-{first + size - 1}/{8 + SOURCE_ROWS * DIM}"
        require(response.status == 206 and response.headers.get("Content-Range") == expected,
                "Server did not honor the reserved-source range")
        block = response.read(size + 1)
    require(len(block) == size, "Incomplete held-out source download; no output written")
    rows, source_ids, seen = [], [], set()
    for row_id in random.Random(seed).sample(range(pool_rows), min(pool_rows, count * 5)):
        row = block[row_id * DIM:(row_id + 1) * DIM]
        if row in measured or row in seen:
            continue
        rows.append(row)
        source_ids.append(START_ROW + row_id)
        seen.add(row)
        if len(rows) == count:
            break
    require(len(rows) == count, "Insufficient independent proxy rows; no output written")
    payload = struct.pack("<II", count, DIM) + b"".join(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(payload)
    with provenance.open("x") as stream:
        json.dump({
            "source": url, "source_row_range": [START_ROW, START_ROW + pool_rows],
            "seed": seed, "source_row_ids": source_ids,
            "warmup_sha256": hashlib.sha256(payload).hexdigest(),
            "measured_query_sha256": hashlib.sha256(Path(query).read_bytes()).hexdigest(),
            "policy": "base_distribution_proxy_outside_first_100M_measured_overlap_rejected",
        }, stream, indent=2)
    print(f"Wrote {output} and {provenance}")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--query-file", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=positive, default=10000)
    args = p.parse_args()
    try:
        acquire(args.query_file, args.output, args.count)
    except (OSError, ValueError) as error:
        p.exit(1, f"heldout_queries: {error}\n")


if __name__ == "__main__":
    main()

# Small SPFresh NVMe/SATA comparison

This sweep fixes **target ratio 0.10**, eight query threads, **one repeat**,
`MaxCheck=16324`, and IRN **8, 16, 32, 64, 128, 256**. The recorded
`eval-data/c6525-25g-spfresh_posting_count/r0.10` sweep achieved approximately
0.668–0.987 Recall@10, including 0.923 at IRN 64 and 0.965 at IRN 128.

From the repository root on a Linux host with both drives mounted:

```sh
python3 benchmark/SPFresh/sift/query_sweep.py \
  /mnt/nvme/spfresh-mini \
  /mnt/sata/spfresh-mini
```

Those are the **only two arguments**, in NVMe/SATA order. Disk types are assumed,
not detected or validated. Use fresh work directories for the first invocation.
Cache eviction requires root or noninteractive `sudo` permission for
`/bin/sh -c "sync && printf '3\\n' > /proc/sys/vm/drop_caches"`.
Permission is checked before expensive preparation; failure stops the experiment.
Do not rely on a short-lived sudo authentication timestamp surviving a long build.

## Preparation and execution

1. Load the standard `sift100m` dataset profile. Source vectors must already be
   available: `DATA_BIN` defaults to `$HOME/project/ann-data/sift100m/base.bin`
   (100M uint8 vectors) and `QUERY_BIN` to the same directory's `query.10K.bin`.
   Set `SIFT100M_ROOT`, or set `DATA_BIN` and `QUERY_BIN`, to use other locations.
2. Materialize a real 90M-vector base prefix and 10K queries on NVMe.
3. Generate full-source deep GT if missing, check prefix coverage, and derive
   exact Recall@10 GT for the 90M prefix using the existing repository helpers.
   Existing covered GT is reused; GT is copied into the runtime tree.
4. Compile SPFresh and build the index once on NVMe using ratio 0.10, build page
   limit 4, replica count 8, build IRN 64 and build MaxCheck 4096.
5. Collect the executable's transitive shared-library dependencies with `ldd`
   into NVMe's `tools/lib`, then copy the same index, vectors, GT, executable
   and library bundle to SATA. Copies are sequential, not parallel, and are real
   files rather than links to NVMe/shared caches. Copied index INIs are relocated
   to SATA.
6. Run six fresh query processes on NVMe, then six on SATA. Each uses that
   device's executable, bundled libraries, base/query files, GT, head index and
   RocksDB directory, with that work directory as its working directory.
   `LD_LIBRARY_PATH` points only to its own `tools/lib`; inherited `LD_PRELOAD`
   and `LD_AUDIT` are removed. The host kernel and ELF interpreter remain system
   components; a full source checkout on each drive is not needed for querying.
   Immediately before **each** native process, run `sync` and write `3` to
   `/proc/sys/vm/drop_caches`; this occurs after all staging, validation and
   per-query INI creation. A failed cache drop prevents that query from running.

The machine still needs the normal repository compiler/CMake/MKL/RocksDB
dependencies. `BENCH_DEPS_PREFIX` and `SPFRESH_BUILD_THREADS` retain their usual
meanings. Preparation can be expensive; its output goes to the NVMe
`prepare.log`. The script does not download the raw SIFT dataset.

Completed preparation is reused on later invocations. A copied `build_id`
prevents mixing a SATA tree from an unrelated build. Partial directories are
preserved rather than deleted; choose fresh directories after an interrupted
preparation. The ratio-blind general index cache is not used.

Existing completed NVMe/SATA preparations receive the library bundle without
rebuilding the index or recopying its data. Runtime manifests record executable
and library hashes; changed bundles are rejected rather than silently replaced.
Both copies must finish before either drive's query sweep begins. The two work
directories must be separate and non-overlapping.

## Results

Each workdir gets `runs/run-0001/results.csv`, settings and per-IRN INIs, results
and logs. A rerun creates `run-0002`, etc. CSV rows identify **`nvme` or `sata`**,
not a user-supplied hardware label. Recall is fractional and tie-aware; QPS is
the native query-batch timing, excluding preparation/startup/scoring.
Native read errors reject a measurement even if a timing line was printed.
Each IRN directory also contains `cache_drop.log`. Settings record cache eviction
as enabled, and CSV rows use `sync_then_drop_caches_3_before_each_query_process`.

Queries use buffered RocksDB reads, a fresh process and no explicit warmup.
Linux page cache and reclaimable dentries/inodes are intentionally dropped before
every query process, on both devices. This is a **system-wide** operation; use an
isolated benchmark host. Startup and the measured query batch can subsequently
warm caches; SSD/controller caches are not reset.
The script does not inspect or change open-file limits.

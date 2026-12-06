# Lindorm-inspired IVF: NVMe versus SATA

From the repository root on Linux:

```bash
python3 benchmark/IVF/drive_sweep.py \
  /nvmemnt/lindorm-mini \
  /satamnt/lindorm-mini
```

These are the only two arguments, in **NVMe, SATA** order. Use separate, fresh
directories, not the SPFresh work directories. Drive types are assumed, not
detected. Source vectors, PQ64 inputs and native build dependencies must already
be installed; this is not a dependency/data downloader.

## Fixed experiment

- SIFT100M: first **90M uint8, 128D vectors**, 10K queries, Recall@10.
- **nlist=500,000**, full-base LV+ training, 10 passes plus final assignment,
  PCA-refined assignment/query routing, router breadth 128, both rerank factors 3.
- **8 query threads**, one fresh process per configuration, one repeat,
  **zero explicit warmup queries**, 262144 buffer frames, 96 GiB memory allowance.
- The same 20 nprobes on each drive:
  **64, 80, 96, 100, 104, 108, 112, 128, 144, 160, 192, 208, 216, 220, 224,
  228, 232, 240, 256, 288**.

The nlist choice is an empirical compromise, **not a universal optimum**. In
`eval-data/sift100m-summary/faiss_ablate_c6525-25g.csv`, 500K achieved
1548.78 QPS at recall 0.90529 (nprobe 112) and 941.22 QPS at 0.95035
(nprobe 224). At >=0.90, 400K was slightly faster (1578.22 QPS); at >=0.95,
500K was faster (400K achieved 851.88 QPS). The other completed posting-count
measurements did not improve the >=0.95 result. These older measurements are
selection evidence, not cold-cache predictions.

The grid targets approximately **0.85–0.96**, concentrating points around the
estimated **0.90 and 0.95** crossings. It deliberately brackets the region;
actual recall may differ after rebuilding or changing execution policy.

## Preparation and reuse

One invocation finishes **all staging before any query measurement**, then runs
all NVMe configurations followed by all SATA configurations.

By default, the script uses the existing IVF experiment's fixed build preset
and location defaults:

- `SIFT100M_ROOT`, `DATA_BIN`, `QUERY_BIN`: source vectors and queries.
- `IVF_PQ_PREFIX`: existing full-source PQ64 pivots/codes; defaults to
  `$(dirname "$DATA_BIN")/pq/pq64`.
- `IVF_BUILD_DIR`: full routing-enabled build; defaults to `build/ivf-benchmark`.
  Missing IVF tools are compiled through `benchmark/IVF/build.sh`; dependencies
  are not bootstrapped. `IVF_BUILD_THREADS` controls preparation workers.
- `GT_BIN_KCACHED`, `GT_ARTIFACT_DIR`: existing deep exact GT and shared GT cache.
  Coverage is checked before deriving 90M-prefix GT. Missing/undercovered deep GT
  can trigger expensive exact generation through the existing helper.
- `IVF_GT_FILE`: optional already-derived exact GT for these queries and the
  90M prefix, such as an existing SPFresh sweep's GT. Shape is checked; provenance
  remains the caller's responsibility.
- `EVAL_CACHED`: existing verified IVF index cache. Matching entries can be
  restored; this runner does not store another large index cache copy.

To avoid rebuilding, explicitly reuse a completed **500K query preparation**
from the existing IVF runner:

```bash
IVF_PREPARED_DIR=/path/to/nlist-500000/sift100m/IVF/query \
python3 benchmark/IVF/drive_sweep.py \
  /nvmemnt/lindorm-mini /satamnt/lindorm-mini
```

Its dataset, build preset (except preparation worker count), query and GT
identities are checked before copying. The current `IVF_BUILD_DIR` must contain
the query driver. No original vectors or external PQ inputs are needed for this
reuse path.

Fresh builds stage a real full-source vector copy on NVMe for preparation.
Querying needs only the completed index, including its coordinate heap and PQ,
plus queries and GT. Those runtime files, `ivf_driver`, and its transitive
`ldd`-discovered shared libraries are copied sequentially to SATA. No runtime
symlinks point back to NVMe or the repository. Every process uses its own work
directory and local `tools/lib`; inherited `LD_PRELOAD`/`LD_AUDIT` are removed.
The host ELF interpreter/kernel remain system components.

The native **immutable search-only** path serves the local index directly:
there is no per-configuration private heap copy and no updates. Completed
comparison preparations are reused on subsequent invocations, which create new
numbered run directories. Partial/occupied preparations are preserved and rejected;
choose fresh paths rather than deleting evidence.

## Cache and timing policy

As in the SPFresh sweep, immediately before **each** native query process:

```sh
sync && printf '3\n' > /proc/sys/vm/drop_caches
```

Root or noninteractive sudo permission for that exact `/bin/sh -c` command is
required. Permission is checked before expensive preparation; eviction failure
stops execution without recording the failed trial. Each trial retains
`cache_drop.log`. **This clears caches system-wide**: avoid unrelated workloads.
No open-file limits are inspected or changed.

This is **pre-process OS-cache eviction**, not a claim that every timed query
is cold. Native startup still hashes the full index and loads routing/PQ/list
state after eviction; it can warm OS/controller caches. The IVF coordinate
heap retains its native **O_DIRECT** reads, unlike SPFresh's buffered RocksDB
reads. Each process has a fresh application buffer pool, which can warm during
the 10K-query batch. These are native storage-policy differences, not matched
I/O implementations. No SSD/controller-cache eviction is attempted.

QPS and query time come from the native timed query batch, excluding preparation,
startup validation/loading, GT scoring, and export. The 1800-second query-process
timeout includes startup; preparation commands have a 172800-second timeout.
Full index verification on SATA can take much longer than the timed batch.

## Outputs

Each drive writes `runs/run-NNNN/results.csv` plus settings, per-probe commands,
logs, native JSON records, and neighbor exports. CSV recall is a **fraction**;
the original native `result.json` retains its **percent** recall unchanged.
Native records are checked against requested counts/settings before accepting
timing. Keep the native records and startup/cache-policy qualifications when
comparing with historical data.

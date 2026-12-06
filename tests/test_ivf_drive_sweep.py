"""Tiny orchestration fixtures only: no ANN, GT generation, sudo or cache eviction."""
import argparse
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmark/IVF"))
import drive_sweep as sweep


class DriveSweepTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="ivf drive sweep ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.nvme, self.sata = self.root / "NVMe", self.root / "SATA"
        self.args = argparse.Namespace(nvme_workdir=self.nvme, sata_workdir=self.sata)
        self.events, self.calls = [], []
        self.fail_drop = self.fail_query = self.bad_metrics = False
        clean = patch.dict(os.environ, {"HOME": str(self.root), "USERPROFILE": str(self.root)}, clear=True)
        clean.start()
        self.addCleanup(clean.stop)
        small = patch.multiple(sweep, FULL_COUNT=24, BASE_COUNT=20, QUERY_COUNT=2, DIM=2)
        small.start()
        self.addCleanup(small.stop)
        self.env = sweep.environment()
        build = self.root / "native build"
        (build / "tests").mkdir(parents=True)
        for name in ("ivf_build", "ivf_driver"):
            path = build / "tests" / name
            path.write_bytes(b"fixture executable")
            path.chmod(0o755)
        self.env["IVF_BUILD_DIR"] = str(build)
        self.env["IVF_NLIST"] = str(sweep.NLIST)
        self.library = self.root / "libfixture.so"
        self.library.write_bytes(b"fixture shared library")
        for mock in (
            patch.object(sweep, "environment", side_effect=lambda: dict(self.env)),
            patch.object(sweep, "cache_drop_command", return_value=["fixture-drop"]),
            patch.object(sweep, "runtime_libraries", return_value=[self.library]),
            patch.object(sweep, "validate_pq64"),
            patch.object(sweep.platform, "node", return_value="fixture-host"),
            patch.object(sweep.platform, "platform", return_value="fixture-linux"),
            patch.object(sweep, "execute", side_effect=self.fake_execute),
            patch.object(sweep.subprocess, "run", side_effect=self.fake_drop),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def write_prepared(self, work, marker_name="build_prepared.json"):
        for name in ("data", "groundtruth", "index"):
            (work / name).mkdir(parents=True, exist_ok=True)
        query = work / "data/query.bin"
        query.write_bytes(struct.pack("<II", sweep.QUERY_COUNT, sweep.DIM)
                          + bytes(sweep.QUERY_COUNT * sweep.DIM))
        truth = work / "groundtruth/truth.bin"
        truth.write_bytes(struct.pack("<II", sweep.QUERY_COUNT, sweep.K)
                          + bytes(sweep.QUERY_COUNT * sweep.K * 12))
        manifest = work / "index/sift100m.manifest"
        manifest.write_text("IVFINDEX4\noptimized_modes 1\n")
        for suffix in sweep.bundle_suffixes(work / "index/sift100m"):
            if suffix != ".manifest":
                (work / ("index/sift100m" + suffix)).write_bytes(b"fixture component")
        record = dict(version=1, profile=sweep.profile(), settings=sweep.build_settings(self.env),
                      router_backend=sweep.ROUTER_BACKEND_ID, query=str(query), truth=str(truth),
                      query_identity=sweep.digest(query), truth_identity=sweep.digest(truth))
        sweep.write_json(work / marker_name, record)
        return record

    def fake_drop(self, command, stdout, stderr, check, timeout):
        self.assertEqual(command, ["fixture-drop"])
        self.events.append("drop")
        if self.fail_drop:
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0)

    def fake_execute(self, command, log, timeout, cpus, env=None, cwd=None):
        log.write_text("fixture native log\n")
        if command[:2] == ["bash", "-c"]:
            self.events.append("prepare")
            self.write_prepared(Path(command[-1]))
            return 0
        self.assertEqual(self.events[-1], "drop")
        self.events.append("query")
        options = dict(zip(command[1::2], command[2::2]))
        work = Path(options["--index_prefix"]).parent.parent
        self.assertEqual(cwd, work)
        self.assertEqual(command[0], str(work / "tools/ivf_driver"))
        self.assertEqual(env["LD_LIBRARY_PATH"], str(work / "tools/lib"))
        self.assertNotIn("LD_PRELOAD", env)
        self.assertNotIn("LD_AUDIT", env)
        self.assertNotIn("--private_heap_path", options)
        self.assertNotIn("--full_data_file", options)
        self.assertEqual(options["--warmup_queries"], "0")
        self.assertEqual(options["--router_mode"], "pca-refined")
        self.assertEqual(options["--query_threads"], "8")
        for key in ("--query_file", "--gt_file", "--index_prefix"):
            self.assertTrue(Path(options[key]).is_relative_to(work))
        # Both drives must be fully staged before the first query.
        self.assertEqual(sweep.preflight(self.nvme), sweep.preflight(self.sata))
        self.calls.append((work, int(options["--nprobe"])))
        if self.fail_query:
            raise ValueError("fixture native query failure")
        record = dict(baseline="IVF", phase="query", workload="query",
                      nlist=sweep.NLIST, nprobe=int(options["--nprobe"]), dim=sweep.DIM,
                      base_count=sweep.BASE_COUNT, query_count=sweep.QUERY_COUNT,
                      query_threads=8, recall_at=10, rerank_factor=3, router_mode="pca-refined",
                      router_rerank_factor=3, router_breadth=128, pq_chunks=64,
                      buffer_pool_frames=sweep.BUFFER_FRAMES, explicit_warmup_query_count=0,
                      warmup_query_count_requested=0, recall=95.25, query_qps=2.0, query_time_s=1.0)
        if self.bad_metrics:
            record["query_count"] += 1
        sweep.write_json(Path(options["--result_file"]), record)
        Path(options["--search_result_file"]).write_bytes(
            struct.pack("<II", sweep.QUERY_COUNT, sweep.K) + bytes(sweep.QUERY_COUNT * sweep.K * 8))
        return 0

    def invoke(self):
        with redirect_stdout(io.StringIO()):
            sweep.run(self.args)

    def rows(self, work, run=1):
        with (work / f"runs/run-{run:04d}/results.csv").open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_stages_once_then_queries_local_drives_in_order(self):
        with patch.dict(os.environ, {"IVF_NLIST": "1", "IVF_NPROBE": "1", "IVF_WARMUP_QUERIES": "64",
                                     "LD_PRELOAD": "ignore-fixture", "LD_AUDIT": "ignore-fixture"}):
            self.invoke()
        self.assertEqual(self.events, ["prepare"] + ["drop", "query"] * (2 * len(sweep.PROBES)))
        self.assertEqual(self.calls, [(work, probe) for work in (self.nvme, self.sata)
                                    for probe in sweep.PROBES])
        for work in (self.nvme, self.sata):
            rows = self.rows(work)
            self.assertEqual(len(rows), len(sweep.PROBES))
            self.assertEqual(float(rows[0]["recall_at_10"]), 0.9525)
            self.assertEqual(rows[0]["cache_policy"], sweep.CACHE_POLICY)
            self.assertFalse(any(path.is_symlink() for path in work.rglob("*")))
            self.assertEqual((work / "tools/lib/libfixture.so").read_bytes(), self.library.read_bytes())
            record = sweep.read_json(work / f"runs/run-0001/np{sweep.PROBES[0]}/result.json")
            self.assertEqual(record["recall"], 95.25)  # Preserve canonical native units.

    def test_completed_preparations_are_reused_with_new_runs(self):
        self.invoke()
        self.invoke()
        self.assertEqual(self.events.count("prepare"), 1)
        self.assertEqual(len(self.calls), 4 * len(sweep.PROBES))
        self.assertEqual(len(self.rows(self.sata, 2)), len(sweep.PROBES))

    def test_existing_query_preparation_is_copied_without_building(self):
        source = self.root / "existing query preparation"
        self.write_prepared(source, "prepared.json")
        with patch.dict(os.environ, {"IVF_PREPARED_DIR": str(source)}):
            self.invoke()
        self.assertNotIn("prepare", self.events)
        self.assertEqual(len(self.calls), 2 * len(sweep.PROBES))
        self.assertEqual(sweep.component_digests(source / "index", "sift100m"),
                         sweep.component_digests(self.sata / "index", "sift100m"))

    def test_wrong_nlist_is_rejected_before_copying(self):
        source = self.root / "wrong preparation"
        record = self.write_prepared(source, "prepared.json")
        record["settings"]["nlist"] = "400000"
        (source / "prepared.json").write_text(json.dumps(record))
        with patch.dict(os.environ, {"IVF_PREPARED_DIR": str(source)}):
            with self.assertRaisesRegex(ValueError, "nlist"):
                self.invoke()
        self.assertEqual(self.calls, [])
        self.assertFalse((self.nvme / "index").exists())

    def test_failed_eviction_does_not_launch_or_record_query(self):
        self.fail_drop = True
        with self.assertRaises(subprocess.CalledProcessError):
            self.invoke()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.rows(self.nvme), [])
        self.assertFalse((self.sata / "runs").exists())

    def test_failed_query_does_not_record_measurement(self):
        self.fail_query = True
        with self.assertRaisesRegex(ValueError, "native query failure"):
            self.invoke()
        self.assertEqual(self.rows(self.nvme), [])
        self.assertFalse((self.sata / "runs").exists())

    def test_incorrect_native_counts_are_not_recorded(self):
        self.bad_metrics = True
        with self.assertRaisesRegex(ValueError, "count/settings mismatch"):
            self.invoke()
        self.assertEqual(self.rows(self.nvme), [])

    def test_modified_runtime_is_rejected_before_another_run(self):
        self.invoke()
        path = self.sata / "tools/lib/libfixture.so"
        path.write_bytes(b"changed library")
        with self.assertRaisesRegex(ValueError, "changed local runtime"):
            self.invoke()
        self.assertEqual(len(self.calls), 2 * len(sweep.PROBES))
        self.assertEqual(path.read_bytes(), b"changed library")

    def test_occupied_sata_tree_is_preserved(self):
        self.sata.mkdir()
        user_file = self.sata / "keep.txt"
        user_file.write_text("keep")
        with self.assertRaisesRegex(ValueError, "occupied SATA"):
            self.invoke()
        self.assertEqual(self.calls, [])
        self.assertEqual(user_file.read_text(), "keep")

    def test_overlapping_directories_are_rejected(self):
        self.args.sata_workdir = self.nvme / "nested"
        with self.assertRaisesRegex(ValueError, "non-overlapping"):
            self.invoke()
        self.assertEqual(self.events, [])


if __name__ == "__main__":
    unittest.main()

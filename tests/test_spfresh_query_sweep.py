"""Tiny-file orchestration tests; native index building, GT and ANN are mocked."""
import argparse
import configparser
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmark/SPFresh/sift"))
import query_sweep as sweep


class QuerySweepTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="spfresh disk sweep ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.nvme, self.sata = self.root / "NVMe work", self.root / "SATA work"
        self.args = argparse.Namespace(nvme_workdir=self.nvme, sata_workdir=self.sata)
        self.calls, self.events = [], []
        self.builds = 0
        self.malformed_log = False
        self.fail_query = False
        self.read_error = False
        self.fail_cache_drop = False
        cache_command = patch.object(sweep, "cache_drop_command", return_value=["fixture-drop-caches"])
        cache_command.start()
        self.addCleanup(cache_command.stop)
        self.library = self.root / "shared dependencies/libfixture.so"
        self.library.parent.mkdir()
        self.library.write_bytes(b"fixture shared library")
        libraries = patch.object(sweep, "runtime_libraries", return_value=[self.library])
        libraries.start()
        self.addCleanup(libraries.stop)
        small = patch.multiple(sweep, BASE_COUNT=20, QUERY_COUNT=2, DIM=2)
        small.start()
        self.addCleanup(small.stop)
        platform = patch.object(sweep.platform, "platform", return_value="fixture-linux")
        platform.start()
        self.addCleanup(platform.stop)

    def write_prepared(self, work, marker=False, with_tags=True):
        index = work / "index"
        for path in (index / "head_index", index / "KVDatabase", index / "tmp",
                     work / "data", work / "groundtruth", work / "tools"):
            path.mkdir(parents=True, exist_ok=True)
        (index / "build.ini").write_text(
            f"[Base]\nValueType=UInt8\nDim=2\nVectorSize=20\nIndexDirectory={index}\n"
            "[SelectHead]\nRatio=0.10\n"
            f"[BuildSSDIndex]\nPostingPageLimit=4\nReplicaCount=8\nKVPath={index / 'KVDatabase'}\n")
        (index / "head_index/indexloader.ini").write_text(
            f"[Index]\nVectorFilePath={index / 'head_index/vectors.bin'}\n")
        (index / "head_index/vectors.bin").write_bytes(b"head vectors")
        (index / "tmp/build-only").write_bytes(b"do not stage temporary build files")
        (index / "KVDatabase/CURRENT").write_text("MANIFEST-000001\n")
        (index / "DeletedIDs.bin").write_bytes(b"fixture")
        (index / "SsdInfoFile").write_bytes(struct.pack("<ii", 123, 1) + bytes(123 * 4))
        for name, rows in (("base", 20), ("query", 2)):
            (work / f"data/{name}.bin").write_bytes(struct.pack("<ii", rows, 2) + bytes(rows * 2))
        truth = struct.pack("<ii", 2, 10)
        ids = struct.pack("<10i", *range(10)) * 2
        truth += ids
        truth += struct.pack("<10f", *range(1, 11)) * 2
        if with_tags:
            truth += ids  # Match incremental_groundtruth's duplicate identity-tag plane.
        (work / "groundtruth/sift100m_20_gt10.bin").write_bytes(truth)
        binary = work / "tools/ssdserving"
        binary.write_bytes(b"fake binary; never executed")
        binary.chmod(0o755)
        (work / "tools/runtime_env.json").write_text('{"LD_LIBRARY_PATH": "/fixture/lib"}')
        if marker:
            (work / "prepared.json").write_text('{"build_id": "fixture", "target_ratio": 0.1}')

    def fake_native(self, command, stdout, stderr, check, timeout, env=None, cwd=None):
        self.assertTrue(check)
        self.assertEqual(stderr, subprocess.STDOUT)
        if command == ["fixture-drop-caches"]:
            self.events.append("drop_caches")
            self.assertTrue((self.sata / "prepared.json").is_file())
            self.assertEqual(timeout, 300)
            if self.fail_cache_drop:
                raise subprocess.CalledProcessError(1, command)
            return
        if command[0] == "bash":
            self.events.append("prepare")
            self.builds += 1
            self.assertEqual(timeout, 172800)
            self.assertIn("gen_deep_gt.sh", command[2])
            self.assertIn("ensure_gt.py", command[2])
            self.assertIn("resolve_incremental_gt", command[2])
            self.assertIn("SPFRESH_SELECT_HEAD_RATIO=0.10", command[2])
            self.assertNotIn("spfresh_provision_index_into", command[2])
            self.write_prepared(Path(command[-1]))
            return
        self.events.append("query")
        self.assertEqual(self.events[-2], "drop_caches")
        self.assertTrue((self.sata / "prepared.json").is_file())  # Copy precedes both sweeps.
        self.assertEqual(timeout, 1800)
        self.assertEqual(env["OMP_NUM_THREADS"], "8")
        self.assertEqual(env["MKL_NUM_THREADS"], "1")
        config = configparser.ConfigParser()
        config.read(command[1])
        self.calls.append(config)
        index = Path(config.get("Base", "IndexDirectory"))
        work = index.parent
        self.assertIn(work, (self.nvme, self.sata))
        self.assertEqual(command[0], str(work / "tools/ssdserving"))
        self.assertEqual(cwd, work)
        self.assertEqual(env["LD_LIBRARY_PATH"], str(work / "tools/lib"))
        self.assertNotIn("LD_PRELOAD", env)
        self.assertNotIn("LD_AUDIT", env)
        for section, option in (("Base", "VectorPath"), ("Base", "QueryPath"),
                                ("Base", "TruthPath"), ("SearchSSDIndex", "KVPath"),
                                ("SearchSSDIndex", "SearchResult")):
            self.assertTrue(Path(config.get(section, option)).is_relative_to(work))
        self.assertEqual(config.get("BuildSSDIndex", "BuildSsdIndex"), "false")
        self.assertEqual(config.get("SearchSSDIndex", "Update"), "false")
        self.assertEqual(config.get("SearchSSDIndex", "UseDirectIO"), "false")
        self.assertEqual(config.get("Base", "WarmupPath"), "")
        if self.fail_query:
            raise subprocess.CalledProcessError(1, command)
        result = Path(config.get("SearchSSDIndex", "SearchResult"))
        row = b"".join(struct.pack("<if", vid, 1.0) for vid in (*range(9), 99))
        result.write_bytes(struct.pack("<ii", 2, 10) + row * 2)
        if self.read_error:
            stdout.write("[4] Error in MultiGet: Too many open files, key: 1\n")
        stdout.write("no timing\n" if self.malformed_log else
                     "Finish sending in 0.800 seconds, actuallQPS is 2.50, query count 2.\n")

    def invoke(self):
        with patch.object(sweep.subprocess, "run", self.fake_native), redirect_stdout(io.StringIO()):
            sweep.run(self.args)

    def rows(self, device, number=1):
        with (device / f"runs/run-{number:04d}/results.csv").open() as source:
            return list(csv.DictReader(source))

    def test_preflight_accepts_truth_with_or_without_tags(self):
        for with_tags in (False, True):
            with self.subTest(with_tags=with_tags):
                work = self.root / f"tags-{with_tags}"
                self.write_prepared(work, with_tags=with_tags)
                self.assertEqual(sweep.preflight(work), 123)

    def test_preflight_rejects_partial_or_extra_truth_data(self):
        self.write_prepared(self.nvme, with_tags=False)
        truth = sweep.truth_path(self.nvme)
        ids_and_dists = truth.read_bytes()
        with_tags = ids_and_dists + struct.pack("<10i", *range(10)) * 2
        for name, contents in (
            ("truncated distances", ids_and_dists[:-4]),
            ("partial tags", ids_and_dists + bytes(4)),
            ("truncated tags", with_tags[:-4]),
            ("extra data", with_tags + bytes(4)),
        ):
            with self.subTest(layout=name):
                truth.write_bytes(contents)
                with self.assertRaisesRegex(ValueError, "ground-truth shape/size"):
                    sweep.preflight(self.nvme)

    def test_prepare_once_then_query_both_devices(self):
        self.invoke()
        self.assertEqual(self.builds, 1)
        self.assertEqual(self.events, ["prepare"] + ["drop_caches", "query"] * (2 * len(sweep.IRNS)))
        for device, path in (("nvme", self.nvme), ("sata", self.sata)):
            rows = self.rows(path)
            self.assertEqual(len(rows), len(sweep.IRNS))
            self.assertEqual([int(r["search_internal_result_num"]) for r in rows], list(sweep.IRNS))
            self.assertTrue(all(float(r["recall_at_10"]) == 0.9 for r in rows))
            self.assertTrue(all(float(r["qps"]) == 2.5 and int(r["threads"]) == 8 for r in rows))
            self.assertTrue(all(r["device"] == device and r["repeat"] == "1" for r in rows))
            self.assertTrue(all(r["cache_policy"] == sweep.CACHE_POLICY for r in rows))
            self.assertTrue(all("hardware" not in r for r in rows))
            settings = json.loads((path / "runs/run-0001/settings.json").read_text())
            self.assertEqual(settings["device"], device)
            self.assertEqual(settings["repeats"], 1)
            self.assertEqual(settings["target_ratio"], 0.10)
            self.assertTrue(settings["drop_caches"])
            self.assertEqual(settings["cache_drop_value"], 3)
            for irn in sweep.IRNS:
                cache_log = path / f"runs/run-0001/irn{irn}/cache_drop.log"
                self.assertIn("completed successfully", cache_log.read_text())
        self.assertEqual((self.nvme / "prepared.json").read_bytes(),
                         (self.sata / "prepared.json").read_bytes())

    def test_real_copies_and_relocated_paths(self):
        self.invoke()
        for name in ("data/base.bin", "data/query.bin", "groundtruth/sift100m_20_gt10.bin",
                     "index/KVDatabase/CURRENT", "tools/ssdserving",
                     "tools/lib/libfixture.so", "tools/runtime_manifest.json"):
            source, destination = self.nvme / name, self.sata / name
            self.assertFalse(destination.is_symlink())
            self.assertEqual(destination.read_bytes(), source.read_bytes())
            self.assertNotEqual(destination.stat().st_ino, source.stat().st_ino)
        for path in (self.sata / "index").rglob("*.ini"):
            self.assertNotIn(str(self.nvme), path.read_text())
            self.assertIn(str(self.sata), path.read_text())
        self.assertFalse((self.sata / "index/tmp").exists())

    def test_existing_preparation_gains_local_runtime_without_rebuilding(self):
        self.write_prepared(self.nvme, marker=True)
        self.write_prepared(self.sata, marker=True)
        self.invoke()
        self.assertEqual(self.builds, 0)
        self.assertEqual(len(self.calls), 2 * len(sweep.IRNS))
        self.assertEqual((self.nvme / "tools/lib/libfixture.so").read_bytes(),
                         (self.sata / "tools/lib/libfixture.so").read_bytes())
        self.assertEqual(sweep.validate_runtime(self.nvme), sweep.validate_runtime(self.sata))

    def test_changed_sata_runtime_is_rejected_before_queries(self):
        self.invoke()
        library = self.sata / "tools/lib/libfixture.so"
        library.write_bytes(b"changed runtime")
        with self.assertRaisesRegex(ValueError, "changed local runtime library"):
            self.invoke()
        self.assertEqual(len(self.calls), 2 * len(sweep.IRNS))
        self.assertEqual(library.read_bytes(), b"changed runtime")

    def test_overlapping_work_directories_are_rejected_before_preparation(self):
        self.args.sata_workdir = self.nvme / "nested"
        with self.assertRaisesRegex(ValueError, "non-overlapping"):
            self.invoke()
        self.assertEqual(self.events, [])

    def test_rerun_reuses_preparation_and_preserves_previous_results(self):
        self.invoke()
        first = (self.nvme / "runs/run-0001/results.csv").read_bytes()
        self.invoke()
        self.assertEqual(self.builds, 1)
        self.assertEqual(len(self.calls), 4 * len(sweep.IRNS))
        self.assertEqual((self.nvme / "runs/run-0001/results.csv").read_bytes(), first)
        self.assertEqual(len(self.rows(self.nvme, 2)), len(sweep.IRNS))
        self.assertEqual(len(self.rows(self.sata, 2)), len(sweep.IRNS))

    def test_wrong_ratio_is_rejected_before_queries(self):
        self.write_prepared(self.nvme, marker=True)
        path = self.nvme / "index/build.ini"
        path.write_text(path.read_text().replace("Ratio=0.10", "Ratio=0.05"))
        with self.assertRaisesRegex(ValueError, "wrong target ratio"):
            self.invoke()
        self.assertFalse(self.calls)

    def test_wrong_build_profile_is_rejected(self):
        self.write_prepared(self.nvme, marker=True)
        path = self.nvme / "index/build.ini"
        path.write_text(path.read_text().replace("PostingPageLimit=4", "PostingPageLimit=3"))
        with self.assertRaisesRegex(ValueError, "recorded ratio"):
            self.invoke()
        self.assertFalse(self.calls)

    def test_unrelated_sata_build_is_preserved(self):
        self.write_prepared(self.nvme, marker=True)
        self.write_prepared(self.sata, marker=True)
        marker = self.sata / "prepared.json"
        marker.write_text('{"build_id": "other", "target_ratio": 0.1}')
        with self.assertRaisesRegex(ValueError, "different build"):
            self.invoke()
        self.assertEqual(json.loads(marker.read_text())["build_id"], "other")
        self.assertFalse(self.calls)

    def test_partial_sata_tree_is_not_overwritten(self):
        path = self.sata / "data"
        path.mkdir(parents=True)
        (path / "sentinel").write_text("keep")
        with self.assertRaises(FileExistsError):
            self.invoke()
        self.assertEqual((path / "sentinel").read_text(), "keep")
        self.assertFalse(self.calls)

    def test_no_fabricated_measurement_when_timing_is_missing(self):
        self.malformed_log = True
        with self.assertRaisesRegex(ValueError, "one timed batch"):
            self.invoke()
        self.assertEqual(self.rows(self.nvme), [])
        self.assertFalse((self.sata / "runs").exists())

    def test_failed_native_process_is_not_recorded(self):
        self.fail_query = True
        with self.assertRaises(subprocess.CalledProcessError):
            self.invoke()
        self.assertEqual(self.rows(self.nvme), [])
        self.assertFalse((self.sata / "runs").exists())

    def test_native_read_error_is_not_recorded_even_with_timing(self):
        self.read_error = True
        with self.assertRaisesRegex(ValueError, "Native query reported a read error"):
            self.invoke()
        self.assertEqual(self.rows(self.nvme), [])
        self.assertFalse((self.sata / "runs").exists())

    def test_failed_cache_drop_stops_before_native_query(self):
        self.fail_cache_drop = True
        with self.assertRaises(subprocess.CalledProcessError):
            self.invoke()
        self.assertEqual(self.events, ["prepare", "drop_caches"])
        self.assertFalse(self.calls)
        self.assertEqual(self.rows(self.nvme), [])
        self.assertFalse((self.sata / "runs").exists())

    def test_cache_drop_permission_failure_precedes_preparation(self):
        with patch.object(sweep, "cache_drop_command", side_effect=ValueError("cache-drop permission")):
            with self.assertRaisesRegex(ValueError, "cache-drop permission"):
                self.invoke()
        self.assertEqual(self.events, [])
        self.assertFalse(self.nvme.exists())


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Tiny mocked orchestration tests; no ANN benchmarks or cache eviction."""
import csv
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark/IVF"))
import heldout_warm as experiment


class HeldoutWarmTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("IVF_TEST_SCRATCH"))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.driver = self.root / "driver"
        self.driver.write_text("fixture")
        self.query = self.root / "query.bin"
        self.warmup = self.root / "heldout.bin"
        self.truth = self.root / "truth.bin"
        self.query.write_bytes(struct.pack("<II4B", 2, 2, 1, 2, 3, 4))
        self.warmup.write_bytes(struct.pack("<II6B", 3, 2, 5, 6, 7, 8, 9, 10))
        self.truth.write_bytes(struct.pack("<II", 2, 10) + bytes(2 * 10 * 8))
        self.prefix = self.root / "index"
        Path(str(self.prefix) + ".manifest").write_bytes(b"immutable fixture")
        self.args = experiment.parser().parse_args([
            "--driver", str(self.driver), "--index-prefix", str(self.prefix),
            "--query-file", str(self.query), "--gt-file", str(self.truth),
            "--warmup-query-file", str(self.warmup), "--nlist", "2",
            "--nprobes", "1,2", "--warmup-counts", "0,3", "--repeats", "2",
            "--output", str(self.root / "output"),
        ])
        self.calls = []

    def fake_execute(self, command, log, timeout, cpus):
        self.calls.append(command)
        Path(log).write_text("mocked: no native execution\n")
        if command[0] == "sudo":
            return 0.01
        def value(key):
            return command[command.index(key) + 1]
        count = int(value("--warmup_queries"))
        self.assertEqual("--warmup_query_file" in command, bool(count))
        if count:
            self.assertEqual(value("--warmup_query_file"), str(self.warmup.resolve()))
        record = {
            "baseline": "IVF", "phase": "query", "workload": "query",
            "nlist": 2, "nprobe": int(value("--nprobe")), "query_threads": 8,
            "query_count": 2, "explicit_warmup_query_count": count,
            "warmup_query_count_requested": count,
            "warmup_policy": "heldout_query_file_v1" if count else "none",
            "logical_fetch_stages": 2, "query_qps": 12.0, "recall": 95,
            "query_lat_p99_us": 10, "heap_pages_read": 2,
            "fetch_us_total": 4, "open_time_s": 1, "warmup_time_s": count * 0.1,
            "query_time_s": 0.2, "peak_process_rss_mb": 8,
        }
        Path(value("--result_file")).write_text(json.dumps(record))
        return 1.5

    def run_sweep(self):
        with patch.object(experiment.os, "access", return_value=True), \
             patch.object(experiment, "affinity", return_value={"selected": [0, 1]}), \
             patch.object(experiment, "execute", side_effect=self.fake_execute):
            return experiment.run_sweep(self.args)

    def test_trials_retain_cold_and_application_warm_results(self):
        rows = self.run_sweep()
        self.assertEqual(len(rows), 8)
        self.assertEqual({r["warmup_count"] for r in rows}, {0, 3})
        self.assertTrue(all(r["recall_at_10"] == 0.95 for r in rows))
        self.assertTrue(all(r["cache_policy"] == "uncontrolled" for r in rows))
        self.assertTrue(all("scope" not in r for r in rows))
        plan = json.loads((self.args.output / "plan.json").read_text())
        self.assertIn("sha256", plan["identities"]["warmup_queries"])
        self.assertIn("same_index", plan["warming_policy"])
        self.assertNotIn("scope", plan["settings"])
        with (self.args.output / "results.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 8)

    def test_default_repeat_runs_each_condition_once(self):
        self.args.repeats = experiment.parser().get_default("repeats")
        self.assertEqual(self.args.repeats, 1)
        rows = self.run_sweep()
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["repeat"] for row in rows}, {1})
        self.assertEqual(
            {(row["nprobe"], row["warmup_count"]) for row in rows},
            {(1, 0), (1, 3), (2, 0), (2, 3)},
        )

    def test_eviction_happens_once_immediately_before_each_process(self):
        self.args.drop_caches = True
        self.run_sweep()
        self.assertEqual(len(self.calls), 16)
        for offset in range(0, 16, 2):
            self.assertEqual(self.calls[offset][:2], ["sudo", "-n"])
            self.assertIn("/proc/sys/vm/drop_caches", self.calls[offset][-1])
            self.assertEqual(self.calls[offset + 1][0], str(self.driver.resolve()))

    def test_eviction_failure_does_not_launch_query(self):
        self.args.drop_caches = True
        with patch.object(experiment.os, "access", return_value=True), \
             patch.object(experiment, "affinity", return_value={}), \
             patch.object(experiment, "execute", side_effect=ValueError("sudo denied")) as execute:
            with self.assertRaisesRegex(ValueError, "sudo denied"):
                experiment.run_sweep(self.args)
            self.assertEqual(execute.call_count, 1)
        self.assertTrue((self.args.output / "plan.json").exists())
        self.assertFalse((self.args.output / "results.csv").exists())

    def test_existing_output_is_never_overwritten(self):
        self.args.output.mkdir()
        sentinel = self.args.output / "user.txt"
        sentinel.write_text("keep")
        with self.assertRaises(FileExistsError):
            self.run_sweep()
        self.assertEqual(sentinel.read_text(), "keep")
        self.assertFalse(self.calls)

    def test_invalid_counts_and_same_file_fail_before_execution(self):
        for counts in ("0,0", "0,4", "100001"):
            self.args.warmup_counts = counts
            with self.assertRaises(ValueError):
                self.run_sweep()
        self.args.warmup_counts = "0,2"
        self.args.warmup_query_file = self.query
        with self.assertRaisesRegex(ValueError, "must differ"):
            self.run_sweep()
        self.assertFalse(self.calls)

    def test_invalid_native_policy_is_not_published_in_summary(self):
        original = self.fake_execute
        def wrong_policy(command, log, timeout, cpus):
            result = original(command, log, timeout, cpus)
            path = Path(command[command.index("--result_file") + 1])
            record = json.loads(path.read_text())
            record["warmup_policy"] = "frozen_base_centroid_grid_v1"
            path.write_text(json.dumps(record))
            return result
        self.fake_execute = wrong_policy
        with self.assertRaisesRegex(ValueError, "warmup_policy"):
            self.run_sweep()
        self.assertFalse((self.args.output / "results.csv").exists())


if __name__ == "__main__":
    unittest.main()

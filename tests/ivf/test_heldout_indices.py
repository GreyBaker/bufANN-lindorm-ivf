#!/usr/bin/env python3
"""Reuse/planning tests with tiny synthetic manifests; no ANN or real eviction."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark/IVF"))
import heldout_indices as indices
import heldout_warm
from harness import SUFFIXES, NATIVE_SUFFIXES


class IndexReuseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("IVF_TEST_SCRATCH"))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.existing = self.root / "existing indices"
        self.existing.mkdir()
        self.args = type("Args", (), {
            "search_root": [self.existing], "index": [],
            "prepare_root": self.root / "new preparations",
            "prepare_missing": False, "output": self.root / "evidence/indices.json",
        })()

    def bundle(self, root, nlist, threads=16, pq=b"shared PQ"):
        prefix = Path(root) / f"nlist-{nlist}/index/sift100m"
        prefix.parent.mkdir(parents=True)
        rows = [
            "IVFINDEX4 l2 global_nonresidual_pq8_external_unverified faiss-1.9.0-cpu1",
            f"uint8 128 {nlist} 64 100000000 90000000 0 100000000 4096 262144",
            f"training 1 10 0 {threads} 96",
            "trainer lv-plus random_partition 64",
            "training_search 3 128 pca95_refit_each_pass_initial_refinement",
            "routing 16 200 128 64 100 103079215104",
            "optimized_modes 1",
            "native_routing pca-refined 128 1 0.95 3 10000000000 55",
            "source 12800000008 0", "source 6 0", "source 6400000008 0",
        ]
        for suffix in SUFFIXES + NATIVE_SUFFIXES:
            if suffix == ".manifest":
                continue
            payload = pq if suffix == ".pq.bin" else b"tiny fixture"
            Path(str(prefix) + suffix).write_bytes(payload)
            rows.append(f"{suffix} {len(payload)} 0")
        Path(str(prefix) + ".manifest").write_text("\n".join(rows) + "\n")
        return prefix

    def invoke(self):
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return indices.run(self.args)

    def populate(self, exclude=()):
        return {n: self.bundle(self.existing, n) for n in indices.GRID if n not in exclude}

    def test_fixed_warmup_defaults_are_four_trials_not_a_posting_count_sweep(self):
        defaults = heldout_warm.parser()
        self.assertEqual(indices.GRID, {500000: (108, 224)})
        self.assertEqual(defaults.get_default("nlist"), 500000)
        self.assertEqual(defaults.get_default("nprobes"), "108,224")
        self.assertEqual(defaults.get_default("warmup_counts"), "0,10000")
        self.assertEqual(defaults.get_default("repeats"), 1)

    def test_reuses_all_indices_without_build_inputs_or_matching_build_workers(self):
        self.populate()
        before = {p: p.read_bytes() for p in self.existing.rglob("*") if p.is_file()}
        self.args.prepare_missing = True
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(indices, "prepare_missing") as prepare:
            plan = self.invoke()
        prepare.assert_not_called()
        self.assertEqual([r["nlist"] for r in plan["indices"]], list(indices.GRID))
        self.assertTrue(all(r["action"] == "reuse" for r in plan["indices"]))
        self.assertTrue(all(r["build_threads"] == 16 for r in plan["indices"]))
        self.assertEqual(len(self.stdout.getvalue().splitlines()), 1)
        for path, payload in before.items():
            self.assertEqual(path.read_bytes(), payload)

    def test_only_missing_list_is_prepared(self):
        self.args.prepare_missing = True
        pivots = self.root / "pq64"
        Path(str(pivots) + "_pq_pivots.bin").write_bytes(b"shared PQ")
        def prepare(nlist, root, evidence, expected_pq):
            self.assertEqual(nlist, 500000)
            return indices.inspect_index(self.bundle(root, nlist), nlist)
        with patch.dict(os.environ, {"IVF_PQ_PREFIX": str(pivots)}), \
                patch.object(indices, "prepare_missing", side_effect=prepare) as prepare:
            plan = self.invoke()
        prepare.assert_called_once()
        self.assertEqual([r["action"] for r in plan["indices"]],
                         ["prepared"])
        self.assertEqual(json.loads(self.args.output.read_text()), plan)

    def test_clean_system_plans_missing_without_preparing(self):
        self.args.search_root = []
        with patch.object(indices, "prepare_missing") as prepare:
            plan = self.invoke()
        prepare.assert_not_called()
        self.assertTrue(all(r["action"] == "missing" for r in plan["indices"]))
        self.assertEqual(self.stdout.getvalue(), "")

    def test_clean_system_prepares_in_requested_order(self):
        self.args.search_root = []
        self.args.prepare_missing = True
        prefix = self.root / "pq64"
        Path(str(prefix) + "_pq_pivots.bin").write_bytes(b"shared PQ")
        calls = []
        def prepare(nlist, root, evidence, expected_pq):
            calls.append(nlist)
            return indices.inspect_index(self.bundle(root, nlist), nlist)
        with patch.dict(os.environ, {"IVF_PQ_PREFIX": str(prefix)}), \
                patch.object(indices, "prepare_missing", side_effect=prepare):
            plan = self.invoke()
        self.assertEqual(calls, list(indices.GRID))
        self.assertTrue(all(r["action"] == "prepared" for r in plan["indices"]))

    def test_incomplete_index_does_not_trigger_rebuild(self):
        prefixes = self.populate()
        missing = Path(str(prefixes[500000]) + ".heap")
        missing.unlink()  # Only this test's own fixture.
        self.args.prepare_missing = True
        with patch.object(indices, "prepare_missing") as prepare:
            with self.assertRaisesRegex(ValueError, "incomplete/incompatible"):
                self.invoke()
        prepare.assert_not_called()
        self.assertFalse(self.args.output.exists())

    def test_different_training_is_rejected_not_rebuilt(self):
        prefix = self.bundle(self.existing, 500000)
        manifest = Path(str(prefix) + ".manifest")
        manifest.write_text(manifest.read_text().replace("training 1 10", "training 1 15"))
        with self.assertRaisesRegex(ValueError, "incomplete/incompatible"):
            self.invoke()
        self.assertIn("training 1 15", manifest.read_text())

    def test_legacy_format_and_different_training_search_are_not_reused(self):
        prefix = self.bundle(self.existing, 500000)
        manifest = Path(str(prefix) + ".manifest")
        original = manifest.read_text()
        for old, new in (("IVFINDEX4", "IVFINDEX3"),
                         ("training_search 3 128", "training_search 2 64")):
            manifest.write_text(original.replace(old, new))
            with self.subTest(change=new), self.assertRaisesRegex(ValueError, "incomplete/incompatible"):
                self.invoke()
        self.assertFalse(self.args.output.exists())

    def test_multiple_builds_require_explicit_choice(self):
        first = self.bundle(self.existing / "first", 500000, threads=16)
        self.bundle(self.existing / "second", 500000, threads=32)
        with self.assertRaisesRegex(ValueError, "Multiple different"):
            self.invoke()
        self.args.index = [f"500000={first}"]
        plan = self.invoke()
        self.assertEqual(plan["indices"][0]["index_prefix"], str(first.resolve()))

    def test_identical_bundle_copies_are_not_ambiguous(self):
        self.bundle(self.existing / "first", 500000)
        self.bundle(self.existing / "second", 500000)
        plan = self.invoke()
        self.assertEqual(plan["indices"][0]["action"], "reuse")

    def test_search_root_priority_is_respected(self):
        first = self.bundle(self.existing, 500000)
        second_root = self.root / "second"
        self.bundle(second_root, 500000, threads=32)
        self.args.search_root.append(second_root)
        plan = self.invoke()
        self.assertEqual(plan["indices"][0]["index_prefix"], str(first.resolve()))

    def test_partial_canonical_work_is_preserved(self):
        work = self.args.prepare_root / "nlist-500000/sift100m/IVF/query"
        work.mkdir(parents=True)
        sentinel = work / "partial.heap"
        sentinel.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "Partial/occupied"):
            self.invoke()
        self.assertEqual(sentinel.read_bytes(), b"keep")

    def test_other_nlists_are_ignored_not_prepared(self):
        self.bundle(self.existing, 500000)
        self.bundle(self.existing, 600000, pq=b"different PQ")
        self.bundle(self.existing, 400000, pq=b"different PQ")
        self.args.prepare_missing = True
        with patch.object(indices, "prepare_missing") as prepare:
            plan = self.invoke()
        prepare.assert_not_called()
        self.assertEqual(indices.GRID, {500000: (108, 224)})
        self.assertEqual([(r["nlist"], r["nprobes"]) for r in plan["indices"]],
                         [(500000, [108, 224])])

    def test_existing_plan_is_not_overwritten(self):
        self.args.output.parent.mkdir()
        self.args.output.write_text("keep")
        with self.assertRaisesRegex(ValueError, "Evidence already exists"):
            self.invoke()
        self.assertEqual(self.args.output.read_text(), "keep")

    def test_existing_query_and_truth_are_suggested_without_raw_vectors(self):
        prefix = self.bundle(self.existing, 500000)
        work = prefix.parent.parent
        (work / "data").mkdir()
        (work / "groundtruth").mkdir()
        query = work / "data/query.bin"
        truth = work / "groundtruth/truth.bin"
        query.write_bytes(struct.pack("<II", 2, 128) + bytes(256))
        truth.write_bytes(struct.pack("<II", 2, 10) + bytes(160))
        plan = self.invoke()
        self.assertEqual(plan["indices"][0]["query_file"], str(query.resolve()))
        self.assertEqual(plan["indices"][0]["gt_file"], str(truth.resolve()))

    def test_failed_preparation_retains_inventory(self):
        self.args.prepare_missing = True
        pivots = self.root / "pq64"
        Path(str(pivots) + "_pq_pivots.bin").write_bytes(b"shared PQ")
        with patch.dict(os.environ, {"IVF_PQ_PREFIX": str(pivots)}), \
                patch.object(indices, "prepare_missing", side_effect=ValueError("build failed")):
            with self.assertRaisesRegex(ValueError, "build failed"):
                self.invoke()
        plan = json.loads(self.args.output.read_text())
        self.assertEqual(plan["indices"][0]["action"], "missing")

    def test_prepare_uses_new_workers_and_fixed_preset_only_for_new_build(self):
        pivots = self.root / "pq64_pq_pivots.bin"
        pivots.write_bytes(b"shared PQ")
        env = dict(DATA_BIN="base.bin", QUERY_BIN="query.bin",
                   IVF_PQ_PREFIX=str(self.root / "pq64"), IVF_BUILD_DIR="build",
                   IVF_GT_FILE="truth.bin", IVF_BUILD_THREADS="24",
                   IVF_MAX_REPS="15", IVF_COST_MODEL_REPORT="do-not-inherit")
        def execute(command, log, timeout, cpus, env, cwd):
            self.assertEqual(env["IVF_BUILD_THREADS"], "24")
            self.assertEqual(env["IVF_MAX_REPS"], "10")
            self.assertNotIn("IVF_COST_MODEL_REPORT", env)
            self.assertEqual(env["QUERY_THREADS"], "8")
            self.assertEqual(env["OMP_NUM_THREADS"], "24")
            work = Path(env["EVAL_TEMPFILES"]) / "sift100m/IVF/query"
            # Match the fixture helper's nlist/index layout.
            made = self.bundle(work.parent, 500000, threads=24)
            (work / "index").mkdir(parents=True)
            for source in made.parent.iterdir():
                (work / "index" / source.name).write_bytes(source.read_bytes())
        with patch.dict(os.environ, env), patch.object(indices, "header"), \
                patch.object(indices, "query_truth_shapes"), \
                patch.object(indices, "execute", side_effect=execute):
            record = indices.prepare_missing(500000, self.args.prepare_root,
                                             self.root, indices.digest(pivots))
        self.assertEqual(record["build_threads"], 24)


if __name__ == "__main__":
    unittest.main()

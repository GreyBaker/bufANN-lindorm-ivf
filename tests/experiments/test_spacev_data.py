"""Tiny Python-only signed input, trace, coverage and tie-aware scoring oracles."""

from pathlib import Path
import json
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark/experiments"))
import spacev_data as data


def write_matrix(path, rows):
    rows = np.asarray(rows, dtype=np.int8)
    with Path(path).open("xb") as stream:
        stream.write(struct.pack("<II", *rows.shape))
        rows.tofile(stream)


class DataTests(unittest.TestCase):
    def test_disjoint_sorted_pools_reversible_mapping_and_signed_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = np.arange(-120, 120, dtype=np.int8).reshape(80, 3)
            write_matrix(root / "source.bin", source)
            first = data.materialize_pools(root / "source.bin", root / "one", 25, 25, 81, 11)
            second = data.materialize_pools(root / "source.bin", root / "two", 25, 25, 81, 11)
            self.assertEqual(first, second)
            b = np.load(root / "one/base-source-rows.npy")
            c = np.load(root / "one/candidate-source-rows.npy")
            self.assertEqual(len(np.unique(np.concatenate((b, c)))), 50)
            self.assertTrue(np.all(b[:-1] < b[1:]))
            self.assertTrue(np.all(c[:-1] < c[1:]))
            np.testing.assert_array_equal(data.matrix(root / "one/base.bin"), source[b])
            np.testing.assert_array_equal(data.matrix(root / "one/combined.bin"),
                                          source[np.concatenate((b, c))])
            self.assertTrue(np.any(data.matrix(root / "one/combined.bin") < 0))
            with self.assertRaises(FileExistsError):
                data.materialize_pools(root / "source.bin", root / "one", 25, 25, 81)

    def test_original_1402m_header_allocation_without_any_large_data(self):
        blocks = list(data.sample_blocks(np.random.default_rng(81), 0, 1_402_000_000,
                                       200_000_000, 100_000_000))
        self.assertEqual(sum(n for _, _, n in blocks), 200_000_000)
        self.assertEqual(sum(size for _, size, _ in blocks), 1_402_000_000)
        self.assertTrue(all(0 <= count <= size <= 100_000_000 for _, size, count in blocks))
        self.assertEqual(blocks[0][0], 0)
        for first, second in zip(blocks, blocks[1:]):
            self.assertEqual(first[0] + first[1], second[0])

    def test_disjoint_frozen_query_cohorts_and_minimum_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = np.arange(-60, 60, dtype=np.int8).reshape(40, 3)
            write_matrix(root / "queries.bin", source)
            record = data.materialize_queries(root / "queries.bin", root / "out",
                                              {"tuning": 2, "replay": 10, "end": 10}, 91)
            ids = np.load(root / "out/source-rows.npy")
            self.assertEqual(len(np.unique(ids)), 22)
            np.testing.assert_array_equal(data.matrix(root / "out/all.bin"), source[ids])
            for name, info in record["cohorts"].items():
                start, size = info["offset"], info["count"]
                np.testing.assert_array_equal(data.matrix(root / f"out/{name}.bin"),
                                              source[ids[start:start + size]])
            with self.assertRaisesRegex(ValueError, "at least"):
                data.materialize_queries(root / "queries.bin", root / "bad",
                                          {"tuning": 41}, 91)
            milestones = {"milestone-005": 4, "milestone-010": 4,
                          "milestone-015": 4, "milestone-020": 4}
            data.materialize_queries(root / "queries.bin", root / "milestones",
                                     milestones, 91, excluded_rows=ids)
            new_ids = np.load(root / "milestones/source-rows.npy")
            self.assertEqual(len(np.unique(np.concatenate((ids, new_ids)))), 38)
            np.testing.assert_array_equal(data.matrix(root / "milestones/all.bin"), source[new_ids])

    def test_current_live_deletions_include_prior_inserts_and_no_candidate_reuse(self):
        with tempfile.TemporaryDirectory(prefix="spacev space ") as temporary:
            root = Path(temporary)
            trace = root / "trace"
            record = data.make_trace(trace, 10, 10, 2, 5, 2)
            seen = set(range(10))
            deleted_prior_insert = False
            masks = dict((epoch, mask.copy())
                         for epoch, mask in data.live_masks(trace, 10, 20, 5))
            self.assertEqual(len(masks), 6)
            for epoch in range(1, 6):
                inserts = data.read_ids(trace / f"insert-{epoch:03}.u32")
                deletes = data.read_ids(trace / f"delete-{epoch:03}.u32")
                self.assertEqual(int(masks[epoch].sum()), 10)
                self.assertTrue(np.all(masks[epoch - 1][deletes]))
                self.assertFalse(seen.intersection(map(int, inserts)))
                seen.update(map(int, inserts))
                deleted_prior_insert |= bool(np.any(deletes >= 10))
                self.assertEqual(record["rounds"][epoch]["epoch"], epoch)
                self.assertEqual(record["rounds"][epoch]["original_survivors"],
                                 int(masks[epoch][:10].sum()))
            self.assertTrue(deleted_prior_insert)
            self.assertEqual(seen, set(range(20)))
            for line in (trace / "schedule.tsv").read_text().splitlines():
                for token in line.split("\t"):
                    self.assertTrue(Path(json.loads(token)).is_absolute())
                    self.assertTrue(Path(json.loads(token)).is_file())

    def test_reused_insert_and_nonlive_delete_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data.make_trace(root / "trace", 10, 10, 2, 2, 2)
            path = root / "trace/insert-002.u32"
            path.unlink()
            data.write_ids(path, [10, 10])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                list(data.live_masks(root / "trace", 10, 20, 2))

    def test_gt_coverage_signed_thresholds_boundary_ties_and_short_answers(self):
        vectors = np.array([[-128 + i] for i in range(11)] + [[-119]], dtype=np.int8)
        queries = np.array([[-128]], dtype=np.int8)
        active = np.ones(len(vectors), dtype=bool)
        # Arbitrary top10 excludes ID11, tied with ID9 at the boundary.
        gt = np.arange(10, dtype=np.uint32).reshape(1, 10)
        thresholds = data.exact_thresholds(vectors, queries, gt, active)
        self.assertEqual(thresholds.tolist(), [81])
        returned = np.array([list(range(9)) + [11]], dtype="<u4")
        distances = np.array([[i * i for i in range(9)] + [81]], dtype="<f4")
        self.assertEqual(data.score(vectors, queries, returned, distances, thresholds, active), 1)
        returned[0, -2:] = 0xFFFFFFFF
        distances[0, -2:] = np.inf
        self.assertEqual(data.score(vectors, queries, returned, distances, thresholds, active), .8)
        active[9] = False
        with self.assertRaisesRegex(ValueError, "undercoverage.*increase"):
            data.exact_thresholds(vectors, queries, gt, active)

    def test_invalid_ann_slots_are_reported_without_failing_recall(self):
        vectors = np.arange(-128, -108, dtype=np.int8).reshape(20, 1)
        queries = np.array([[-128]], dtype=np.int8)
        ids = np.arange(10, dtype="<u4").reshape(1, 10)
        distances = np.square(np.arange(10, dtype="<f4")).reshape(1, 10)
        active = np.ones(20, dtype=bool)
        threshold = np.array([81], dtype="<i8")
        for invalid, diagnostic, recall in (
                ("duplicate", "neighbor_duplicates", .9), ("inactive", "neighbor_inactive", .9),
                ("bounds", "neighbor_out_of_bounds", .9), ("distance", "neighbor_distance_mismatches", 1.),
                ("padding", "neighbor_bad_padding", .9)):
            ii, dd, aa = ids.copy(), distances.copy(), active.copy()
            if invalid == "duplicate":
                ii[0, 1] = ii[0, 0]
            elif invalid == "inactive":
                aa[9] = False
            elif invalid == "bounds":
                ii[0, 9] = 20
            elif invalid == "distance":
                dd[0, 9] += 1
            elif invalid == "padding":
                ii[0, 9], dd[0, 9] = 0xFFFFFFFF, 0
            with self.subTest(invalid=invalid):
                diagnostics = {}
                self.assertEqual(data.score(vectors, queries, ii, dd, threshold, aa, diagnostics=diagnostics), recall)
                self.assertEqual({key: count for key, count in diagnostics.items() if count}, {diagnostic: 1})

    def test_planar_gt_and_interleaved_ann_are_not_confused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ids = np.arange(20, dtype="<u4").reshape(2, 10)
            distances = np.square(ids.astype("<f4"))
            gt = root / "gt.bin"
            with gt.open("xb") as stream:
                stream.write(struct.pack("<II", 2, 10))
                ids.tofile(stream)
                distances.tofile(stream)
            ii, dd = data.gt_planes(gt, 2)
            np.testing.assert_array_equal(ii, ids)
            np.testing.assert_array_equal(dd, distances)
            pairs = np.empty((2, 10), dtype=[("id", "<u4"), ("distance", "<f4")])
            pairs["id"], pairs["distance"] = ids, distances
            ann = root / "ann.bin"
            with ann.open("xb") as stream:
                stream.write(struct.pack("<II", 2, 10))
                pairs.tofile(stream)
            ii, dd = data.neighbors(ann, 2)
            np.testing.assert_array_equal(ii, ids)
            np.testing.assert_array_equal(dd, distances)
            del ii, dd  # Release mapped fixture files before Windows directory cleanup.


if __name__ == "__main__":
    unittest.main()

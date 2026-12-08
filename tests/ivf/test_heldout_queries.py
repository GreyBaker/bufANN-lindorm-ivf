#!/usr/bin/env python3
"""Tiny held-out acquisition fixtures with mocked HTTP; never download real data."""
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
import heldout_queries as queries


class QueryInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("IVF_TEST_SCRATCH"))
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.query = self.root / "query.bin"
        self.output = self.root / "warmup.bin"
        self.query.write_bytes(struct.pack("<II", 2, 128) + bytes([0]) * 128 + bytes([1]) * 128)

    def response(self, *, status=206, short=False):
        payload = b"".join(bytes([i]) * 128 for i in range(16))
        response = io.BytesIO(payload[:-1] if short else payload)
        response.status = status
        first = 8 + queries.START_ROW * 128
        response.headers = {"Content-Range":
                            f"bytes {first}-{first + 16 * 128 - 1}/{8 + queries.SOURCE_ROWS * 128}"}
        return response

    def test_seeded_queries_exclude_measured_and_record_source_ids(self):
        with patch.object(queries.urllib.request, "urlopen", return_value=self.response()) as fetch:
            queries.acquire(self.query, self.output, count=3, pool_rows=16)
        request = fetch.call_args.args[0]
        self.assertIn("bytes=12800000008-", request.get_header("Range"))
        rows, payload = queries.matrix(self.output, 3)
        self.assertEqual(rows, 3)
        self.assertTrue(all(payload[i:i + 128] not in (bytes(128), bytes([1]) * 128)
                            for i in range(0, len(payload), 128)))
        provenance = json.loads(self.output.with_suffix(".provenance.json").read_text())
        self.assertEqual(len(provenance["source_row_ids"]), 3)
        self.assertTrue(all(i >= 100000000 for i in provenance["source_row_ids"]))

    def test_reuses_existing_without_network_or_overwrite(self):
        payload = struct.pack("<II", 3, 128) + bytes([9]) * (3 * 128)
        self.output.write_bytes(payload)
        with patch.object(queries.urllib.request, "urlopen") as fetch:
            queries.acquire(self.query, self.output, count=3, pool_rows=16)
        fetch.assert_not_called()
        self.assertEqual(self.output.read_bytes(), payload)
        self.assertFalse(self.output.with_suffix(".provenance.json").exists())

    def test_existing_overlap_is_not_replaced(self):
        self.output.write_bytes(self.query.read_bytes())
        before = self.output.read_bytes()
        with patch.object(queries.urllib.request, "urlopen") as fetch:
            with self.assertRaisesRegex(ValueError, "overlap"):
                queries.acquire(self.query, self.output, count=2, pool_rows=16)
        fetch.assert_not_called()
        self.assertEqual(self.output.read_bytes(), before)

    def test_bad_http_or_short_response_does_not_publish_input(self):
        for response in (self.response(status=200), self.response(short=True)):
            with patch.object(queries.urllib.request, "urlopen", return_value=response):
                with self.assertRaises(ValueError):
                    queries.acquire(self.query, self.output, count=3, pool_rows=16)
            self.assertFalse(self.output.exists())

    def test_partial_provenance_is_preserved(self):
        provenance = self.output.with_suffix(".provenance.json")
        provenance.write_text("keep")
        with patch.object(queries.urllib.request, "urlopen") as fetch:
            with self.assertRaisesRegex(ValueError, "Partial"):
                queries.acquire(self.query, self.output, count=3, pool_rows=16)
        fetch.assert_not_called()
        self.assertEqual(provenance.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()

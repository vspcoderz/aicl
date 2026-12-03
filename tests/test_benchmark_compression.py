"""Regression tests for the compression benchmark's measurement contract."""
import contextlib
import io
import unittest
from unittest.mock import patch

from scripts.benchmark_compression import main, measure


class FakeAicl:
    def encode(self, text):
        return list(text)

    def decode(self, ids):
        return "".join(ids)


class FakeGpt:
    def encode_ordinary(self, text):
        return list(text + text)


class CompressionBenchmarkTests(unittest.TestCase):
    def test_equal_segmentation_and_token_ratio(self):
        result = measure(["ab", "c"], FakeAicl(), FakeGpt())
        self.assertEqual(result["examples"], 2)
        self.assertEqual(result["aicl_tokens"], 3)
        self.assertEqual(result["gpt4o_tokens"], 6)
        self.assertEqual(result["gpt4o_per_aicl"], 2.0)
        self.assertEqual(result["roundtrip_failures"], 0)

    def test_empty_population_has_no_ratio(self):
        self.assertIsNone(measure([], FakeAicl(), FakeGpt())["gpt4o_per_aicl"])

    def test_cli_forwards_optimal_mode(self):
        result = {name: {"roundtrip_failures": 0} for name in ("bench8", "heldout55", "unseen600")}
        with patch("scripts.benchmark_compression.run", return_value=result) as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--mode", "optimal"]), 0)
        self.assertEqual(run.call_args.args[2], "optimal")

    def test_reports_roundtrip_failure(self):
        class BrokenAicl(FakeAicl):
            def decode(self, ids):
                return "wrong"

        self.assertEqual(measure(["text"], BrokenAicl(), FakeGpt())["roundtrip_failures"], 1)


if __name__ == "__main__":
    unittest.main()

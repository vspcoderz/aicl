"""Regression checks for the recursive compositional pair-token layer."""

import random
import unittest

from aicl.tokenizer import (
    PAIR_BASE,
    AICLTokenizer,
    _pair_base,
    _pair_encode_ids,
    _pair_expand_ids,
)
from scripts.benchmark_large import chunk_text, select_categories


class PairLayerTests(unittest.TestCase):
    def test_roundtrip_every_length(self) -> None:
        tok = AICLTokenizer(mode="bpe")
        base = tok.encode("The quick brown fox jumps over the lazy dog and runs off " * 4)
        for n in range(65):
            ids = base[:n]
            paired = _pair_encode_ids(ids, tok._merge_base, tok._num_merges)
            self.assertEqual(_pair_expand_ids(paired, tok._merge_base, tok._num_merges), ids)

    def test_pair_mode_is_shorter_and_lossless(self) -> None:
        pair_tok = AICLTokenizer(mode="pair")
        bpe_tok = AICLTokenizer(mode="bpe")
        for text in ("", "a", "hello world", "SELECT * FROM t;", "café 🚀 and \ue000 PUA"):
            with self.subTest(text=text[:24]):
                paired = pair_tok.encode(text)
                plain = bpe_tok.encode(text)
                self.assertLessEqual(len(paired), len(plain))
                self.assertEqual(pair_tok.decode(paired), text)
                self.assertEqual(pair_tok.decode(plain), text)

    def test_dynamic_pair_base_avoids_merge_range(self) -> None:
        # A (hypothetical) vocabulary whose merge range extends past the
        # default PAIR_BASE must shift pair IDs clear of ordinary IDs.
        merge_base, num_merges = 100_000, 21_000_000
        self.assertGreaterEqual(_pair_base(merge_base, num_merges), merge_base + num_merges)
        ids = [merge_base, merge_base + 19_999_999, merge_base + 1]
        paired = _pair_encode_ids(ids, merge_base, num_merges)
        self.assertTrue(all(token >= _pair_base(merge_base, num_merges) or token in ids for token in paired))
        self.assertEqual(_pair_expand_ids(paired, merge_base, num_merges), ids)
        # Default vocabulary keeps the historical PAIR_BASE.
        self.assertEqual(_pair_base(100_000, 187_565), PAIR_BASE)
        self.assertGreater(PAIR_BASE, 100_000 + 187_565)


class BenchmarkLargeHelpersTests(unittest.TestCase):
    def test_chunk_text_respects_limit(self) -> None:
        text = "\n".join(f"line {i} " + "x" * 50 for i in range(200))
        chunks = chunk_text(text, 500)
        self.assertTrue(chunks)
        self.assertTrue(all(0 < len(chunk) <= 500 for chunk in chunks))
        long_line = "y" * 2500
        chunks = chunk_text(long_line, 1000)
        self.assertEqual([len(c) for c in chunks], [1000, 1000, 500])

    def test_select_categories_random_is_disjoint(self) -> None:
        pools = {
            "a": [f"a{i}" for i in range(100)],
            "b": [f"b{i}" for i in range(100)],
        }
        rng = random.Random(7)
        selected = select_categories(pools, cap=10, rng=rng, include_random=True)
        self.assertEqual(len(selected["random"]), 10)
        seen: set[str] = set()
        for texts in selected.values():
            for text in texts:
                self.assertNotIn(text, seen)
                seen.add(text)


if __name__ == "__main__":
    unittest.main()

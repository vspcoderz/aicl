"""Regression checks for opt-in optimal encoding without vocabulary training."""
import random
import unittest

from aicl import encoder
from aicl.tokenizer import AICLTokenizer, CP_BASE, _encode_ids_bpe, _expand_table, _native_optimal

try:
    from aicl import _native
except ImportError:
    _native = None


def reference_segment(text, pieces):
    """Simple independent shortest-path oracle with reference tie-breaking."""
    lengths = sorted({len(piece) for piece in pieces if len(piece) > 1})
    costs = [0] * (len(text) + 1)
    choices = [None] * len(text)
    for i in range(len(text) - 1, -1, -1):
        best, token, end = 1 + costs[i + 1], CP_BASE + ord(text[i]), i + 1
        for length in lengths:
            j = i + length
            if j > len(text):
                break
            candidate = pieces.get(text[i:j])
            if candidate is not None and 1 + costs[j] < best:
                best, token, end = 1 + costs[j], candidate, j
        costs[i], choices[i] = best, (token, end)
    result = []
    pos = 0
    while pos < len(text):
        token, pos = choices[pos]
        result.append(token)
    return result


@unittest.skipIf(_native is None or not hasattr(_native, "build_optimal"), "native optimal extension not installed")
class NativeOptimalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.default = AICLTokenizer(mode="bpe")
        cls.optimal = AICLTokenizer(cls.default.vocab, mode="optimal")
        cls.pieces = {}
        for token, piece in _expand_table(cls.default.vocab["merges"]).items():
            if piece:
                cls.pieces[piece] = min(token, cls.pieces.get(piece, token))

    def test_global_optimum_and_tie_order(self):
        index = _native.build_optimal({"abc": 100, "ab": 101, "cd": 102, "bc": 103})
        self.assertEqual(_native.optimal_segment(index, "abcd"), [101, 102])
        self.assertEqual(_native.optimal_segment(index, "abc"), [100])
        index = _native.build_optimal({"ab": 101, "abc": 100, "cx": 104})
        self.assertEqual(_native.optimal_segment(index, "abcx"), [101, 104])

    def test_default_and_optimal_match_reference(self):
        rng = random.Random(492)
        texts = ["", "hello world", "SELECT * FROM t;", "café 🎉", "x\ue000y", "\ud800", "A\nB\tC"]
        texts += ["".join(rng.choices("abc ! \ue000é🚀", k=rng.randrange(60))) for _ in range(100)]
        for text in texts:
            with self.subTest(text=repr(text)):
                self.assertEqual(self.default.encode(text), _encode_ids_bpe(text, self.default.vocab))
                ids = self.optimal.encode(text)
                self.assertEqual(ids, reference_segment(encoder.encode(text)["output"], self.pieces))
                self.assertEqual(self.optimal.decode(ids), text)
                self.assertLessEqual(len(ids), len(self.default.encode(text)))
        self.assertEqual(self.optimal.encode_batch(texts), [self.optimal.encode(t) for t in texts])

    def test_duplicate_expansion_prefers_smallest_id(self):
        a, b = CP_BASE + ord("a"), CP_BASE + ord("b")
        merges = {101: {"a": a, "b": b, "rank": 0}, 100: {"a": a, "b": b, "rank": 1}}
        index = _native_optimal(merges)
        self.assertEqual(_native.optimal_segment(index, "ab"), [100])

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            AICLTokenizer(mode="other")


if __name__ == "__main__":
    unittest.main()

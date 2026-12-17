"""Regression tests for token-ID validation, cache bounds and the trainer.

These cover behaviors that were previously silent: decoding invalid IDs
dropped them (or aliased them onto code points), every distinct vocabulary
object leaked its compiled index forever, and a missing explicit vocabulary
path returned an empty vocabulary.
"""

import json
import random
import unittest
from pathlib import Path
from unittest import mock

import aicl
from aicl import tokenizer as tokenizer_module
from aicl.tokenizer import (
    CODEC_VERSION,
    DEFAULT_MERGE_BASE,
    PAIR_LEVELS,
    _EXPAND_CACHE,
    _NATIVE_BPE_CACHE,
    _PAIR_INDEX_CACHE,
    _IdentityCache,
    _pair_base,
    _pair_encode_ids,
    _pair_expand_ids,
    _pair_spaces,
    cp_to_id,
    train_tokenizer,
)


def _naive_train(
    aicl_corpus,
    *,
    num_merges: int = 4096,
    merge_base: int = DEFAULT_MERGE_BASE,
    max_token_length: int = 5,
    min_frequency: int = 2,
) -> dict:
    """The historical repeated-scan trainer, kept as a differential oracle."""

    sequences = [[cp_to_id(ch) for ch in text] for text in aicl_corpus]
    merges: dict[int, dict[str, int]] = {}
    token_lengths: dict[int, int] = {}
    rank = 0
    for _ in range(num_merges):
        pair_counts: dict[str, int] = {}
        for sequence in sequences:
            for index in range(len(sequence) - 1):
                left, right = sequence[index], sequence[index + 1]
                if token_lengths.get(left, 1) + token_lengths.get(right, 1) > max_token_length:
                    continue
                key = f"{left}:{right}"
                pair_counts[key] = pair_counts.get(key, 0) + 1
        best_key = None
        best_count = 0
        for key, count in pair_counts.items():
            if count < min_frequency:
                continue
            if count > best_count or (count == best_count and (best_key is None or key < best_key)):
                best_key, best_count = key, count
        if best_key is None or best_count < min_frequency:
            break
        separator = best_key.index(":")
        left = int(best_key[:separator])
        right = int(best_key[separator + 1 :])
        merged_id = merge_base + rank
        merges[merged_id] = {"a": left, "b": right, "rank": rank}
        token_lengths[merged_id] = token_lengths.get(left, 1) + token_lengths.get(right, 1)
        rank += 1
        for sequence_index, sequence in enumerate(sequences):
            next_sequence: list[int] = []
            index = 0
            while index < len(sequence):
                if index < len(sequence) - 1 and sequence[index] == left and sequence[index + 1] == right:
                    next_sequence.append(merged_id)
                    index += 2
                else:
                    next_sequence.append(sequence[index])
                    index += 1
            sequences[sequence_index] = next_sequence
    return {
        "merges": merges,
        "mergeBase": merge_base,
        "numMerges": len(merges),
        "version": "1.0",
        "maxTokenLength": max_token_length,
        "codecVersion": CODEC_VERSION,
        "pairLevels": PAIR_LEVELS,
    }


class InvalidIdTests(unittest.TestCase):
    """Decoding must reject IDs instead of dropping or misreading them."""

    def _bad_ids(self) -> list[list[int]]:
        vocab = aicl.load_tokenizer()
        merge_end = vocab["mergeBase"] + vocab["numMerges"]
        merge_base = vocab["mergeBase"]
        _spaces, bases = _pair_spaces(vocab["numMerges"], merge_base)
        return [
            [-1],
            [0],
            [merge_base - 1],
            [merge_end],  # gap between merge range and code-point range
            [aicl.CP_BASE + 0x110000],  # above the last code point
            [bases[PAIR_LEVELS + 1]],  # one past the last pair block
            [bases[PAIR_LEVELS + 1] + 7],
            [10**400],
        ]

    def test_detokenize_rejects_out_of_range_ids(self) -> None:
        for ids in self._bad_ids():
            with self.subTest(ids=str(ids)[:32]):
                with self.assertRaises(ValueError):
                    aicl.detokenize(ids)

    def test_detokenize_rejects_out_of_range_ids_without_native(self) -> None:
        with mock.patch.object(tokenizer_module, "_NATIVE", None):
            for ids in self._bad_ids():
                with self.subTest(ids=str(ids)[:32]):
                    with self.assertRaises(ValueError):
                        aicl.detokenize(ids)

    def test_decode_ids_rejects_out_of_range_ids(self) -> None:
        for ids in self._bad_ids():
            with self.subTest(ids=str(ids)[:32]):
                with self.assertRaises(ValueError):
                    aicl.decode_ids(ids)

    def test_valid_ids_still_decode(self) -> None:
        vocab = aicl.load_tokenizer()
        source = "The quick brown fox jumps over the lazy dog"
        encoded = aicl.encode(source)["output"]
        ids = aicl.tokenize(encoded, vocab)
        self.assertEqual(aicl.detokenize(ids, vocab), encoded)
        # Pair IDs and code-point IDs remain decodable after encode.
        pair_tokenizer = aicl.AICLTokenizer(mode="pair")
        paired = pair_tokenizer.encode(source)
        self.assertEqual(pair_tokenizer.decode(paired), source)
        with mock.patch.object(tokenizer_module, "_NATIVE", None):
            pure_python = aicl.AICLTokenizer(mode="pair")
            self.assertFalse(pure_python.uses_native)
            self.assertEqual(pure_python.decode(paired), source)
            self.assertEqual(pure_python.encode(source), paired)

    def test_pair_block_ids_round_trip(self) -> None:
        vocab = aicl.load_tokenizer()
        merge_base = vocab["mergeBase"]
        num_merges = vocab["numMerges"]
        base_ids = aicl.tokenize(aicl.encode("hello world hello world")["output"], vocab)
        paired = _pair_encode_ids(base_ids, merge_base, num_merges)
        self.assertEqual(_pair_expand_ids(paired, merge_base, num_merges), base_ids)

    def test_train_tokenizer_rejects_nothing_regressed(self) -> None:
        # merge tokens produced by the trainer must be decodable by detokenize
        vocab = train_tokenizer(["abababab"], {"numMerges": 4})
        encoded = aicl.encode("abababab")["output"]
        ids = aicl.tokenize(encoded, vocab)
        self.assertEqual(aicl.detokenize(ids, vocab), encoded)


class VocabularyLoadTests(unittest.TestCase):
    def test_missing_explicit_path_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            aicl.load_tokenizer("does/not/exist/vocab.json")

    def test_default_vocabulary_still_loads(self) -> None:
        vocab = aicl.load_tokenizer()
        self.assertEqual(vocab["numMerges"], 187565)

    def test_vocab_size_counts_merges_and_code_points(self) -> None:
        tokenizer = aicl.AICLTokenizer()
        self.assertEqual(tokenizer.vocab_size, tokenizer._merge_base + tokenizer._num_merges + 0x110000)
        self.assertGreater(tokenizer.vocab_size, 187565)


class IdentityCacheTests(unittest.TestCase):
    def test_cache_keeps_two_most_recent_entries(self) -> None:
        cache = _IdentityCache(maxsize=2)
        keys = [[1], [2], [3]]
        for index, key in enumerate(keys):
            cache.put(key, index)
        self.assertIsNone(cache.get(keys[0]))
        self.assertEqual(cache.get(keys[1]), 1)
        self.assertEqual(cache.get(keys[2]), 2)

    def test_cache_ignores_recycled_ids(self) -> None:
        cache = _IdentityCache(maxsize=2)
        key = [1, 2, 3]
        cache.put(key, "value")
        self.assertEqual(cache.get(key), "value")
        # A different object whose id happens to be looked up must miss.
        other = {"different": "object"}
        cache.put(other, "other")
        self.assertEqual(cache.get(other), "other")
        self.assertEqual(cache.get(key), "value")

    def test_repeated_vocabulary_loads_do_not_grow_caches(self) -> None:
        for cache in (_PAIR_INDEX_CACHE, _EXPAND_CACHE, _NATIVE_BPE_CACHE):
            for _ in range(6):
                tokenizer = aicl.AICLTokenizer("tokenizer/vocab.json")
                tokenizer.encode("hello world")
            self.assertLessEqual(len(cache._entries), cache._maxsize)


class TrainerDifferentialTests(unittest.TestCase):
    """The incremental trainer must match the repeated-scan oracle exactly."""

    NAIVE_OPTIONS = {
        "numMerges": "num_merges",
        "mergeBase": "merge_base",
        "maxTokenLength": "max_token_length",
        "minFrequency": "min_frequency",
    }

    def _assert_matches(self, corpus: list[str], **opts: int) -> None:
        expected = _naive_train(corpus, **{self.NAIVE_OPTIONS[key]: value for key, value in opts.items()})
        actual = train_tokenizer(corpus, opts)
        self.assertEqual(actual["numMerges"], expected["numMerges"])
        self.assertEqual(actual["merges"], expected["merges"])
        self.assertEqual(
            {key: value for key, value in actual.items() if key != "merges"},
            {key: value for key, value in expected.items() if key != "merges"},
        )

    def test_overlapping_runs_and_ties(self) -> None:
        self._assert_matches(["aaaa", "aaa", "ababab", "banana banana"], numMerges=12, maxTokenLength=4)

    def test_min_frequency_stops_training(self) -> None:
        self._assert_matches(["abcabc"], numMerges=8, minFrequency=3, maxTokenLength=3)

    def test_max_token_length_bounds_merges(self) -> None:
        self._assert_matches(["the quick brown fox " * 3], numMerges=20, maxTokenLength=2)

    def test_empty_and_singleton_corpora(self) -> None:
        self._assert_matches([])
        self._assert_matches(["", "a", "bb"])

    def test_custom_merge_base(self) -> None:
        self._assert_matches(["lorem ipsum dolor sit amet " * 2], numMerges=10, mergeBase=500)

    def test_randomized_corpus_matches(self) -> None:
        rng = random.Random(11)
        alphabet = "abcde "
        corpus = ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 40))) for _ in range(30)]
        self._assert_matches(corpus, numMerges=25, maxTokenLength=3, minFrequency=2)

    def test_large_merge_budget_matches_oracle(self) -> None:
        # Regression: counts that decrease used to leave a pair with no live
        # heap entry, so training stopped early (and the heap churned on stale
        # entries). A budget large enough to consume the corpus exposes it.
        rng = random.Random(2024)
        alphabet = "abcd"
        corpus = ["".join(rng.choice(alphabet) for _ in range(rng.randint(20, 60))) for _ in range(40)]
        self._assert_matches(corpus, numMerges=150, maxTokenLength=8, minFrequency=2)

    def test_diverse_corpus_uses_most_of_requested_budget(self) -> None:
        # Regression: stale heap entries used to orphan still-live pairs, so
        # training halted far short of the requested budget. The oracle never
        # halts early, so both the exact match and the budget floor matter.
        rng = random.Random(7)
        alphabet = "abcdefghij"
        corpus = ["".join(rng.choice(alphabet) for _ in range(80)) for _ in range(50)]
        self._assert_matches(corpus, numMerges=400, maxTokenLength=64, minFrequency=2)
        vocab = train_tokenizer(corpus, {"numMerges": 400, "maxTokenLength": 64, "minFrequency": 2})
        self.assertGreaterEqual(vocab["numMerges"], 300)

    def test_saturated_corpus_stops_at_length_limit(self) -> None:
        # "abab..." collapses to ~8 tokens, so the length cap ends training
        # long before the budget; the count must not be inflated past reality.
        vocab = train_tokenizer(["ab" * 200] * 5, {"numMerges": 300, "maxTokenLength": 64, "minFrequency": 2})
        self.assertEqual(vocab["numMerges"], 6)


class BenchmarkStabilityTests(unittest.TestCase):
    """Token counts must not change: the fixes only touched decode/validation."""

    GOLDEN = {
        "The quick brown fox jumps over the lazy dog. Tokenization benchmarks should stay stable.": 1,
        "class Tokenizer { constructor(vocab) { this.merges = vocab.merges; } }": 1,
        "SELECT id, name FROM users WHERE created_at > '2024-01-01' ORDER BY name LIMIT 10;": 1,
        "ALL CAPS SENTENCE WITH PUNCTUATION! MixedCase camelCaseIdentifiers too.": 1,
    }

    def test_pair_token_counts_unchanged(self) -> None:
        tokenizer = aicl.AICLTokenizer(mode="pair")
        for text, expected in self.GOLDEN.items():
            with self.subTest(text=text[:32]):
                ids = tokenizer.encode(text)
                self.assertEqual(len(ids), expected)
                self.assertEqual(tokenizer.decode(ids), text)

    def test_default_mode_is_the_embeddable_bpe_mode(self) -> None:
        # Pair IDs are arbitrarily large transport codec tokens; the default
        # must stay inside the vocabulary's address space.
        default = aicl.AICLTokenizer()
        self.assertEqual(default._mode, "bpe")
        ids = default.encode("The quick brown fox jumps over the lazy dog")
        self.assertLess(max(ids), default._merge_base + default._num_merges + 0x110000)
        pair_ids = aicl.AICLTokenizer(mode="pair").encode("The quick brown fox jumps over the lazy dog")
        self.assertGreaterEqual(max(pair_ids), 20_000_000)

    def test_pair_levels_mismatch_is_rejected(self) -> None:
        vocab = dict(aicl.load_tokenizer())
        vocab["pairLevels"] = PAIR_LEVELS - 1
        with self.assertRaises(ValueError):
            aicl.AICLTokenizer(vocab, mode="pair")
        # Plain BPE does not depend on the pair layer, so it still loads.
        self.assertEqual(aicl.AICLTokenizer(vocab, mode="bpe")._mode, "bpe")

    def test_saved_vocabulary_records_codec_metadata(self) -> None:
        import tempfile

        vocab = train_tokenizer(["abab"], {"numMerges": 2})
        self.assertEqual(vocab["codecVersion"], CODEC_VERSION)
        self.assertEqual(vocab["pairLevels"], PAIR_LEVELS)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vocab.json"
            aicl.save_tokenizer(vocab, path)
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["pairLevels"], PAIR_LEVELS)
            self.assertEqual(aicl.load_tokenizer(path)["codecVersion"], CODEC_VERSION)

    def test_bpe_token_counts_unchanged(self) -> None:
        tokenizer = aicl.AICLTokenizer(mode="bpe")
        counts = {
            "The quick brown fox jumps over the lazy dog. Tokenization benchmarks should stay stable.": 13,
            "class Tokenizer { constructor(vocab) { this.merges = vocab.merges; } }": 10,
            "SELECT id, name FROM users WHERE created_at > '2024-01-01' ORDER BY name LIMIT 10;": 12,
            "ALL CAPS SENTENCE WITH PUNCTUATION! MixedCase camelCaseIdentifiers too.": 16,
        }
        for text, expected in counts.items():
            with self.subTest(text=text[:32]):
                self.assertEqual(len(tokenizer.encode(text)), expected)


if __name__ == "__main__":
    unittest.main()

"""Tests for the C++17 native accelerator, AICLTokenizer module, and GPU/CPU trainer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import aicl
from aicl import AICLTokenizer, decode_batch, decode_ids, encode_batch, encode_ids
from aicl.trainer import TrainedVocab, resolve_device, train_bpe, train_bpe_cpu, train_bpe_gpu


class NativeAndModuleTests(unittest.TestCase):
    def test_high_level_tokenizer_roundtrip_and_batch(self) -> None:
        tok = AICLTokenizer(mode="bpe")
        self.assertGreater(tok.vocab_size, 100_000)
        samples = [
            "",
            "The quick brown fox jumps over the lazy dog",
            "SELECT u.id, COUNT(o.id) FROM users u WHERE u.active = TRUE;",
            '{"status": "ok", "items": [1, 2, 3], "msg": "HELLO, WORLD!"}',
            "Unicode: café 🚀 𝄞 and literal PUA \ue000\ue010 end",
            "camelCaseWord XMLParser iPhone ALL-CAPS!",
        ]
        batch_ids = tok.encode_batch(samples)
        batch_dec = tok.decode_batch(batch_ids)
        self.assertEqual(batch_dec, samples)

        for text, b_ids in zip(samples, batch_ids):
            with self.subTest(text=text[:32]):
                s1 = aicl.encode(text)["output"]
                s2 = aicl.tokenize(s1, tok.vocab)
                self.assertEqual(b_ids, s2)
                self.assertEqual(tok.encode(text), s2)
                # Module-level encode_ids uses the default pair-composed layer;
                # it must decode back exactly and be no longer than plain BPE.
                paired = encode_ids(text, tok.vocab)
                self.assertLessEqual(len(paired), len(s2))
                self.assertEqual(decode_ids(paired, tok.vocab), text)
                self.assertEqual(tok.decode(s2), text)
                self.assertEqual(decode_ids(s2, tok.vocab), text)

    def test_pair_mode_roundtrip_and_legacy_decode(self) -> None:
        pair_tok = AICLTokenizer()  # default mode="pair"
        bpe_tok = AICLTokenizer(mode="bpe")
        samples = [
            "",
            "a",
            "hello world, this is a pair-composed token test.",
            "Unicode: café 🚀 𝄞 and literal PUA \ue000\ue010 end",
            "SELECT u.id, COUNT(o.id) FROM users u WHERE u.active = TRUE;",
        ]
        for text in samples:
            with self.subTest(text=text[:32]):
                paired = pair_tok.encode(text)
                plain = bpe_tok.encode(text)
                self.assertLessEqual(len(paired), (len(plain) + 1) // 2 if plain else 0)
                self.assertEqual(pair_tok.decode(paired), text)
                self.assertEqual(decode_ids(paired), text)
                self.assertEqual(pair_tok.decode(plain), text)  # legacy IDs still decode
                self.assertEqual(aicl.detokenize(paired, pair_tok.vocab), aicl.detokenize(plain, pair_tok.vocab))
        self.assertEqual(pair_tok.decode_batch(pair_tok.encode_batch(samples)), samples)
        self.assertEqual(decode_batch(encode_batch(samples)), samples)

    def test_batch_helpers_match_single(self) -> None:
        vocab = aicl.load_tokenizer()
        texts = ["hello world", "const x = 42;", "SELECT * FROM t;"]
        ids_batch = encode_batch(texts, vocab)
        self.assertEqual(ids_batch, [encode_ids(t, vocab) for t in texts])
        self.assertEqual(decode_batch(ids_batch, vocab), texts)

    def test_tokenize_with_map_native_matches_single_pass(self) -> None:
        vocab = aicl.load_tokenizer()
        encoded = aicl.encode("SELECT * FROM users WHERE id = 42 AND active = TRUE;")["output"]
        ids, token_map = aicl.tokenize_with_map(encoded, vocab)
        self.assertEqual(ids, aicl.tokenize(encoded, vocab))
        self.assertEqual(len(token_map), len(encoded))
        self.assertTrue(all(0 <= idx < len(ids) for idx in token_map))


class TrainerModuleTests(unittest.TestCase):
    def _tiny_corpus(self) -> list[str]:
        raw = [
            "the quick brown fox jumps over the lazy dog",
            "the quick brown fox runs past the lazy cat",
            "SELECT * FROM users WHERE id = 42;",
            "SELECT * FROM orders WHERE id = 42;",
            "const app = express(); app.get('/api', handler);",
            "const app = express(); app.post('/api', handler);",
        ] * 4
        return [aicl.encode(line)["output"] for line in raw]

    def test_cpu_and_gpu_trainers_match_exact_parity(self) -> None:
        corpus = self._tiny_corpus()
        v_cpu = train_bpe_cpu(
            corpus,
            num_merges=40,
            max_token_length=14,
            min_frequency=2,
            alias_trailing_space=True,
            skip_degenerate_pairs=True,
        )
        v_gpu = train_bpe_gpu(
            corpus,
            num_merges=40,
            max_token_length=14,
            min_frequency=2,
            alias_trailing_space=True,
            skip_degenerate_pairs=True,
            device="cpu",
            batch_merges=1,
        )
        self.assertEqual(v_cpu.to_json_dict(), v_gpu.to_json_dict())
        self.assertGreater(v_cpu.num_merges, 40)

        # Verify lossless round-trip with trained vocab
        tok = AICLTokenizer(v_cpu)
        sample = "the quick brown fox jumps over the lazy dog"
        self.assertEqual(tok.decode(tok.encode(sample)), sample)

    def test_gpu_trainer_batch_merges_and_extended_aliases(self) -> None:
        corpus = self._tiny_corpus()
        v_batch = train_bpe_gpu(
            corpus,
            num_merges=24,
            max_token_length=14,
            min_frequency=2,
            alias_trailing_space=True,
            extended_aliases=True,
            skip_degenerate_pairs=True,
            device="cpu",
            batch_merges=4,
        )
        self.assertGreater(v_batch.num_merges, 0)
        tok = AICLTokenizer(v_batch)
        sample = "SELECT * FROM users WHERE id = 42;"
        self.assertEqual(tok.decode(tok.encode(sample)), sample)

    def test_trainer_checkpoint_and_resume(self) -> None:
        corpus = self._tiny_corpus()
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "wip.json"
            v1 = train_bpe(
                corpus,
                num_merges=10,
                alias_trailing_space=False,
                device="cpu",
                checkpoint_path=ckpt,
                checkpoint_every=5,
            )
            self.assertTrue(ckpt.exists())
            v2 = train_bpe(
                corpus,
                num_merges=20,
                alias_trailing_space=False,
                device="cpu",
                checkpoint_path=ckpt,
                checkpoint_every=5,
            )
            self.assertEqual(v2.num_merges, 20)
            self.assertEqual(list(v2.merges.items())[:10], list(v1.merges.items())[:10])
            loaded = TrainedVocab.from_json_dict(v2.to_json_dict())
            self.assertEqual(loaded.to_json_dict(), v2.to_json_dict())

    def test_resolve_device_valid(self) -> None:
        self.assertIn(resolve_device("auto"), {"cuda", "mps", "cpu"})
        self.assertEqual(resolve_device("cpu"), "cpu")


if __name__ == "__main__":
    unittest.main()

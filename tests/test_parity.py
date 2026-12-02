import json
import unittest
from pathlib import Path

import aicl


class LegacyParityTests(unittest.TestCase):
    """Keep Stage 1 parity exact and verify v1.2 vocab migration compatibility."""

    def test_python_matches_legacy_javascript_fixtures(self) -> None:
        fixture = json.loads((Path(__file__).parent / "fixtures" / "js_parity.json").read_text(encoding="utf-8"))
        vocab = aicl.load_tokenizer()
        for index, expected in enumerate(fixture["results"]):
            with self.subTest(index=index):
                encoded = aicl.encode(expected["text"])["output"]
                self.assertEqual(encoded, expected["encoded"])
                # v1.2 preserves all v1.1 rule IDs (0..117297), so legacy v1.1 token
                # streams still detokenize and decode bit-for-bit identically.
                self.assertEqual(aicl.detokenize(expected["ids"], vocab), encoded)
                self.assertEqual(aicl.decode(aicl.detokenize(expected["ids"], vocab))["output"], expected["text"])
                # v1.2 tokenization is lossless and at least as compact as v1.1.
                ids_v2 = aicl.tokenize(encoded, vocab)
                self.assertLessEqual(len(ids_v2), len(expected["ids"]))
                self.assertEqual(aicl.detokenize(ids_v2, vocab), encoded)
                self.assertEqual(aicl.decode(aicl.detokenize(ids_v2, vocab))["output"], expected["text"])


if __name__ == "__main__":
    unittest.main()

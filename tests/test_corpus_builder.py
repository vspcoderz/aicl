"""Small in-memory tests for corpus builder edge cases."""
import io
import unittest

from scripts.build_corpus_hf import _collect, _write_text


class CorpusBuilderTests(unittest.TestCase):
    def test_truncation_preserves_utf8_boundaries(self):
        output = io.BytesIO()
        written = _write_text(output, "abc😀z", 5)
        self.assertEqual(output.getvalue().decode("utf-8"), "abc\n\n")
        self.assertEqual(written, len(output.getvalue()))

    def test_truncation_inside_first_character_writes_nothing(self):
        output = io.BytesIO()
        self.assertEqual(_write_text(output, "😀", 1), 0)
        self.assertEqual(output.getvalue(), b"")

    def test_zero_target_does_not_consume_stream(self):
        def stream():
            raise AssertionError("zero target must not access the source")
            yield "unreachable"

        output = io.BytesIO()
        self.assertEqual(_collect("test", stream(), 0, output, 100), (0, 0))
        self.assertEqual(output.getvalue(), b"")


if __name__ == "__main__":
    unittest.main()

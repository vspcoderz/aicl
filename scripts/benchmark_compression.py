#!/usr/bin/env python3
"""Compare AICL token counts against GPT-4o on repository validation sets.

Each example is encoded independently by both tokenizers. The fixed datasets are
validation data, not a final test set after they have guided optimization.
Install the optional ``tiktoken`` package to run this benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.heldout_probes import BENCH, HELDOUT


def measure(texts: Sequence[str], aicl: Any, gpt: Any) -> dict[str, Any]:
    """Count tokens for identical examples and verify exact AICL round trips."""
    aicl_count = 0
    gpt_count = 0
    failures = 0
    for text in texts:
        ids = aicl.encode(text)
        aicl_count += len(ids)
        gpt_count += len(gpt.encode_ordinary(text))
        failures += int(aicl.decode(ids) != text)
    return {
        "examples": len(texts),
        "aicl_tokens": aicl_count,
        "gpt4o_tokens": gpt_count,
        "gpt4o_per_aicl": gpt_count / aicl_count if aicl_count else None,
        "roundtrip_failures": failures,
    }


def run(vocab: Path | None, unseen_path: Path, mode: str = "pair") -> dict[str, Any]:
    import tiktoken
    from aicl.tokenizer import AICLTokenizer

    aicl = AICLTokenizer(vocab, mode=mode)
    gpt = tiktoken.get_encoding("o200k_base")
    unseen = json.loads(unseen_path.read_text(encoding="utf-8"))
    if not isinstance(unseen, dict) or not all(
        isinstance(lines, list) and all(isinstance(line, str) for line in lines)
        for lines in unseen.values()
    ):
        raise ValueError("unseen input must be an object of string lists")
    unseen_texts = [text for lines in unseen.values() for text in lines]
    return {
        "bench8": measure([text for _, text in BENCH], aicl, gpt),
        "heldout55": measure([text for _, text in HELDOUT], aicl, gpt),
        "unseen600": measure(unseen_texts, aicl, gpt),
        "unseen_domains": {name: measure(lines, aicl, gpt) for name, lines in unseen.items()},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", type=Path, help="Vocabulary path; defaults to the packaged vocabulary")
    parser.add_argument("--unseen", type=Path, default=ROOT / "scripts" / "unseen_eval.json")
    parser.add_argument("--mode", choices=("bpe", "optimal", "pair"), default="pair")
    args = parser.parse_args(argv)
    try:
        result = run(args.vocab, args.unseen, args.mode)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(2, f"benchmark_compression: {error}\n")
    print(json.dumps(result, indent=2))
    return int(any(result[name]["roundtrip_failures"] for name in ("bench8", "heldout55", "unseen600")))


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Matched-vocabulary ablation: does the Stage-1 dictionary earn its keep?

Three arms are evaluated on the same held-out text:

  A  plain text   - the repo's own BPE trainer over raw text (no dictionary)
  B  dictionary   - the same trainer over Stage-1 encoded text (AICL symbols)
  C  shipped      - the shipped Stage-2 vocabulary (dictionary + 187k merges)

Arms A and B share the trainer, the merge budget and the ID layout
(``DEFAULT_MERGE_BASE`` + code points), so A vs B isolates the dictionary and
all three are directly comparable on token count.  Because a token's *count*
is meaningless without its address space, every arm also reports an
information measure that depends on no vocabulary at all: the size of the
`lzma`-compressed varint token stream (bits per character, lower is better).
GPT-4o (o200k) and GPT-3.5/4 (cl100k) are measured with `tiktoken` when it is
installed.

Usage::

    # train an arm (once per arm; the shipped arm needs no training)
    python scripts/ablation_matched_vocab.py train --arm plain    --merges 187565 --out /tmp/arm-a.json
    python scripts/ablation_matched_vocab.py train --arm dictionary --merges 187565 --out /tmp/arm-b.json

    # evaluate every arm
    python scripts/ablation_matched_vocab.py eval --plain /tmp/arm-a.json --dictionary /tmp/arm-b.json \
        --out scripts/ablation_results.json
"""

from __future__ import annotations

import argparse
import json
import lzma
import math
import sys
import time
from pathlib import Path
from collections import Counter
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aicl import encode  # noqa: E402
from aicl.tokenizer import (  # noqa: E402
    AICLTokenizer,
    CP_BASE,
    DEFAULT_MERGE_BASE,
    _PAIR_CP_RANGE,
    load_tokenizer,
    save_tokenizer,
    train_tokenizer,
)

RAW_CORPUS = ROOT / "corpus" / "raw_train.txt"
EVAL_CHUNKS = ROOT / "scripts" / "unseen_eval.json"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def held_out_text() -> str:
    """The repo's held-out probe set, flattened into one evaluation string."""

    chunks = json.loads(EVAL_CHUNKS.read_text(encoding="utf-8"))
    return "\n".join(chunk for group in chunks.values() for chunk in group)


def stage1_encode(text: str) -> str:
    return str(encode(text)["output"])


def varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def pack_ids(ids: Iterable[int]) -> bytes:
    return b"".join(varint(int(token_id)) for token_id in ids)


def compress_size(payload: bytes) -> int:
    return len(lzma.compress(payload, preset=6))


def unigram_bits_per_char(
    train_ids: Sequence[int],
    eval_ids: Sequence[int],
    chars: int,
    address_bits: float,
) -> float:
    """Cross-entropy of held-out text under a unigram model fit on training text.

    Interpolating the training distribution with a uniform distribution over
    the arm's declared address space keeps the comparison honest:

    * fitting on the evaluation stream itself would reward any code emitting
      never-repeating symbols (the pair layer scores ~0.1 bits/char while
      compressing nothing);
    * add-one smoothing would instead reward *small* training streams, because
      the smoothing mass is shared out over fewer tokens.

    A token the model has never seen therefore costs ``1 + log2(address
    space)`` bits, which is exactly the price of having declared a huge
    vocabulary: pair tokens are one symbol each only if something is willing
    to allocate probability to a ~2**325-symbol alphabet.
    """

    if not eval_ids or not chars:
        return 0.0
    counts = Counter(train_ids)
    train_total = len(train_ids)
    uniform = 2.0**-address_bits
    bits = 0.0
    for token_id in eval_ids:
        seen = counts.get(token_id, 0) / train_total if train_total else 0.0
        probability = 0.5 * seen + 0.5 * uniform
        bits -= math.log2(probability)
    return bits / chars


def address_bits(merge_base: int, num_merges: int) -> float:
    """Nominal bits per token for the AICL ID layout (merges + code points)."""

    return math.log2(merge_base + num_merges + _PAIR_CP_RANGE)


def train_arm(arm: str, corpora: Sequence[str], merges: int, max_token_length: int, min_frequency: int) -> dict[str, Any]:
    started = time.perf_counter()
    vocab = train_tokenizer(
        list(corpora),
        {"numMerges": merges, "maxTokenLength": max_token_length, "minFrequency": min_frequency},
    )
    elapsed = time.perf_counter() - started
    print(f"trained {arm}: {vocab['numMerges']} merges in {elapsed:.1f}s", file=sys.stderr)
    return vocab


def evaluate(
    name: str,
    tokenizer: AICLTokenizer | None,
    vocab: Any,
    text: str,
    train_text: str,
) -> dict[str, Any]:
    """Measure one arm on *text* (raw text in, raw text out)."""

    started = time.perf_counter()
    if tokenizer is not None:
        ids = tokenizer.encode(text)
    else:
        raise SystemExit("tokenizer required")
    elapsed = time.perf_counter() - started
    merge_base = int(vocab.get("mergeBase", DEFAULT_MERGE_BASE))
    num_merges = int(vocab.get("numMerges", len(vocab["merges"])))
    packed = pack_ids(ids)
    chars = len(text)
    return {
        "arm": name,
        "num_merges": num_merges,
        "merge_base": merge_base,
        "tokens": len(ids),
        "chars": chars,
        "chars_per_token": chars / len(ids) if ids else 0.0,
        "nominal_bits_per_token": address_bits(merge_base, num_merges),
        "distinct_tokens": len(set(ids)),
        "packed_bytes": len(packed),
        "lzma_bytes": compress_size(packed),
        "lzma_bits_per_char": 8 * compress_size(packed) / chars,
        "unigram_bits_per_char": unigram_bits_per_char(
            tokenizer.encode(train_text),
            ids,
            chars,
            tokenizer.vocab_address_bits,
        ),
        "encode_seconds": elapsed,
    }


def gpt_arm(name: str, encoding_name: str, text: str, train_text: str) -> dict[str, Any] | None:
    try:
        import tiktoken
    except ImportError:
        return None
    encoding = tiktoken.get_encoding(encoding_name)
    started = time.perf_counter()
    ids = encoding.encode(text, disallowed_special=())
    elapsed = time.perf_counter() - started
    packed = pack_ids(ids)
    chars = len(text)
    return {
        "arm": name,
        "num_merges": None,
        "merge_base": None,
        "tokens": len(ids),
        "chars": chars,
        "chars_per_token": chars / len(ids),
        "nominal_bits_per_token": math.log2(encoding.n_vocab),
        "distinct_tokens": len(set(ids)),
        "packed_bytes": len(packed),
        "lzma_bytes": compress_size(packed),
        "lzma_bits_per_char": 8 * compress_size(packed) / chars,
        "unigram_bits_per_char": unigram_bits_per_char(
            encoding.encode(train_text, disallowed_special=()),
            ids,
            chars,
            math.log2(encoding.n_vocab),
        ),
        "encode_seconds": elapsed,
    }


def chunk_lines(lines: Sequence[str], chunk_chars: int) -> list[str]:
    """Pack text into fixed-size sequences, as the project's own corpora do.

    Sequence length drives merge depth: with ``maxTokenLength`` capping token
    size, short 85-character lines saturate after a few hundred merges, while
    2000-character chunks (``benchmark_large.py`` uses the same size) keep
    pairing length-14 tokens for far longer.
    """

    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for line in lines:
        if size + len(line) + 1 > chunk_chars and current:
            chunks.append(" ".join(current))
            current = []
            size = 0
        current.append(line)
        size += len(line) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def run_train(args: argparse.Namespace) -> int:
    raw = read_text(RAW_CORPUS)
    lines = [line for line in raw.splitlines() if line]
    corpus = chunk_lines(lines, args.chunk_chars)
    if args.arm == "dictionary":
        corpus = [stage1_encode(chunk) for chunk in corpus]
    elif args.arm != "plain":
        raise SystemExit("train --arm must be plain or dictionary")
    print(f"corpus: {len(corpus)} sequences of <= {args.chunk_chars} chars", file=sys.stderr)
    vocab = train_arm(args.arm, corpus, args.merges, args.max_token_length, args.min_frequency)
    save_tokenizer(vocab, args.out)
    print(f"wrote {args.out}")
    return 0


def run_eval(args: argparse.Namespace) -> int:
    text = held_out_text()
    # Training-side tokens for the unigram model: the same corpus every trained
    # arm saw, capped so evaluation stays quick.
    train_text = read_text(RAW_CORPUS)[: args.train_chars]
    arms: list[dict[str, Any]] = []

    for name, path in (("plain", args.plain), ("dictionary", args.dictionary)):
        if path is None:
            print(f"skip {name}: no vocabulary given", file=sys.stderr)
            continue
        vocab = load_tokenizer(path)
        arms.append(evaluate(name, AICLTokenizer(vocab, mode="bpe"), vocab, text, train_text))

    shipped = load_tokenizer()
    arms.append(evaluate("shipped_bpe", AICLTokenizer(shipped, mode="bpe"), shipped, text, train_text))
    arms.append(evaluate("shipped_pair", AICLTokenizer(shipped, mode="pair"), shipped, text, train_text))

    for name, encoding_name in (("gpt4o_o200k", "o200k_base"), ("gpt4_cl100k", "cl100k_base")):
        measured = gpt_arm(name, encoding_name, text, train_text)
        if measured is None:
            print(f"skip {name}: tiktoken not installed", file=sys.stderr)
        else:
            arms.append(measured)

    raw_bytes = text.encode("utf-8")
    raw_lzma = len(lzma.compress(raw_bytes, preset=6))
    baseline = {
        "arm": "lzma(raw_bytes)",
        "num_merges": None,
        "merge_base": None,
        "tokens": None,
        "chars": len(text),
        "chars_per_token": None,
        "nominal_bits_per_token": 8.0,
        "distinct_tokens": 256,
        "packed_bytes": len(raw_bytes),
        "lzma_bytes": raw_lzma,
        "lzma_bits_per_char": 8 * raw_lzma / len(text),
        "unigram_bits_per_char": None,
        "encode_seconds": 0.0,
    }

    header = (
        f"{'arm':<17}{'tokens':>9}{'chars/tok':>10}{'bits/tok':>9}{'types':>8}"
        f"{'unigram bits/char':>19}{'lzma bits/char':>15}"
    )
    print(header)
    print("-" * len(header))
    for row in arms:
        print(
            f"{row['arm']:<17}{row['tokens']:>9}{row['chars_per_token']:>10.2f}"
            f"{row['nominal_bits_per_token']:>9.1f}{row['distinct_tokens']:>8}"
            f"{row['unigram_bits_per_char']:>19.3f}{row['lzma_bits_per_char']:>15.3f}"
        )
    print(
        f"{baseline['arm']:<17}{'-':>9}{'-':>10}{baseline['nominal_bits_per_token']:>9.1f}"
        f"{baseline['distinct_tokens']:>8}{'-':>19}{baseline['lzma_bits_per_char']:>15.3f}"
    )
    print(
        "\nunigram bits/char = cross-entropy of the held-out text under a unigram model fit on "
        f"{args.train_chars} chars of {RAW_CORPUS.name} (vocabulary-size independent)."
    )

    if args.out:
        payload = {
            "eval": {
                "source": str(EVAL_CHUNKS.relative_to(ROOT)),
                "chars": len(text),
            },
            "arms": arms,
            "baseline": baseline,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


def self_check() -> None:
    vocab = train_tokenizer(["ababab"], {"numMerges": 2})
    assert vocab["numMerges"] >= 1
    assert pack_ids([0, 127, 128, 16384]) == b"\x00\x7f\x80\x01\x80\x80\x01"
    assert CP_BASE > 0 and DEFAULT_MERGE_BASE > 0
    print("ablation self-check: ok")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    sub = parser.add_subparsers(dest="command")

    train = sub.add_parser("train", help="train one ablation arm over corpus/raw_train.txt")
    train.add_argument("--arm", choices=("plain", "dictionary"), required=True)
    train.add_argument("--merges", type=int, default=187565)
    train.add_argument("--max-token-length", type=int, default=14)
    train.add_argument("--min-frequency", type=int, default=2)
    train.add_argument("--chunk-chars", type=int, default=2000, help="sequence length used to pack the corpus")
    train.add_argument("--out", type=Path, required=True)
    train.set_defaults(func=run_train)

    evaluation = sub.add_parser("eval", help="evaluate arms on the held-out probe set")
    evaluation.add_argument("--train-chars", type=int, default=300_000, help="training chars for the unigram model")
    evaluation.add_argument("--plain", type=Path, help="vocabulary trained on raw text")
    evaluation.add_argument("--dictionary", type=Path, help="vocabulary trained on Stage-1 text")
    evaluation.add_argument("--out", type=Path, help="write results as JSON")
    evaluation.set_defaults(func=run_eval)

    args = parser.parse_args(argv)
    if args.self_check:
        self_check()
        return 0
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

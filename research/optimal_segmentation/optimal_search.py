#!/usr/bin/env python3
"""Evaluate shortest-path Stage-2 segmentation with the shipped AICL vocabulary.

No training occurs. Each input is independently encoded by the unchanged
Stage-1 encoder, segmented over expansions of existing merge IDs and base code
points, and decoded by the existing AICL decoder.
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

START = time.perf_counter()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aicl.encoder import encode as stage1_encode
from aicl.tokenizer import AICLTokenizer, CP_BASE, _expand_table, detokenize
from scripts.heldout_probes import BENCH, HELDOUT
import tiktoken
from tqdm import tqdm

VOCAB = ROOT / "aicl/data/vocab.json"
OUT = ROOT / "research/optimal_segmentation/results.json"


class OptimalTokenizer:
    """Shortest number of tokens over base codepoints and merge expansions."""

    def __init__(self, baseline: AICLTokenizer):
        self.baseline = baseline
        self.pieces = {}
        for token, piece in _expand_table(baseline.vocab["merges"]).items():
            if piece:
                self.pieces[piece] = min(token, self.pieces.get(piece, token))
        self.lengths = sorted({len(piece) for piece in self.pieces if len(piece) > 1})

    def segment(self, text: str) -> list[int]:
        n = len(text)
        cost = [0] * (n + 1)
        steps = [None] * n
        for i in range(n - 1, -1, -1):
            best_cost, best_id, best_next = 1 + cost[i + 1], CP_BASE + ord(text[i]), i + 1
            for length in self.lengths:
                j = i + length
                if j > n:
                    break
                token = self.pieces.get(text[i:j])
                if token is not None and 1 + cost[j] < best_cost:
                    best_cost, best_id, best_next = 1 + cost[j], token, j
            cost[i] = best_cost
            steps[i] = (best_id, best_next)
        out = []
        i = 0
        while i < n:
            token, i = steps[i]
            out.append(token)
        return out

    def encode(self, text: str) -> list[int]:
        return self.segment(stage1_encode(text)["output"])

    def decode(self, ids: list[int]) -> str:
        return self.baseline.decode(ids)


def verify_vocab(baseline: AICLTokenizer) -> int:
    expansions = _expand_table(baseline.vocab["merges"])
    errors = 0
    for token, expected in tqdm(expansions.items(), desc="Checking vocabulary expansions", unit="token"):
        errors += detokenize([token], baseline.vocab) != expected
    return errors


def measure(texts: list[str], optimal: OptimalTokenizer, baseline: AICLTokenizer, gpt, name: str) -> dict:
    opt_count = gpt_count = base_count = failures = segment_failures = worse = improved = 0
    start = time.perf_counter()
    for text in tqdm(texts, desc=f"Validating {name}", unit="example"):
        aicl_text = stage1_encode(text)["output"]
        ids = optimal.segment(aicl_text)
        base_ids = baseline.encode(text)
        opt_count += len(ids)
        base_count += len(base_ids)
        gpt_count += len(gpt.encode_ordinary(text))
        segment_failures += detokenize(ids, baseline.vocab) != aicl_text
        failures += baseline.decode(ids) != text
        worse += len(ids) > len(base_ids)
        improved += len(ids) < len(base_ids)
    return {"examples": len(texts), "candidate_tokens": opt_count, "baseline_tokens": base_count,
            "gpt4o_tokens": gpt_count, "ratio": gpt_count / opt_count,
            "baseline_ratio": gpt_count / base_count, "roundtrip_failures": failures,
            "stage1_mismatches": segment_failures, "worse_examples": worse,
            "improved_examples": improved, "evaluation_seconds": time.perf_counter() - start}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    baseline = AICLTokenizer(VOCAB, mode="pair")
    optimal = OptimalTokenizer(baseline)
    startup = time.perf_counter() - START
    print(f"Cold startup (imports + vocabulary + index): {startup:.3f} s", flush=True)
    print(f"Vocabulary pieces: {len(optimal.pieces)}, lengths: {optimal.lengths}", flush=True)
    errors = verify_vocab(baseline)
    print(f"Native expansion mismatches: {errors}", flush=True)
    if errors:
        raise RuntimeError("Merge expansions do not match native decoder")
    probes = ["", "hello, world!", "HELLO world.", "a  b\n", "x\ue000y", "🎉 café", "SELECT * FROM users WHERE id = 42;"]
    for text in probes:
        ids = optimal.encode(text)
        assert detokenize(ids, baseline.vocab) == stage1_encode(text)["output"]
        assert optimal.decode(ids) == text
        assert len(ids) <= len(baseline.encode(text))
    # A known greedy-longest counterexample verifies global optimization.
    toy = OptimalTokenizer.__new__(OptimalTokenizer)
    toy.pieces = {"abc": 100, "ab": 101, "cd": 102}
    toy.lengths = [2, 3]
    assert toy.segment("abcd") == [101, 102]
    print("Hand-authored probes and shortest-path counterexample passed", flush=True)
    if args.smoke:
        return
    gpt = tiktoken.get_encoding("o200k_base")
    unseen = json.loads((ROOT / "scripts/unseen_eval.json").read_text(encoding="utf-8"))
    datasets = {"bench8": [t for _, t in BENCH], "heldout55": [t for _, t in HELDOUT],
                "unseen600": [t for group in unseen.values() for t in group]}
    scores = {name: measure(texts, optimal, baseline, gpt, name) for name, texts in datasets.items()}
    assert all(v["roundtrip_failures"] == 0 and v["stage1_mismatches"] == 0 and v["worse_examples"] == 0 for v in scores.values())
    # Same representative 10k raw characters, independent calls after both paths are warm.
    sample = (" ".join(datasets["unseen600"]) * 2)[:10000]
    for fn in (optimal.encode, baseline.encode):
        fn(sample)
    timings = {}
    for name, fn in (("optimal", optimal.encode), ("baseline_native", baseline.encode)):
        times = []
        for _ in range(10):
            start = time.perf_counter()
            fn(sample)
            times.append(time.perf_counter() - start)
        timings[name] = {"median_ms": statistics.median(times) * 1000, "samples_ms": [t * 1000 for t in times]}
    result = {"vocab": str(VOCAB.relative_to(ROOT)), "startup_seconds": startup,
              "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              "vocab_expansion_mismatches": errors, "unique_expansions": len(optimal.pieces),
              "token_lengths": optimal.lengths, "scores": scores, "warm_10000_chars": timings,
              "population_note": "All splits are validation sets, not untouched final tests."}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

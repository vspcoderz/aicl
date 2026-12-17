#!/usr/bin/env python3
"""Verify the saved vocabulary, corpus split, and stored benchmark results."""
import asyncio
import hashlib
import json
import sys
from pathlib import Path

import qualia
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "research/corpus_pilot"
from aicl.tokenizer import AICLTokenizer
from scripts.benchmark_compression import run
from research.corpus_pilot.prepare_corpus import grams
from research.corpus_pilot.pilot import suffix_encode


async def main():
    original = json.loads((ROOT / "aicl/data/vocab.json").read_text())
    candidate_raw = json.loads((OUT / "pilot_vocab.json").read_text())
    original_len = len(original["merges"])
    assert candidate_raw["merges"][:original_len] == original["merges"]
    assert candidate_raw["numMerges"] == len(candidate_raw["merges"])
    suffix = candidate_raw["merges"][original_len:]
    assert [x[0] for x in suffix] == list(range(original["mergeBase"] + original_len, original["mergeBase"] + original_len + len(suffix)))
    corpus = [json.loads(line) for line in (OUT / "corpus.jsonl").open(encoding="utf-8")]
    docs = {split: {r["doc_id"] for r in corpus if r["split"] == split} for split in ("train", "validation", "test")}
    assert not (docs["train"] & docs["validation"] or docs["train"] & docs["test"] or docs["validation"] & docs["test"])
    holdout = set()
    for row in tqdm((r for r in corpus if r["split"] != "train"), desc="Index holdout overlap"):
        holdout.update(grams(row["text"]))
    for row in tqdm((r for r in corpus if r["split"] == "train"), desc="Check train overlap"):
        assert not (grams(row["text"]) & holdout)
    baseline = AICLTokenizer(ROOT / "aicl/data/vocab.json", mode="pair")
    candidate = AICLTokenizer(OUT / "pilot_vocab.json", mode="pair")
    pairs = {(r["a"], r["b"]): (r["rank"], tid) for tid, r in suffix}
    test = [r["text"] for r in corpus if r["split"] == "test"][:200]
    assert test
    for text in tqdm(test, desc="Check independent suffix replay"):
        assert candidate.encode(text) == suffix_encode(baseline.encode(text), pairs)
    result = run(OUT / "pilot_vocab.json", ROOT / "scripts/unseen_eval.json")
    stored = json.loads((OUT / "pilot_results.json").read_text())
    assert result == stored["candidate"]
    assert all(result[s]["roundtrip_failures"] == 0 for s in ("bench8", "heldout55", "unseen600"))
    verification_passed = True
    print("verification receipt", await qualia.add_evidence("verification_passed", description="Saved candidate preserves every packaged prefix rule, split IDs are disjoint, no train/holdout 12-word overlap remains, suffix replay matches 200 test paragraphs, and saved benchmark results reproduce."))
    print("vocabulary sha256", hashlib.sha256((OUT / "pilot_vocab.json").read_bytes()).hexdigest())
    print("source sha256", hashlib.sha256((OUT / "gutenberg-00000.jsonl.gz").read_bytes()).hexdigest())
    print("corpus sha256", hashlib.sha256((OUT / "corpus.jsonl").read_bytes()).hexdigest())
    print("Verification passed", verification_passed, flush=True)


if __name__ == "__main__":
    asyncio.run(main())

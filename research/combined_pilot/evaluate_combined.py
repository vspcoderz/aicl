#!/usr/bin/env python3
"""Evaluate the saved corpus-pilot vocabulary with the Python DP encoder.

Inference only. Inputs are the existing candidate and fixed validation sets.
Run --smoke first; run without flags to record one campaign row.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import resource
import statistics
import sys
import time
from pathlib import Path

START = time.perf_counter()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import qualia
import tiktoken
from tqdm import tqdm
from aicl.encoder import encode as stage1_encode
from aicl.tokenizer import AICLTokenizer, _expand_table, detokenize
from research.optimal_segmentation.optimal_search import OptimalTokenizer, verify_vocab
from scripts.heldout_probes import BENCH, HELDOUT

PILOT = ROOT / "research/corpus_pilot/pilot_vocab.json"
BASE = ROOT / "aicl/data/vocab.json"
OUTPUT = ROOT / "research/combined_pilot/results.json"
TASK = "T-582334f4620b"


def score(name, texts, combined, base_dp, pilot_bpe, gpt):
    counts = {"candidate_tokens": 0, "pilot_bpe_tokens": 0, "base_dp_tokens": 0,
              "gpt4o_tokens": 0, "roundtrip_failures": 0, "stage1_mismatches": 0,
              "worse_than_pilot_examples": 0, "worse_than_base_dp_examples": 0,
              "improved_over_pilot_examples": 0, "improved_over_base_dp_examples": 0,
              "new_id_occurrences": 0, "different_from_pilot_examples": 0,
              "packaged_decoder_failures": 0}
    base_ids = set(base_dp.baseline.vocab["merges"])
    started = time.perf_counter()
    for text in tqdm(texts, desc=f"Validating {name}", unit="text"):
        stage1 = stage1_encode(text)["output"]
        ids = combined.segment(stage1)
        pilot_ids = pilot_bpe.encode(text)
        base_dp_ids = base_dp.segment(stage1)
        counts["candidate_tokens"] += len(ids)
        counts["pilot_bpe_tokens"] += len(pilot_ids)
        counts["base_dp_tokens"] += len(base_dp_ids)
        counts["gpt4o_tokens"] += len(gpt.encode_ordinary(text))
        counts["roundtrip_failures"] += combined.decode(ids) != text
        counts["stage1_mismatches"] += detokenize(ids, pilot_bpe.vocab) != stage1
        counts["worse_than_pilot_examples"] += len(ids) > len(pilot_ids)
        counts["worse_than_base_dp_examples"] += len(ids) > len(base_dp_ids)
        counts["improved_over_pilot_examples"] += len(ids) < len(pilot_ids)
        counts["improved_over_base_dp_examples"] += len(ids) < len(base_dp_ids)
        counts["new_id_occurrences"] += sum(token < 0x1000000 and token not in base_ids for token in ids)
        counts["packaged_decoder_failures"] += base_dp.baseline.decode(ids) != text
        counts["different_from_pilot_examples"] += ids != pilot_ids
    counts["examples"] = len(texts)
    counts["ratio"] = counts["gpt4o_tokens"] / counts["candidate_tokens"]
    counts["evaluation_seconds"] = time.perf_counter() - started
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-record", action="store_true", help="do not append campaign rows")
    args = parser.parse_args()
    pilot_bpe = AICLTokenizer(PILOT, mode="pair")
    base_bpe = AICLTokenizer(BASE, mode="pair")
    combined = OptimalTokenizer(pilot_bpe)
    base_dp = OptimalTokenizer(base_bpe)
    startup = time.perf_counter() - START
    errors = verify_vocab(pilot_bpe)
    print(f"Startup {startup:.3f}s; candidate decoder expansion mismatches: {errors}", flush=True)
    assert errors == 0
    # Every inherited ID must retain its exact expanded representation.
    pilot_expansion = _expand_table(pilot_bpe.vocab["merges"])
    base_expansion = _expand_table(base_bpe.vocab["merges"])
    assert all(pilot_expansion.get(k) == v for k, v in base_expansion.items())
    probes = ["", "hello, world!", "HELLO world.", "a  b\n", "x\ue000y", "🎉 café", "SELECT * FROM users WHERE id = 42;"]
    for text in probes:
        ids = combined.encode(text)
        assert detokenize(ids, pilot_bpe.vocab) == stage1_encode(text)["output"]
        assert combined.decode(ids) == text
        assert len(ids) <= min(len(pilot_bpe.encode(text)), len(base_dp.encode(text)))
    if args.smoke:
        print("Smoke checks passed", flush=True)
        return
    unseen = json.loads((ROOT / "scripts/unseen_eval.json").read_text(encoding="utf-8"))
    datasets = {"bench8": [t for _, t in BENCH], "heldout55": [t for _, t in HELDOUT],
                "unseen600": [t for group in unseen.values() for t in group]}
    gpt = tiktoken.get_encoding("o200k_base")
    scores = {name: score(name, texts, combined, base_dp, pilot_bpe, gpt) for name, texts in datasets.items()}
    for result in scores.values():
        for key in ("roundtrip_failures", "stage1_mismatches", "worse_than_pilot_examples", "worse_than_base_dp_examples"):
            assert result[key] == 0, (key, result[key])
    sample = (" ".join(datasets["unseen600"]) * 2)[:10000]
    timings = {}
    for name, fn in (("combined_python_dp", combined.encode), ("pilot_native_bpe", pilot_bpe.encode)):
        fn(sample)
        samples = []
        for _ in range(10):
            started = time.perf_counter()
            fn(sample)
            samples.append((time.perf_counter() - started) * 1000)
        timings[name] = {"median_ms": statistics.median(samples), "samples_ms": samples}
    result = {"candidate_vocab": str(PILOT.relative_to(ROOT)), "startup_seconds": startup,
              "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              "candidate_vocab_expansion_mismatches": errors, "scores": scores,
              "warm_10000_chars": timings,
              "population_note": "Reused validation, not independent final test; candidate vocabulary required for new IDs."}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if not args.no_record:
        asyncio.run(record(scores, startup, timings, result["peak_rss_mib"]))


async def record(scores, startup, timings, peak_rss_mib):
    table = qualia.table("aicl-compression-campaign-2026-12")
    row = {"unseen_ratio": float(scores["unseen600"]["ratio"]),
           "heldout_ratio": float(scores["heldout55"]["ratio"]),
           "bench_ratio": float(scores["bench8"]["ratio"]),
           "roundtrip_failures": sum(int(s["roundtrip_failures"]) for s in scores.values()),
           "layer": 2, "approach": "Gutenberg pilot vocabulary + Python exact DP"}
    print("Campaign receipt:", await table.write([row], row_ids=[TASK]), flush=True)
    for name in ("unseen_ratio", "heldout_ratio", "bench_ratio"):
        print("Binding:", await table.bind_output(TASK, name, row_ids=[TASK], columns=[name]), flush=True)
    details = qualia.table("aicl-combined-pilot-diagnostics-2026-12", title="Combined pilot validation diagnostics")
    detail_rows = [{"split": name, **data} for name, data in scores.items()]
    print("Diagnostics receipt:", await details.write(detail_rows, row_ids=[f"{TASK}:{name}" for name in scores]), flush=True)
    runtime = qualia.table("aicl-combined-pilot-runtime-2026-12", title="Combined pilot runtime diagnostics")
    runtime_row = {"startup_seconds": float(startup), "peak_process_rss_mib": float(peak_rss_mib),
                   "combined_python_dp_median_ms": float(timings["combined_python_dp"]["median_ms"]),
                   "pilot_native_bpe_median_ms": float(timings["pilot_native_bpe"]["median_ms"])}
    print("Runtime receipt:", await runtime.write([runtime_row], row_ids=[TASK]), flush=True)


if __name__ == "__main__":
    main()

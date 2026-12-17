#!/usr/bin/env python3
"""One-pass ranked-pair extension of the packaged vocabulary on book paragraphs."""
import argparse
import asyncio
from collections import Counter
import json
import sys
import time
from pathlib import Path

import qualia
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "research/corpus_pilot"
TASK = "T-819c018534aa"


def suffix_encode(ids, pairs):
    ids = list(ids)
    while len(ids) > 1:
        candidates = [(pairs[(a, b)][0], i) for i, (a, b) in enumerate(zip(ids, ids[1:])) if (a, b) in pairs]
        if not candidates:
            break
        rank, position = min(candidates)
        merged_id = pairs[(ids[position], ids[position + 1])][1]
        ids[position:position + 2] = [merged_id]
    return ids


def measurements(tokenizer, texts):
    import tiktoken
    from scripts.benchmark_compression import measure
    return measure(texts, tokenizer, tiktoken.get_encoding("o200k_base"))


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-record", action="store_true", help="Recompute without appending campaign rows")
    parser.add_argument("--merges", type=int, default=5000)
    args = parser.parse_args()
    from aicl import encode as stage1_encode
    from aicl.tokenizer import AICLTokenizer, tokenize
    from scripts.benchmark_compression import run
    corpus = [json.loads(line) for line in (OUT / "corpus.jsonl").open(encoding="utf-8")]
    train = [r["text"] for r in corpus if r["split"] == "train"]
    final_test = [r["text"] for r in corpus if r["split"] == "test"]
    if args.smoke:
        train, final_test = train[:20], final_test[:5]
    if not train:
        raise ValueError("No training documents")
    baseline_file = ROOT / "aicl/data/vocab.json"
    raw = json.loads(baseline_file.read_text(encoding="utf-8"))
    baseline = AICLTokenizer(baseline_file, mode="pair")
    if not baseline.uses_native:
        raise RuntimeError("Native runtime is required for this pilot")
    old = raw["merges"]
    if [item[0] for item in old] != list(range(raw["mergeBase"], raw["mergeBase"] + len(old))):
        raise ValueError("Existing merge IDs are not contiguous")
    lengths = {}
    old_pairs = set()
    for token_id, rule in old:
        a, b = int(rule["a"]), int(rule["b"])
        lengths[token_id] = lengths.get(a, 1) + lengths.get(b, 1)
        old_pairs.add((a, b))
    counts = Counter()
    started = time.monotonic()
    progress = qualia.table("aicl-fresh-corpus-pilot-progress-2026-12") if not (args.smoke or args.no_record) else None
    for i in tqdm(range(0, len(train), 128), desc="Count baseline token pairs", unit="batch"):
        batch = train[i:i+128]
        encoded = baseline.encode_batch(batch)
        if i == 0:
            for text, ids in zip(batch[:20], encoded[:20]):
                assert ids == tokenize(stage1_encode(text)["output"], baseline.vocab)
                assert baseline.decode(ids) == text
        for ids in encoded:
            for left, right in zip(ids, ids[1:]):
                if (left, right) not in old_pairs and lengths.get(left, 1) + lengths.get(right, 1) <= 14:
                    counts[(left, right)] += 1
        if progress and (i == 0 or (i // 128) % 20 == 0 or i + 128 >= len(train)):
            await progress.write([{"documents_processed": int(min(i + 128, len(train))), "distinct_pairs": int(len(counts)), "elapsed_seconds": float(time.monotonic() - started)}])
    chosen = sorted(((pair, count) for pair, count in counts.items() if count >= 2), key=lambda x: (-x[1], x[0]))[:args.merges]
    if not chosen:
        raise ValueError("No repeated eligible token pairs")
    next_id = raw["mergeBase"] + len(old)
    for offset, ((left, right), _) in enumerate(chosen):
        old.append([next_id + offset, {"a": left, "b": right, "rank": len(old)}])
    raw["numMerges"] = len(old)
    raw["version"] = "1.2-fresh-pilot"
    vocab_path = OUT / ("smoke_vocab.json" if args.smoke else "pilot_vocab.json")
    temp_path = vocab_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(raw, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    temp_path.replace(vocab_path)
    candidate = AICLTokenizer(vocab_path, mode="pair")
    pairs = {(int(r["a"]), int(r["b"])): (int(r["rank"]), int(tid)) for tid, r in old[-len(chosen):]}
    for text in tqdm(train[:100], desc="Verify suffix replay", unit="paragraph"):
        baseline_ids = baseline.encode(text)
        candidate_ids = candidate.encode(text)
        assert candidate_ids == suffix_encode(baseline_ids, pairs), "Suffix replay mismatch"
        assert candidate.decode(candidate_ids) == text
    print(f"Kept {len(chosen)} appended rules; elapsed {time.monotonic()-started:.1f}s", flush=True)
    if args.smoke:
        from scripts.heldout_probes import BENCH
        result = measurements(candidate, [x[1] for x in BENCH])
        print("smoke", json.dumps(result), flush=True)
        if result["roundtrip_failures"]:
            raise ValueError("Smoke roundtrip failure")
        return
    result = run(vocab_path, ROOT / "scripts/unseen_eval.json")
    base_result = run(baseline_file, ROOT / "scripts/unseen_eval.json")
    failures = sum(result[name]["roundtrip_failures"] for name in ("bench8", "heldout55", "unseen600"))
    improvement = result["unseen600"]["gpt4o_per_aicl"] > base_result["unseen600"]["gpt4o_per_aicl"]
    final = {"candidate": measurements(candidate, final_test), "baseline": measurements(baseline, final_test)} if final_test else None
    if final:
        failures += final["candidate"]["roundtrip_failures"] + final["baseline"]["roundtrip_failures"]
    if failures:
        raise ValueError(f"Roundtrip failures: {failures}")
    output = {"candidate": result, "baseline": base_result, "final_test": final, "appended_rules": len(chosen), "improves_unseen_validation": improvement, "training_paragraphs": len(train), "elapsed_seconds": time.monotonic()-started, "prefix_preserved": True, "suffix_replay_samples": min(100, len(train))}
    (OUT / "pilot_results.json").write_text(json.dumps(output, indent=2) + "\n")
    if args.no_record:
        print(json.dumps(output, indent=2), flush=True)
        return
    row = {"unseen_ratio": float(result["unseen600"]["gpt4o_per_aicl"]), "heldout_ratio": float(result["heldout55"]["gpt4o_per_aicl"]), "bench_ratio": float(result["bench8"]["gpt4o_per_aicl"]), "roundtrip_failures": int(failures), "layer": 1, "approach": "v1.2 + fresh Gutenberg baseline-pair pilot"}
    table = qualia.table("aicl-compression-campaign-2026-12")
    receipt = await table.write([row], row_ids=[TASK])
    print("campaign receipt", receipt, flush=True)
    for name in ("unseen_ratio", "heldout_ratio", "bench_ratio"):
        print("binding", name, await table.bind_output(TASK, name, row_ids=[TASK], columns=[name]), flush=True)
    test_table = qualia.table("aicl-gutenberg-document-disjoint-pilot-2026-12", title="Document-disjoint book sample compression")
    if final:
        records = [{"approach": name, "paragraphs": int(final[name]["examples"]), "gpt4o_tokens": int(final[name]["gpt4o_tokens"]), "aicl_tokens": int(final[name]["aicl_tokens"]), "ratio": float(final[name]["gpt4o_per_aicl"]), "roundtrip_failures": int(final[name]["roundtrip_failures"])} for name in ("baseline", "candidate")]
        print("test receipt", await test_table.write(records, row_ids=[TASK + ":baseline", TASK + ":candidate"]), flush=True)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())

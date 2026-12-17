#!/usr/bin/env python3
"""Verify mixed-corpus exclusions, saved vocabulary, and benchmark results."""
import asyncio
import hashlib
import json
from pathlib import Path

import qualia
from tqdm import tqdm
from research.corpus_pilot.prepare_corpus import grams, normalize
from research.corpus_pilot.pilot import suffix_encode
from scripts.benchmark_compression import run
from scripts.heldout_probes import BENCH, HELDOUT
from aicl.tokenizer import AICLTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/mixed_corpus'


async def main():
    rows = [json.loads(line) for line in (OUT / 'corpus.jsonl').open()]
    training = [r for r in rows if r['split'] == 'train']
    heldout = [r for r in rows if r['split'] == 'heldout']
    assert not ({r['doc_id'] for r in training} & {r['doc_id'] for r in heldout})
    books = [json.loads(line) for line in (ROOT / 'research/corpus_pilot/corpus.jsonl').open()]
    pilot_holdout = [r['text'] for r in books if r['split'] != 'train']
    unseen = json.loads((ROOT / 'scripts/unseen_eval.json').read_text())
    probes = [text for _, text in BENCH + HELDOUT] + [s for group in unseen.values() for s in group]
    protected = [r['text'] for r in heldout] + pilot_holdout + probes
    protected_grams = set().union(*(grams(t) for t in protected))
    protected_exact = {normalize(t) for t in protected if normalize(t)}
    probe_norms = {normalize(t) for t in probes if normalize(t)}
    for r in tqdm(training, desc='Verify exclusion invariants', unit='chunk'):
        norm = normalize(r['text'])
        assert norm not in protected_exact
        assert not (grams(r['text']) & protected_grams)
        assert not any(p in norm for p in probe_norms)
    baseline_path = ROOT / 'aicl/data/vocab.json'
    raw_base = json.loads(baseline_path.read_text())
    raw_candidate = json.loads((OUT / 'vocab.json').read_text())
    prefix = len(raw_base['merges'])
    assert raw_candidate['merges'][:prefix] == raw_base['merges']
    assert len(raw_candidate['merges']) - prefix == 5000
    pairs = {(int(rule['a']), int(rule['b'])):(int(rule['rank']), int(token_id)) for token_id,rule in raw_candidate['merges'][prefix:]}
    baseline = AICLTokenizer(baseline_path, mode="pair")
    candidate = AICLTokenizer(OUT / 'vocab.json', mode="pair")
    for row in tqdm(heldout[:200], desc='Verify holdout replay', unit='chunk'):
        text = row['text']
        ids = candidate.encode(text)
        assert ids == suffix_encode(baseline.encode(text), pairs)
        assert candidate.decode(ids) == text
    saved = json.loads((OUT / 'results.json').read_text())
    fresh = run(OUT / 'vocab.json', ROOT / 'scripts/unseen_eval.json')
    assert fresh == saved['evaluations']['candidate']['benchmark']
    verification_passed = True
    print('verification', await qualia.add_evidence('verification_passed', description='Mixed experiment: saved prefix, 5000 appended rules, split and exact/12-word exclusions, 200 holdout replays, and reproduced candidate benchmark'), flush=True)
    print('sha256', {p:hashlib.sha256((OUT / p).read_bytes()).hexdigest() for p in ('corpus.jsonl','vocab.json','cpython.tar','sqlite.tar')}, flush=True)


if __name__ == '__main__':
    asyncio.run(main())

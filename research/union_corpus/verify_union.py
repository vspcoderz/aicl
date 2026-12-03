#!/usr/bin/env python3
"""Re-read union files and independently recompute benchmark results."""
import asyncio
import hashlib
import json
import sys
from pathlib import Path

import qualia
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_compression import run

OUT = ROOT / 'research/union_corpus'


async def main():
    results = json.loads((OUT / 'results.json').read_text())
    for name, expected in results['source_sha256'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    candidate = OUT / 'vocab.json'
    assert hashlib.sha256(candidate.read_bytes()).hexdigest() == results['candidate_sha256']
    book = json.loads((ROOT / 'research/corpus_pilot/pilot_vocab.json').read_text())
    mixed = json.loads((ROOT / 'research/mixed_corpus/vocab.json').read_text())
    base = json.loads((ROOT / 'aicl/data/vocab.json').read_text())
    union = json.loads(candidate.read_text())
    assert union['merges'][:len(book['merges'])] == book['merges']
    seen = {(rule['a'], rule['b']) for _, rule in book['merges']}
    expected_pairs = []
    for _, rule in mixed['merges'][len(base['merges']):]:
        pair = (rule['a'], rule['b'])
        if pair not in seen:
            expected_pairs.append(pair)
            seen.add(pair)
    suffix = union['merges'][len(book['merges']):]
    assert [(r['a'],r['b']) for _,r in suffix] == expected_pairs
    for mode in ('bpe', 'optimal'):
        fresh = run(candidate, ROOT / 'scripts/unseen_eval.json', mode=mode)
        for population in ('bench8','heldout55','unseen600'):
            r = next(r for r in results['scores'] if r['approach']=='union' and r['mode']==mode and r['population']==population)
            for key in ('examples','gpt4o_tokens','aicl_tokens','roundtrip_failures'):
                assert r[key] == fresh[population][key], (mode,population,key)
            assert r['ratio'] == fresh[population]['gpt4o_per_aicl']
        for domain, expected in fresh['unseen_domains'].items():
            r = next(r for r in results['scores'] if r['approach']=='union' and r['mode']==mode and r['population']=='unseen_'+domain)
            for key in ('examples','gpt4o_tokens','aicl_tokens','roundtrip_failures'):
                assert r[key] == expected[key], (mode,domain,key)
    verification_passed = True
    print('verification receipt', await qualia.add_evidence('verification_passed', description='Saved union vocabulary preserves book prefix, contains ordered unique mixed suffix, and independently reproduces both modes on all fixed validation sets and domains'), flush=True)


if __name__ == '__main__':
    asyncio.run(main())

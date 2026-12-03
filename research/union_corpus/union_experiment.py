#!/usr/bin/env python3
"""Append distinct mixed-source baseline-pair rules after the book pilot.

Run from the repository root on a separate machine, as required by AGENT.md.
--smoke writes separate artifacts; --no-record reruns without campaign writes.
"""
import argparse
import asyncio
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import qualia
import tiktoken
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aicl.tokenizer import AICLTokenizer, CP_BASE
from research.corpus_pilot.pilot import suffix_encode
from scripts.heldout_probes import BENCH, HELDOUT

OUT = ROOT / 'research/union_corpus'
TASK = 'T-59a6fc9e35c3'
PATHS = {'baseline': ROOT / 'aicl/data/vocab.json',
         'book': ROOT / 'research/corpus_pilot/pilot_vocab.json',
         'mixed': ROOT / 'research/mixed_corpus/vocab.json'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def construct(output):
    vocab = {name: json.loads(path.read_text(encoding='utf-8')) for name, path in PATHS.items()}
    base, book, mixed = (vocab[k] for k in ('baseline', 'book', 'mixed'))
    nbase, nbook = len(base['merges']), len(book['merges'])
    assert book['merges'][:nbase] == mixed['merges'][:nbase] == base['merges']
    assert book['mergeBase'] == mixed['mergeBase'] == base['mergeBase']
    assert nbook - nbase == len(mixed['merges']) - nbase == 5000
    for name, raw in vocab.items():
        assert raw['numMerges'] == len(raw['merges'])
        for rank, (token, rule) in enumerate(raw['merges']):
            assert token == raw['mergeBase'] + rank and rule['rank'] == rank, (name, rank)
            for part in (rule['a'], rule['b']):
                assert (raw['mergeBase'] <= part < token) or (CP_BASE <= part <= CP_BASE + 0x10ffff), (name, rank, part)
    book_prefix = list(book['merges'])
    pairs = {(r['a'], r['b']) for _, r in book_prefix}
    appended = []
    duplicate = 0
    for _, rule in mixed['merges'][nbase:]:
        pair = (rule['a'], rule['b'])
        # Mixed suffix rules were learned on baseline IDs, not mixed suffix IDs.
        assert all((base['mergeBase'] <= v < base['mergeBase'] + nbase) or
                   (CP_BASE <= v <= CP_BASE + 0x10ffff) for v in pair)
        if pair in pairs:
            duplicate += 1
            continue
        pairs.add(pair)
        rank = len(book['merges'])
        token = book['mergeBase'] + rank
        book['merges'].append([token, {'a':pair[0], 'b':pair[1], 'rank':rank}])
        appended.append((pair, (rank, token)))
    assert appended
    book['numMerges'] = len(book['merges'])
    book['version'] = '1.2-book-plus-mixed-union'
    output.write_text(json.dumps(book, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    saved = json.loads(output.read_text(encoding='utf-8'))
    assert saved['merges'][:nbook] == book_prefix
    assert saved['numMerges'] == len(saved['merges'])
    for rank, (token, rule) in enumerate(saved['merges'][nbook:], start=nbook):
        assert token == saved['mergeBase'] + rank and rule['rank'] == rank
    assert len({pair for pair, _ in appended}) == len(appended)
    return dict(appended), {'baseline_rules':nbase, 'book_rules':nbook,
                            'mixed_suffix_rules':5000, 'duplicate_pairs_skipped':duplicate,
                            'appended_rules':len(appended), 'union_rules':len(saved['merges']),
                            'prefix_preserved':True, 'structural_validation':True}


def evaluate(vocab_path, suffix_pairs, smoke):
    files = {'union':vocab_path, 'book':PATHS['book'], 'mixed':PATHS['mixed']}
    tokenizers = {(name, mode):AICLTokenizer(path, mode=mode)
                  for name, path in files.items() for mode in ('bpe', 'optimal')}
    assert all(t.uses_native for t in tokenizers.values())
    gpt = tiktoken.get_encoding('o200k_base')
    unseen = json.loads((ROOT / 'scripts/unseen_eval.json').read_text(encoding='utf-8'))
    datasets = {'bench8':[t for _, t in BENCH], 'heldout55':[t for _, t in HELDOUT],
                **{f'unseen_{name}': texts for name, texts in unseen.items()}}
    if smoke:
        datasets = {name:texts[:2] for name,texts in datasets.items()}
    rows = []
    comparisons = []
    replay_count = 0
    for population, texts in datasets.items():
        counts = {(name,mode):{'examples':0, 'gpt4o_tokens':0, 'aicl_tokens':0, 'roundtrip_failures':0}
                  for name, mode in tokenizers}
        cmp = {(mode,parent):{'union_worse':0, 'union_better':0, 'union_equal':0}
               for mode in ('bpe','optimal') for parent in ('book','mixed')}
        for text in tqdm(texts, desc=f'Evaluate {population}', unit='example'):
            ids = {key:tok.encode(text) for key,tok in tokenizers.items()}
            gpt_n = len(gpt.encode_ordinary(text))
            for key,tok in tokenizers.items():
                item = counts[key]
                item['examples'] += 1
                item['gpt4o_tokens'] += gpt_n
                item['aicl_tokens'] += len(ids[key])
                item['roundtrip_failures'] += int(tok.decode(ids[key]) != text)
            assert ids['union','bpe'] == suffix_encode(ids['book','bpe'], suffix_pairs)
            replay_count += 1
            for (mode,parent), item in cmp.items():
                diff = len(ids['union',mode]) - len(ids[parent,mode])
                item['union_worse' if diff > 0 else 'union_better' if diff < 0 else 'union_equal'] += 1
                if mode == 'optimal' and parent == 'book':
                    assert diff <= 0
        for (name,mode), item in counts.items():
            assert not item['roundtrip_failures'], (population,name,mode,item)
            rows.append({'approach':name, 'mode':mode, 'population':population, **item,
                         'ratio':item['gpt4o_tokens']/item['aicl_tokens']})
        comparisons.extend({'mode':mode, 'parent':parent, 'population':population, **item}
                           for (mode,parent),item in cmp.items())
    for name,mode in tokenizers:
        sub = [r for r in rows if r['approach']==name and r['mode']==mode and r['population'].startswith('unseen_')]
        totals = {k:sum(r[k] for r in sub) for k in ('examples','gpt4o_tokens','aicl_tokens','roundtrip_failures')}
        rows.append({'approach':name, 'mode':mode, 'population':'unseen600', **totals,
                     'ratio':totals['gpt4o_tokens']/totals['aicl_tokens']})
    return rows, comparisons, replay_count


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--no-record', action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    vocab_path = OUT / ('smoke_vocab.json' if args.smoke else 'vocab.json')
    source_hashes = {str(path.relative_to(ROOT)):digest(path) for path in PATHS.values()}
    for path in (ROOT/'scripts/unseen_eval.json', ROOT/'scripts/heldout_probes.py',
                 ROOT/'research/corpus_pilot/README.md', ROOT/'research/mixed_corpus/README.md'):
        source_hashes[str(path.relative_to(ROOT))] = digest(path)
    suffix_pairs, integrity = construct(vocab_path)
    rows, comparisons, replay_count = evaluate(vocab_path, suffix_pairs, args.smoke)
    output = {'integrity':integrity, 'suffix_replay_examples':replay_count,
              'source_sha256':source_hashes, 'candidate_sha256':digest(vocab_path),
              'python':platform.python_version(), 'tiktoken':tiktoken.__version__,
              'scores':rows, 'per_example_comparisons':comparisons,
              'elapsed_seconds':time.monotonic()-start,
              'scope':'Previously reused validation sets, not untouched tests; new token IDs need matching vocabulary.'}
    result_path = OUT / ('smoke_results.json' if args.smoke else 'results.json')
    result_path.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2), flush=True)
    if args.smoke or args.no_record:
        return
    lookup = {(r['approach'],r['mode'],r['population']):r for r in rows}
    row = {'unseen_ratio':float(lookup['union','bpe','unseen600']['ratio']),
           'heldout_ratio':float(lookup['union','bpe','heldout55']['ratio']),
           'bench_ratio':float(lookup['union','bpe','bench8']['ratio']),
           'roundtrip_failures':sum(int(lookup['union','bpe',p]['roundtrip_failures']) for p in ('unseen600','heldout55','bench8')),
           'layer':4, 'approach':'book pilot prefix + distinct mixed-source baseline-pair rules'}
    table = qualia.table('aicl-compression-campaign-2026-12')
    print('campaign receipt', await table.write([row], row_ids=[TASK]), flush=True)
    for name in ('unseen_ratio','heldout_ratio','bench_ratio'):
        print('binding', name, await table.bind_output(TASK, name, row_ids=[TASK], columns=[name]), flush=True)
    details = qualia.table('aicl-union-corpus-validation-2026-12', title='Union vocabulary validation')
    print('details receipt', await details.write(rows, row_ids=[f"{TASK}:{r['approach']}:{r['mode']}:{r['population']}" for r in rows]), flush=True)


if __name__ == '__main__':
    asyncio.run(main())

#!/usr/bin/env python3
"""Train and evaluate the fixed-budget mixed-source AICL vocabulary."""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
import sys
import time
from pathlib import Path

import qualia
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.corpus_pilot.pilot import suffix_encode, measurements
from scripts.benchmark_compression import run
from aicl.tokenizer import AICLTokenizer

OUT = ROOT / 'research/mixed_corpus'
TASK = 'T-072b942cea8e'


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--no-record', action='store_true')
    args = parser.parse_args()
    suffix = '_smoke' if args.smoke else ''
    corpus = [json.loads(line) for line in (OUT / f'corpus{suffix}.jsonl').open()]
    train = [r['text'] for r in corpus if r['split'] == 'train']
    source_eval = {name:[r['text'] for r in corpus if r['split'] == 'heldout' and r['source'] == name] for name in ('python','documentation','sqlite')}
    pilot_rows = [json.loads(line) for line in (ROOT / 'research/corpus_pilot/corpus.jsonl').open()]
    book_eval = [r['text'] for r in pilot_rows if r['split'] == 'test']
    assert train and all(source_eval.values())
    baseline_file = ROOT / 'aicl/data/vocab.json'
    raw = json.loads(baseline_file.read_text())
    baseline = AICLTokenizer(baseline_file, mode="pair")
    assert baseline.uses_native
    old = raw['merges']
    prefix = len(old)
    assert [item[0] for item in old] == list(range(raw['mergeBase'], raw['mergeBase'] + prefix))
    lengths, old_pairs = {}, set()
    for token_id, rule in old:
        left, right = int(rule['a']), int(rule['b'])
        lengths[token_id] = lengths.get(left, 1) + lengths.get(right, 1)
        old_pairs.add((left, right))
    counts = Counter()
    started = time.monotonic()
    for i in tqdm(range(0, len(train), 128), desc='Count baseline pairs', unit='batch'):
        batch = train[i:i+128]
        encoded = baseline.encode_batch(batch)
        if i == 0:
            assert all(baseline.decode(ids) == text for ids, text in zip(encoded, batch))
        for ids in encoded:
            for left, right in zip(ids, ids[1:]):
                if (left, right) not in old_pairs and lengths.get(left, 1) + lengths.get(right, 1) <= 14:
                    counts[(left, right)] += 1
    chosen = sorted(((pair, count) for pair, count in counts.items() if count >= 2), key=lambda x:(-x[1], x[0]))[:5000]
    assert chosen and (args.smoke or len(chosen) == 5000)
    next_id = raw['mergeBase'] + len(old)
    for offset, ((left, right), _) in enumerate(chosen):
        old.append([next_id + offset, {'a':left, 'b':right, 'rank':len(old)}])
    raw['numMerges'] = len(old)
    raw['version'] = '1.2-mixed-corpus'
    vocab = OUT / f'vocab{suffix}.json'
    vocab.write_text(json.dumps(raw, ensure_ascii=False, separators=(',', ':')) + '\n')
    candidate = AICLTokenizer(vocab, mode="pair")
    pairs = {(int(r['a']), int(r['b'])):(int(r['rank']), int(tid)) for tid, r in old[prefix:]}
    for text in tqdm(train[:100], desc='Verify appended merge replay', unit='chunk'):
        ids = candidate.encode(text)
        assert ids == suffix_encode(baseline.encode(text), pairs)
        assert candidate.decode(ids) == text
    assert json.loads(baseline_file.read_text())['merges'] == old[:prefix]
    vocabularies = {'candidate':candidate, 'baseline':baseline, 'pilot':AICLTokenizer(ROOT / 'research/corpus_pilot/pilot_vocab.json', mode="pair")}
    if args.smoke:
        source_eval = {name:values[:3] for name, values in source_eval.items()}
        book_eval = book_eval[:3]
    evaluations = {}
    for name, tokenizer in vocabularies.items():
        print('Evaluate', name, flush=True)
        benchmark = run({'candidate':vocab, 'baseline':baseline_file, 'pilot':ROOT / 'research/corpus_pilot/pilot_vocab.json'}[name], ROOT / 'scripts/unseen_eval.json')
        extras = {'pilot_book_validation':measurements(tokenizer, book_eval)}
        extras.update({f'source_{source}':measurements(tokenizer, texts) for source, texts in source_eval.items()})
        evaluations[name] = {'benchmark':benchmark, 'extra':extras}
    failures = sum(e['benchmark'][k]['roundtrip_failures'] for e in evaluations.values() for k in ('bench8','heldout55','unseen600'))
    failures += sum(m['roundtrip_failures'] for e in evaluations.values() for m in e['extra'].values())
    result = {'evaluations':evaluations, 'training_chunks':len(train), 'appended_rules':len(chosen), 'roundtrip_failures_all_models':failures, 'prefix_preserved':True, 'suffix_replay_samples':min(100, len(train)), 'elapsed_seconds':time.monotonic()-started, 'vocab_sha256':hashlib.sha256(vocab.read_bytes()).hexdigest()}
    (OUT / f'results{suffix}.json').write_text(json.dumps(result, indent=2) + '\n')
    if failures:
        raise ValueError(f'{failures} roundtrip failures')
    if args.smoke or args.no_record:
        print(json.dumps(result, indent=2), flush=True)
        return
    bench = evaluations['candidate']['benchmark']
    row = {'unseen_ratio':float(bench['unseen600']['gpt4o_per_aicl']), 'heldout_ratio':float(bench['heldout55']['gpt4o_per_aicl']), 'bench_ratio':float(bench['bench8']['gpt4o_per_aicl']), 'roundtrip_failures':int(failures), 'layer':3, 'approach':'v1.2 + mixed Gutenberg CPython SQLite baseline-pair rules'}
    table = qualia.table('aicl-compression-campaign-2026-12')
    print('campaign receipt', await table.write([row], row_ids=[TASK]), flush=True)
    for name in ('unseen_ratio','heldout_ratio','bench_ratio'):
        print('bind', name, await table.bind_output(TASK, name, row_ids=[TASK], columns=[name]), flush=True)
    records = []
    for name, evaluation in evaluations.items():
        populations = {f'unseen_{domain}':values for domain, values in evaluation['benchmark']['unseen_domains'].items()}
        populations.update(evaluation['extra'])
        for population, values in populations.items():
            records.append({'approach':name, 'population':population, 'examples':int(values['examples']), 'gpt4o_tokens':int(values['gpt4o_tokens']), 'aicl_tokens':int(values['aicl_tokens']), 'ratio':float(values['gpt4o_per_aicl']), 'roundtrip_failures':int(values['roundtrip_failures'])})
    details = qualia.table('aicl-mixed-corpus-validation-2026-12', title='Mixed corpus vocabulary validation')
    print('details receipt', await details.write(records, row_ids=[TASK + ':' + r['approach'] + ':' + r['population'] for r in records]), flush=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    asyncio.run(main())

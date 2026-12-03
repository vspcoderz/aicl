#!/usr/bin/env python3
"""Prepare a capped, document-disjoint Gutenberg/CPython/SQLite mixture."""
import argparse
import hashlib
import json
import random
import re
import tarfile
from collections import Counter
from pathlib import Path

from tqdm import tqdm
from research.corpus_pilot.prepare_corpus import normalize, grams
from scripts.heldout_probes import BENCH, HELDOUT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/mixed_corpus'


def split_for(path):
    bucket = int.from_bytes(hashlib.sha256(('aicl-mixed-v1:' + path).encode()).digest()[:4], 'big') % 10
    return 'heldout' if bucket == 0 else 'train'


def chunks(text, max_chars=1200):
    current = ''
    for line in text.splitlines(keepends=True):
        while len(line) > max_chars:
            if current:
                yield current
                current = ''
            yield line[:max_chars]
            line = line[max_chars:]
        if len(current) + len(line) > max_chars:
            yield current
            current = ''
        current += line
    if current:
        yield current


def source_rows(smoke):
    specs = [
        ('cpython', 'Lib/', 'python', ('.py',), ('/test/', '/tests/', '/site-packages/', '/ctypes/macholib/')),
        ('cpython', 'Doc/library/', 'documentation', ('.rst',), ()),
        ('sqlite', 'src/', 'sqlite', ('.c', '.h'), ()),
        ('sqlite', 'test/', 'sqlite', ('.test', '.sql'), ()),
    ]
    archives = {name:tarfile.open(OUT / f'{name}.tar') for name in ('cpython', 'sqlite')}
    paths = []
    for archive, prefix, label, extensions, excluded in specs:
        for member in archives[archive].getmembers():
            name = member.name
            if member.isfile() and name.startswith(prefix) and name.endswith(extensions) and not any(x in '/' + name for x in excluded):
                paths.append((archive, label, member))
    random.Random(119).shuffle(paths)
    if smoke:
        paths = paths[:120]
    for archive, label, member in tqdm(paths, desc='Read source documents', unit='file'):
        try:
            text = archives[archive].extractfile(member).read().decode('utf-8')
        except UnicodeDecodeError:
            continue
        rel = archive + '/' + member.name
        # Bound per-document influence; each retained chunk is independently encoded.
        for chunk in chunks(text[:15000]):
            if len(chunk) >= 80:
                yield {'split': split_for(rel), 'doc_id': rel, 'source': label, 'text': chunk}
    for archive in archives.values():
        archive.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    pilot = [json.loads(line) for line in (ROOT / 'research/corpus_pilot/corpus.jsonl').open()]
    books = [r for r in pilot if r['split'] == 'train']
    book_holdout = [r['text'] for r in pilot if r['split'] != 'train']
    full_budget = sum(len(r['text']) for r in books)
    budget = min(full_budget, 120000) if args.smoke else full_budget
    unseen = json.loads((ROOT / 'scripts/unseen_eval.json').read_text())
    probes = [text for _, text in BENCH + HELDOUT] + [text for group in unseen.values() for text in group]
    probe_norms = {normalize(t) for t in probes if normalize(t)}
    probe_grams = set().union(*(grams(t) for t in probes))
    def overlaps_probe(text):
        norm = normalize(text)
        return norm in probe_norms or bool(grams(text) & probe_grams) or any(p in norm for p in probe_norms)
    source = list(source_rows(args.smoke))
    removals = Counter()
    selected_holdout = []
    for row in source:
        text = row['text']
        norm = normalize(text)
        if row['split'] != 'heldout':
            continue
        if overlaps_probe(text):
            removals['heldout_probe_overlap'] += 1
            continue
        if sum(r['source'] == row['source'] for r in selected_holdout) < 150:
            selected_holdout.append(row)
    protected = book_holdout + [r['text'] for r in selected_holdout] + probes
    protected_norms = {normalize(t) for t in protected if normalize(t)}
    protected_grams = set().union(*(grams(t) for t in protected))
    accepted = []
    chars = Counter()
    # Quotas 50% Gutenberg, 1/6 each for Python, documentation and SQLite.
    limits = {'book': budget // 2, 'python': budget // 6, 'documentation': budget // 6, 'sqlite': budget // 6}
    for r in books:
        text = r['text']
        if chars['book'] + len(text) <= limits['book']:
            accepted.append({'split':'train', 'doc_id':'gutenberg:' + r['doc_id'], 'source':'book', 'text':text})
            chars['book'] += len(text)
    for r in tqdm(source, desc='Filter source training chunks', unit='chunk'):
        if r['split'] != 'train':
            continue
        text, name = r['text'], r['source']
        norm = normalize(text)
        if norm in protected_norms or bool(grams(text) & protected_grams) or overlaps_probe(text):
            removals['train_protected_overlap'] += 1
            continue
        if chars[name] + len(text) > limits[name]:
            continue
        accepted.append(r)
        chars[name] += len(text)
    # Remove any selected book paragraphs sharing 12-word sequences with held-out source chunks.
    source_heldout_grams = set().union(*(grams(r['text']) for r in selected_holdout))
    clean = []
    for r in accepted:
        if r['source'] == 'book' and (normalize(r['text']) in protected_norms or grams(r['text']) & source_heldout_grams or overlaps_probe(r['text'])):
            removals['book_source_heldout_overlap'] += 1
            chars['book'] -= len(r['text'])
        else:
            clean.append(r)
    assert not ({r['doc_id'] for r in clean} & {r['doc_id'] for r in selected_holdout})
    rows = clean + selected_holdout
    suffix = '_smoke' if args.smoke else ''
    with (OUT / f'corpus{suffix}.jsonl').open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    manifest = {'total_pilot_training_characters':full_budget, 'budget_characters':budget, 'quotas':limits, 'actual_train_characters':dict(chars), 'heldout_chunks':dict(Counter(r['source'] for r in selected_holdout)), 'training_chunks':dict(Counter(r['source'] for r in clean)), 'training_documents':len({r['doc_id'] for r in clean}), 'heldout_documents':len({r['doc_id'] for r in selected_holdout}), 'removals':dict(removals), 'document_split':'SHA256(aicl-mixed-v1:<source/path>) mod 10 = 0 heldout; other buckets train', 'chunking':'source files truncated to 15000 characters; line-preserving chunks at most 1200 characters; minimum 80 characters', 'limitations':'File split and exact/12-word chunk filters do not eliminate short overlaps, paraphrases, duplicates split across different files, or overlap with original v1.2 training. Fixed benchmarks and pilot-book validation are reused.'}
    (OUT / f'manifest{suffix}.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()

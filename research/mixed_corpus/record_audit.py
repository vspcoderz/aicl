#!/usr/bin/env python3
"""Capture the corpus audit and read the two validation tables."""
import asyncio
import json
from pathlib import Path
import qualia

OUT = Path('research/mixed_corpus')
TASK = 'T-072b942cea8e'


async def main():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    records = [{'source':name, 'training_characters':int(count), 'training_chunks':int(manifest['training_chunks'][name]), 'heldout_chunks':int(manifest['heldout_chunks'].get(name, 0))} for name, count in manifest['actual_train_characters'].items()]
    audit = qualia.table('aicl-mixed-corpus-audit-2026-12', title='Mixed corpus audit')
    print('audit', await audit.write(records, row_ids=[TASK + ':' + r['source'] for r in records]), flush=True)
    print('campaign', await qualia.table('aicl-compression-campaign-2026-12').read(), flush=True)
    print('details', await qualia.table('aicl-mixed-corpus-validation-2026-12').read(), flush=True)


if __name__ == '__main__':
    asyncio.run(main())

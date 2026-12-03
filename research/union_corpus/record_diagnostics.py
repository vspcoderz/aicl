#!/usr/bin/env python3
"""Record diagnostics recovered from the completed experiment's results.json."""
import asyncio
import json
from pathlib import Path
import qualia

TASK = 'T-59a6fc9e35c3'
RESULTS = Path('research/union_corpus/results.json')


async def main():
    saved = json.loads(RESULTS.read_text())
    comparisons = saved['per_example_comparisons']
    table = qualia.table('aicl-union-per-example-2026-12', title='Union per-example comparison')
    print('comparison receipt', await table.write(comparisons, row_ids=[f"{TASK}:{r['mode']}:{r['parent']}:{r['population']}" for r in comparisons]), flush=True)
    integrity = saved['integrity'] | {'suffix_replay_examples':int(saved['suffix_replay_examples'])}
    audit = qualia.table('aicl-union-integrity-2026-12', title='Union vocabulary integrity')
    print('integrity receipt', await audit.write([integrity], row_ids=[TASK]), flush=True)


if __name__ == '__main__':
    asyncio.run(main())

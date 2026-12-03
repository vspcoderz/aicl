#!/usr/bin/env python3
"""Capture excluded source-chunk count from the preparation manifest."""
import asyncio
import json
from pathlib import Path
import qualia


async def main():
    manifest = json.loads(Path('research/mixed_corpus/manifest.json').read_text())
    excluded_source_chunks = int(manifest['removals']['train_protected_overlap'])
    print(await qualia.add_evidence('excluded_source_chunks', description='Source training chunks removed for protected normalized-exact or 12-word overlap, from the saved preparation manifest.'), flush=True)


if __name__ == '__main__':
    asyncio.run(main())

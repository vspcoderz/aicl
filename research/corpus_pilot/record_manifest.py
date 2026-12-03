#!/usr/bin/env python3
"""Record audit counts from the already-prepared corpus manifest."""
import asyncio
import json
from pathlib import Path
import qualia

async def main():
    manifest = json.loads((Path(__file__).resolve().parent / "corpus_manifest.json").read_text())
    counts = manifest["counts"]
    row = {"source_revision": manifest["revision"], "train_documents": counts["train"]["documents"], "train_paragraphs": counts["train"]["paragraphs"], "train_characters": counts["train"]["characters"], "validation_documents": counts["validation"]["documents"], "validation_paragraphs": counts["validation"]["paragraphs"], "test_documents": counts["test"]["documents"], "test_paragraphs": counts["test"]["paragraphs"], "exact_paragraphs_removed": manifest["exact_paragraphs_removed"], "train_holdout_12gram_removed": manifest["near_train_eval_paragraphs_removed_12gram"], "benchmark_overlap_removed": manifest["benchmark_overlap_paragraphs_removed"]}
    table = qualia.table("aicl-gutenberg-corpus-audit-2026-12", title="Gutenberg pilot corpus audit")
    print(await table.write([row], row_ids=["T-819c018534aa:corpus"]))

if __name__ == "__main__":
    asyncio.run(main())

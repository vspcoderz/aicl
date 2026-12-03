#!/usr/bin/env python3
"""Prepare a bounded, book-disjoint Project Gutenberg pilot sample."""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/corpus_pilot"
SOURCE = OUT / "gutenberg-00000.jsonl.gz"
WORD = re.compile(r"\w+", re.UNICODE)


def normalize(text):
    return " ".join(WORD.findall(text.casefold()))


def grams(text, n=12):
    words = normalize(text).split()
    return {" ".join(words[i:i+n]) for i in range(max(0, len(words)-n+1))}


def document_bucket(doc_id):
    return int.from_bytes(hashlib.sha256(f"aicl-gutenberg-v1:{doc_id}".encode()).digest()[:4], "big") % 100


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--books", type=int, default=400)
    parser.add_argument("--chars-per-book", type=int, default=15000)
    args = parser.parse_args()
    from scripts.heldout_probes import BENCH, HELDOUT
    unseen = json.loads((ROOT / "scripts/unseen_eval.json").read_text())
    probes = [text for _, text in BENCH + HELDOUT] + [s for group in unseen.values() for s in group]
    probe_exact = {normalize(text) for text in probes}
    probe_grams = set().union(*(grams(text) for text in probes))
    old_path = ROOT / "corpus/raw_train.txt"
    old_grams = grams(old_path.read_text(encoding="utf-8"))
    docs = []
    seen_ids, seen_doc_hashes = set(), set()
    duplicates = 0
    with gzip.open(SOURCE, "rt", encoding="utf-8") as source:
        for line in tqdm(source, total=args.books, desc="Read books", unit="book"):
            doc = json.loads(line)
            text, doc_id = doc.get("text", ""), str(doc["id"])
            if not text or doc_id in seen_ids:
                duplicates += 1
                continue
            digest = hashlib.sha256(normalize(text).encode()).hexdigest()
            if digest in seen_doc_hashes:
                duplicates += 1
                continue
            seen_ids.add(doc_id)
            seen_doc_hashes.add(digest)
            bucket = document_bucket(doc_id)
            split = "test" if bucket < 10 else "validation" if bucket < 20 else "train"
            paragraphs = []
            for block in re.split(r"\n\s*\n", text):
                paragraph = re.sub(r"\s+", " ", block).strip()
                if 80 <= len(paragraph) <= 1200:
                    paragraphs.append(paragraph)
                    if sum(map(len, paragraphs)) >= args.chars_per_book:
                        break
            if paragraphs:
                docs.append({"id": doc_id, "title": doc.get("metadata", {}).get("title", ""), "sha256_normalized_full": digest, "split": split, "paragraphs": paragraphs})
            if len(docs) >= args.books:
                break
    # Filter exact and contiguous 12-word overlap. Priority gives evaluation splits
    # first claim on shared paragraphs, then removes train overlaps with them.
    seen_paragraphs, heldout_grams = set(), set()
    excluded_exact = excluded_near = excluded_probe = excluded_old_test = 0
    rows = []
    for split in ("test", "validation", "train"):
        for doc in tqdm((d for d in docs if d["split"] == split), desc=f"Filter {split}"):
            for text in doc["paragraphs"]:
                norm, gs = normalize(text), grams(text)
                if norm in seen_paragraphs:
                    excluded_exact += 1
                    continue
                if norm in probe_exact or bool(gs & probe_grams) or any(len(p) >= 80 and p in norm for p in probe_exact):
                    excluded_probe += 1
                    continue
                if split == "test" and bool(gs & old_grams):
                    excluded_old_test += 1
                    continue
                if split == "train" and bool(gs & heldout_grams):
                    excluded_near += 1
                    continue
                seen_paragraphs.add(norm)
                if split != "train":
                    heldout_grams.update(gs)
                rows.append({"split": split, "doc_id": doc["id"], "text": text})
    out_path = OUT / "corpus.jsonl"
    with out_path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {"source": "https://huggingface.co/datasets/common-pile/project_gutenberg", "revision": "01dc90a5002f8977c7fb03a372c14bca29c65cf1", "source_shard": "v0/documents/00000_pg.jsonl.gz", "license": "Public Domain per source metadata; check jurisdiction and source metadata caveats", "split": "SHA-256(aicl-gutenberg-v1:<book-id>) mod 100: 0-9 test, 10-19 validation, 20-99 train", "books_requested": args.books, "max_chars_per_book": args.chars_per_book, "documents": [{k:v for k,v in d.items() if k != "paragraphs"} for d in docs], "document_duplicates": duplicates, "exact_paragraphs_removed": excluded_exact, "near_train_eval_paragraphs_removed_12gram": excluded_near, "benchmark_overlap_paragraphs_removed": excluded_probe, "old_raw_train_overlap_test_paragraphs_removed_12gram": excluded_old_test, "counts": {s: {"paragraphs": sum(1 for r in rows if r["split"] == s), "documents": len({r["doc_id"] for r in rows if r["split"] == s}), "characters": sum(len(r["text"]) for r in rows if r["split"] == s)} for s in ("train", "validation", "test")}, "limitations": "12-word contiguous matching and exact paragraph/document hashes do not establish absence of paraphrases, short overlaps, or contamination from undocumented historical corpora; the final sample is document-disjoint only from this pilot's training/validation."}
    (OUT / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k:v for k,v in manifest.items() if k != "documents"}, indent=2))


if __name__ == "__main__":
    main()

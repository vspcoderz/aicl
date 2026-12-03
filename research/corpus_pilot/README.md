# Gutenberg vocabulary extension pilot

This pilot tests whether an existing AICL v1.2 vocabulary can be extended using a separate book corpus. The metric is the sum of GPT-4o `o200k_base` token counts divided by the sum of AICL token counts, with each example encoded independently. The comparison uses the packaged v1.2 vocabulary as the baseline.

The extension raises the ratio on the reused UNSEEN-600 validation set from 1.3206 to 1.3283. HELDOUT-55 rises from 1.3140 to 1.3181, and BENCH-8 remains 2.5723; all benchmark round trips pass. [[claim:C-b9f7e0ec9cd9]] On 2,049 paragraphs from books held out from this pilot, the ratio rises from 1.1858 to 1.2576, with no round-trip failures. [[claim:C-6b4205967fea]] These numbers are below the requested 3× target on UNSEEN-600.

## Data and separation

The input is [Common Pile Project Gutenberg](https://huggingface.co/datasets/common-pile/project_gutenberg), revision `01dc90a5002f8977c7fb03a372c14bca29c65cf1`, file `v0/documents/00000_pg.jsonl.gz`. The source marks these English texts as public domain, but notes that metadata-based licensing can be inaccurate; copyright status depends on jurisdiction. The source metadata is recorded here. The compressed shard is a local download and is not included in the commit; download it separately before reproducing the pilot. The shard SHA-256 is `e85210b8f8b55623b7d4ee0fba41504e67143a1eb295c49a164fd998fbd45a05`.

The preparation script reads the first 400 unique usable books, assigns books to splits using SHA-256 of their IDs, and takes up to approximately 15,000 characters of qualifying paragraphs per book. Training contains 14,055 paragraphs from 321 books; validation contains 1,376 paragraphs from 34 books; the test sample contains 2,049 paragraphs from 43 books. The remaining read books contributed no retained paragraphs after filtering. [[claim:C-a864b8dceb6d]] The validation split was held out during training and not used to choose the merge count; the test sample was measured once after the fixed pilot was trained.

The preparation removes duplicate full documents by ID and normalized-content SHA-256, duplicate normalized paragraphs across splits, and training paragraphs sharing a contiguous 12-word sequence with either held-out split. It also filters benchmark overlap and checks the test paragraphs for 12-word overlap against the checked-in `corpus/raw_train.txt`. The script and manifest define the exact order and filters. These checks do not exclude paraphrases, shorter overlaps, duplicated books with changed text, or overlap with undocumented historical training data. UNSEEN-600 and HELDOUT-55 have previously guided model selection and are validation sets, not independent final tests. [[claim:C-03a0a6c009c3]] The book test is disjoint from this pilot at the book-ID level, not proven disjoint from all previous AICL training.

## Method and verification

`pilot.py` tokenizes training paragraphs with the complete, native packaged v1.2 tokenizer. It counts adjacent baseline-token pairs once, keeps pairs occurring at least twice whose combined AICL-symbol length is at most 14, sorts by frequency and pair ID, and appends the first 5,000 as new ranked rules. This is a single static pair-count pass, not iterative BPE retraining: the counts are not recomputed after every new rule. Existing rule definitions and IDs remain unchanged; encoding may produce the newly added IDs.

The saved vocabulary's complete original rule prefix, split disjointness, train-versus-holdout 12-word exclusions, suffix replay on 200 held-out paragraphs, and benchmark results were verified from the saved artifacts. [[claim:C-9a7fbed28820]] The vocabulary SHA-256 is `160ce1b2cecf51bf1a020ab58dc6a90133d2d00685a3024a22f02bc00efe5b93`; the prepared `corpus.jsonl` SHA-256 is `d13d27194a67d1b92578f66ec3dcebba7bad7f4a2eadfbbfd21d82fec24cefe3`.

## Reproduction

Run from the repository root on a separate training machine, in accordance with `AGENT.md`. The scripts use the packaged baseline vocabulary at `aicl/data/vocab.json`; reproduce this pilot with its original v1.2 vocabulary, for example in a separate checkout of commit `47d9260`, with the pilot scripts copied into that checkout. Python 3.12, `tqdm`, the native AICL extension, and `tiktoken` are needed; the baseline comparison used `tiktoken` 0.14.0. The first execution may need network access to obtain the `o200k_base` encoding. Download the pinned source shard from `https://huggingface.co/datasets/common-pile/project_gutenberg/resolve/01dc90a5002f8977c7fb03a372c14bca29c65cf1/v0/documents/00000_pg.jsonl.gz` to `research/corpus_pilot/gutenberg-00000.jsonl.gz`.

```sh
PYTHONPATH=".:$PYTHONPATH" python research/corpus_pilot/prepare_corpus.py --books 400 --chars-per-book 15000
PYTHONPATH=".:$PYTHONPATH" python research/corpus_pilot/pilot.py --merges 5000 --no-record
python research/corpus_pilot/verify_pilot.py
```

`--no-record` prevents a rerun from appending a duplicate campaign row. The preparation and pilot commands rewrite the local prepared corpus, manifest, candidate vocabulary, and results; they do not modify the packaged vocabulary. `verify_pilot.py` records a fresh verification receipt. The separate `record_manifest.py` captured the original corpus audit table and should not be rerun without choosing a fresh row ID.

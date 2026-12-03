# Mixed-source vocabulary experiment

This experiment asks whether replacing part of a book-only vocabulary-training sample with source code and documentation improves compression on AICL's validation sets. Compression is total GPT-4o `o200k_base` tokens divided by total AICL tokens, counting each example separately; a higher ratio means fewer AICL tokens relative to GPT-4o. The comparison uses the packaged v1.2 vocabulary and a vocabulary with 5,000 pairs learned from the 400-book Gutenberg sample. The mixed candidate also appends 5,000 baseline-token pairs.

The mixed candidate improves HELDOUT-55, the SQL portion of UNSEEN-600, and the held-out source-file samples against the book-only pilot, but slightly reduces aggregate UNSEEN-600 compression and has a lower ratio on the pilot book-validation sample. The outcome is a domain-dependent tradeoff, not a uniform gain. [[claim:C-670a2680595e]]

| Validation population | Packaged v1.2 | 400-book pilot | Mixed candidate |
| --- | ---: | ---: | ---: |
| UNSEEN-600 | 1.320592 | 1.328261 | 1.326193 |
| HELDOUT-55 | 1.314043 | 1.318111 | 1.337785 |
| BENCH-8 | 2.572289 | 2.572289 | 2.572289 |
| UNSEEN English | 1.352469 | 1.361481 | 1.354539 |
| UNSEEN code | 1.302344 | 1.310976 | 1.304749 |
| UNSEEN SQL | 1.283207 | 1.287492 | 1.304522 |
| UNSEEN Markdown | 1.305229 | 1.312232 | 1.307322 |
| Pilot book validation | 1.185831 | 1.257557 | 1.205002 |
| Held-out CPython code | 1.215602 | 1.220073 | 1.481166 |
| Held-out CPython documentation | 1.080091 | 1.086441 | 1.281971 |
| Held-out SQLite source and tests | 1.063806 | 1.069442 | 1.403269 |

Table: GPT-4o/AICL compression ratios. The source populations each contain 150 selected chunks from files held out from mixed-candidate training; the book population contains 2,049 paragraphs. [[claim:C-b9f7e0ec9cd9]] [[claim:C-b50137a55c30]]

No round-trip failures occurred for any of the three vocabularies across the evaluated populations. The saved candidate retains the full v1.2 merge prefix and passes suffix-replay checks on 200 held-out chunks. [[claim:C-b50137a55c30]] [[claim:C-dfb344c81b26]] Appended IDs nevertheless require a matching decoder; compatibility with the packaged decoder is not implied by round-trip success with the candidate.

## Corpus, method and limitations

The mixed training input contains 2,410,991 Gutenberg characters, 803,666 CPython code characters, 803,644 CPython documentation characters, and 803,643 SQLite source/test characters, for 4,821,944 characters against the 4,822,057-character book-pilot input budget. [[claim:C-1a09ce2decc2]] [[claim:C-a864b8dceb6d]] The budget is in Unicode characters, not bytes, and the book and source inputs use different chunking, so the comparison changes multiple corpus properties at once. SQLite test files can contain Tcl and SQL, so this category is not exclusively SQL.

The source sample uses CPython `v3.12.8` commit `2dc476bcb9142cd25d7e1d52392b73a3dcdf1756` from `Lib/*.py` and `Doc/library/*.rst`, and SQLite `version-3.47.2` commit `262de1bebb0647eb6fa6a2b0434111c7d831a14d` from `src` C/headers and `test` `.test`/`.sql` files. CPython is distributed under the Python Software Foundation license, with distinct third-party notices in some components; the archive retains the project license and the script excludes the `ctypes/macholib` third-party directory. SQLite's repository license disclaims copyright to its source code. Project-level notices do not replace a file-level licensing review for redistribution. The Gutenberg sample and its public-domain metadata caveats are documented in `research/corpus_pilot/README.md`.

Files are assigned to train or held-out using a deterministic path hash; each contributes up to 15,000 characters and is divided into chunks of at most 1,200 characters. Held-out source chunks are selected in deterministic shuffled-file order, capped at 150 per source category, and are not a representative random sample of all source files. The preparation removes training chunks with exact normalized matches or contiguous normalized 12-word overlaps with retained source holdouts, original pilot book holdouts, or the 663 fixed validation examples; it additionally excludes normalized occurrences of complete benchmark examples. The source filter removed 2,032 training chunks. [[claim:C-40b4d8db823b]] The manifest and scripts give exact rules and counts.

These exclusions do not detect paraphrases, shorter shared sequences, or all cross-file duplication. Overlap with the undocumented original v1.2 training inputs is unknown, and a file-level split does not imply repository-level independence. UNSEEN-600, HELDOUT-55, BENCH-8 and the pilot book sample have informed prior selection and are reused validation, not pristine final tests. [[claim:C-03a0a6c009c3]]

The trainer uses the packaged v1.2 tokenizer to count eligible adjacent baseline-token pairs once, with minimum frequency two and combined AICL-symbol length at most 14; it sorts by descending frequency and then pair IDs. The resulting 5,000 rules are appended without modifying the baseline prefix. Counts are not recomputed after each merge.

## Reproduction

Run on a separate machine as required by the repository's `AGENT.md`, with the native AICL extension, Python, `tqdm`, and `tiktoken` installed. The scripts use the original packaged v1.2 vocabulary at `aicl/data/vocab.json`; after a package upgrade, use a separate checkout with the v1.2 vocabulary from commit `47d9260` and copy the experiment artifacts there. Input source tar archives are local downloads and are not included in the commit; they were produced directly from the two commits with `git archive HEAD Lib Doc/library LICENSE` and `git archive HEAD src test LICENSE.md`, respectively. If obtaining the repositories again, use the URLs `https://github.com/python/cpython.git` and `https://github.com/sqlite/sqlite.git`, check out the exact commits named above, and build those archives at `research/mixed_corpus/cpython.tar` and `research/mixed_corpus/sqlite.tar`. The archive SHA-256 values are `f65eb6ef6f73535a1ab877273b1514b66397f223e90984cc9f655f199a75aa2a` and `b621e0a23ff02b337a83578ed50e906d005c6eb9548d62ef685d0f7236e46cc4`, respectively. The book input is the previously prepared `research/corpus_pilot/corpus.jsonl` and its saved pilot vocabulary.

```sh
PYTHONPATH=.:$PYTHONPATH python research/mixed_corpus/prepare.py
PYTHONPATH=.:$PYTHONPATH python research/mixed_corpus/experiment.py --no-record
PYTHONPATH=.:$PYTHONPATH python research/mixed_corpus/verify.py
```

These commands rewrite the mixed corpus, candidate vocabulary and results, but `--no-record` avoids a duplicate campaign row. The recorded corpus SHA-256 is `b0d15c434ec6cc7c002d0708b922a3a4cf836c11a7c997061364b057d78f294e`; candidate vocabulary SHA-256 is `a41435353ba6b157cbc6f73732e311ed80fab86c1f5be64a96078f6d82d20438`. The verifier records a separate verification receipt. The source audit script should not be rerun with the same row IDs.

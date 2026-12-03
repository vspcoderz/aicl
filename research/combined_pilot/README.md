# Combined Gutenberg vocabulary and exact segmentation

This inference-only experiment runs the Python shortest-path Stage-2 segmenter from `research/optimal_segmentation/optimal_search.py` using the 5,000-rule Gutenberg pilot vocabulary in `research/corpus_pilot/pilot_vocab.json`. Each input is Stage-1 encoded independently, then segmented and decoded with the candidate vocabulary. Token ratios are the aggregate GPT-4o `o200k_base` count divided by the aggregate candidate count. The checked-in sets are reused validation data, not uncontaminated final tests. [[claim:C-03a0a6c009c3]]

| Validation set | Pilot BPE | v1.2 exact DP | Combined DP |
| --- | ---: | ---: | ---: |
| BENCH-8 | 2.5723 | 2.7908 | 2.7908 |
| HELDOUT-55 | 1.3181 | 1.3305 | 1.3336 |
| UNSEEN-600 | 1.3283 | 1.3305 | 1.3387 |

Table: GPT-4o tokens per AICL token on the reused validation sets. [[claim:C-b9f7e0ec9cd9]]

The candidate decoder reproduced all 663 input texts and all their Stage-1 strings. Every candidate merge expansion agreed with its candidate decoder, and inherited merge expansions matched the v1.2 vocabulary. On the same examples the combined DP token count was never larger than either parent, and was strictly smaller than v1.2 DP for 85 UNSEEN-600 and 3 HELDOUT-55 examples. [[claim:C-b92d0628e87a]]

The packaged v1.2 decoder failed to reproduce 227 of 600 UNSEEN texts and 10 of 55 HELDOUT texts because it lacks newly added IDs; the candidate vocabulary is required for decoding. Different token sequences can also change a trained model's behavior even when decoded text is correct. [[claim:C-b92d0628e87a]] No model-level compatibility was evaluated.

For one warmed 10,000-character UNSEEN-derived sample, median encoding time over 10 calls was 16.76 ms for combined Python DP and 0.321 ms for pilot native BPE. Cold startup was 2.37 s for importing and loading both vocabularies and the Python indexes; peak process RSS was 452 MiB and included both vocabularies, GPT-4o, and the rest of the process. These are single-machine measurements, not isolated index memory or a native-DP measurement. [[claim:C-6d97db30482a]]

## Reproduction

Requires Python, `tiktoken`, `tqdm`, the native AICL extension, the saved pilot vocabulary, and the repository validation files. Run from the repository root:

```sh
python research/combined_pilot/evaluate_combined.py --smoke
python research/combined_pilot/evaluate_combined.py --no-record
```

The second command overwrites `research/combined_pilot/results.json` with a fresh evaluation but does not append to the shared evidence tables. The full run tests all candidate merge expansions, compares inherited expansions, checks per-text losslessness and segmentation, and writes timings and counts. It does not modify the packaged runtime or vocabulary, train, or create a corpus.

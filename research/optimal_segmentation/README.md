# Exact shortest-path segmentation experiment

This experiment searches the existing packaged vocabulary for a segmentation
with the fewest Stage-2 tokens. It does not train a vocabulary and does not
change the default tokenizer. Run it from the repository root with:

```bash
python research/optimal_segmentation/optimal_search.py
```

It requires `tiktoken` and `tqdm`, and writes the measured counts and timings to
`research/optimal_segmentation/results.json`. The checked-in benchmark sets
are development validation, not independent final tests. The script checks
Stage-2 reconstruction, full AICL round trips, and that token count is no worse
than the standard encoder for each tested example.

The Python prototype has substantially higher latency than the native encoder.
It can select different existing token IDs even though the decoder still
reconstructs the same text. Do not use it with an existing model without
validating model-level behavior and the performance tradeoff.

# Book and mixed-corpus rule union

This experiment combines the book-pilot vocabulary with rules learned from a mixture of Gutenberg, CPython, and SQLite text. It asks whether the union retains the book vocabulary's compression while recovering the mixed vocabulary's gains. The score is total GPT-4o `o200k_base` tokens divided by total AICL tokens, with each text encoded independently; a higher ratio means fewer AICL tokens. The fixed sets are BENCH-8, HELDOUT-55 and UNSEEN-600, including four 150-example UNSEEN domains.

On these reused validation sets, default BPE with the union improves aggregate UNSEEN-600 and HELDOUT-55 versus both parent vocabularies, while tying both on BENCH-8. No individual example used more tokens than either parent in either evaluated mode, and all round trips passed. [[claim:C-23ca2f976097]] [[claim:C-39841bed3043]] This is an observed result on these examples, not a general monotonicity guarantee for rank-ordered BPE. The sets have guided model selection and cannot establish contamination-free generalization. [[claim:C-03a0a6c009c3]]

| Validation population | Book BPE | Mixed BPE | Union BPE | Book optimal | Mixed optimal | Union optimal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BENCH-8 | 2.572289 | 2.572289 | 2.572289 | 2.790850 | 2.790850 | 2.790850 |
| HELDOUT-55 | 1.318111 | 1.337785 | 1.340945 | 1.333594 | 1.360224 | 1.362400 |
| UNSEEN-600 | 1.328261 | 1.326193 | 1.332560 | 1.338698 | 1.335947 | 1.342773 |
| UNSEEN English | 1.361481 | 1.354539 | 1.361830 | 1.371499 | 1.364278 | 1.371853 |
| UNSEEN code | 1.310976 | 1.304749 | 1.312716 | 1.317262 | 1.311323 | 1.319018 |
| UNSEEN SQL | 1.287492 | 1.304522 | 1.307337 | 1.302119 | 1.317899 | 1.320772 |
| UNSEEN Markdown | 1.312232 | 1.307322 | 1.313289 | 1.323951 | 1.317178 | 1.325027 |

Table: Aggregate GPT-4o/AICL token-count ratios, encoding each example separately; optimal is the opt-in native shortest-path segmentation mode. [[claim:C-39841bed3043]]

## Construction and checks

Both parent vocabularies have the identical packaged v1.2 prefix. Preserve the complete 183,213-rule book vocabulary unchanged, then visit the 5,000 mixed-parent suffix rules in original rank order, skipping any pair already in the book prefix or already appended. Append the remaining 4,352 pairs with contiguous new IDs and ranks; 648 duplicate pairs are omitted. The resulting vocabulary has 187,565 rules. [[claim:C-fa8edfb447b1]] Mixed suffix operands are verified to be existing baseline IDs or valid code-point IDs, and all parent rules are checked for contiguous IDs, ranks and backward references. The saved candidate preserves the complete book prefix; BPE suffix replay from book output matches the union output on all 663 validation examples. [[claim:C-fa8edfb447b1]] An independent verifier reloads the saved vocabulary, reconstructs the suffix from the parents, checks hashes and reproduces union BPE and optimal counts on each population. [[claim:C-0904a8f76ffe]]

The union retains book-pilot token IDs, but does not retain mixed-parent suffix IDs. Union-only token IDs require the matching vocabulary for decoding; this experiment does not establish compatibility with the original v1.2 or mixed-parent decoder. The evaluation used the original packaged v1.2 vocabulary before any subsequent package update. The book and mixed parent notes describe their corpus origins, filtering, versioning, and the unresolved possibility of overlap with the original v1.2 training data: [[file:research/corpus_pilot/README.md]] and [[file:research/mixed_corpus/README.md]].

## Reproduction

Run on a separate machine as required by `AGENT.md`; no retraining or source downloads are needed when the three input vocabularies and benchmark files are present. The scripts expect the original v1.2 vocabulary at `aicl/data/vocab.json`; after a package upgrade, use a separate checkout with the v1.2 vocabulary from commit `47d9260` and copy the experiment artifacts there. The run used Python 3.12.15, `tiktoken` 0.14.0 and the native AICL extension with optimal mode. The scripts write only inside `research/union_corpus/`.

```sh
PYTHONPATH=.:$PYTHONPATH python research/union_corpus/union_experiment.py --smoke
PYTHONPATH=.:$PYTHONPATH python research/union_corpus/union_experiment.py --no-record
PYTHONPATH=.:$PYTHONPATH python research/union_corpus/verify_union.py
```

`--no-record` avoids duplicating the campaign table row. The first two commands rewrite the smoke and full candidate/results respectively; the verifier records a new verification receipt. The per-example and integrity tables were recovered once from the original saved results with `record_diagnostics.py`; rerunning that script with the same row IDs is not needed. The complete counts, per-example comparison totals, source hashes, and timing are in [[file:research/union_corpus/results.json]].

SHA-256 provenance:

| File | SHA-256 |
| --- | --- |
| `aicl/data/vocab.json` | `e3934a4de7ba33d32b50548e46f10d0879e620469ecc54f540d61d2bad084eee` |
| `research/corpus_pilot/pilot_vocab.json` | `160ce1b2cecf51bf1a020ab58dc6a90133d2d00685a3024a22f02bc00efe5b93` |
| `research/mixed_corpus/vocab.json` | `a41435353ba6b157cbc6f73732e311ed80fab86c1f5be64a96078f6d82d20438` |
| `research/union_corpus/vocab.json` | `afd6bb2643efb7df3b3896ac6ecee23dd45f5edefba57b9982f10eb646821608` |
| `scripts/unseen_eval.json` | `bee5ba30ab0cbdc8f4efc6e844d7fa2407da9eead22fb5709055b398fc7a1bf7` |
| `scripts/heldout_probes.py` | `b9ac07c14a5396d5bdef9d810cc04255cfb34c9a7794355b4e7f73ed81277c25` |
| `research/union_corpus/union_experiment.py` | `b0fb766621ce19f8583f2df6d85522e2ac5c4d0ff56cc86c87191b6c5fe660b5` |
| `aicl/tokenizer.py` | `f558f9518f6ae417e068b5bddbd18cfcd71085e31ace150643313e696f27a6d8` |
| `aicl/encoder.py` | `bce5217c5098f2bb5c77039d3f046d08ccd7456cf03dc90dee6c2b97a01b0e35` |
| `aicl/decoder.py` | `704f81763aa17e217c5161281e06999c3ad015dadae988c1a45c5350429fd18a` |
| `aicl/dict.py` | `18c16137de43be5d9fd0180d7a3ec2e8ed6f7f8727d375be386ab0f1124fd56f` |
| `aicl/data/code.json` | `7f27e3b19e6945337407e08172ced635993c83fe6a2ee0ac69f5dc615770e5dd` |
| `aicl/data/english.json` | `5df1087bc9b16abe6d874d21670fa3e9995184f9b105101d8f6486c51dbf830a` |
| `aicl/data/modifiers.json` | `80dad59d03f0d047daf18440299e5ac1ba5576349e0395a284c6008c3d373c1c` |
| `aicl/data/symbols.json` | `6e249754b2f22e19216076a89273708e51052837706801c77ba03ef9fa685dc7` |
| `aicl/_native.cpython-312-x86_64-linux-gnu.so` | `fe2c2de50a4465f7e1baf09671b79fd9a7d48434f507bdd1aaa3bb3439ce517d` |

The checkout reported HEAD `eb9c5e4513d96c5b73a0b8e2464409ef7b3d7d6a`; the working tree and native binary may include changes beyond that commit. Rebuilding the extension can produce a different binary hash.

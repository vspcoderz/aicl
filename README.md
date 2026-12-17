<div align="center">

# ◈ AICL — AI Compression Language

**A lossless two-stage tokenizer for code and text: a 51k-pattern dictionary over Unicode PUA symbols, then BPE over those symbols. In its default mode it uses ~24% fewer tokens than GPT-4o on the same text — fewer, wider symbols, not free compression. This README reports the measured numbers, including the ones that argue against the project.**

[![License](https://img.shields.io/badge/license-MIT-black)](#license)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![Vocab](https://img.shields.io/badge/vocab-187%2C565_rules-blue)](#stage-2--bpe-over-pua-symbols)
[![Playground](https://img.shields.io/badge/playground-live_on_GitHub_Pages-8A2BE2)](https://vspcoderz.github.io/aicl/)

**[▶ Open the live playground](https://vspcoderz.github.io/aicl/)** — runs 100% in your browser, nothing leaves your machine.

</div>

---

## TL;DR — measured, not asserted

Evaluated on the repo's held-out probe set (600 chunks, ~121k chars, `scripts/unseen_eval.json`), every tokenizer measured the same way. `bits/char` is vocabulary-size independent: cross-entropy of the held-out text under a unigram model fit on training text, with uniform backoff over each tokenizer's address space (lower is better).

| Tokenizer | tokens | chars/token | address bits/symbol | **bits/char** | lzma bits/char |
|---|---:|---:|---:|---:|---:|
| GPT-4o `o200k_base` | 24,769 | 4.87 | 17.6 | **3.235** | **2.471** |
| GPT-4 `cl100k_base` | 25,023 | 4.82 | 16.6 | **3.120** | **2.427** |
| AICL `bpe` (default, shipped vocab) | 18,761 | 6.43 | 20.4 | 3.289 | 2.588 |
| AICL `pair` (codec mode) | 1,173 | 102.92 | 325.0 | 3.167 | 3.236 |
| AICL dictionary+BPE, 1,149 merges (ablation) | 34,566 | 3.49 | 20.2 | 5.014 | 2.841 |
| Plain BPE, 1,149 merges, no dictionary (ablation) | 38,179 | 3.16 | 20.2 | 4.044 | 2.533 |
| `lzma` on raw bytes (baseline) | – | – | 8.0 | – | 2.898 |

What this says:

- **AICL uses 24% fewer tokens than GPT-4o (18,761 vs 24,769) and is not more informative.** Its symbol space is 20.4 bits wide versus 17.6, and on both honest measures it is slightly *worse* than GPT-4o (3.289 vs 3.235 unigram; 2.588 vs 2.471 lzma). Most of a "fewer tokens" win at this vocabulary size is arithmetic, not compression.
- **`mode="pair"` is a transport codec, not a model vocabulary.** It reports 21× fewer tokens than GPT-4o, but its information rate is ~equal to GPT-4o (3.167) and its `lzma` stream is the *worst* of every arm measured — worse than compressing raw bytes (3.236 vs 2.898). Fewer, wider symbols; nothing gained. Its IDs are also unbounded (~2³²⁵-symbol space), so no embedding table can address them.
- **The Stage-1 dictionary reduces token count but not information.** Matched at the same corpus, settings and merge budget (1,149 merges), the dictionary cuts tokens 9.5% (38,179 → 34,566) while making both information measures *worse* (4.044 → 5.014 unigram; 2.533 → 2.841 lzma). A larger symbol inventory costs predictability: dictionary symbols are rare on held-out text, so a model must pay for symbols it has barely seen. That is the honest verdict on the design's core idea.
- **No model-level evidence exists yet.** Everything above is a tokenizer-level measurement. Whether AICL tokens help a *model* at equal compute is untested ([what's missing](#-what-is-not-established)); it needs a GPU and a matched training run.

Reproduce all of it:

```bash
uv run python scripts/ablation_matched_vocab.py --self-check
# arms were trained on a CPU box over corpus/raw_train.txt (2000-char chunks):
uv run python scripts/ablation_matched_vocab.py train --arm plain      --merges 1149 --out /tmp/plain.json
uv run python scripts/ablation_matched_vocab.py train --arm dictionary --merges 1149 --out /tmp/dict.json
uv run python scripts/ablation_matched_vocab.py eval --plain /tmp/plain.json --dictionary /tmp/dict.json
```

---

## Benchmark: GPT-4o vs AICL, default (`bpe`) mode

`uv run python scripts/benchmark.py` — GPT counts are **measured live with `tiktoken`** in your environment, not read from a checked-in file (a fallback file is used only if `tiktoken` is absent, and LLaMA rows are unsupported live).

<div align="center">
  <img src="assets/benchmark.svg" width="820" alt="AICL vs GPT-4o — tokens, lower is better, 8 tests"/>
</div>

| Test | Raw chars | GPT-4o | AICL `bpe` | Ratio |
|---|---:|---:|---:|---:|
| API response | 193 | 73 | 21 | 3.48× |
| Code (const/let) | 140 | 36 | 12 | 3.00× |
| SQL | 272 | 73 | 28 | 2.61× |
| Paths/URLs | 235 | 72 | 28 | 2.57× |
| Markdown | 169 | 43 | 18 | 2.39× |
| Shell | 258 | 83 | 37 | 2.24× |
| Common English | 154 | 32 | 15 | 2.13× |
| Prompt | 61 | 15 | 7 | 2.14× |
| **Total** | **1,482** | **427** | **166** | **2.57×** |

`mode="pair"` totals 14 tokens on this same set (30.5×) — see the TL;DR for why that number is not a compression result. Every result is lossless (`decode(encode(x)) == x`); round-trip failures are asserted to be zero in the eval scripts.

### Larger stored run (3,405 chunks, 5.95M chars)

`python scripts/benchmark_large.py` (results in `scripts/large_benchmark_results.json`; the corpus is harvested from this machine's own skills/prompts/books/stdlib/docs, `seed=42`, 2000-char chunks):

| Mode | tokens | vs GPT-4o o200k (1,480,450) |
|---|---:|---:|
| AICL `bpe` | 1,275,209 | 1.16× fewer |
| AICL `pair` | 81,275 | 18.22× fewer |

Provenance honestly stated: this is a **self-generated, self-graded** probe set with baselines recorded in the bundled JSON, not an external replication. Treat the `bpe` row as the tokenizer claim and the `pair` row as a symbol-count artifact.

---

## Quick Start

```bash
git clone https://github.com/vspcoderz/aicl && cd aicl
uv sync

# Encode / decode / tokenize from the CLI
uv run python -m aicl encode "the quick brown fox jumps over the lazy dog"
uv run python -m aicl decode "<AICL output>"
uv run python -m aicl stats "SELECT * FROM users WHERE id = 42"
uv run python -m aicl tok "SELECT * FROM users WHERE id = 42"              # default: BPE tokens
uv run python -m aicl tok --compare "SELECT * FROM users WHERE id = 42"    # BPE vs optimal vs pair

# Local playground (Python server)
uv run python playground/server.py   # → http://127.0.0.1:8787

# Tests, corpus round trips, benchmarks
uv run python -m unittest discover -s tests -v
uv run python test_corpus.py
uv run python scripts/benchmark.py                 # live tiktoken baselines
uv run python scripts/ablation_matched_vocab.py eval --plain /tmp/plain.json --dictionary /tmp/dict.json
```

### As a library

```python
from aicl import AICLTokenizer, decode, encode, detokenize, load_tokenizer, tokenize

tok = AICLTokenizer()                    # mode="bpe" — embeddable IDs (default)
ids = tok.encode("SELECT * FROM users WHERE id = 42")
assert tok.decode(ids) == "SELECT * FROM users WHERE id = 42"
batch = tok.encode_batch(["hello world", "SELECT * FROM users"])

# Low-level Stage 1 + Stage 2 API
aicl = encode("SELECT * FROM users WHERE id = 42")
vocab = load_tokenizer()
tokens = tokenize(aicl["output"], vocab)
assert detokenize(tokens, vocab) == aicl["output"]
assert decode(aicl["output"])["output"] == "SELECT * FROM users WHERE id = 42"
```

Build the optional C++17 accelerator (falls back to pure Python automatically):

```bash
python setup.py build_ext --inplace
```

#### Modes

| Mode | IDs | Use it for | Notes |
|---|---|---|---|
| `bpe` **(default)** | inside the vocabulary range (≤ ~10⁶, 20.4 bits) | anything that embeds tokens | plain rank-BPE over AICL symbols; the only mode a model can train on |
| `pair` | compositional integers, up to ~2³²⁵ | transport / storage experiments | 16-unit composition; **cannot** address an embedding table; needs the same `PAIR_LEVELS` to decode |
| `optimal` | inside the vocabulary range | minimizing tokens with the native ext | shortest-path segmentation; token sequences differ from `bpe` |

Decoding is strict: IDs outside the vocabulary's ranges raise `ValueError` instead of silently decoding to garbage. Vocabularies record `codecVersion` and `pairLevels`; loading a pair-mode vocabulary built for a different level count raises rather than corrupting text.

### Training

```python
from aicl.trainer import train_bpe          # GPU/vectorized trainer (optional)
from aicl.tokenizer import train_tokenizer  # dependency-free reference trainer

vocab = train_tokenizer(aicl_lines, {"numMerges": 32768, "maxTokenLength": 14, "minFrequency": 2})
```

The reference trainer is incremental (pair counts and occurrence indexes updated in place): on a 62 KB corpus with 4,096 merges it runs **30.2 s → 0.41 s** versus the previous full-corpus recount, with byte-identical merges. That equivalence is enforced by a differential test against the historical algorithm (`tests/test_tokenizer_hardening.py`).

---

## How It Works

Three lossless stages. Stage 1 is a dictionary; Stage 2 is BPE over the dictionary's symbols; Stage 2b is an optional compositional codec.

### Stage 1 — dictionary encoder (Unicode PUA)

Greedy longest-match trie over ~51k patterns, each mapping to one Private Use Area code point:

- **word symbols** — English words plus uppercase variants, so `HELLO` costs the same as `hello`
- **code patterns** — `console.log(`, `SELECT *`, `=>`, …
- **symbols and runs** — markdown, whitespace runs, box-drawing
- **18 modifiers** — `MOD_CAPS`, `MOD_ALLCAPS`, trailing punctuation, leading brackets
- **fragments** for out-of-vocabulary lowercase words (`tion`, `ing`, …) — never longer than the raw text

Measured effect: 2.18× fewer *characters* on `test_corpus.py`, and 9.5% fewer tokens at matched vocabulary (see the TL;DR) — with a measured *cost* in information rate, which is why the ablation above is in this README rather than a footnote.

### Stage 2 — BPE over PUA symbols

187,565 rules in the shipped vocabulary, of which:

- **84,530 alias rules** — (symbol + trailing form) pairs fused deterministically first, so a known word followed by a space or punctuation is one token
- **103,035 learned merges** — frequent collocations chained on top, in rank order

`maxTokenLength: 14` at the BPE level. Note from the ablation work: on 2.5 MB of raw text the same trainer saturates at ~1,150–1,550 merges, because merge depth is bounded by corpus size, sequence length and `minFrequency`. The shipped vocabulary's 103k learned merges therefore lean on the alias mechanism and a larger blend corpus, not on raw-text BPE headroom.

### Stage 2b — recursive pair composition (opt-in codec)

Adjacent units are paired arithmetically (`PAIR_BASE + a·stride + b` over cumulative unit-index spaces) for `PAIR_LEVELS = 4` passes, so one symbol can address up to 16 ordinary tokens. Decoding is the exact recursive inverse. This is where the project's headline claim came from, and the measurement above explains why it no longer is the default: it changes the *shape* of the token stream (fewer, wider symbols) without improving the information rate, and its IDs cannot be embedded.

---

## What Is *Not* Established

Stated plainly, because the previous README asserted these as fact:

1. **No model-level result.** No trained model, no perplexity, no downstream task, no compute-matched comparison. "Beats GPT-4o" was a token-count claim; token count alone is a gameable axis.
2. **No external benchmark.** Every corpus and baseline in this repo was produced here; the 8-test set and the 3,405-chunk set are self-generated. Treat them as development probes.
3. **The dictionary is not shown to pay off.** At matched vocabulary it produces fewer but *less* predictable tokens (TL;DR, row 5 vs 6). Demonstrating otherwise needs a model experiment, not a count.
4. **Vocabulary-size effects are not controlled in the shipped comparison.** AICL ships ~1.3M addressable symbols versus o200k's 200k; the 24% token reduction is largely explained by that (20.4 vs 17.6 bits per symbol).
5. **Pair mode has no deployment path** for language models: unbounded IDs, no embeddable vocabulary, `> 2⁵³` IDs not representable in JavaScript without BigInt.

The experiment that would settle (3) and (1): train the same small model (~50–100M params) on matched *token budgets* using (a) o200k, (b) AICL `bpe`, (c) a same-size BPE trained without the dictionary, then compare loss per FLOP and one downstream task. This needs a GPU; the CPU box used for the ablation above cannot produce that evidence.

---

## Tests

```bash
uv run python -m unittest discover -s tests -v   # 66 tests (2 GPU-trainer tests need optional torch)
uv run python test_corpus.py                     # domain round trips, checks zero loss
```

Coverage includes full-pipeline round trips, native/Python parity, native-vs-reference optimal segmentation, invalid-ID rejection, cache bounds, vocabulary metadata, and the trainer differential test. **No training runs as part of the suite**; the trainer tests use hand-authored fixtures.

## Playground

| | |
|---|---|
| **[Live on GitHub Pages](https://vspcoderz.github.io/aicl/)** | client-side JavaScript demo, same dictionary/vocabulary schemas |
| **Local (`uv run python playground/server.py`)** | token heatmap, pipeline views, GPT comparisons |
| **Token Lab (`/token/`)** | Pair/BPE/Optimal switch, GPT o200k/cl100k bars, token inspector |

The browser port in `docs/aicl.js` is deliberately isolated; Python is the canonical runtime.

## Layout

```
aicl/              canonical Python runtime, CLI, packaged data
dict/              source dictionary JSON
tokenizer/         source vocabulary JSON (packaged into the wheel)
corpus/            local corpus fixtures used by the ablation
data/corpus_banks/ versioned corpus-builder inputs
scripts/           trainers, corpus builders, evals, benchmarks
                   ablation_matched_vocab.py  ← matched-vocabulary A/B harness
                   benchmark.py               ← live-tiktoken 8-test benchmark
playground/        Python server + browser client
docs/              static browser client and copied data
assets/            benchmark charts (SVG, regenerated by scripts/benchmark.py)
tests/             unit, parity, performance and hardening coverage
```

## Retraining

Training code lives under `scripts/` and `aicl/trainer.py`. Large corpus preparation and vocabulary training are intended for a separate machine; copy the resulting vocabulary back to `tokenizer/vocab.json`.

```bash
uv run python scripts/train_fast.py --help
uv run python scripts/retrain_final.py --help
uv run python scripts/ablation_matched_vocab.py train --arm dictionary --merges 32768 --out /tmp/dict.json
```

Vocabularies are written with `codecVersion` and `pairLevels` so a future format change cannot silently decode older streams into wrong text.

## 📜 License

MIT · [github.com/vspcoderz/aicl](https://github.com/vspcoderz/aicl)

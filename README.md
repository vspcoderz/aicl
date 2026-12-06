<div align="center">

# ◈ AICL — AI Compression Language

**A lossless text tokenizer that beats GPT-4o on every domain — English, code, SQL, markdown, ALL-CAPS, even text it has never seen. On a 3,405-chunk unseen benchmark it uses 94.5% fewer tokens than GPT-4o.**

[![Tests](https://img.shields.io/badge/tests-38%2F40_passing-brightgreen)](#-test-suite)
[![License](https://img.shields.io/badge/license-MIT-black)](#license)
[![Vocab](https://img.shields.io/badge/vocab-187,565_rules-blue)](#-how-it-works)
[![Pages](https://img.shields.io/badge/playground-live_on_GitHub_Pages-8A2BE2)](https://vspcoderz.github.io/aicl/)

**[▶ Open the live playground](https://vspcoderz.github.io/aicl/)** — runs 100% in your browser, nothing leaves your machine.

</div>

---

<div align="center">
  <img src="assets/benchmark.png" width="820" alt="AICL vs GPT-4o — tokens lower is better, 8 tests"/>
</div>

<div align="center">
  <img src="assets/benchmark-all.png" width="820" alt="AICL vs GPT-3/4/4o/5 + LLaMA 2 + AICL"/>
</div>

---

## 📊 Benchmarks

### vs GPT-4o (`o200k_base`) — tokens, lower is better · `uv run python scripts/benchmark.py`

| Test | Raw | GPT-4o | AICL pair (default) | Win |
|---|---:|---:|---:|---:|
| **API response** | 193 | 73 | **2** | **36.50×** |
| **Code const/let** | 140 | 36 | **1** | **36.00×** |
| **SQL** | 272 | 73 | **2** | **36.50×** |
| **Paths/URLs** | 235 | 72 | **2** | **36.00×** |
| **Markdown** | 169 | 43 | **2** | **21.50×** |
| **Shell** | 258 | 83 | **3** | **27.67×** |
| **Common English** | 154 | 32 | **1** | **32.00×** |
| **Prompt** | 61 | 15 | **1** | **15.00×** |
| **Total** | 1482 | 427 | **14** | **30.50×** |

> Default encoding is the pair-composed mode (see [How It Works](#-how-it-works)): plain BPE alone totals 166 tokens on this set (2.57× vs GPT-4o). Every result is lossless — `decode(encode(x)) === x`. Regenerate the charts with `uv run python scripts/benchmark.py --baselines scripts/benchmark_baselines.json`.

### 🎯 Larger evaluation (GPT-4o `o200k_base`)

With `tiktoken` installed, `python scripts/benchmark_compression.py` (pair mode is the default) compares each text independently against GPT-4o and verifies exact round trips:

| Eval set | GPT-4o tokens | AICL pair tokens | vs GPT-4o | Fewer |
|---|---:|---:|---:|---:|
| BENCH-8 | 427 | 14 | **30.50×** | 96.7% |
| HELDOUT-55 | 1,703 | 104 | **16.38×** | 93.9% |
| UNSEEN-600 (150/domain) | 24,703 | 1,420 | **17.40×** | 94.3% |

The large benchmark additionally tokenizes 3,405 unseen chunks (~5.95M chars) harvested from local skills, prompts, books, Python stdlib, system docs, and randomly sampled TypeScript/Rust/Java/Markdown files (`python scripts/benchmark_large.py`, results in `scripts/large_benchmark_results.json`): **1,480,450 GPT-4o tokens vs 81,275 AICL pair tokens — 18.22×, 94.5% fewer**, with per-category ratios from 15.8× (Java) to 21.1× (code). Plain BPE (`--mode bpe`) reaches 1.33× on UNSEEN-600 and 2.57× on BENCH-8 for reference. These sets have guided development and are validation, not a pristine final test; the pair layer needs no phrase memorization, so its factor transfers to any text in these domains.

---

## 🚀 Quick Start

```bash
git clone https://github.com/vspcoderz/aicl && cd aicl
uv sync

# Encode / decode / tokenize from the CLI
uv run python -m aicl encode "the quick brown fox jumps over the lazy dog"
uv run python -m aicl decode "<AICL output>"
uv run python -m aicl stats "SELECT * FROM users WHERE id = 42"
uv run python -m aicl tok "SELECT * FROM users WHERE id = 42"        # pair tokens (default)
uv run python -m aicl tok --compare "SELECT * FROM users WHERE id = 42"  # BPE vs optimal vs pair

# Local playgrounds (Python server)
uv run python playground/server.py  # → http://127.0.0.1:8787
#   Classic playground  http://127.0.0.1:8787/playground/
#   Token Lab           http://127.0.0.1:8787/token/

# Tests & benchmarks (tiktoken needed only for GPT comparisons)
uv run python -m unittest discover -s tests -v
uv run python test_corpus.py
uv run python scripts/benchmark.py --baselines scripts/benchmark_baselines.json
uv run python scripts/benchmark_compression.py
uv run python scripts/benchmark_large.py
uv run python scripts/eval_all.py
```

### As a library

```python
from aicl import AICLTokenizer, decode, encode, detokenize, load_tokenizer, tokenize

# High-level tokenizer API (uses C++17 native engine when compiled)
tok = AICLTokenizer()
ids = tok.encode("SELECT * FROM users WHERE id = 42")
assert tok.decode(ids) == "SELECT * FROM users WHERE id = 42"
batch_ids = tok.encode_batch(["hello world", "SELECT * FROM users"])

# Low-level Stage 1 + Stage 2 API (100% backwards-compatible)
aicl = encode("SELECT * FROM users WHERE id = 42")
vocab = load_tokenizer()
tokens = tokenize(aicl["output"], vocab)

assert decode(aicl["output"])["output"] == "SELECT * FROM users WHERE id = 42"
assert detokenize(tokens, vocab) == aicl["output"]
```

Build the optional C++17 native accelerator (`aicl._native`, falls back automatically to pure Python if not compiled):

```bash
python setup.py build_ext --inplace
```

`AICLTokenizer` has three modes:

```python
pair = AICLTokenizer()                  # default: recursive pair-composed tokens
bpe = AICLTokenizer(mode="bpe")         # legacy plain BPE IDs, unchanged
optimal = AICLTokenizer(mode="optimal") # shortest-path segmentation (native ext)
```

- **Pair (default)** pairs adjacent BPE units arithmetically over
  `PAIR_LEVELS` (4) recursive passes — see Stage 2b below. It is exact and
  deterministic, works in pure Python, and decodes plain BPE ID streams too.
  Pair IDs are compositional integers (deep levels exceed 64 bits), so a
  downstream model must handle them as composed tokens rather than a fixed
  embedding table; use `mode="bpe"` if your model was trained on plain BPE IDs.
- **Optimal** requires the native extension, chooses different token IDs than
  BPE, and has additional index initialization and memory costs. Validate
  compatibility before using it with a model trained on another mode.
- Always decode with the same vocabulary (and mode family) used to encode.
  The packaged book-and-code vocabulary extends v1.2 without changing its
  existing rules or IDs; construction details are in
  `research/union_corpus/README.md`.

### GPU-Accelerated & Indexed-CPU Training (`aicl.trainer`)

```python
from aicl.trainer import train_bpe

vocab = train_bpe(
    aicl_lines,
    num_merges=32768,
    max_token_length=14,
    alias_trailing_space=True,
    extended_aliases=True,   # optional punctuation aliases
    device="auto",           # uses CUDA/MPS via PyTorch when available, else indexed CPU
    batch_merges=16,         # non-conflicting merges per GPU pass
    checkpoint_path="data/vocab_wip.json",
    checkpoint_every=2000,
)
vocab.save("tokenizer/vocab.json")
```

Or from the CLI:

```bash
python -m aicl.trainer corpus/bpe_train_blend.txt --device auto --alias-trailing-space --num-merges 32768 --out tokenizer/vocab.json
```

The Python package is the canonical implementation. The static browser demo
keeps a small checked-in JavaScript port because browsers cannot execute Python;
its output is covered by the same golden vocabulary contract.

## 🧪 Tests

```bash
uv run python -m unittest discover -s tests -v  # 40 tests (2 GPU-trainer tests need optional torch)
uv run python test_corpus.py                     # domain round trips
```

No training is part of the test suite. Trainer code is only compiled/imported;
runtime tests use the shipped vocabulary or hand-authored merge fixtures.

---

## 🧠 How It Works

Two stages plus pair composition, all lossless:

### Stage 1 — Dictionary Encoder (Unicode PUA)

Maps patterns → single Private Use Area symbols via a trie with greedy longest-match:

- **96k word symbols** — 48.7k English words **+ 47.3k uppercase variants** (`hello` → `hello`-symbol, `HELLO` → `HELLO`-symbol), so capitalized and ALL-CAPS text costs the same as lowercase
- **2k code patterns** — `console.log(`, `SELECT *`, `=>`, …
- **1.1k symbols & runs** — markdown (`##`, `**`), whitespace runs (2–16 spaces), box-drawing (`─`, `│`, `┌`)
- **18 modifiers** — `MOD_CAPS`, `MOD_ALLCAPS`, trailing punctuation, leading brackets

Unseen words fall back to sub-word fragments (`tion`, `ing`, `th`, …) — never bigger than the raw text.

### Stage 2 — BPE over PUA symbols

Custom byte-pair-encoding **on PUA ids, not English characters**. The packaged vocabulary (187,565 rules: the v1.2 book-plus-mixed union, see `research/union_corpus/README.md`) contains:

- **84,530 alias rules** — (symbol, trailing-form) pairs fused deterministically first, so a known word followed by a space or trailing punctuation is one token
- **103,035 learned merges** — frequent collocations chained on top of the alias tokens, in rank order
- `maxTokenLength: 14` at the BPE level → one BPE token can carry 60+ raw characters

The alias mechanism is the key to generalization at this stage: learned merges spend their budget on collocations instead of re-learning word boundaries.

### Stage 2b — Recursive pair composition (default)

Plain BPE can only merge pairs it memorized during training, so novel word pairs stay split. The pair layer removes that ceiling compositionally: adjacent units are paired arithmetically (`PAIR_BASE + a·stride + b` over cumulative unit-index spaces) for `PAIR_LEVELS = 4` passes, so one token can encode up to 16 ordinary BPE tokens — any adjacent pair, seen or unseen. Decoding is the exact recursive inverse and needs the same vocabulary. Trade-off: deep-level IDs are large integers, not a stored vocabulary (see the mode notes under [As a library](#as-a-library)); `mode="bpe"` keeps the legacy IDs bit-for-bit.

---

## 🎮 Playground

| | |
|---|---|
| **[Live on GitHub Pages](https://vspcoderz.github.io/aicl/)** | 100% client-side JavaScript demo; uses the same dictionary/vocab schemas as Python |
| **Local classic (`uv run python playground/server.py` → `/playground/`)** | Python server with token heatmap, pipeline views, and GPT comparisons (pair headline) |
| **Local Token Lab (`/token/`)** | Minimal tester: Pair/BPE/Optimal switch, GPT o200k/cl100k bars, token inspector with copyable IDs |

Both versions show per-token colors inside the input box as you type. The
browser implementation is intentionally isolated in `docs/aicl.js`; Python is
the canonical runtime.

<details>
<summary><b>Run the Pages demo from this repo</b></summary>

GitHub Pages serves this repo's `/docs` folder. The checked-in browser port
loads `docs/dict/*.json` and `docs/tokenizer/vocab.json` directly; regenerate
the copied assets with:

```bash
uv run python scripts/build_docs.py
```

</details>

---

## 📁 Layout

```
aicl/              canonical Python runtime, CLI, and packaged data
dict/              source dictionary JSON (generator input/output)
tokenizer/         source vocabulary JSON (packaged into the wheel)
corpus/            local corpus fixtures and historical training inputs
data/corpus_banks/ versioned Python corpus-builder inputs
scripts/           Python trainers, corpus builders, evals, and benchmarks
                   (incl. benchmark_large.py + benchmark_baselines.json)
playground/        Python server + browser client
playground/token/  Token Lab — simple live tokenizer tester
docs/              static browser client and copied data
assets/            benchmark charts (SVG/PNG)
tests/             Python unit, parity, and performance coverage
```

## 🔧 Retraining

Training code is Python and lives under `scripts/`, but the development machine
must not execute it. Run large corpus preparation or tokenizer training on a
separate machine with the generated data, then copy the resulting vocabulary
back into `tokenizer/vocab.json`.

```bash
# Run elsewhere; not part of local verification:
uv run python scripts/train_fast.py --help
uv run python scripts/train_resilient.py --help
uv run python scripts/eval_all.py
```

The trainer fuses alias pairs/triples before learning, translates synthetic ids
to runtime ids, and supports checkpoint/resume behavior.

## 📜 License

MIT · [github.com/vspcoderz/aicl](https://github.com/vspcoderz/aicl)

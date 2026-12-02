"""GPU-accelerated (PyTorch) and indexed-CPU BPE trainer for AICL.

Provides a reusable Python training module (``aicl.trainer``) supporting:
- CUDA / MPS / CPU vectorized BPE training via PyTorch (``device="auto"``).
- Fast indexed-CPU BPE training (inverted pair->sequence index + lazy max-heap)
  that requires only the Python standard library and produces exact parity with
  the legacy ``train_fast.py`` trainer at 20-100x higher speed.
- Trailing-space and capitalization alias pre-fusion (L1 + L2) plus optional
  extended punctuation aliases for stronger compression on unseen text.
- Built-in checkpointing and resume support.
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from collections import defaultdict
from collections.abc import Mapping as AbstractMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .tokenizer import CP_BASE, DEFAULT_MERGE_BASE

DEFAULT_MAX_TOKEN_LENGTH = 14
DEFAULT_MIN_FREQUENCY = 2
DEFAULT_TRAILING_SPACE_CODEPOINTS: tuple[int, ...] = (
    0x100406,
    0x100801,
    0x10AE54,
    0x10AE55,
    0x10AE56,
    0x10AE57,
    0x10AE58,
    0x10AE72,
    0x10AE73,
    0x10AE74,
    0x10AE75,
)
EXTENDED_PUNCT_CODEPOINTS: tuple[int, ...] = (
    0x100802,  # MOD_TRAIL_COMMA
    0x100803,  # MOD_TRAIL_PERIOD
    0x100804,  # MOD_TRAIL_QUESTION
    0x100805,  # MOD_TRAIL_EXCL
    0x100806,  # MOD_TRAIL_SEMI
    0x100807,  # MOD_TRAIL_COLON
    0x100808,  # MOD_TRAIL_RPAREN
    0x100809,  # MOD_TRAIL_RBRACKET
    0x10080A,  # MOD_TRAIL_RBRACE
    0x10080B,  # MOD_TRAIL_RQUOTE
)
MOD_CAPS_CP = 0x100800
MOD_ALLCAPS_CP = 0x100811

ProgressCallback = Callable[[int, int, "TrainedVocab"], None]


def _pack_pair(a: int, b: int) -> int:
    return (a << 32) | (b & 0xFFFFFFFF)


def _unpack_pair(key: int) -> tuple[int, int]:
    return key >> 32, key & 0xFFFFFFFF


def _is_ws_id(token_id: int) -> bool:
    return token_id in {
        CP_BASE + 0x20,
        CP_BASE + 0x09,
        CP_BASE + 0x0A,
        CP_BASE + 0x100406,
        CP_BASE + 0x100801,
    } or (
        CP_BASE + 0x10AE54 <= token_id <= CP_BASE + 0x10AE58
    ) or (
        CP_BASE + 0x10AE72 <= token_id <= CP_BASE + 0x10AE75
    )


def _rule_object(rule: Any, default_rank: int) -> dict[str, Any]:
    if isinstance(rule, Mapping):
        result = dict(rule)
        result.setdefault("rank", default_rank)
        return result
    if isinstance(rule, (list, tuple)) and len(rule) >= 2:
        return {
            "a": int(rule[0]),
            "b": int(rule[1]),
            "rank": int(rule[2]) if len(rule) > 2 else default_rank,
        }
    raise ValueError(f"invalid merge rule: {rule!r}")


@dataclass
class TrainedVocab(AbstractMapping[str, Any]):
    """Trained vocabulary object compatible with ``aicl.tokenize`` and JSON schema."""

    merges: dict[int, dict[str, Any]]
    merge_base: int = DEFAULT_MERGE_BASE
    num_merges: int = 0
    version: str = "1.1"
    max_token_length: int = DEFAULT_MAX_TOKEN_LENGTH
    aliases: int = 0

    @property
    def mergeBase(self) -> int:
        return self.merge_base

    @property
    def numMerges(self) -> int:
        return self.num_merges

    @property
    def maxTokenLength(self) -> int:
        return self.max_token_length

    def __getitem__(self, key: str) -> Any:
        values = {
            "merges": self.merges,
            "mergeBase": self.merge_base,
            "merge_base": self.merge_base,
            "numMerges": self.num_merges,
            "num_merges": self.num_merges,
            "version": self.version,
            "maxTokenLength": self.max_token_length,
            "max_token_length": self.max_token_length,
        }
        if key not in values:
            raise KeyError(key)
        return values[key]

    def __iter__(self) -> Any:
        return iter(("merges", "mergeBase", "numMerges", "version", "maxTokenLength"))

    def __len__(self) -> int:
        return 5

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "merges": [[int(token_id), rule] for token_id, rule in self.merges.items()],
            "mergeBase": self.merge_base,
            "version": self.version,
            "numMerges": self.num_merges,
            "maxTokenLength": self.max_token_length,
        }

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(self.to_json_dict(), handle, ensure_ascii=False, separators=(",", ":"))
            handle.write("\n")
        temporary.replace(destination)
        return destination

    @classmethod
    def from_json_dict(cls, raw: Mapping[str, Any], *, aliases: int = 0) -> "TrainedVocab":
        raw_merges = raw.get("merges", [])
        entries: Iterable[tuple[Any, Any]] = raw_merges.items() if isinstance(raw_merges, Mapping) else raw_merges
        merges: dict[int, dict[str, Any]] = {}
        for entry in entries:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError("each merge must be a [id, rule] pair")
            token_id, rule = entry
            if not isinstance(rule, Mapping):
                raise ValueError(f"merge rule for {token_id!r} must be an object")
            merges[int(token_id)] = dict(rule)
        merge_base = int(raw.get("mergeBase", raw.get("merge_base", DEFAULT_MERGE_BASE)))
        num_merges = int(raw.get("numMerges", raw.get("num_merges", len(merges))))
        max_length = int(raw.get("maxTokenLength", raw.get("max_token_length", DEFAULT_MAX_TOKEN_LENGTH)))
        return cls(
            merges=merges,
            merge_base=merge_base,
            num_merges=num_merges,
            version=str(raw.get("version", "1.0")),
            max_token_length=max_length,
            aliases=aliases,
        )


def _prepare_sequences_and_aliases(
    aicl_corpus: Sequence[str],
    *,
    merge_base: int,
    alias_trailing_space: bool,
    extended_aliases: bool,
    trailing_space_code_points: Sequence[int] | None,
    init_merges: Sequence[tuple[int, Any]] | None,
) -> tuple[list[list[int]], dict[int, dict[str, Any]], dict[int, int], int]:
    """Encode strings to base IDs and fuse L1/L2 alias pairs & triples."""

    if trailing_space_code_points is not None:
        tsp_cps = tuple(trailing_space_code_points)
    elif extended_aliases:
        tsp_cps = DEFAULT_TRAILING_SPACE_CODEPOINTS + EXTENDED_PUNCT_CODEPOINTS
    else:
        tsp_cps = DEFAULT_TRAILING_SPACE_CODEPOINTS

    tsp_id_to_form: dict[int, int] = {CP_BASE + cp: idx for idx, cp in enumerate(tsp_cps)}
    seqs: list[list[int]] = [[CP_BASE + ord(ch) for ch in text] for text in aicl_corpus]

    merges: dict[int, dict[str, Any]] = {}
    token_len: dict[int, int] = {}
    alias_merged_id: dict[tuple[int, int], int] = {}
    caps_merged_id: dict[tuple[int, int, int], int] = {}
    alias_count = 0

    if init_merges:
        for token_id, raw_rule in init_merges:
            rule = _rule_object(raw_rule, len(merges))
            a = int(rule["a"])
            b = int(rule["b"])
            rule.setdefault("rank", len(merges))
            tid = int(token_id)
            merges[tid] = rule
            token_len[tid] = token_len.get(a, 1) + token_len.get(b, 1)
            if rule.get("alias") is True and a >= CP_BASE and a not in tsp_id_to_form:
                form = tsp_id_to_form.get(b, -1)
                if form != -1:
                    alias_merged_id[(a - CP_BASE, form)] = tid
        alias_count = len(alias_merged_id)
        if alias_trailing_space:
            for seq in seqs:
                w = 0
                i = 0
                n = len(seq)
                while i < n:
                    cur = seq[i]
                    if i + 1 < n and cur not in tsp_id_to_form:
                        form = tsp_id_to_form.get(seq[i + 1], -1)
                        if form != -1:
                            aid = alias_merged_id.get((cur - CP_BASE, form))
                            if aid is not None:
                                seq[w] = aid
                                w += 1
                                i += 2
                                continue
                    seq[w] = cur
                    w += 1
                    i += 1
                del seq[w:]
        return seqs, merges, token_len, alias_count

    if not alias_trailing_space:
        return seqs, merges, token_len, 0

    alias_freq: dict[tuple[int, int], int] = defaultdict(int)
    caps_freq: dict[tuple[int, int, int], int] = defaultdict(int)
    # Temporary tagged lists to avoid bit-packing collisions when extended_aliases > 11
    tagged_seqs: list[list[tuple[int, int, int, int]]] = []

    for seq in seqs:
        out_tags: list[tuple[int, int, int, int]] = []
        i = 0
        n = len(seq)
        while i < n:
            cur = seq[i]
            cp = cur - CP_BASE
            if i + 1 < n and cur not in tsp_id_to_form:
                form1 = tsp_id_to_form.get(seq[i + 1], -1)
                if form1 != -1:
                    alias_freq[(cp, form1)] += 1
                    out_tags.append((1, cp, form1, 0))
                    i += 2
                    continue
                mod_cp = seq[i + 1] - CP_BASE
                if (
                    i + 2 < n
                    and mod_cp in (MOD_CAPS_CP, MOD_ALLCAPS_CP)
                    and cp not in (MOD_CAPS_CP, MOD_ALLCAPS_CP)
                ):
                    form2 = tsp_id_to_form.get(seq[i + 2], -1)
                    if form2 != -1:
                        kind = 1 if mod_cp == MOD_ALLCAPS_CP else 0
                        caps_freq[(cp, kind, form2)] += 1
                        alias_freq[(mod_cp, form2)] += 1
                        out_tags.append((2, cp, kind, form2))
                        i += 3
                        continue
            out_tags.append((0, cur, 0, 0))
            i += 1
        tagged_seqs.append(out_tags)

    # Sort descending by frequency, then lexical "cp:form" / "cp:kind:form" for exact parity
    sorted_aliases = sorted(alias_freq.items(), key=lambda kv: (-kv[1], f"{kv[0][0]}:{kv[0][1]}"))
    for (cp, form), _ in sorted_aliases:
        tid = merge_base + len(merges)
        merges[tid] = {
            "a": CP_BASE + cp,
            "b": CP_BASE + tsp_cps[form],
            "rank": len(merges),
            "alias": True,
        }
        token_len[tid] = 2
        alias_merged_id[(cp, form)] = tid

    sorted_caps = sorted(caps_freq.items(), key=lambda kv: (-kv[1], f"{kv[0][0]}:{kv[0][1]}:{kv[0][2]}"))
    for (cp, kind, form), _ in sorted_caps:
        mod_cp = MOD_ALLCAPS_CP if kind else MOD_CAPS_CP
        right = alias_merged_id.get((mod_cp, form))
        if right is None:
            continue
        tid = merge_base + len(merges)
        merges[tid] = {
            "a": CP_BASE + cp,
            "b": right,
            "rank": len(merges),
            "alias": True,
            "caps": kind,
        }
        token_len[tid] = 3
        caps_merged_id[(cp, kind, form)] = tid

    for s_idx, tags in enumerate(tagged_seqs):
        resolved: list[int] = []
        append = resolved.append
        for tag, x, y, z in tags:
            if tag == 0:
                append(x)
            elif tag == 1:
                append(alias_merged_id[(x, y)])
            else:
                append(caps_merged_id[(x, y, z)])
        seqs[s_idx] = resolved

    alias_count = len(alias_freq)
    return seqs, merges, token_len, alias_count


def train_bpe_cpu(
    aicl_corpus: Sequence[str],
    *,
    num_merges: int = 4096,
    merge_base: int = DEFAULT_MERGE_BASE,
    max_token_length: int = DEFAULT_MAX_TOKEN_LENGTH,
    min_frequency: int = DEFAULT_MIN_FREQUENCY,
    alias_trailing_space: bool = False,
    extended_aliases: bool = False,
    trailing_space_code_points: Sequence[int] | None = None,
    learn_every: int = 1,
    skip_degenerate_pairs: bool = False,
    init_merges: Sequence[tuple[int, Any]] | None = None,
    on_progress: ProgressCallback | None = None,
) -> TrainedVocab:
    """Fast indexed-CPU BPE trainer with exact deterministic parity to ``train_fast.py``.

    Uses 64-bit integer pair keys, a lazy max-heap, and an inverted
    pair-to-sequence index so each merge updates only the sequences containing
    the winning pair.
    """

    if num_merges < 0 or merge_base < 0 or max_token_length < 1 or min_frequency < 1:
        raise ValueError("merge and frequency options must be non-negative, max length positive")
    if learn_every < 1:
        raise ValueError("learn_every must be at least 1")

    seqs, merges, token_len, alias_count = _prepare_sequences_and_aliases(
        aicl_corpus,
        merge_base=merge_base,
        alias_trailing_space=alias_trailing_space,
        extended_aliases=extended_aliases,
        trailing_space_code_points=trailing_space_code_points,
        init_merges=init_merges,
    )
    learn_seqs = seqs[::learn_every] if learn_every > 1 else seqs
    resume = bool(init_merges)

    pair_counts: dict[int, int] = defaultdict(int)
    pair_to_seqs: dict[int, set[int]] = defaultdict(set)

    def allowed_pair(a: int, b: int) -> bool:
        if skip_degenerate_pairs and (a == b or (_is_ws_id(a) and _is_ws_id(b))):
            return False
        return token_len.get(a, 1) + token_len.get(b, 1) <= max_token_length

    for s_idx, seq in enumerate(learn_seqs):
        for i in range(len(seq) - 1):
            a = seq[i]
            b = seq[i + 1]
            if allowed_pair(a, b):
                key = _pack_pair(a, b)
                pair_counts[key] += 1
                pair_to_seqs[key].add(s_idx)

    # Max-heap entries: (-count, lexical_key_str, packed_key)
    heap: list[tuple[int, str, int]] = []
    for key, cnt in pair_counts.items():
        if cnt >= min_frequency:
            a, b = _unpack_pair(key)
            heap.append((-cnt, f"{a}:{b}", key))
    heapq.heapify(heap)

    learn_target = max(0, num_merges - len(merges)) if resume else num_merges

    for learned in range(learn_target):
        best_key: int | None = None
        while heap:
            neg_cnt, _lex, key = heapq.heappop(heap)
            cur_cnt = pair_counts.get(key, 0)
            if cur_cnt < min_frequency:
                continue
            if -neg_cnt != cur_cnt:
                a0, b0 = _unpack_pair(key)
                heapq.heappush(heap, (-cur_cnt, f"{a0}:{b0}", key))
                continue
            best_key = key
            break
        if best_key is None:
            break

        a, b = _unpack_pair(best_key)
        merged_id = merge_base + len(merges)
        merges[merged_id] = {"a": a, "b": b, "rank": len(merges)}
        token_len[merged_id] = token_len.get(a, 1) + token_len.get(b, 1)

        affected_seqs = pair_to_seqs.pop(best_key, set())
        touched_keys: set[int] = set()

        for s_idx in affected_seqs:
            seq = learn_seqs[s_idx]
            n = len(seq)
            if n < 2:
                continue
            next_seq: list[int] = []
            prev_tok = -1
            i = 0
            while i < n:
                if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                    if prev_tok != -1 and allowed_pair(prev_tok, a):
                        k = _pack_pair(prev_tok, a)
                        pair_counts[k] -= 1
                        touched_keys.add(k)
                    if i + 2 < n and allowed_pair(b, seq[i + 2]):
                        k = _pack_pair(b, seq[i + 2])
                        pair_counts[k] -= 1
                        touched_keys.add(k)
                    pair_counts[best_key] -= 1
                    if prev_tok != -1 and allowed_pair(prev_tok, merged_id):
                        k = _pack_pair(prev_tok, merged_id)
                        pair_counts[k] += 1
                        pair_to_seqs[k].add(s_idx)
                        touched_keys.add(k)
                    next_seq.append(merged_id)
                    prev_tok = merged_id
                    if i + 2 < n and allowed_pair(merged_id, seq[i + 2]):
                        k = _pack_pair(merged_id, seq[i + 2])
                        pair_counts[k] += 1
                        pair_to_seqs[k].add(s_idx)
                        touched_keys.add(k)
                    i += 2
                else:
                    next_seq.append(seq[i])
                    prev_tok = seq[i]
                    i += 1
            learn_seqs[s_idx] = next_seq

        if pair_counts.get(best_key, 0) <= 0:
            pair_counts.pop(best_key, None)

        for k in touched_keys:
            cnt = pair_counts.get(k, 0)
            if cnt <= 0:
                pair_counts.pop(k, None)
                pair_to_seqs.pop(k, None)
            elif cnt >= min_frequency:
                ka, kb = _unpack_pair(k)
                heapq.heappush(heap, (-cnt, f"{ka}:{kb}", k))

        if on_progress is not None:
            on_progress(
                learned + 1,
                learn_target,
                TrainedVocab(
                    merges=merges,
                    merge_base=merge_base,
                    num_merges=len(merges),
                    version="1.1",
                    max_token_length=max_token_length,
                    aliases=alias_count,
                ),
            )

    return TrainedVocab(
        merges=merges,
        merge_base=merge_base,
        num_merges=len(merges),
        version="1.1",
        max_token_length=max_token_length,
        aliases=alias_count,
    )


def resolve_device(device: str = "auto") -> str:
    """Select the best available PyTorch compute device."""

    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _non_overlapping_same_token_mask(tokens: Any, target: int) -> Any:
    """Return boolean mask of left-to-right non-overlapping (target, target) starts on tensor."""

    import torch

    n = int(tokens.numel())
    if n < 2:
        return torch.zeros(0, dtype=torch.bool, device=tokens.device)
    is_t = tokens == target
    # Compute 0-based position inside each contiguous run of `target`
    # A pair starts at index i iff is_t[i] & is_t[i+1] & (run_offset[i] % 2 == 0)
    run_starts = is_t.clone()
    run_starts[1:] = is_t[1:] & (~is_t[:-1])
    idx = torch.arange(n, dtype=torch.int64, device=tokens.device)
    start_idx = torch.where(run_starts, idx, torch.full_like(idx, -1))
    # Propagate last start_idx via cummax (vectorized on CUDA/CPU!)
    last_start = torch.cummax(start_idx, dim=0).values
    offset_in_run = idx - last_start
    return is_t[:-1] & is_t[1:] & ((offset_in_run[:-1] & 1) == 0)


def train_bpe_gpu(
    aicl_corpus: Sequence[str],
    *,
    num_merges: int = 4096,
    merge_base: int = DEFAULT_MERGE_BASE,
    max_token_length: int = DEFAULT_MAX_TOKEN_LENGTH,
    min_frequency: int = DEFAULT_MIN_FREQUENCY,
    alias_trailing_space: bool = False,
    extended_aliases: bool = False,
    trailing_space_code_points: Sequence[int] | None = None,
    learn_every: int = 1,
    skip_degenerate_pairs: bool = False,
    init_merges: Sequence[tuple[int, Any]] | None = None,
    device: str = "auto",
    batch_merges: int = 1,
    on_progress: ProgressCallback | None = None,
) -> TrainedVocab:
    """Vectorized PyTorch GPU/CPU BPE trainer for AICL symbol sequences.

    Packs the corpus into a single contiguous 1D ``torch.int64`` tensor on
    ``device`` (CUDA / MPS / CPU) with ``-1`` sequence separators. Pair
    counting runs via parallel ``torch.unique`` on packed 64-bit pair keys,
    and sequence compaction runs via vectorized masked selection.

    When ``batch_merges == 1``, produces exact frequency-first, lexical-tie
    merges matching ``train_bpe_cpu`` and ``train_fast.py``. Setting
    ``batch_merges > 1`` (e.g., 16-64 on large CUDA corpora) merges multiple
    non-conflicting top pairs per GPU pass for much higher throughput.
    """

    import torch

    if num_merges < 0 or merge_base < 0 or max_token_length < 1 or min_frequency < 1:
        raise ValueError("merge and frequency options must be non-negative, max length positive")
    if learn_every < 1 or batch_merges < 1:
        raise ValueError("learn_every and batch_merges must be at least 1")

    seqs, merges, token_len, alias_count = _prepare_sequences_and_aliases(
        aicl_corpus,
        merge_base=merge_base,
        alias_trailing_space=alias_trailing_space,
        extended_aliases=extended_aliases,
        trailing_space_code_points=trailing_space_code_points,
        init_merges=init_merges,
    )
    learn_seqs = seqs[::learn_every] if learn_every > 1 else seqs
    resume = bool(init_merges)

    target_device = torch.device(resolve_device(device))

    # Pack sequences into a single 1D int64 tensor separated by -1 sentinels
    flat: list[int] = []
    for seq in learn_seqs:
        if seq:
            flat.extend(seq)
            flat.append(-1)
    if not flat:
        return TrainedVocab(
            merges=merges,
            merge_base=merge_base,
            num_merges=len(merges),
            version="1.1",
            max_token_length=max_token_length,
            aliases=alias_count,
        )

    tokens = torch.tensor(flat, dtype=torch.int64, device=target_device)

    # Precompute whitespace ID tensor for optional skip_degenerate_pairs on GPU
    ws_ids_tensor: torch.Tensor | None = None
    if skip_degenerate_pairs:
        ws_list = [
            CP_BASE + 0x20,
            CP_BASE + 0x09,
            CP_BASE + 0x0A,
            CP_BASE + 0x100406,
            CP_BASE + 0x100801,
            *(CP_BASE + cp for cp in range(0x10AE54, 0x10AE59)),
            *(CP_BASE + cp for cp in range(0x10AE72, 0x10AE76)),
        ]
        ws_ids_tensor = torch.tensor(ws_list, dtype=torch.int64, device=target_device)

    # Dense lookup table for merged token lengths (IDs in [merge_base, merge_base + max_total))
    learn_target = max(0, num_merges - len(merges)) if resume else num_merges
    max_total_merges = len(merges) + learn_target + 16
    merged_len_lut = torch.ones(max_total_merges, dtype=torch.int32, device=target_device)
    for tid, length in token_len.items():
        if merge_base <= tid < merge_base + max_total_merges:
            merged_len_lut[tid - merge_base] = length

    def _token_lengths(t: torch.Tensor) -> torch.Tensor:
        is_merged = (t >= merge_base) & (t < merge_base + max_total_merges)
        safe_idx = torch.where(is_merged, t - merge_base, torch.zeros_like(t))
        return torch.where(is_merged, merged_len_lut[safe_idx], torch.ones_like(safe_idx, dtype=torch.int32))

    learned = 0
    while learned < learn_target and tokens.numel() >= 2:
        left = tokens[:-1]
        right = tokens[1:]
        valid = (left >= 0) & (right >= 0)

        if skip_degenerate_pairs:
            valid = valid & (left != right)
            assert ws_ids_tensor is not None
            left_ws = torch.isin(left, ws_ids_tensor)
            right_ws = torch.isin(right, ws_ids_tensor)
            valid = valid & (~(left_ws & right_ws))

        if max_token_length < 1_000_000:
            pair_lens = _token_lengths(left) + _token_lengths(right)
            valid = valid & (pair_lens <= max_token_length)

        v_left = left[valid]
        v_right = right[valid]
        if v_left.numel() == 0:
            break

        packed = (v_left << 32) | (v_right & 0xFFFFFFFF)
        uniq_keys, counts = torch.unique(packed, return_counts=True)

        keep_freq = counts >= min_frequency
        if not bool(keep_freq.any().item()):
            break
        uniq_keys = uniq_keys[keep_freq]
        counts = counts[keep_freq]

        if batch_merges == 1:
            max_cnt = counts.max()
            tie_mask = counts == max_cnt
            cand_keys = uniq_keys[tie_mask].cpu().tolist()
            # Exact lexical tie-breaking matching f"{a}:{b}"
            best_pair = min(
                (_unpack_pair(int(k)) for k in cand_keys),
                key=lambda ab: f"{ab[0]}:{ab[1]}",
            )
            chosen_pairs = [best_pair]
        else:
            k_top = min(batch_merges * 4, int(counts.numel()))
            top_vals, top_idx = torch.topk(counts, k=k_top, largest=True, sorted=True)
            top_keys = uniq_keys[top_idx].cpu().tolist()
            chosen_pairs = []
            used_tokens: set[int] = set()
            for raw_k in top_keys:
                a, b = _unpack_pair(int(raw_k))
                if a in used_tokens or b in used_tokens:
                    continue
                chosen_pairs.append((a, b))
                used_tokens.add(a)
                used_tokens.add(b)
                if len(chosen_pairs) >= min(batch_merges, learn_target - learned):
                    break

        for a, b in chosen_pairs:
            merged_id = merge_base + len(merges)
            merges[merged_id] = {"a": a, "b": b, "rank": len(merges)}
            new_len = token_len.get(a, 1) + token_len.get(b, 1)
            token_len[merged_id] = new_len
            if merged_id - merge_base < max_total_merges:
                merged_len_lut[merged_id - merge_base] = new_len

            if a == b:
                match = _non_overlapping_same_token_mask(tokens, a)
            else:
                match = (tokens[:-1] == a) & (tokens[1:] == b)

            if bool(match.any().item()):
                # Vectorized in-place replace + compaction on GPU/CPU
                tokens = tokens.clone()
                tokens[:-1] = torch.where(match, torch.full_like(tokens[:-1], merged_id), tokens[:-1])
                keep = torch.ones(tokens.numel(), dtype=torch.bool, device=target_device)
                keep[1:] = ~match
                tokens = tokens[keep]

            learned += 1
            if on_progress is not None:
                on_progress(
                    learned,
                    learn_target,
                    TrainedVocab(
                        merges=merges,
                        merge_base=merge_base,
                        num_merges=len(merges),
                        version="1.1",
                        max_token_length=max_token_length,
                        aliases=alias_count,
                    ),
                )
            if learned >= learn_target:
                break

    return TrainedVocab(
        merges=merges,
        merge_base=merge_base,
        num_merges=len(merges),
        version="1.1",
        max_token_length=max_token_length,
        aliases=alias_count,
    )


def train_bpe(
    aicl_corpus: Sequence[str],
    *,
    num_merges: int = 4096,
    merge_base: int = DEFAULT_MERGE_BASE,
    max_token_length: int = DEFAULT_MAX_TOKEN_LENGTH,
    min_frequency: int = DEFAULT_MIN_FREQUENCY,
    alias_trailing_space: bool = False,
    extended_aliases: bool = False,
    trailing_space_code_points: Sequence[int] | None = None,
    learn_every: int = 1,
    skip_degenerate_pairs: bool = False,
    init_merges: Sequence[tuple[int, Any]] | None = None,
    device: str = "auto",
    batch_merges: int = 1,
    checkpoint_path: str | Path | None = None,
    checkpoint_every: int = 0,
    on_progress: ProgressCallback | None = None,
) -> TrainedVocab:
    """Train an AICL Stage-2 BPE vocabulary using GPU (PyTorch) or indexed CPU.

    When ``device="auto"``, selects PyTorch GPU (``cuda`` or ``mps``) when
    available, and uses the fast indexed-CPU trainer on CPU-only machines.
    Pass ``device="cuda"`` / ``"mps"`` / ``"torch-cpu"`` to force PyTorch
    tensor execution, or ``device="cpu"`` to force the indexed-CPU trainer.
    """

    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else None
    effective_init = init_merges
    if ckpt_path is not None and effective_init is None and ckpt_path.exists():
        raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if isinstance(raw.get("merges"), list):
            effective_init = [(int(tid), rule) for tid, rule in raw["merges"]]

    def _wrapped_progress(done: int, total: int, vocab: TrainedVocab) -> None:
        if ckpt_path is not None and checkpoint_every > 0 and (done % checkpoint_every == 0 or done == total):
            vocab.save(ckpt_path)
        if on_progress is not None:
            on_progress(done, total, vocab)

    cb = _wrapped_progress if (on_progress is not None or (ckpt_path is not None and checkpoint_every > 0)) else None

    use_gpu = False
    torch_device = device
    if device == "auto":
        resolved = resolve_device("auto")
        if resolved in ("cuda", "mps"):
            use_gpu = True
            torch_device = resolved
    elif device in ("cuda", "mps") or device.startswith("cuda:"):
        use_gpu = True
    elif device == "torch-cpu":
        use_gpu = True
        torch_device = "cpu"

    if use_gpu:
        return train_bpe_gpu(
            aicl_corpus,
            num_merges=num_merges,
            merge_base=merge_base,
            max_token_length=max_token_length,
            min_frequency=min_frequency,
            alias_trailing_space=alias_trailing_space,
            extended_aliases=extended_aliases,
            trailing_space_code_points=trailing_space_code_points,
            learn_every=learn_every,
            skip_degenerate_pairs=skip_degenerate_pairs,
            init_merges=effective_init,
            device=torch_device,
            batch_merges=batch_merges,
            on_progress=cb,
        )

    return train_bpe_cpu(
        aicl_corpus,
        num_merges=num_merges,
        merge_base=merge_base,
        max_token_length=max_token_length,
        min_frequency=min_frequency,
        alias_trailing_space=alias_trailing_space,
        extended_aliases=extended_aliases,
        trailing_space_code_points=trailing_space_code_points,
        learn_every=learn_every,
        skip_degenerate_pairs=skip_degenerate_pairs,
        init_merges=effective_init,
        on_progress=cb,
    )


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train an AICL Stage-2 BPE vocabulary (GPU or indexed CPU).")
    parser.add_argument("corpus", type=Path, help="Newline-delimited Stage-1 AICL or raw text corpus")
    parser.add_argument("--raw", action="store_true", help="Run Stage-1 encode on input lines before BPE training")
    parser.add_argument("--out", type=Path, default=Path("tokenizer/vocab.json"))
    parser.add_argument("--num-merges", type=int, default=4096)
    parser.add_argument("--merge-base", type=int, default=DEFAULT_MERGE_BASE)
    parser.add_argument("--max-token-length", type=int, default=DEFAULT_MAX_TOKEN_LENGTH)
    parser.add_argument("--min-frequency", type=int, default=DEFAULT_MIN_FREQUENCY)
    parser.add_argument("--alias-trailing-space", action="store_true")
    parser.add_argument("--extended-aliases", action="store_true")
    parser.add_argument("--learn-every", type=int, default=1)
    parser.add_argument("--skip-degenerate-pairs", action="store_true")
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | torch-cpu | cpu")
    parser.add_argument("--batch-merges", type=int, default=1)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=2000)
    args = parser.parse_args(argv)

    text = args.corpus.read_text(encoding="utf-8")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if args.raw:
        from .encoder import encode as stage1_encode
        lines = [stage1_encode(line)["output"] for line in lines]

    started = time.perf_counter()
    vocab = train_bpe(
        lines,
        num_merges=args.num_merges,
        merge_base=args.merge_base,
        max_token_length=args.max_token_length,
        min_frequency=args.min_frequency,
        alias_trailing_space=args.alias_trailing_space,
        extended_aliases=args.extended_aliases,
        learn_every=args.learn_every,
        skip_degenerate_pairs=args.skip_degenerate_pairs,
        device=args.device,
        batch_merges=args.batch_merges,
        checkpoint_path=args.checkpoint,
        checkpoint_every=args.checkpoint_every,
        on_progress=lambda d, t, _v: print(f"learned {d}/{t}", file=sys.stderr)
        if d == t or d % 250 == 0
        else None,
    )
    vocab.save(args.out)
    elapsed = time.perf_counter() - started
    print(
        f"trained {vocab.num_merges} merges ({vocab.aliases} aliases + {vocab.num_merges - vocab.aliases} learned) "
        f"in {elapsed:.2f}s on {args.device}; saved {args.out}"
    )
    return 0


__all__ = [
    "DEFAULT_MAX_TOKEN_LENGTH",
    "DEFAULT_MIN_FREQUENCY",
    "DEFAULT_TRAILING_SPACE_CODEPOINTS",
    "EXTENDED_PUNCT_CODEPOINTS",
    "TrainedVocab",
    "resolve_device",
    "train_bpe",
    "train_bpe_cpu",
    "train_bpe_gpu",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli_main())

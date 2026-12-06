"""Stage 2 rank-aware BPE tokenizer over AICL code-point symbols."""

from __future__ import annotations

import hashlib
import heapq
import json
import marshal
import os
from collections.abc import Mapping
from functools import lru_cache
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .dict import build as _build_dict
from .unicode import code_points, require_text

try:
    from . import _native as _NATIVE  # type: ignore[attr-defined]
except ImportError:
    _NATIVE = None

_REPOSITORY_VOCAB_PATH = Path(__file__).resolve().parents[1] / "tokenizer" / "vocab.json"
_PACKAGE_VOCAB_PATH = Path(__file__).resolve().parent / "data" / "vocab.json"
VOCAB_PATH: Path = _REPOSITORY_VOCAB_PATH if _REPOSITORY_VOCAB_PATH.exists() else _PACKAGE_VOCAB_PATH
CP_BASE: int = 0x1000000
DEFAULT_MERGE_BASE: int = 100000

# Compositional pair-token layer (default encode path).
#
# Recursive pairing: adjacent units are paired arithmetically for
# ``PAIR_LEVELS`` passes, so one token can encode up to ``2**PAIR_LEVELS``
# ordinary BPE/base tokens. A pair token ID encodes its two children by
# mixed-radix arithmetic over cumulative unit-index spaces (``_pair_spaces``):
# singles occupy ``[0, S0)``, level-1 pairs ``[S0, S1)``, and so on, with a
# disjoint ID block per level starting at ``PAIR_BASE``. No pair vocabulary
# is stored: any adjacent pair of pairable units can be represented, so the
# reduction applies to any text (not just memorized phrases) while decoding
# stays exact and deterministic. Deeper-level IDs are arbitrary-precision
# integers (they exceed 64 bits at levels >= 2); decoding requires the same
# vocabulary (for ``num_merges`` / ``mergeBase``). Legacy unpaired IDs
# (``mode="bpe"``) decode unchanged. Reduce ``PAIR_LEVELS`` (e.g. to 1) for
# smaller IDs at the cost of a higher token count.
PAIR_BASE: int = 20_000_000
PAIR_LEVELS: int = 4
_PAIR_CP_RANGE: int = 0x110000

# A vocabulary's merge map is immutable at runtime.  The identity-keyed cache
# retains the map object as well as its id, so Python cannot recycle an id for
# a different mapping while an entry is alive.
_PAIR_INDEX_CACHE: list[tuple[object, dict[tuple[int, int], tuple[int, int, int, int]]]] = []
_EXPAND_CACHE: list[tuple[object, dict[int, str]]] = []
_NATIVE_BPE_CACHE: list[tuple[object, int, int, object]] = []
_NATIVE_OPTIMAL_CACHE: list[tuple[object, object]] = []


def _native_optimal(merges: Mapping[int, Mapping[str, Any]]) -> object:
    """Compile the opt-in shortest-path index from existing merge expansions."""
    if _NATIVE is None or not hasattr(_NATIVE, "build_optimal"):
        raise RuntimeError("optimal encoding requires the native extension")
    for cached_merges, cap in _NATIVE_OPTIMAL_CACHE:
        if cached_merges is merges:
            return cap
    pieces: dict[str, int] = {}
    for token, piece in _expand_table(merges).items():
        if piece:
            pieces[piece] = min(token, pieces.get(piece, token))
    cap = _NATIVE.build_optimal(pieces)
    _NATIVE_OPTIMAL_CACHE.append((merges, cap))
    return cap


def _native_bpe(
    merges: Mapping[int, Mapping[str, Any]],
    merge_base: int = DEFAULT_MERGE_BASE,
    num_merges: int | None = None,
) -> object | None:
    """Compile and cache the native BPE engine once per merges mapping."""

    if _NATIVE is None:
        return None
    nm = len(merges) if num_merges is None else num_merges
    for cached_merges, cached_base, cached_nm, cap in _NATIVE_BPE_CACHE:
        if cached_merges is merges and cached_base == merge_base and cached_nm == nm:
            return cap
    cap = _NATIVE.build_bpe(merges, merge_base, nm)
    _NATIVE_BPE_CACHE.append((merges, merge_base, nm, cap))
    return cap


def _expand_table(merges: Mapping[int, Mapping[str, Any]]) -> dict[int, str]:
    """Build a flat token_id -> expanded AICL string map once per merges object."""

    cached = next((entry for entry in _EXPAND_CACHE if entry[0] is merges), None)
    if cached is not None:
        return cached[1]

    expanded: dict[int, str] = {}

    def resolve(token_id: int) -> str:
        cached_str = expanded.get(token_id)
        if cached_str is not None:
            return cached_str
        rule = merges.get(token_id)
        if rule is not None:
            text = resolve(_rule_value(rule, "a")) + resolve(_rule_value(rule, "b"))
            expanded[token_id] = text
            return text
        if token_id >= CP_BASE:
            return id_to_cp(token_id)
        return ""

    for token_id in merges:
        resolve(token_id)
    _EXPAND_CACHE.append((merges, expanded))
    return expanded


def cp_to_id(ch: str) -> int:
    """Return the base token ID for a character/code point."""

    require_text(ch, "ch")
    if not ch:
        raise ValueError("ch must contain a code point")
    return CP_BASE + ord(ch[0])


def id_to_cp(token_id: int) -> str:
    """Return the character represented by a self-token ID."""

    cp = token_id - CP_BASE
    if cp < 0 or cp > 0x10FFFF:
        raise ValueError(f"invalid code-point token id: {token_id}")
    # chr() preserves lone surrogate code points, as String.fromCodePoint does.
    return chr(cp)


def empty_vocab(merge_base: int = DEFAULT_MERGE_BASE) -> Mapping[str, Any]:
    """Return an untrained vocabulary object."""

    return MappingProxyType({"merges": MappingProxyType({}), "mergeBase": merge_base, "numMerges": 0, "version": "empty"})


def _rule_value(rule: Mapping[str, Any], key: str) -> int:
    value = rule[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"merge rule {key} must be an integer")
    return value


def _pair_index(merges: Mapping[int, Mapping[str, Any]]) -> dict[tuple[int, int], tuple[int, int, int, int]]:
    """Compile a pair lookup once for each runtime vocabulary object."""

    cached = next((entry for entry in _PAIR_INDEX_CACHE if entry[0] is merges), None)
    if cached is not None:
        return cached[1]

    pair_index: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for merged_id, rule in merges.items():
        a = _rule_value(rule, "a")
        b = _rule_value(rule, "b")
        rank = _rule_value(rule, "rank")
        existing = pair_index.get((a, b))
        if existing is None or rank < existing[0]:
            pair_index[(a, b)] = (rank, merged_id, a, b)
    _PAIR_INDEX_CACHE.append((merges, pair_index))
    return pair_index


class _Node:
    __slots__ = ("token", "prev", "next", "version", "pos")

    def __init__(self, token: int, pos: int) -> None:
        self.token = token
        self.prev: _Node | None = None
        self.next: _Node | None = None
        self.version = 0
        self.pos = pos


_Candidate = tuple[int, int, int, _Node, int, _Node, int, tuple[int, int, int, int]]


def _candidate(left: _Node, pair_index: Mapping[tuple[int, int], tuple[int, int, int, int]], serial: int) -> _Candidate | None:
    right = left.next
    if right is None:
        return None
    rule = pair_index.get((left.token, right.token))
    if rule is None:
        return None
    return (rule[0], left.pos, serial, left, left.version, right, right.version, rule)


def _bpe_merge_internal(
    ids: list[int] | tuple[int, ...],
    merges: Mapping[int, Mapping[str, Any]],
    with_map: bool,
) -> list[int] | tuple[list[int], list[int]]:
    sequence = list(ids)
    if not sequence:
        return ([], []) if with_map else []
    pair_index = _pair_index(merges)
    if not pair_index:
        return (sequence, list(range(len(sequence)))) if with_map else sequence

    nodes: list[_Node] = [_Node(token, index) for index, token in enumerate(sequence)]
    spans: list[list[int]] | None = [[index] for index in range(len(sequence))] if with_map else None
    for left, right in zip(nodes, nodes[1:]):
        left.next = right
        right.prev = left
    head = nodes[0]

    heap: list[_Candidate] = []
    serial = 0
    node = head
    while node is not None:
        candidate = _candidate(node, pair_index, serial)
        if candidate is not None:
            heap.append(candidate)
        serial += 1
        node = node.next
    heapq.heapify(heap)
    deferred: list[_Candidate] = []

    while heap:
        candidate = heapq.heappop(heap)
        best_rank, _, _, left, left_version, right, right_version, rule = candidate
        if left.version != left_version or right.version != right_version or left.next is not right:
            continue
        _rank, merged_id, a, b = rule

        # Merge every non-overlapping occurrence of the selected pair in one
        # left-to-right pass by popping all same-rank entries from the min-heap
        # (which are ordered by left.pos). Newly-created pairs wait until the
        # next pass, preserving exact rank/tie behavior in O(N log N).
        repush: list[_Candidate] = []
        batch: list[tuple[_Node, _Node]] = [(left, right)]
        while heap and heap[0][0] == best_rank:
            c2 = heapq.heappop(heap)
            _, _, _, l2, lv2, r2, rv2, rule2 = c2
            if l2.version != lv2 or r2.version != rv2 or l2.next is not r2:
                continue
            if rule2[1] == merged_id and l2.token == a and r2.token == b:
                batch.append((l2, r2))
            else:
                repush.append(c2)

        for l_node, r_node in batch:
            if l_node.next is not r_node or l_node.token != a or r_node.token != b:
                continue
            after = r_node.next
            l_node.next = after
            if after is not None:
                after.prev = l_node
            r_node.next = None
            r_node.version += 1
            if spans is not None:
                spans[l_node.pos].extend(spans[r_node.pos])
            l_node.token = merged_id
            l_node.version += 1

            prev_node = l_node.prev
            if prev_node is not None:
                nc = _candidate(prev_node, pair_index, serial)
                if nc is not None:
                    deferred.append(nc)
                serial += 1
            nc = _candidate(l_node, pair_index, serial)
            if nc is not None:
                deferred.append(nc)
            serial += 1

        for c2 in repush:
            heapq.heappush(heap, c2)
        for new_candidate in deferred:
            heapq.heappush(heap, new_candidate)
        deferred.clear()

    result: list[int] = []
    for node in _iter_nodes(head):
        result.append(node.token)
    if not with_map:
        return result

    assert spans is not None
    token_map = [-1] * len(sequence)
    for token_index, node in enumerate(_iter_nodes(head)):
        for position in spans[node.pos]:
            token_map[position] = token_index
    return result, token_map


def bpe_merge(ids: list[int] | tuple[int, ...], merges: Mapping[int, Mapping[str, Any]]) -> list[int]:
    """Apply the same lowest-rank BPE passes as the JavaScript implementation."""

    cap = _native_bpe(merges)
    if cap is not None:
        return _NATIVE.bpe_merge_ids(cap, ids, False)
    result = _bpe_merge_internal(ids, merges, False)
    assert isinstance(result, list)
    return result


def bpe_merge_with_map(
    ids: list[int] | tuple[int, ...],
    merges: Mapping[int, Mapping[str, Any]],
) -> tuple[list[int], list[int]]:
    """Return BPE IDs plus the original-position to final-token map."""

    cap = _native_bpe(merges)
    if cap is not None:
        return _NATIVE.bpe_merge_ids(cap, ids, True)
    result = _bpe_merge_internal(ids, merges, True)
    assert isinstance(result, tuple)
    return result


def _iter_nodes(head: _Node):
    node: _Node | None = head
    while node is not None:
        yield node
        node = node.next


def tokenize(aicl_text: str, vocab: Mapping[str, Any] | None = None) -> list[int]:
    """Tokenize AICL text into integer IDs."""

    require_text(aicl_text, "aiclText")
    active_vocab = load_tokenizer() if vocab is None else vocab
    merges = active_vocab["merges"]
    if not isinstance(merges, Mapping):
        raise TypeError("vocab.merges must be a mapping")
    merge_base = active_vocab.get("mergeBase", DEFAULT_MERGE_BASE)
    num_merges = active_vocab.get("numMerges", len(merges))
    cap = _native_bpe(merges, merge_base, num_merges)
    if cap is not None:
        return _NATIVE.tokenize_str(cap, aicl_text, False)
    return bpe_merge([cp_to_id(ch) for ch in code_points(aicl_text)], merges)


def tokenize_with_map(
    aicl_text: str,
    vocab: Mapping[str, Any] | None = None,
) -> tuple[list[int], list[int]]:
    """Tokenize once and return ``(ids, original_symbol_to_token)``."""

    require_text(aicl_text, "aiclText")
    active_vocab = load_tokenizer() if vocab is None else vocab
    merges = active_vocab["merges"]
    if not isinstance(merges, Mapping):
        raise TypeError("vocab.merges must be a mapping")
    merge_base = active_vocab.get("mergeBase", DEFAULT_MERGE_BASE)
    num_merges = active_vocab.get("numMerges", len(merges))
    cap = _native_bpe(merges, merge_base, num_merges)
    if cap is not None:
        return _NATIVE.tokenize_str(cap, aicl_text, True)
    ids = [cp_to_id(ch) for ch in code_points(aicl_text)]
    return bpe_merge_with_map(ids, merges)


tokenizeWithMap = tokenize_with_map


def _pair_stride(num_merges: int) -> int:
    return int(num_merges) + _PAIR_CP_RANGE


def _pair_base(merge_base: int, num_merges: int) -> int:
    """First pair-token ID for a vocabulary.

    Must clear every ordinary token ID (merge range and all base code
    points) so pair IDs can never collide with plain BPE/base IDs, even for
    vocabularies with an unusually large merge range.
    """

    return max(PAIR_BASE, int(merge_base) + int(num_merges), CP_BASE + _PAIR_CP_RANGE)


def _pair_spaces(num_merges: int, merge_base: int = DEFAULT_MERGE_BASE) -> tuple[list[int], list[int]]:
    """Return ``(spaces, block_bases)`` for the recursive pair layer.

    ``spaces[k]`` is the cumulative unit-index space size for units of pair
    depth ``<= k`` (``spaces[0]`` = singles). ``block_bases[k]`` is the first
    token ID of the level-``k`` pair block (index 0 unused); the final entry
    is a sentinel one past the last level-``PAIR_LEVELS`` ID.
    """

    spaces = [_pair_stride(num_merges)]
    for _ in range(PAIR_LEVELS):
        prev = spaces[-1]
        spaces.append(prev + prev * prev)
    bases = [0] * (PAIR_LEVELS + 2)
    bases[1] = _pair_base(merge_base, num_merges)
    for level in range(1, PAIR_LEVELS + 1):
        bases[level + 1] = bases[level] + spaces[level - 1] * spaces[level - 1]
    return spaces, bases


def _expand_pair_cumidx(idx: int, level: int, spaces: list[int], merge_base: int, num_merges: int) -> list[int]:
    if level == 0:
        return [_pair_idx_to_token(idx, merge_base, num_merges)]
    child_space = spaces[level - 1]
    if idx < child_space:
        return _expand_pair_cumidx(idx, level - 1, spaces, merge_base, num_merges)
    a_idx, b_idx = divmod(idx - child_space, child_space)
    return _expand_pair_cumidx(a_idx, level - 1, spaces, merge_base, num_merges) + _expand_pair_cumidx(b_idx, level - 1, spaces, merge_base, num_merges)


def _token_to_pair_idx(token_id: int, merge_base: int, num_merges: int) -> int:
    if merge_base <= token_id < merge_base + num_merges:
        return token_id - merge_base
    if token_id >= CP_BASE:
        return num_merges + (token_id - CP_BASE)
    return -1


def _pair_idx_to_token(idx: int, merge_base: int, num_merges: int) -> int:
    if idx < num_merges:
        return merge_base + idx
    return CP_BASE + (idx - num_merges)


def _pair_encode_ids(ids: list[int], merge_base: int, num_merges: int) -> list[int]:
    """Recursively pair adjacent units for ``PAIR_LEVELS`` passes.

    Each pass greedily pairs adjacent units whose cumulative index is known
    (unpairable singles pass through). Units carry ``(cumidx, token_id)``;
    a pair created at level ``L`` gets cumulative index
    ``S[L-1] + a*S[L-1] + b`` and token ID ``block[L] + a*S[L-1] + b`` over
    the child cumulative indices ``a``/``b`` (exact inverse below).
    """

    spaces, bases = _pair_spaces(num_merges, merge_base)
    units: list[tuple[int, int]] = [(_token_to_pair_idx(token_id, merge_base, num_merges), token_id) for token_id in ids]
    for level in range(1, PAIR_LEVELS + 1):
        if len(units) <= 1:
            break
        child_space = spaces[level - 1]
        block = bases[level]
        out: list[tuple[int, int]] = []
        append = out.append
        i = 0
        n = len(units)
        while i < n:
            if i + 1 < n and units[i][0] >= 0 and units[i + 1][0] >= 0:
                a_idx, b_idx = units[i][0], units[i + 1][0]
                append((child_space + a_idx * child_space + b_idx, block + a_idx * child_space + b_idx))
                i += 2
            else:
                append(units[i])
                i += 1
        units = out
    return [token_id for _, token_id in units]


def _pair_expand_ids(ids: list[int] | tuple[int, ...], merge_base: int, num_merges: int) -> list[int]:
    """Expand pair-token IDs (any level) back to ordinary BPE/base IDs."""

    spaces, bases = _pair_spaces(num_merges, merge_base)
    pair_base = bases[1]
    if not any(token_id >= pair_base for token_id in ids):
        return list(ids)
    out: list[int] = []
    extend = out.extend
    for token_id in ids:
        if token_id < pair_base:
            out.append(token_id)
            continue
        level = PAIR_LEVELS
        for candidate in range(1, PAIR_LEVELS + 1):
            if token_id < bases[candidate + 1]:
                level = candidate
                break
        child_space = spaces[level - 1]
        a_idx, b_idx = divmod(token_id - bases[level], child_space)
        extend(_expand_pair_cumidx(a_idx, level - 1, spaces, merge_base, num_merges))
        extend(_expand_pair_cumidx(b_idx, level - 1, spaces, merge_base, num_merges))
    return out


def detokenize(ids: list[int] | tuple[int, ...], vocab: Mapping[str, Any] | None = None) -> str:
    """Expand token IDs back into exact AICL text."""

    active_vocab = load_tokenizer() if vocab is None else vocab
    merges = active_vocab["merges"]
    merge_base = active_vocab.get("mergeBase", DEFAULT_MERGE_BASE)
    num_merges = active_vocab.get("numMerges", len(merges))
    ids = _pair_expand_ids(ids, int(merge_base), int(num_merges))
    cap = _native_bpe(merges, merge_base, num_merges)
    if cap is not None:
        return _NATIVE.detokenize_ids(cap, ids)
    merge_end = merge_base + num_merges
    expanded = _expand_table(merges)
    output: list[str] = []
    append = output.append
    for token_id in ids:
        if merge_base <= token_id < merge_end:
            piece = expanded.get(token_id)
            if piece is not None:
                append(piece)
                continue
        if token_id >= CP_BASE:
            append(id_to_cp(token_id))
    return "".join(output)


def _encode_ids_bpe(text: str, vocab: Mapping[str, Any] | None = None) -> list[int]:
    """Fused Stage 1 + Stage 2 pipeline: raw text -> plain BPE token IDs (legacy)."""

    require_text(text, "text")
    active_vocab = load_tokenizer() if vocab is None else vocab
    merges = active_vocab["merges"]
    merge_base = active_vocab.get("mergeBase", DEFAULT_MERGE_BASE)
    num_merges = active_vocab.get("numMerges", len(merges))
    if _NATIVE is not None:
        s1_cap = _build_dict().get("_native")
        bpe_cap = _native_bpe(merges, merge_base, num_merges)
        if s1_cap is not None and bpe_cap is not None:
            return _NATIVE.encode_ids(s1_cap, bpe_cap, text)
    from .encoder import encode as _stage1_encode
    return tokenize(_stage1_encode(text)["output"], active_vocab)


def encode_ids(text: str, vocab: Mapping[str, Any] | None = None) -> list[int]:
    """Fused Stage 1 + Stage 2 pipeline: raw text -> pair-composed token IDs.

    Plain BPE IDs are paired compositionally (see ``PAIR_BASE``) over
    ``PAIR_LEVELS`` recursive passes. Use ``AICLTokenizer(mode="bpe")`` for
    legacy IDs.
    """

    require_text(text, "text")
    active_vocab = load_tokenizer() if vocab is None else vocab
    ids = _encode_ids_bpe(text, active_vocab)
    return _pair_encode_ids(ids, int(active_vocab.get("mergeBase", DEFAULT_MERGE_BASE)), int(active_vocab.get("numMerges", len(active_vocab["merges"]))))


def _decode_ids_bpe(ids: list[int] | tuple[int, ...], vocab: Mapping[str, Any] | None = None) -> str:
    """Fused Stage 2 + Stage 1 pipeline: plain BPE token IDs -> raw text."""

    active_vocab = load_tokenizer() if vocab is None else vocab
    merges = active_vocab["merges"]
    merge_base = active_vocab.get("mergeBase", DEFAULT_MERGE_BASE)
    num_merges = active_vocab.get("numMerges", len(merges))
    if _NATIVE is not None:
        s1_cap = _build_dict().get("_native")
        bpe_cap = _native_bpe(merges, merge_base, num_merges)
        if s1_cap is not None and bpe_cap is not None:
            return _NATIVE.decode_ids(s1_cap, bpe_cap, ids)
    from .decoder import decode as _stage1_decode
    return _stage1_decode(detokenize(ids, active_vocab))["output"]


def decode_ids(ids: list[int] | tuple[int, ...], vocab: Mapping[str, Any] | None = None) -> str:
    """Fused Stage 2 + Stage 1 pipeline: pair-composed token IDs -> raw text.

    Legacy unpaired BPE IDs are also accepted unchanged.
    """

    active_vocab = load_tokenizer() if vocab is None else vocab
    expanded = _pair_expand_ids(ids, int(active_vocab.get("mergeBase", DEFAULT_MERGE_BASE)), int(active_vocab.get("numMerges", len(active_vocab["merges"]))))
    return _decode_ids_bpe(expanded, active_vocab)


def encode_batch(texts: list[str] | tuple[str, ...], vocab: Mapping[str, Any] | None = None) -> list[list[int]]:
    """Fused batch raw text -> BPE token IDs."""

    for text in texts:
        require_text(text, "text")
    active_vocab = load_tokenizer() if vocab is None else vocab
    merges = active_vocab["merges"]
    merge_base = active_vocab.get("mergeBase", DEFAULT_MERGE_BASE)
    num_merges = active_vocab.get("numMerges", len(merges))
    if _NATIVE is not None:
        s1_cap = _build_dict().get("_native")
        bpe_cap = _native_bpe(merges, merge_base, num_merges)
        if s1_cap is not None and bpe_cap is not None:
            paired = _NATIVE.encode_batch(s1_cap, bpe_cap, texts)
            return [_pair_encode_ids(ids, int(merge_base), int(num_merges)) for ids in paired]
    return [encode_ids(t, active_vocab) for t in texts]


def decode_batch(
    batch: list[list[int]] | tuple[list[int], ...],
    vocab: Mapping[str, Any] | None = None,
) -> list[str]:
    """Fused batch BPE token IDs -> raw text."""

    active_vocab = load_tokenizer() if vocab is None else vocab
    merges = active_vocab["merges"]
    merge_base = active_vocab.get("mergeBase", DEFAULT_MERGE_BASE)
    num_merges = active_vocab.get("numMerges", len(merges))
    if _NATIVE is not None:
        s1_cap = _build_dict().get("_native")
        bpe_cap = _native_bpe(merges, merge_base, num_merges)
        if s1_cap is not None and bpe_cap is not None:
            expanded = [_pair_expand_ids(ids, int(merge_base), int(num_merges)) for ids in batch]
            return _NATIVE.decode_batch(s1_cap, bpe_cap, expanded)
    return [decode_ids(ids, active_vocab) for ids in batch]


def _option(options: Mapping[str, Any], camel: str, snake: str, default: Any) -> Any:
    value = options.get(camel)
    if value is None:
        value = options.get(snake)
    return default if value is None else value


def train_tokenizer(
    aicl_corpus: list[str] | tuple[str, ...],
    opts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train deterministic BPE merges over already-encoded AICL strings."""

    options = opts or {}
    num_merges = int(_option(options, "numMerges", "num_merges", 4096))
    merge_base = int(_option(options, "mergeBase", "merge_base", DEFAULT_MERGE_BASE))
    max_token_length = int(_option(options, "maxTokenLength", "max_token_length", 5))
    min_frequency = int(_option(options, "minFrequency", "min_frequency", 2))

    sequences = [[cp_to_id(ch) for ch in code_points(text)] for text in aicl_corpus]
    merges: dict[int, dict[str, int]] = {}
    token_lengths: dict[int, int] = {}
    rank = 0

    for _ in range(num_merges):
        pair_counts: dict[str, int] = {}
        for sequence in sequences:
            for index in range(len(sequence) - 1):
                left = sequence[index]
                right = sequence[index + 1]
                if token_lengths.get(left, 1) + token_lengths.get(right, 1) > max_token_length:
                    continue
                key = f"{left}:{right}"
                pair_counts[key] = pair_counts.get(key, 0) + 1

        best_key: str | None = None
        best_count = 0
        for key, count in pair_counts.items():
            if count < min_frequency:
                continue
            if count > best_count or (count == best_count and (best_key is None or key < best_key)):
                best_key = key
                best_count = count
        if best_key is None or best_count < min_frequency:
            break

        separator = best_key.index(":")
        left = int(best_key[:separator])
        right = int(best_key[separator + 1 :])
        merged_id = merge_base + rank
        merges[merged_id] = {"a": left, "b": right, "rank": rank}
        token_lengths[merged_id] = token_lengths.get(left, 1) + token_lengths.get(right, 1)
        rank += 1

        for sequence_index, sequence in enumerate(sequences):
            next_sequence: list[int] = []
            index = 0
            while index < len(sequence):
                if index < len(sequence) - 1 and sequence[index] == left and sequence[index + 1] == right:
                    next_sequence.append(merged_id)
                    index += 2
                else:
                    next_sequence.append(sequence[index])
                    index += 1
            sequences[sequence_index] = next_sequence

    return {
        "merges": merges,
        "mergeBase": merge_base,
        "numMerges": len(merges),
        "version": "1.0",
        "maxTokenLength": max_token_length,
    }


@lru_cache(maxsize=1)
def _default_vocab_json() -> dict[str, Any]:
    if VOCAB_PATH == _REPOSITORY_VOCAB_PATH:
        return json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    resource = resources.files("aicl.data").joinpath("vocab.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def _vocab_from_json(raw: Mapping[str, Any]) -> dict[str, Any]:
    raw_merges = raw.get("merges", [])
    # Merge rules are immutable runtime data: wrap the mapping itself, but keep
    # each rule a plain dict. Wrapping all 187k rules individually costs ~850 ms
    # on every cold start and buys nothing (no caller mutates rules).
    merges: dict[int, Mapping[str, Any]] = {}
    if isinstance(raw_merges, list):
        for merged_id, rule in raw_merges:
            merges[int(merged_id)] = rule
    elif isinstance(raw_merges, Mapping):
        for merged_id, rule in raw_merges.items():
            merges[int(merged_id)] = dict(rule)
    else:
        raise TypeError("vocab merges must be a list or mapping")
    return {
        "merges": MappingProxyType(merges),
        "mergeBase": raw.get("mergeBase", DEFAULT_MERGE_BASE),
        "numMerges": raw.get("numMerges", len(merges)),
        "version": raw.get("version", "1.0"),
        "maxTokenLength": raw.get("maxTokenLength", 5),
    }


# Parsing the 11 MB vocabulary JSON costs ~1.3 s per process. Cache the parsed
# form keyed by the source file's identity so repeat cold starts skip the JSON
# parse. The cache is disposable: a miss or any corruption falls back to JSON.
_VOCAB_CACHE_VERSION = 1


def _cache_dir() -> Path | None:
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"
    try:
        directory = root / "aicl"
        directory.mkdir(parents=True, exist_ok=True)
        return directory
    except OSError:
        return None


def _vocab_cache_key(source: Path) -> str | None:
    try:
        stat = source.stat()
    except OSError:
        return None
    py = f"{os.sys.version_info.major}.{os.sys.version_info.minor}"
    return hashlib.sha1(f"{py}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:16]


def _load_cached_vocab(source: Path) -> dict[str, Any] | None:
    key = _vocab_cache_key(source)
    if key is None:
        return None
    cache = _cache_dir()
    if cache is None:
        return None
    path = cache / f"vocab-{key}.marshal"
    try:
        version, data = marshal.loads(path.read_bytes())
    except (OSError, ValueError, EOFError, TypeError):
        return None
    if version != _VOCAB_CACHE_VERSION or not isinstance(data, dict):
        return None
    return data


def _store_cached_vocab(source: Path, data: dict[str, Any]) -> None:
    key = _vocab_cache_key(source)
    if key is None:
        return
    cache = _cache_dir()
    if cache is None:
        return
    try:
        (cache / f"vocab-{key}.marshal").write_bytes(
            marshal.dumps((_VOCAB_CACHE_VERSION, data))
        )
    except OSError:
        pass


@lru_cache(maxsize=1)
def _default_vocab() -> Mapping[str, Any]:
    """Return one immutable runtime vocabulary for the packaged data."""

    if VOCAB_PATH == _REPOSITORY_VOCAB_PATH:
        cached = _load_cached_vocab(VOCAB_PATH)
        if cached is not None:
            cached["merges"] = MappingProxyType(cached["merges"])
            return MappingProxyType(cached)
        vocab = _vocab_from_json(_default_vocab_json())
        _store_cached_vocab(VOCAB_PATH, {**vocab, "merges": dict(vocab["merges"])})
        return MappingProxyType(vocab)
    return MappingProxyType(_vocab_from_json(_default_vocab_json()))


def load_tokenizer(path: str | Path | None = None) -> Mapping[str, Any]:
    """Load the packaged trained vocabulary, or an explicit JSON file."""

    if path is None:
        if not VOCAB_PATH.exists():
            return empty_vocab()
        return _default_vocab()
    selected = Path(path)
    if not selected.exists():
        return empty_vocab()
    raw = json.loads(selected.read_text(encoding="utf-8"))
    return MappingProxyType(_vocab_from_json(raw))


def save_tokenizer(
    vocab: Mapping[str, Any],
    path: str | Path | None = None,
) -> None:
    """Serialize a vocabulary in the legacy JSON schema."""

    if path is None and VOCAB_PATH == _PACKAGE_VOCAB_PATH:
        raise ValueError("an explicit vocabulary path is required outside a source checkout")
    destination = VOCAB_PATH if path is None else Path(path)
    merges = vocab["merges"]
    data = {
        "merges": [[int(merged_id), dict(rule)] for merged_id, rule in merges.items()],
        "mergeBase": vocab.get("mergeBase", DEFAULT_MERGE_BASE),
        "version": vocab.get("version", "1.0"),
        "numMerges": vocab.get("numMerges", len(merges)),
        "maxTokenLength": vocab.get("maxTokenLength", 5),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    if path is None:
        _default_vocab_json.cache_clear()
        _default_vocab.cache_clear()


def save_trained(
    corpus: list[str] | tuple[str, ...],
    opts: Mapping[str, Any] | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Train and save a vocabulary in one call."""

    vocab = train_tokenizer(corpus, opts)
    save_tokenizer(vocab, path)
    return vocab


class AICLTokenizer:
    """High-level Python tokenizer module wrapping AICL Stage 1 + Stage 2.

    Mirrors modern tokenizer ergonomics (``encode``, ``decode``, ``encode_batch``,
    ``decode_batch``, ``train``, ``save``) while using the native C++17 engine
    when compiled and falling back transparently to pure Python.

    ``mode="pair"`` (default) applies the compositional pair-token layer on
    top of plain BPE (``PAIR_LEVELS`` recursive pairing passes); pair IDs are
    arithmetic and need the same vocabulary to decode. ``mode="bpe"`` is the
    legacy plain-BPE encoding, unchanged. ``mode="optimal"`` requires the
    native extension and minimizes token count using existing vocabulary IDs;
    its token sequences can differ and need not be compatible with models
    trained on the default encoder. All modes decode legacy unpaired IDs.
    """

    def __init__(self, vocab: Mapping[str, Any] | str | Path | None = None, *, mode: str = "pair") -> None:
        if mode not in {"bpe", "optimal", "pair"}:
            raise ValueError("mode must be 'bpe', 'optimal' or 'pair'")
        self._mode = mode
        if vocab is None:
            self.vocab: Mapping[str, Any] = load_tokenizer()
        elif isinstance(vocab, (str, Path)):
            self.vocab = load_tokenizer(vocab)
        else:
            self.vocab = vocab
        self._merges = self.vocab["merges"]
        self._merge_base = int(self.vocab.get("mergeBase", DEFAULT_MERGE_BASE))
        self._num_merges = int(self.vocab.get("numMerges", len(self._merges)))
        self._optimal_cap = _native_optimal(self._merges) if mode == "optimal" else None
        self._s1_cap = _build_dict().get("_native") if _NATIVE is not None else None
        self._bpe_cap = (
            _native_bpe(self._merges, self._merge_base, self._num_merges)
            if _NATIVE is not None
            else None
        )

    @property
    def vocab_size(self) -> int:
        return self._num_merges

    @property
    def uses_native(self) -> bool:
        return self._s1_cap is not None and self._bpe_cap is not None

    def encode(self, text: str) -> list[int]:
        """Encode raw text directly to Stage-2 BPE token IDs."""

        require_text(text, "text")
        if self._optimal_cap is not None:
            if self._s1_cap is None:
                raise RuntimeError("optimal encoding requires the native Stage 1 engine")
            return _NATIVE.encode_optimal(self._s1_cap, self._optimal_cap, text)
        if self._s1_cap is not None and self._bpe_cap is not None:
            ids = _NATIVE.encode_ids(self._s1_cap, self._bpe_cap, text)
        else:
            ids = _encode_ids_bpe(text, self.vocab)
        if self._mode == "pair":
            return _pair_encode_ids(ids, self._merge_base, self._num_merges)
        return ids

    def decode(self, ids: list[int] | tuple[int, ...]) -> str:
        """Decode Stage-2 token IDs directly back to exact raw text."""

        expanded = _pair_expand_ids(ids, self._merge_base, self._num_merges)
        if self._s1_cap is not None and self._bpe_cap is not None:
            return _NATIVE.decode_ids(self._s1_cap, self._bpe_cap, expanded)
        return _decode_ids_bpe(expanded, self.vocab)

    def encode_batch(self, texts: list[str] | tuple[str, ...]) -> list[list[int]]:
        """Encode a batch of raw strings to Stage-2 BPE token ID lists."""

        for text in texts:
            require_text(text, "text")
        if self._optimal_cap is not None:
            return [self.encode(text) for text in texts]
        if self._s1_cap is not None and self._bpe_cap is not None:
            ids_batch = _NATIVE.encode_batch(self._s1_cap, self._bpe_cap, texts)
        else:
            ids_batch = [_encode_ids_bpe(t, self.vocab) for t in texts]
        if self._mode == "pair":
            return [_pair_encode_ids(ids, self._merge_base, self._num_merges) for ids in ids_batch]
        return ids_batch

    def decode_batch(self, batch: list[list[int]] | tuple[list[int], ...]) -> list[str]:
        """Decode a batch of token ID lists back to exact raw strings."""

        expanded = [_pair_expand_ids(ids, self._merge_base, self._num_merges) for ids in batch]
        if self._s1_cap is not None and self._bpe_cap is not None:
            return _NATIVE.decode_batch(self._s1_cap, self._bpe_cap, expanded)
        return [_decode_ids_bpe(ids, self.vocab) for ids in expanded]

    def save(self, path: str | Path) -> None:
        save_tokenizer(self.vocab, path)

    @classmethod
    def train(
        cls,
        texts: list[str] | tuple[str, ...],
        *,
        is_aicl: bool = False,
        num_merges: int = 4096,
        max_token_length: int = 14,
        min_frequency: int = 2,
        alias_trailing_space: bool = True,
        extended_aliases: bool = False,
        skip_degenerate_pairs: bool = True,
        device: str = "auto",
        batch_merges: int = 1,
        checkpoint_path: str | Path | None = None,
        checkpoint_every: int = 0,
    ) -> "AICLTokenizer":
        """Train a new AICLTokenizer from raw or Stage-1 encoded strings."""

        from .encoder import encode as _stage1_encode
        from .trainer import train_bpe

        aicl_corpus = list(texts) if is_aicl else [_stage1_encode(t)["output"] for t in texts]
        vocab = train_bpe(
            aicl_corpus,
            num_merges=num_merges,
            max_token_length=max_token_length,
            min_frequency=min_frequency,
            alias_trailing_space=alias_trailing_space,
            extended_aliases=extended_aliases,
            skip_degenerate_pairs=skip_degenerate_pairs,
            device=device,
            batch_merges=batch_merges,
            checkpoint_path=checkpoint_path,
            checkpoint_every=checkpoint_every,
        )
        return cls(vocab)


# JavaScript-shaped aliases and public constants.
cpToId = cp_to_id
idToCp = id_to_cp
emptyVocab = empty_vocab
bpeMerge = bpe_merge
bpeMergeWithMap = bpe_merge_with_map
loadTokenizer = load_tokenizer
saveTokenizer = save_tokenizer
saveTrained = save_trained
trainTokenizer = train_tokenizer

__all__ = [
    "AICLTokenizer",
    "CP_BASE",
    "DEFAULT_MERGE_BASE",
    "VOCAB_PATH",
    "bpeMerge",
    "bpe_merge",
    "bpeMergeWithMap",
    "bpe_merge_with_map",
    "cpToId",
    "cp_to_id",
    "decode_batch",
    "decode_ids",
    "detokenize",
    "emptyVocab",
    "empty_vocab",
    "encode_batch",
    "encode_ids",
    "idToCp",
    "id_to_cp",
    "loadTokenizer",
    "load_tokenizer",
    "saveTokenizer",
    "saveTrained",
    "save_trained",
    "save_tokenizer",
    "tokenize",
    "tokenizeWithMap",
    "tokenize_with_map",
    "trainTokenizer",
    "train_tokenizer",
]

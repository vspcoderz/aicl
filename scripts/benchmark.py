#!/usr/bin/env python3
"""Benchmark AICL Stage-2 token counts and render the two legacy SVG charts.

GPT/LLaMA counts are optional because the JavaScript implementation obtained
them from third-party packages.  This Python port remains stdlib-only; pass
``--baselines`` with the same per-test counts when those comparison charts are
needed.  AICL counts, warm-up independent, and the chart generation work with
no third-party package installed.
"""

from __future__ import annotations

import argparse
import html
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from .eval_vocab import _load_vocab, _result_output, _tokenizer_api, vocab_summary  # noqa: E402
    from .heldout_probes import BENCH  # noqa: E402
except ImportError:
    from eval_vocab import _load_vocab, _result_output, _tokenizer_api, vocab_summary  # noqa: E402
    from heldout_probes import BENCH  # noqa: E402


def load_baselines(path: Path | None) -> dict[str, dict[str, int]]:
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "rows" in raw:
        raw = raw["rows"]
    if isinstance(raw, list):
        raw = {str(item["name"]): item for item in raw}
    if not isinstance(raw, dict):
        raise ValueError("baseline file must be an object keyed by test name")
    result: dict[str, dict[str, int]] = {}
    for name, values in raw.items():
        if not isinstance(values, Mapping):
            continue
        result[str(name)] = {
            key: int(value)
            for key, value in values.items()
            if key in {"gpt3", "gpt4", "gpt4o", "gpt5", "llama"}
        }
    return result


# Tokenizer names tiktoken can reproduce locally, keyed by the row label the
# charts use.  Anything tiktoken cannot produce (LLaMA) still comes from the
# checked-in baselines file, which is now only a fallback.
LIVE_BASELINE_ENCODINGS = {
    "gpt3": "p50k_base",
    "gpt4": "cl100k_base",
    "gpt4o": "o200k_base",
}


def live_baselines() -> dict[str, dict[str, int]] | None:
    """Measure GPT baseline token counts here and now, if tiktoken is present."""

    try:
        import tiktoken
    except ImportError:
        return None
    encodings = {}
    try:
        for label, encoding_name in LIVE_BASELINE_ENCODINGS.items():
            encodings[label] = tiktoken.get_encoding(encoding_name)
    except Exception:
        return None
    measured: dict[str, dict[str, int]] = {}
    for name, text in BENCH:
        row: dict[str, int] = {}
        for label, encoding in encodings.items():
            tokens = encoding.encode(text, disallowed_special=())
            row[label] = len(tokens)
        measured[str(name)] = row
    return measured


def measure(
    vocab: Any,
    tokenize: Any,
    baselines: Mapping[str, Mapping[str, int]],
    mode: str = "bpe",
) -> list[dict[str, Any]]:
    from aicl import encode

    optimal = None
    if mode in ("optimal", "pair"):
        from aicl import AICLTokenizer

        optimal = AICLTokenizer(vocab, mode=mode)
    rows: list[dict[str, Any]] = []
    for name, text in BENCH:
        started = time.perf_counter()
        if optimal is not None:
            ids = optimal.encode(text)
        else:
            encoded = encode(text)
            aicl = _result_output(encoded)
            ids = tokenize(aicl, vocab)
        elapsed_ms = (time.perf_counter() - started) * 1000
        row: dict[str, Any] = {
            "name": name,
            "raw": len(text),
            "aicl": len(ids),
            "ms": elapsed_ms,
            "gpt3": None,
            "gpt4": None,
            "gpt4o": None,
            "gpt5": None,
            "llama": None,
        }
        for key in ("gpt3", "gpt4", "gpt4o", "gpt5", "llama"):
            if key in baselines.get(name, {}):
                row[key] = baselines[name][key]
        if row["gpt4o"] is not None:
            row["win"] = round(row["gpt4o"] / row["aicl"], 2) if row["aicl"] else 0.0
        else:
            row["win"] = None
        rows.append(row)
    return rows


def hotpath_summary() -> dict[str, float]:
    """Measure cold startup plus warmed 10k encode/tokenize medians."""

    from aicl import encode, load_tokenizer, tokenize

    text = ("the quick brown fox jumps over the lazy dog " * 250)[:10_000]
    started = time.perf_counter()
    encoded = encode(text)["output"]
    cold_encode_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    vocab = load_tokenizer()
    tokenize(encoded, vocab)
    cold_tokenize_ms = (time.perf_counter() - started) * 1000

    encode_times: list[float] = []
    tokenize_times: list[float] = []
    for _ in range(5):
        started = time.perf_counter()
        encoded = encode(text)["output"]
        encode_times.append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        tokenize(encoded, vocab)
        tokenize_times.append((time.perf_counter() - started) * 1000)
    return {
        "cold_encode_ms": cold_encode_ms,
        "cold_tokenize_ms": cold_tokenize_ms,
        "encode_median_ms": statistics.median(encode_times),
        "tokenize_median_ms": statistics.median(tokenize_times),
    }


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _bar_chart(
    rows: Sequence[Mapping[str, Any]],
    *,
    title: str,
    subtitle: str,
    all_tokenizers: bool,
) -> str:
    """Render token counts as rounded-square bars on full-height tracks.

    Theme: deep-slate panel, violet-to-teal gradient for AICL, muted slate
    scale for GPT/LLaMA baselines, value labels above bars, dashed grid.
    The single-tokenizer chart shows GPT-4o alongside AICL when baseline
    counts are present; the all-tokenizers chart shows every key present.
    """

    width = 960
    height = 650 if all_tokenizers else 570
    top = 132
    bottom = height - 108
    chart_height = bottom - top
    plot_x0 = 64
    plot_x1 = 928
    ordered_keys = ["gpt3", "gpt4", "gpt4o", "gpt5", "llama", "aicl"]
    labels_by_key = {
        "gpt3": "GPT-3",
        "gpt4": "GPT-4 (cl100k)",
        "gpt4o": "GPT-4o (o200k)",
        "gpt5": "GPT-5",
        "llama": "LLaMA 2",
        "aicl": "AICL pair",
    }
    present = [key for key in ordered_keys if any(row.get(key) is not None for row in rows)]
    if not present:
        present = ["aicl"]
    if not all_tokenizers:
        keys = [key for key in ("gpt4o", "aicl") if key in present] or ["aicl"]
    else:
        keys = present
    values = [
        int(value)
        for row in rows
        for key in keys
        for value in [row.get(key)]
        if value is not None
    ]
    max_tokens = max([*values, 90])
    scale = chart_height / (max_tokens * 1.12)
    palette = {
        "gpt3": "#8a8f9e",
        "gpt4": "#6d7280",
        "gpt4o": "#4b505e",
        "gpt5": "#333845",
        "llama": "#a5acbc",
        "aicl": "url(#aiclGrad)",
    }
    group_width = (plot_x1 - plot_x0) / max(1, len(rows))
    if len(keys) == 1:
        bar_width = 54.0
    elif len(keys) == 2:
        bar_width = 40.0
    else:
        bar_width = max(12.0, min(24.0, (group_width * 0.8) / len(keys)))
    bar_gap = 5.0
    cluster_width = len(keys) * bar_width + (len(keys) - 1) * bar_gap
    label_all_bars = bar_width >= 24

    groups: list[str] = []
    for index, row in enumerate(rows):
        center_x = plot_x0 + group_width * (index + 0.5)
        start_x = center_x - cluster_width / 2
        bars: list[str] = []
        for key_index, key in enumerate(keys):
            value = row.get(key)
            if value is None:
                continue
            bx = start_x + key_index * (bar_width + bar_gap)
            # Full-height rounded track behind every bar.
            bars.append(
                f'<rect x="{bx:.1f}" y="{top}" width="{bar_width:.1f}" height="{chart_height}" '
                f'rx="{bar_width / 2:.1f}" fill="#141922" stroke="#1f2735" stroke-width="1"/>'
            )
            bar_height = max(12, round(int(value) * scale)) if int(value) > 0 else 0
            if bar_height:
                y = bottom - bar_height
                bars.append(
                    f'<rect x="{bx:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height}" '
                    f'rx="{min(bar_width / 2, 12):.1f}" fill="{palette[key]}"/>'
                )
                if label_all_bars or key == "aicl":
                    cls = "va" if key == "aicl" else "v"
                    bars.append(
                        f'<text x="{bx + bar_width / 2:.1f}" y="{y - 8:.1f}" text-anchor="middle" class="{cls}">{_escape(int(value))}</text>'
                    )
        label = "Common" if row["name"] == "Common English" else "API" if row["name"] == "API" else row["name"]
        label_lines = ["Common", "English"] if row["name"] == "Common English" else ["API", "response"] if row["name"] == "API" else [label]
        labels = "".join(
            f'<text x="{center_x:.1f}" y="{bottom + 22 + line_index * 14}" '
            f'text-anchor="middle" class="n">{_escape(value)}</text>'
            for line_index, value in enumerate(label_lines)
        )
        groups.append(f"<g>{''.join(bars)}{labels}</g>")

    grids: list[str] = []
    ticks: list[str] = []
    for fraction in (0, 0.25, 0.5, 0.75, 1.0):
        y = round(bottom - max_tokens * fraction * scale)
        dashed = ' stroke-dasharray="3 5"' if fraction not in (0, 1.0) else ""
        grids.append(f'<line x1="{plot_x0}" y1="{y}" x2="{plot_x1}" y2="{y}"{dashed}/>')
        ticks.append(f'<text x="{plot_x0 - 10}" y="{y + 4}" text-anchor="end" class="a">{round(max_tokens * fraction)}</text>')

    legend_parts: list[str] = []
    legend_x = 32
    for key in keys:
        label = labels_by_key[key]
        legend_parts.append(
            f'<rect x="{legend_x}" y="70" width="13" height="13" rx="6.5" fill="{palette[key]}"/>'
            f'<text x="{legend_x + 19}" y="80" class="s">{_escape(label)}</text>'
        )
        legend_x += 19 + len(label) * 7.2 + 18
    legend = "".join(legend_parts)

    subtitle = subtitle.replace("131/131 pass", "lossless checked")
    return f'''<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{_escape(title)}">
<defs><linearGradient id="aiclGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#a78bfa"/><stop offset="1" stop-color="#2dd4bf"/></linearGradient></defs>
<style>.t{{font:800 20px 'Stack Sans Notch','Inter',system-ui,sans-serif;fill:#f2f4f9;letter-spacing:-0.4px}}.s{{font:500 12px 'Stack Sans Notch','Inter',system-ui,sans-serif;fill:#8b93a7}}.n{{font:600 11.5px 'Stack Sans Notch','Inter',system-ui,sans-serif;fill:#d7dce6}}.a{{font:400 10px 'Stack Sans Notch','Inter',system-ui,sans-serif;fill:#5d6579}}.v{{font:600 11px 'Stack Sans Notch','Inter',system-ui,sans-serif;fill:#9aa3b5}}.va{{font:800 12.5px 'Stack Sans Notch','Inter',system-ui,sans-serif;fill:#ede9fe}}</style>
<rect width="{width}" height="{height}" rx="20" fill="#0b0e14" stroke="#232936" stroke-width="1.5"/>
<text x="32" y="38" class="t">{_escape(title)}</text>
<text x="32" y="59" class="s">{_escape(subtitle)}</text>
<g>{legend}</g>
<g stroke="#1c2230" stroke-width="1">{''.join(grids)}</g>{''.join(ticks)}
<line x1="{plot_x0}" y1="{bottom}" x2="{plot_x1}" y2="{bottom}" stroke="#2e3648" stroke-width="1.5" stroke-linecap="round"/>
{''.join(groups)}
<text x="32" y="{height - 36}" class="s">Lower is better · rounded bars on tracks · value labels on top</text>
<text x="{width - 32}" y="{height - 36}" text-anchor="end" class="a">AICL benchmark · {len(rows)} tests · stdlib Python</text>
</svg>'''
def self_check() -> None:
    rows = [{"name": "x", "aicl": 2, "gpt3": None, "gpt4": None, "gpt4o": None, "gpt5": None, "llama": None}]
    assert "<svg" in _bar_chart(rows, title="x", subtitle="x", all_tokenizers=False)
    assert "AICL" in _bar_chart(rows, title="x", subtitle="x", all_tokenizers=True)
    print("benchmark self-check: chart generation ok")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", type=Path, default=ROOT / "tokenizer" / "vocab.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "assets")
    parser.add_argument("--baselines", type=Path, help="optional JSON with per-test GPT/LLaMA counts")
    parser.add_argument("--no-live-baselines", action="store_true", help="do not measure GPT counts with tiktoken")
    parser.add_argument("--mode", choices=("bpe", "optimal", "pair"), default="bpe")
    parser.add_argument("--no-svg", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        self_check()
        return 0
    hotpath = None
    if args.vocab.resolve() == (ROOT / "tokenizer" / "vocab.json").resolve():
        hotpath = hotpath_summary()
        print(
            "hotpath 10k: "
            f"cold encode={hotpath['cold_encode_ms']:.1f}ms, "
            f"cold tokenize={hotpath['cold_tokenize_ms']:.1f}ms, "
            f"warm median encode={hotpath['encode_median_ms']:.1f}ms, "
            f"warm median tokenize={hotpath['tokenize_median_ms']:.1f}ms"
        )
    _load, tokenize, _detokenize = _tokenizer_api()
    vocab = _load_vocab(args.vocab)
    baselines = load_baselines(args.baselines)
    provenance = "baselines file"
    if not args.no_live_baselines:
        live = live_baselines()
        if live is not None:
            baselines = {**baselines, **live}
            provenance = "tiktoken (measured now)"
        else:
            provenance = "baselines file (tiktoken unavailable)"
    elif baselines:
        provenance = "baselines file"
    rows = measure(vocab, tokenize, baselines, args.mode)
    merge_count, max_length, _version = vocab_summary(vocab)
    for row in rows:
        baseline = ", ".join(f"{key}={row[key]}" for key in ("gpt3", "gpt4", "gpt4o", "gpt5", "llama") if row[key] is not None)
        print(
            f"{row['name']:<16} raw={row['raw']:>3} AICL={row['aicl']:>3}"
            + (f" {baseline}" if baseline else " external-baselines=not-configured")
            + (f" win={row['win']}x" if row["win"] is not None else "")
        )
    print(f"vocab {merge_count} merges maxLen={max_length}; mode={args.mode}; total AICL={sum(row['aicl'] for row in rows)}")
    print(f"baselines: {provenance}")
    if not args.no_svg:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        subtitle = f"{merge_count} merges · max {max_length} PUA/token · 8 tests · {args.mode} · {provenance}"
        (args.out_dir / "benchmark.svg").write_text(
            _bar_chart(rows, title="AICL vs GPT-4o — tokens (lower is better)", subtitle=subtitle, all_tokenizers=False),
            encoding="utf-8",
        )
        (args.out_dir / "benchmark-all.svg").write_text(
            _bar_chart(rows, title="AICL vs All Tokenizers — 8 tests", subtitle=subtitle, all_tokenizers=True),
            encoding="utf-8",
        )
        print(f"wrote {args.out_dir / 'benchmark.svg'}")
        print(f"wrote {args.out_dir / 'benchmark-all.svg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Large, categorised benchmark: AICL (pair/BPE) vs GPT tokenizers.

Harvests real-world text from the local machine — SKILL.md files, agent and
system prompts, books, Python stdlib source, system documentation, and
randomly sampled TypeScript, Rust, Java, and Markdown files — packs it into
fixed-size chunks, then tokenizes every chunk with GPT-4o (o200k_base), GPT
cl100k_base, AICL pair mode (default) and legacy AICL BPE. Categories are
disjoint: files are assigned to exactly one category, and the ``random``
category is sampled without replacement from the other pools. Sampling is
seeded and deterministic given the same local files.

Install the optional ``tiktoken`` package to run this benchmark::

    .venv/bin/python scripts/benchmark_large.py --out scripts/large_benchmark_results.json
    .venv/bin/python scripts/benchmark_large.py --categories typescript,rust,java,markdown
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import sysconfig
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HOME = Path.home()
ALL_CATEGORIES = (
    "skills",
    "prompts",
    "books",
    "code",
    "docs",
    "typescript",
    "rust",
    "java",
    "markdown",
    "random",
)


def safe_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Pack lines (hard-splitting overlong lines) into <= max_chars chunks."""

    chunks: list[str] = []
    current = ""
    for line in text.splitlines():
        while len(line) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:max_chars])
            line = line[max_chars:]
        if current and len(current) + len(line) + 1 > max_chars:
            chunks.append(current)
            current = line
        elif current:
            current += "\n" + line
        else:
            current = line
    if current:
        chunks.append(current)
    return [chunk for chunk in chunks if chunk]


def chunks_from_files(files: Sequence[Path], max_chars: int) -> list[str]:
    chunks: list[str] = []
    for path in files:
        chunks.extend(chunk_text(read_text(path), max_chars))
    return chunks


def chunks_from_random_files(
    files: Sequence[Path],
    max_chars: int,
    rng: random.Random,
    pool_target: int,
    per_file_cap: int = 20_000,
) -> list[str]:
    """Shuffle files (seeded), then read until the chunk pool reaches target."""

    ordered = list(files)
    rng.shuffle(ordered)
    chunks: list[str] = []
    for path in ordered:
        if len(chunks) >= pool_target:
            break
        chunks.extend(chunk_text(read_text(path)[:per_file_cap], max_chars))
    return chunks


def sample(chunks: list[str], cap: int, rng: random.Random) -> list[str]:
    if len(chunks) <= cap:
        return list(chunks)
    picked = sorted(rng.sample(range(len(chunks)), cap))
    return [chunks[i] for i in picked]


def select_categories(
    pools: dict[str, list[str]],
    cap: int,
    rng: random.Random,
    include_random: bool,
) -> dict[str, list[str]]:
    """Sample each pool disjointly; ``random`` chunks are removed from pools."""

    excluded: dict[str, set[int]] = {name: set() for name in pools}
    random_texts: list[str] = []
    if include_random:
        refs = [(name, i) for name, chunks in pools.items() for i in range(len(chunks))]
        count = min(cap, len(refs))
        chosen = sorted(rng.sample(range(len(refs)), count)) if count else []
        for pos in chosen:
            name, idx = refs[pos]
            excluded[name].add(idx)
            random_texts.append(pools[name][idx])
    categories: dict[str, list[str]] = {}
    for name, chunks in pools.items():
        available = [chunk for i, chunk in enumerate(chunks) if i not in excluded[name]]
        categories[name] = sample(available, cap, rng)
    if include_random:
        categories["random"] = random_texts
    return categories


def walk_files(
    roots: Sequence[Path],
    suffixes: tuple[str, ...],
    prune_names: set[str],
    max_files: int = 8000,
    max_dirs: int = 30_000,
) -> list[Path]:
    """Collect matching files with bounded traversal (roots can be huge trees)."""

    files: list[Path] = []
    dirs_seen = 0
    for root in roots:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirs_seen += 1
            if dirs_seen > max_dirs or len(files) >= max_files:
                return files
            dirnames[:] = sorted(d for d in dirnames if d not in prune_names)
            for filename in sorted(filenames):
                if filename.endswith(suffixes):
                    files.append(Path(dirpath) / filename)
                    if len(files) >= max_files:
                        return files
    return files


def skill_files() -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for root in (HOME / ".claude/skills", HOME / ".config/opencode/skills", HOME / ".agents/skills"):
        if root.is_dir():
            for path in sorted(root.rglob("SKILL.md")):
                if "node_modules" not in path.parts and path not in seen:
                    seen.add(path)
                    files.append(path)
    return files


def prompt_files() -> list[Path]:
    files: list[Path] = []
    explicit = [
        HOME / ".claude/CLAUDE.md",
        HOME / ".claude/LIFEOS/LIFEOS_SYSTEM_PROMPT.md",
    ]
    files.extend(p for p in explicit if p.is_file())
    agents = HOME / ".config/opencode/agents"
    if agents.is_dir():
        files.extend(sorted(p for p in agents.rglob("*.md") if "node_modules" not in p.parts))
    files.extend(sorted(ROOT.glob("*.md")))
    research = ROOT / "research"
    if research.is_dir():
        files.extend(sorted(research.rglob("*.md")))
    return files


def typescript_files() -> list[Path]:
    prune = {".git", ".venv", "target", "dist", "build", ".next", ".turbo", ".cache", "coverage", "vendor", "__pycache__"}
    return walk_files(
        [HOME / ".config/opencode/node_modules", HOME / "Projects"],
        (".ts", ".tsx"),
        prune,
    )


def rust_files() -> list[Path]:
    roots = [
        HOME / ".cargo/registry/src",
        HOME / ".cargo/git/checkouts",
        *sorted(HOME.glob(".rustup/toolchains/*/lib/rustlib/src")),
    ]
    return walk_files(roots, (".rs",), {".git", "target", ".cargo"})


def java_files() -> list[Path]:
    prune = {".git", ".venv", "node_modules", "target", "build", ".gradle", "dist", ".idea", "out", "bin", "obj", ".cache", "vendor", "__pycache__"}
    return walk_files([HOME / "Projects"], (".java",), prune)


def java_zip_chunks(max_chars: int, rng: random.Random, pool_target: int) -> list[str]:
    """Chunk .java entries from any JDK src.zip found under /usr/lib/jvm."""

    chunks: list[str] = []
    zips: list[Path] = []
    for pattern in ("*/lib/src.zip", "*/*/lib/src.zip", "*/*/*/lib/src.zip"):
        zips.extend(sorted(Path("/usr/lib/jvm").glob(pattern)))
    for zip_path in zips:
        try:
            archive = zipfile.ZipFile(zip_path)
        except (OSError, zipfile.BadZipFile):
            continue
        entries = [name for name in archive.namelist() if name.endswith(".java")]
        rng.shuffle(entries)
        for entry in entries:
            if len(chunks) >= pool_target:
                break
            try:
                text = archive.read(entry).decode("utf-8", errors="replace")
            except (OSError, RuntimeError):
                continue
            chunks.extend(chunk_text(text[:20_000], max_chars))
    return chunks


def markdown_files() -> list[Path]:
    prune = {
        ".git",
        ".venv",
        "node_modules",
        "target",
        "dist",
        "build",
        "__pycache__",
        "cache",
        "Cache",
        "projects",
        "file-history",
        "paste-cache",
        "shell-snapshots",
    }
    # Top-level ~/.claude/*.md plus the LIFEOS documentation tree; skills and
    # prompt files under it are de-duplicated against earlier categories.
    top_level = sorted(HOME.glob(".claude/*.md")) if (HOME / ".claude").is_dir() else []
    files = walk_files(
        [HOME / "Projects", HOME / ".config/opencode/agents", HOME / ".claude/LIFEOS"],
        (".md",),
        prune,
    )
    return top_level + files


def book_chunks(path: Path, max_chars: int) -> list[str]:
    if not path.is_file():
        return []
    return chunk_text(read_text(path), max_chars)


def code_files() -> list[Path]:
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    return [p for p in sorted(stdlib.rglob("*.py")) if safe_size(p) > 1000]


def doc_files() -> list[Path]:
    base = Path("/usr/share/doc")
    if not base.is_dir():
        return []
    files = [
        p
        for p in sorted(base.rglob("*"))
        if p.is_file()
        and safe_size(p) < 200_000
        and (p.suffix in {".txt", ".md"} or p.name.startswith("README"))
    ]
    return files


def measure(
    texts: Sequence[str],
    pair_tok: Any,
    bpe_tok: Any | None,
    gpt_encodings: dict[str, Any],
) -> dict[str, Any]:
    counts: dict[str, int] = {name: 0 for name in gpt_encodings}
    counts["aicl_pair"] = 0
    if bpe_tok is not None:
        counts["aicl_bpe"] = 0
    failures = 0
    for text in texts:
        pair_ids = pair_tok.encode(text)
        counts["aicl_pair"] += len(pair_ids)
        failures += int(pair_tok.decode(pair_ids) != text)
        if bpe_tok is not None:
            counts["aicl_bpe"] += len(bpe_tok.encode(text))
        for name, encoding in gpt_encodings.items():
            counts[name] += len(encoding.encode_ordinary(text))
    raw = sum(len(text) for text in texts)
    result: dict[str, Any] = {"examples": len(texts), "raw_chars": raw, "tokens": counts, "roundtrip_failures": failures}
    if counts["aicl_pair"]:
        result["raw_per_aicl_pair_token"] = raw / counts["aicl_pair"]
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-per-category", type=int, default=400)
    parser.add_argument("--chunk-chars", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--books", type=Path, default=HOME / "aicl-big/books_eng.txt")
    parser.add_argument("--categories", help="comma-separated subset of: " + ",".join(ALL_CATEGORIES))
    parser.add_argument("--include-bpe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out", type=Path, help="also write full results JSON to this path")
    args = parser.parse_args(argv)

    wanted: set[str] | None = None
    if args.categories:
        wanted = {name.strip() for name in args.categories.split(",") if name.strip()}
        unknown = wanted - set(ALL_CATEGORIES)
        if unknown:
            parser.error(f"unknown categories: {sorted(unknown)} (valid: {', '.join(ALL_CATEGORIES)})")

    import tiktoken

    from aicl.tokenizer import AICLTokenizer

    rng = random.Random(args.seed)
    cap = args.max_per_category
    pool_target = max(cap * 6, 2000)

    # File assignment priority: a path feeds exactly one category.
    file_builders: dict[str, Any] = {
        "skills": skill_files,
        "prompts": prompt_files,
        "typescript": typescript_files,
        "rust": rust_files,
        "java": java_files,
        "markdown": markdown_files,
        "code": code_files,
        "docs": doc_files,
    }
    claimed: set[Path] = set()
    assigned: dict[str, list[Path]] = {}
    for name, builder in file_builders.items():
        if wanted is not None and name not in wanted:
            continue
        keep: list[Path] = []
        for path in builder():
            try:
                key = path.resolve()
            except OSError:
                key = path
            if key not in claimed:
                claimed.add(key)
                keep.append(path)
        assigned[name] = keep

    pools: dict[str, list[str]] = {}
    display_order = ("skills", "prompts", "books", "code", "docs", "typescript", "rust", "java", "markdown")
    for name in display_order:
        if wanted is not None and name not in wanted:
            continue
        if name == "books":
            pools[name] = book_chunks(args.books, args.chunk_chars)
        elif name in ("typescript", "rust", "java", "markdown"):
            pools[name] = chunks_from_random_files(assigned.get(name, []), args.chunk_chars, rng, pool_target)
            if name == "java":
                pools[name] = pools[name] + java_zip_chunks(args.chunk_chars, rng, pool_target)
        else:
            pools[name] = chunks_from_files(assigned.get(name, []), args.chunk_chars)

    include_random = wanted is None or "random" in wanted
    categories = select_categories(pools, cap, rng, include_random)

    pair_tok = AICLTokenizer(mode="pair")
    bpe_tok = AICLTokenizer(mode="bpe") if args.include_bpe else None
    gpt_encodings = {
        "gpt_o200k": tiktoken.get_encoding("o200k_base"),
        "gpt_cl100k": tiktoken.get_encoding("cl100k_base"),
    }

    results: dict[str, Any] = {}
    totals: dict[str, Any] = {"examples": 0, "raw_chars": 0, "tokens": {}, "roundtrip_failures": 0}
    for name, texts in categories.items():
        if not texts:
            print(f"{name}: (no source text found, skipped)")
            continue
        measured = measure(texts, pair_tok, bpe_tok, gpt_encodings)
        results[name] = measured
        totals["examples"] += measured["examples"]
        totals["raw_chars"] += measured["raw_chars"]
        totals["roundtrip_failures"] += measured["roundtrip_failures"]
        for key, value in measured["tokens"].items():
            totals["tokens"][key] = totals["tokens"].get(key, 0) + value
    if totals["tokens"].get("aicl_pair"):
        totals["raw_per_aicl_pair_token"] = totals["raw_chars"] / totals["tokens"]["aicl_pair"]
    results["TOTAL"] = totals

    header = ("category", "examples", "raw", "gpt_o200k", "gpt_cl100k", "aicl_pair", "aicl_bpe", "raw/tok_pair", "gpt/pair", "fewer_vs_gpt", "fail")
    print(" | ".join(header))
    for name, measured in results.items():
        tokens = measured["tokens"]
        pair_count = tokens.get("aicl_pair", 0)
        gpt_count = tokens.get("gpt_o200k", 0)
        ratio = gpt_count / pair_count if pair_count else 0.0
        fewer = 100.0 * (1 - pair_count / gpt_count) if gpt_count else 0.0
        raw_per = measured["raw_chars"] / pair_count if pair_count else 0.0
        print(
            f"{name} | {measured['examples']} | {measured['raw_chars']} | {gpt_count} | "
            f"{tokens.get('gpt_cl100k', 0)} | {pair_count} | {tokens.get('aicl_bpe', '-')} | "
            f"{raw_per:.2f} | {ratio:.2f}x | {fewer:.1f}% | {measured['roundtrip_failures']}"
        )

    if args.out:
        payload = {
            "seed": args.seed,
            "chunk_chars": args.chunk_chars,
            "max_per_category": cap,
            "categories": results,
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    return int(totals["roundtrip_failures"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())

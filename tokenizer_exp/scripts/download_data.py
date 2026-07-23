#!/usr/bin/env python3
from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Dict

from common import DATA_ROOT, write_json


warnings.filterwarnings("ignore", message="resource_tracker: There appear to be .*")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download tokenizer experiment corpora.")
    parser.add_argument("--output-dir", default=str(DATA_ROOT / "raw"))
    parser.add_argument("--dataset", default="wikimedia/wikipedia")
    parser.add_argument("--zh-config", default="20231101.zh")
    parser.add_argument("--en-config", default="20231101.en")
    parser.add_argument("--split", default="train")
    parser.add_argument("--chars-per-lang", type=int, default=60_000_000)
    parser.add_argument("--min-line-chars", type=int, default=80)
    parser.add_argument("--cache-dir", default=str(DATA_ROOT / "hf_cache"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def clean_text(value: object) -> str:
    return " ".join(str(value or "").split())


def download_wikipedia_language(
    *,
    dataset_name: str,
    config_name: str,
    split: str,
    output_path: Path,
    chars_target: int,
    min_line_chars: int,
    cache_dir: str | None,
    force: bool,
) -> Dict[str, object]:
    if output_path.exists() and not force:
        lines = output_path.read_text(encoding="utf-8").splitlines()
        char_count = sum(len(line.strip()) for line in lines)
        return {
            "path": str(output_path),
            "config": config_name,
            "line_count": len(lines),
            "char_count": char_count,
            "skipped_existing": True,
        }

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Failed to import datasets. The package may be installed, but one of its "
            f"runtime imports is broken: {exc!r}\n"
            "Run this inside tokenizer_exp to inspect the real environment error:\n"
            "python3 - <<'PY'\n"
            "from datasets import load_dataset\n"
            "print('datasets import ok')\n"
            "PY\n"
            "If datasets is actually missing, install inside tokenizer_exp with: "
            "python3 -m pip install -r requirements.txt"
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    line_count = 0
    char_count = 0

    stream = load_dataset(
        dataset_name,
        config_name,
        split=split,
        streaming=True,
        cache_dir=cache_dir,
    )
    with tmp_path.open("w", encoding="utf-8") as handle:
        for row in stream:
            text = clean_text(row.get("text"))
            if len(text) < min_line_chars:
                continue
            handle.write(text + "\n")
            line_count += 1
            char_count += len(text)
            if char_count >= chars_target:
                break

    if char_count < chars_target:
        tmp_path.unlink(missing_ok=True)
        raise SystemExit(
            f"Not enough text from {dataset_name}/{config_name}: "
            f"requested {chars_target} chars, got {char_count}."
        )

    tmp_path.replace(output_path)
    return {
        "path": str(output_path),
        "config": config_name,
        "line_count": line_count,
        "char_count": char_count,
        "skipped_existing": False,
    }


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    zh_path = output_dir / "wikipedia_zh.txt"
    en_path = output_dir / "wikipedia_en.txt"
    manifest = {
        "dataset": args.dataset,
        "split": args.split,
        "chars_per_lang": args.chars_per_lang,
        "min_line_chars": args.min_line_chars,
        "zh": download_wikipedia_language(
            dataset_name=args.dataset,
            config_name=args.zh_config,
            split=args.split,
            output_path=zh_path,
            chars_target=args.chars_per_lang,
            min_line_chars=args.min_line_chars,
            cache_dir=args.cache_dir,
            force=args.force,
        ),
        "en": download_wikipedia_language(
            dataset_name=args.dataset,
            config_name=args.en_config,
            split=args.split,
            output_path=en_path,
            chars_target=args.chars_per_lang,
            min_line_chars=args.min_line_chars,
            cache_dir=args.cache_dir,
            force=args.force,
        ),
    }
    write_json(output_dir / "manifest.json", manifest)
    print(f"wrote {zh_path}")
    print(f"wrote {en_path}")
    print(f"wrote {output_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    import os
    import sys

    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)

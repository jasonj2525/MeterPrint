#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path

from common import DEFAULT_CONFIG, EXPERIMENT_ROOT, load_text_lines, read_json, sample_lines_by_chars, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare controlled zh/en tokenizer training corpora.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--zh-source", required=True, help="Chinese corpus .txt/.jsonl file or directory.")
    parser.add_argument("--en-source", required=True, help="English corpus .txt/.jsonl file or directory.")
    parser.add_argument("--output-dir", default=str(EXPERIMENT_ROOT / "corpus"))
    parser.add_argument("--jsonl-field", default="text")
    parser.add_argument("--min-line-chars", type=int, default=20)
    parser.add_argument("--total-chars", type=int, help="Override config total_chars for smoke tests.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = read_json(Path(args.config).resolve())
    total_chars = int(args.total_chars or config["total_chars"])
    seed = int(config.get("seed") or 0)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    zh_lines = load_text_lines(Path(args.zh_source).resolve(), jsonl_field=args.jsonl_field, min_chars=args.min_line_chars)
    en_lines = load_text_lines(Path(args.en_source).resolve(), jsonl_field=args.jsonl_field, min_chars=args.min_line_chars)

    manifest = {
        "total_chars": total_chars,
        "seed": seed,
        "zh_source": str(Path(args.zh_source).resolve()),
        "en_source": str(Path(args.en_source).resolve()),
        "groups": [],
    }
    for index, ratio in enumerate(config["ratios"]):
        name = str(ratio["name"])
        zh_weight = int(ratio["zh_weight"])
        en_weight = int(ratio["en_weight"])
        denom = zh_weight + en_weight
        if denom <= 0:
            raise SystemExit(f"Invalid ratio weights for {name}")
        zh_target = round(total_chars * zh_weight / denom)
        en_target = total_chars - zh_target
        zh_sample = sample_lines_by_chars(zh_lines, zh_target, seed=seed + index * 1009 + 1)
        en_sample = sample_lines_by_chars(en_lines, en_target, seed=seed + index * 1009 + 2)
        mixed = [{"lang": "zh", "text": line} for line in zh_sample] + [{"lang": "en", "text": line} for line in en_sample]
        random.Random(seed + index * 1009 + 3).shuffle(mixed)

        output_path = output_dir / f"{name}.txt"
        with output_path.open("w", encoding="utf-8") as handle:
            for item in mixed:
                handle.write(str(item["text"]).replace("\n", " ").strip() + "\n")

        zh_actual = sum(len(line) for line in zh_sample)
        en_actual = sum(len(line) for line in en_sample)
        manifest["groups"].append(
            {
                "name": name,
                "label": ratio.get("label"),
                "path": str(output_path),
                "zh_chars": zh_actual,
                "en_chars": en_actual,
                "total_chars": zh_actual + en_actual,
                "line_count": len(mixed),
            }
        )
        print(f"wrote {output_path} zh_chars={zh_actual} en_chars={en_actual}")

    write_json(output_dir / "manifest.json", manifest)
    print(f"wrote {output_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

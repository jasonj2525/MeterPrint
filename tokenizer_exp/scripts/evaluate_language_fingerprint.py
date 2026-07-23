#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Dict, List

from common import (
    DEFAULT_CONFIG,
    EXPERIMENT_ROOT,
    mean,
    median,
    read_json,
    read_jsonl,
    stdev,
    write_json,
    write_jsonl,
)


def _load_sentencepiece():
    try:
        import sentencepiece as spm  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "sentencepiece is not installed. Install with: python3 -m pip install -r requirements.txt"
        ) from exc
    return spm


def _load_bytelevel_bpe():
    try:
        from tokenizers.implementations import ByteLevelBPETokenizer  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "tokenizers is not installed. Install with: python3 -m pip install -r requirements.txt"
        ) from exc
    return ByteLevelBPETokenizer


def _tokenizer_records(tokenizer_dir: Path) -> List[Dict[str, Any]]:
    manifest_path = tokenizer_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        records = []
        for item in manifest.get("tokenizers", []):
            tokenizer_type = str(item.get("tokenizer_type") or "")
            if tokenizer_type == "sentencepiece_bpe" and Path(str(item.get("model_path"))).is_file():
                records.append(item)
            elif tokenizer_type == "bytelevel_bpe" and Path(str(item.get("vocab_path"))).is_file() and Path(str(item.get("merges_path"))).is_file():
                records.append(item)
        return records

    records: List[Dict[str, Any]] = []
    for model_path in sorted(tokenizer_dir.glob("sentencepiece_bpe_32k/*/tokenizer.model")):
        group = model_path.parent.name
        records.append(
            {
                "group": group,
                "tokenizer_spec": "sentencepiece_bpe_32k",
                "tokenizer_type": "sentencepiece_bpe",
                "model_path": str(model_path),
            }
        )
    for vocab_path in sorted(tokenizer_dir.glob("bytelevel_bpe_32k/*/vocab.json")):
        group = vocab_path.parent.name
        records.append(
            {
                "group": group,
                "tokenizer_spec": "bytelevel_bpe_32k",
                "tokenizer_type": "bytelevel_bpe",
                "model_path": str(vocab_path.parent),
                "vocab_path": str(vocab_path),
                "merges_path": str(vocab_path.parent / "merges.txt"),
            }
        )
    return records


def _load_token_counter(item: Dict[str, Any]):
    tokenizer_type = str(item.get("tokenizer_type") or "")
    if tokenizer_type == "sentencepiece_bpe":
        spm = _load_sentencepiece()
        processor = spm.SentencePieceProcessor()
        processor.Load(str(Path(str(item["model_path"])).resolve()))
        return (
            lambda text: len(processor.EncodeAsIds(text)),
            lambda: processor.GetPieceSize(),
        )
    if tokenizer_type == "bytelevel_bpe":
        ByteLevelBPETokenizer = _load_bytelevel_bpe()
        tokenizer = ByteLevelBPETokenizer(
            str(Path(str(item["vocab_path"])).resolve()),
            str(Path(str(item["merges_path"])).resolve()),
        )
        return (
            lambda text: len(tokenizer.encode(text).ids),
            lambda: tokenizer.get_vocab_size(),
        )
    raise SystemExit(f"Unsupported tokenizer type: {tokenizer_type}")


def _write_summary_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "tokenizer",
        "tokenizer_spec",
        "tokenizer_type",
        "group",
        "vocab_size",
        "ratio_label",
        "zh_weight",
        "en_weight",
        "zh_share",
        "zh_en_train_ratio",
        "log10_zh_en_train_ratio",
        "prompt_count",
        "mean_ratio",
        "median_ratio",
        "std_ratio",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _ratio_lookup(config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    for item in config.get("ratios", []):
        zh_weight = float(item["zh_weight"])
        en_weight = float(item["en_weight"])
        if zh_weight <= 0 or en_weight <= 0:
            continue
        train_ratio = zh_weight / en_weight
        lookup[str(item["name"])] = {
            "ratio_label": str(item.get("label") or item["name"]),
            "zh_weight": int(item["zh_weight"]),
            "en_weight": int(item["en_weight"]),
            "zh_share": zh_weight / (zh_weight + en_weight),
            "zh_en_train_ratio": train_ratio,
            "log10_zh_en_train_ratio": math.log10(train_ratio),
        }
    return lookup


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate zh/en language fingerprint ratios for trained tokenizers.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--tokenizer-dir", default=str(EXPERIMENT_ROOT / "tokenizers"))
    parser.add_argument("--prompts", default=str(EXPERIMENT_ROOT / "validation" / "prompts.jsonl"))
    parser.add_argument("--output-dir", default=str(EXPERIMENT_ROOT / "validation"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = read_json(Path(args.config).resolve())
    ratio_lookup = _ratio_lookup(config)
    prompts = read_jsonl(Path(args.prompts).resolve())
    if not prompts:
        raise SystemExit(f"No validation prompts found: {args.prompts}")

    output_dir = Path(args.output_dir).resolve()
    records: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for item in _tokenizer_records(Path(args.tokenizer_dir).resolve()):
        group = str(item["group"])
        tokenizer_spec = str(item["tokenizer_spec"])
        tokenizer_type = str(item["tokenizer_type"])
        tokenizer_name = f"{tokenizer_spec}_{group}"
        ratio_info = ratio_lookup.get(group, {})
        count_tokens, vocab_size = _load_token_counter(item)
        ratios: List[float] = []

        for prompt in prompts:
            en = str(prompt["en"])
            zh = str(prompt["zh"])
            en_tokens = count_tokens(en)
            zh_tokens = count_tokens(zh)
            ratio = zh_tokens / en_tokens if en_tokens else 0.0
            ratios.append(ratio)
            records.append(
                {
                    "tokenizer": tokenizer_name,
                    "tokenizer_spec": tokenizer_spec,
                    "tokenizer_type": tokenizer_type,
                    "group": group,
                    "model_path": str(item.get("model_path") or ""),
                    "prompt_id": prompt.get("id"),
                    "prompt_source": prompt.get("source"),
                    "en_tokens": en_tokens,
                    "zh_tokens": zh_tokens,
                    "ratio": ratio,
                }
            )

        summary_rows.append(
            {
                "tokenizer": tokenizer_name,
                "tokenizer_spec": tokenizer_spec,
                "tokenizer_type": tokenizer_type,
                "group": group,
                "vocab_size": vocab_size(),
                "ratio_label": ratio_info.get("ratio_label"),
                "zh_weight": ratio_info.get("zh_weight"),
                "en_weight": ratio_info.get("en_weight"),
                "zh_share": ratio_info.get("zh_share"),
                "zh_en_train_ratio": ratio_info.get("zh_en_train_ratio"),
                "log10_zh_en_train_ratio": ratio_info.get("log10_zh_en_train_ratio"),
                "prompt_count": len(prompts),
                "mean_ratio": mean(ratios),
                "median_ratio": median(ratios),
                "std_ratio": stdev(ratios),
            }
        )

    curve_32k = sorted(
        [
            row
            for row in summary_rows
            if row.get("tokenizer_spec") == "sentencepiece_bpe_32k" and row.get("zh_en_train_ratio") is not None
        ],
        key=lambda item: float(item["zh_en_train_ratio"]),
    )
    monotonic_32k_decreasing = all(
        float(curve_32k[index]["mean_ratio"]) >= float(curve_32k[index + 1]["mean_ratio"])
        for index in range(len(curve_32k) - 1)
    )

    write_jsonl(output_dir / "prompt_token_counts.jsonl", records)
    _write_summary_csv(output_dir / "summary_table.csv", summary_rows)
    write_json(
        output_dir / "language_fingerprint_summary.json",
        {
            "prompt_count": len(prompts),
            "tokenizer_count": len(summary_rows),
            "monotonic_32k_decreasing_by_zh_share": monotonic_32k_decreasing,
            "summary": summary_rows,
        },
    )

    print(f"wrote {output_dir / 'language_fingerprint_summary.json'}")
    print(f"wrote {output_dir / 'summary_table.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

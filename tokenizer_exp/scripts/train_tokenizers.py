#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from common import DEFAULT_CONFIG, EXPERIMENT_ROOT, read_json, write_json


def _load_sentencepiece():
    try:
        import sentencepiece as spm  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "sentencepiece is not installed. Install inside tokenizer_exp with: python3 -m pip install -r requirements.txt"
        ) from exc
    return spm


def _load_bytelevel_bpe():
    try:
        from tokenizers.implementations import ByteLevelBPETokenizer  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "tokenizers is not installed. Install inside tokenizer_exp with: python3 -m pip install -r requirements.txt"
        ) from exc
    return ByteLevelBPETokenizer


def _groups_for_spec(spec: Dict[str, Any], ratios: List[Dict[str, Any]]) -> List[str]:
    groups = spec.get("groups")
    if groups == "all":
        return [str(item["name"]) for item in ratios]
    if isinstance(groups, list):
        return [str(item) for item in groups]
    raise SystemExit(f"Invalid tokenizer spec groups: {spec}")


def _train_spm_bpe(
    *,
    corpus_path: Path,
    output_dir: Path,
    vocab_size: int,
    sentencepiece_config: Dict[str, Any],
) -> Dict[str, Any]:
    spm = _load_sentencepiece()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = output_dir / "tokenizer"
    trainer_kwargs = {
        "input": str(corpus_path),
        "model_prefix": str(output_prefix),
        "model_type": str(sentencepiece_config.get("model_type", "bpe")),
        "vocab_size": int(vocab_size),
        "character_coverage": float(sentencepiece_config.get("character_coverage", 0.9995)),
        "byte_fallback": bool(sentencepiece_config.get("byte_fallback", True)),
        "normalization_rule_name": str(sentencepiece_config.get("normalization_rule_name", "identity")),
        "unk_id": int(sentencepiece_config.get("unk_id", 0)),
        "bos_id": int(sentencepiece_config.get("bos_id", 1)),
        "eos_id": int(sentencepiece_config.get("eos_id", 2)),
        "hard_vocab_limit": bool(sentencepiece_config.get("hard_vocab_limit", False)),
    }
    spm.SentencePieceTrainer.Train(**trainer_kwargs)
    vocab_path = output_prefix.with_suffix(".vocab")
    actual_vocab_size = sum(1 for _ in vocab_path.open("r", encoding="utf-8")) if vocab_path.is_file() else None
    return {
        "model_path": str(output_prefix.with_suffix(".model")),
        "vocab_path": str(vocab_path),
        "actual_vocab_size": actual_vocab_size,
        "trainer_kwargs": trainer_kwargs,
    }


def _train_bytelevel_bpe(
    *,
    corpus_path: Path,
    output_dir: Path,
    vocab_size: int,
    bytelevel_config: Dict[str, Any],
) -> Dict[str, Any]:
    ByteLevelBPETokenizer = _load_bytelevel_bpe()
    output_dir.mkdir(parents=True, exist_ok=True)
    special_tokens = [str(item) for item in bytelevel_config.get("special_tokens", ["<unk>", "<s>", "</s>"])]
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=[str(corpus_path)],
        vocab_size=int(vocab_size),
        min_frequency=int(bytelevel_config.get("min_frequency", 2)),
        special_tokens=special_tokens,
    )
    tokenizer.save_model(str(output_dir))
    vocab_path = output_dir / "vocab.json"
    merges_path = output_dir / "merges.txt"
    return {
        "model_path": str(output_dir),
        "vocab_path": str(vocab_path),
        "merges_path": str(merges_path),
        "actual_vocab_size": tokenizer.get_vocab_size(),
        "trainer_kwargs": {
            "files": [str(corpus_path)],
            "vocab_size": int(vocab_size),
            "min_frequency": int(bytelevel_config.get("min_frequency", 2)),
            "special_tokens": special_tokens,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tokenizer variants for the language fingerprint experiment.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--corpus-dir", default=str(EXPERIMENT_ROOT / "corpus"))
    parser.add_argument("--output-dir", default=str(EXPERIMENT_ROOT / "tokenizers"))
    parser.add_argument("--only-group", action="append", help="Train only this ratio group; can be repeated.")
    parser.add_argument("--only-tokenizer", action="append", help="Train only this tokenizer spec, e.g. sentencepiece_bpe_32k.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = read_json(Path(args.config).resolve())
    corpus_dir = Path(args.corpus_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    selected_groups = set(args.only_group or [])
    selected_tokenizers = set(args.only_tokenizer or [])

    manifest: Dict[str, Any] = {
        "config": str(Path(args.config).resolve()),
        "corpus_dir": str(corpus_dir),
        "output_dir": str(output_dir),
        "tokenizers": [],
    }

    for spec in config["tokenizer_specs"]:
        spec_name = str(spec["name"])
        spec_type = str(spec["type"])
        if selected_tokenizers and spec_name not in selected_tokenizers:
            continue
        for group_name in _groups_for_spec(spec, config["ratios"]):
            if selected_groups and group_name not in selected_groups:
                continue
            corpus_path = corpus_dir / f"{group_name}.txt"
            if not corpus_path.is_file():
                raise SystemExit(f"Missing corpus for {group_name}: {corpus_path}")
            item_output_dir = output_dir / spec_name / group_name
            if spec_type == "sentencepiece_bpe":
                result = _train_spm_bpe(
                    corpus_path=corpus_path,
                    output_dir=item_output_dir,
                    vocab_size=int(spec["vocab_size"]),
                    sentencepiece_config=config["sentencepiece"],
                )
            elif spec_type == "bytelevel_bpe":
                result = _train_bytelevel_bpe(
                    corpus_path=corpus_path,
                    output_dir=item_output_dir,
                    vocab_size=int(spec["vocab_size"]),
                    bytelevel_config=config["bytelevel_bpe"],
                )
            else:
                raise SystemExit(f"Unsupported tokenizer type: {spec_type}")

            result.update(
                {
                    "tokenizer_spec": spec_name,
                    "tokenizer_type": spec_type,
                    "group": group_name,
                    "requested_vocab_size": int(spec["vocab_size"]),
                    "corpus_path": str(corpus_path),
                }
            )
            manifest["tokenizers"].append(result)
            print(
                f"trained {spec_name}/{group_name} actual_vocab_size={result.get('actual_vocab_size')} "
                f"model={result['model_path']}"
            )

    write_json(output_dir / "manifest.json", manifest)
    print(json.dumps({"trained_count": len(manifest["tokenizers"]), "manifest": str(output_dir / "manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

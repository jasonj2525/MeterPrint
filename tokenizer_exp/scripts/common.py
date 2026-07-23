#!/usr/bin/env python3
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List


TOKENIZER_EXP_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = TOKENIZER_EXP_ROOT / "data"
RESULTS_ROOT = TOKENIZER_EXP_ROOT / "results"
EXPERIMENT_ROOT = RESULTS_ROOT
DEFAULT_CONFIG = TOKENIZER_EXP_ROOT / "config.json"
DEFAULT_PROJECT_PROMPTS = TOKENIZER_EXP_ROOT / "data" / "probes" / "language" / "simple_en_zh_prompt_pair_1.jsonl"


def read_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"JSON root must be an object: {path}")
    return payload


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def collect_text_files(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise SystemExit(f"Corpus path not found: {path}")
    files = sorted(
        item for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in {".txt", ".jsonl"}
    )
    if not files:
        raise SystemExit(f"No .txt or .jsonl files found under {path}")
    return files


def load_text_lines(path: Path, *, jsonl_field: str = "text", min_chars: int = 1) -> List[str]:
    lines: List[str] = []
    for file_path in collect_text_files(path):
        if file_path.suffix.lower() == ".jsonl":
            for row in read_jsonl(file_path):
                value = str(row.get(jsonl_field) or "").strip()
                if len(value) >= min_chars:
                    lines.append(value)
        else:
            with file_path.open("r", encoding="utf-8", errors="replace") as handle:
                for raw in handle:
                    value = raw.strip()
                    if len(value) >= min_chars:
                        lines.append(value)
    if not lines:
        raise SystemExit(f"No usable text lines loaded from {path}")
    return lines


def sample_lines_by_chars(lines: List[str], target_chars: int, *, seed: int) -> List[str]:
    if target_chars <= 0:
        return []
    rng = random.Random(seed)
    pool = list(lines)
    rng.shuffle(pool)
    selected: List[str] = []
    total = 0
    for line in pool:
        remaining = target_chars - total
        if remaining <= 0:
            break
        if len(line) <= remaining:
            selected.append(line)
            total += len(line)
        else:
            selected.append(line[:remaining])
            total += remaining
            break
    if total < target_chars:
        raise SystemExit(
            f"Not enough corpus text: requested {target_chars} chars, got {total} chars."
        )
    return selected


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def median(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def stdev(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    value_mean = mean(values)
    return (sum((value - value_mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5

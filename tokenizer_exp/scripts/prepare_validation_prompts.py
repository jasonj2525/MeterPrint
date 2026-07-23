#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

from common import DEFAULT_PROJECT_PROMPTS, EXPERIMENT_ROOT, read_jsonl, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build validation prompt set for tokenizer language fingerprint.")
    parser.add_argument("--project-prompts", default=str(DEFAULT_PROJECT_PROMPTS))
    parser.add_argument("--output", default=str(EXPERIMENT_ROOT / "validation" / "prompts.jsonl"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows: List[Dict[str, str]] = []

    for row in read_jsonl(Path(args.project_prompts).resolve()):
        rows.append(
            {
                "id": str(row.get("id") or f"project_{len(rows) + 1:03d}"),
                "source": "project_simple_1",
                "category": str(row.get("category") or ""),
                "en": str(row["en"]),
                "zh": str(row["zh"]),
            }
        )

    output = Path(args.output).resolve()
    write_jsonl(output, rows)
    write_json(
        output.with_suffix(".summary.json"),
        {
            "output": str(output),
            "prompt_count": len(rows),
            "project_prompt_count": len([row for row in rows if row["source"] == "project_simple_1"]),
        },
    )
    print(f"wrote {output} prompts={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

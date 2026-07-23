#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from common import DEFAULT_CONFIG, EXPERIMENT_ROOT, TOKENIZER_EXP_ROOT


def run(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("+ " + shlex.join(command), flush=True)
    print(f"  log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as handle:
        try:
            subprocess.run(
                command,
                cwd=str(TOKENIZER_EXP_ROOT),
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
            )
        except subprocess.CalledProcessError:
            print(f"failed; see log: {log_path}", flush=True)
            raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tokenizer language fingerprint experiment end to end.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--zh-source", required=True)
    parser.add_argument("--en-source", required=True)
    parser.add_argument("--total-chars", type=int)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    py = sys.executable
    log_dir = EXPERIMENT_ROOT / "logs"

    prepare_cmd = [
        py,
        "scripts/prepare_corpora.py",
        "--config",
        args.config,
        "--zh-source",
        args.zh_source,
        "--en-source",
        args.en_source,
    ]
    if args.total_chars:
        prepare_cmd.extend(["--total-chars", str(args.total_chars)])
    run(prepare_cmd, log_dir / "prepare_corpora.log")

    prompt_cmd = [
        py,
        "scripts/prepare_validation_prompts.py",
    ]
    run(prompt_cmd, log_dir / "prepare_validation_prompts.log")

    if not args.skip_train:
        run([py, "scripts/train_tokenizers.py", "--config", args.config], log_dir / "train_tokenizers.log")

    if not args.skip_eval:
        eval_cmd = [py, "scripts/evaluate_language_fingerprint.py", "--config", args.config]
        run(eval_cmd, log_dir / "evaluate_language_fingerprint.log")

    print(f"done: {EXPERIMENT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

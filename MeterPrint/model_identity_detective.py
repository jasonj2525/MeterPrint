#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio

from factual_knowledge_fingerprint.factual_knowledge_infer import DEFAULT_FACTUAL_KNOWLEDGE_DATABASE
from model_meta_fingerprint.model_meta_infer import DEFAULT_MODEL_META_DATABASE
from reasoning_depth_fingerprint.reasoning_depth_infer import DEFAULT_REASONING_DEPTH_DATABASE
from api_behavior_fingerprint.api_behavior_infer import DEFAULT_API_BEHAVIOR_DATABASE
from usage_behavior_fingerprint.usage_behavior_infer import DEFAULT_USAGE_BEHAVIOR_DATABASE
from runtime_utils import DEFAULT_PROBE_SET, DEFAULT_TOKEN_DATABASE as DEFAULT_DATABASE
from token_fingerprint.token_infer import DEFAULT_API_CONFIG, DEFAULT_OUTPUT_ROOT, run_investigation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MeterPrint.")
    parser.add_argument("--api-config", default=str(DEFAULT_API_CONFIG))
    parser.add_argument("--database", default=str(DEFAULT_DATABASE))
    parser.add_argument("--factual-knowledge-database", default=str(DEFAULT_FACTUAL_KNOWLEDGE_DATABASE))
    parser.add_argument("--model-meta-database", default=str(DEFAULT_MODEL_META_DATABASE))
    parser.add_argument("--reasoning-depth-database", default=str(DEFAULT_REASONING_DEPTH_DATABASE))
    parser.add_argument("--api-behavior-database", default=str(DEFAULT_API_BEHAVIOR_DATABASE))
    parser.add_argument("--usage-behavior-database", default=str(DEFAULT_USAGE_BEHAVIOR_DATABASE))
    parser.add_argument("--probe-set", default=str(DEFAULT_PROBE_SET))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--retry-failed", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument(
        "--disable-evidence",
        default="",
        help=(
            "Comma-separated optional evidence modules to skip: "
            "factual_knowledge,model_meta,reasoning_depth,usage_behavior,api_behavior."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    asyncio.run(run_investigation(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

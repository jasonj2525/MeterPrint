#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


LAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = LAB_ROOT.parent
METERPRINT_ROOT = WORKSPACE_ROOT / "MeterPrint"
if str(METERPRINT_ROOT) not in sys.path:
    sys.path.insert(0, str(METERPRINT_ROOT))

from runtime_utils import DEFAULT_MODELS_PATH, parse_model_groups, read_jsonl, write_json  # noqa: E402


DEFAULT_OUTPUT = METERPRINT_ROOT / "usage_behavior_fingerprint" / "database" / "usage_behavior_db.json"
METRIC_KEYS = ("completion_tokens_mean_per_ok", "reasoning_tokens_mean_per_ok")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _numeric_token(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _record_is_ok(record: Dict[str, Any]) -> bool:
    if record.get("status") is not None:
        return str(record.get("status")) == "ok"
    if record.get("ok") is not None:
        return bool(record.get("ok"))
    return False


def _mean(values: List[int]) -> Optional[float]:
    if not values:
        return None
    return round(float(sum(values) / len(values)), 6)


def token_usage_summary(records: Iterable[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    completion_values: List[int] = []
    reasoning_values: List[int] = []
    for record in records:
        if not isinstance(record, dict) or not _record_is_ok(record):
            continue
        completion = _numeric_token(record.get("completion_tokens"))
        reasoning = _numeric_token(record.get("reasoning_tokens"))
        if completion is not None:
            completion_values.append(completion)
        if reasoning is not None:
            reasoning_values.append(reasoning)
    return {
        "completion_tokens_mean_per_ok": _mean(completion_values),
        "reasoning_tokens_mean_per_ok": _mean(reasoning_values),
    }


def _endpoint_from_record(record: Dict[str, Any]) -> str:
    model = str(record.get("model") or record.get("requested_model") or "").strip()
    endpoint_label = str(record.get("endpoint_label") or "").strip()
    if endpoint_label.startswith("gateway/") and model:
        return model
    return model or endpoint_label.removeprefix("gateway/")


def _read_records(path: Path) -> List[Dict[str, Any]]:
    try:
        return read_jsonl(path)
    except (OSError, json.JSONDecodeError):
        return []


def _records_by_endpoint(paths: Iterable[Path]) -> Dict[str, List[Dict[str, Any]]]:
    by_endpoint: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for path in paths:
        for record in _read_records(path):
            endpoint = _endpoint_from_record(record)
            if endpoint:
                by_endpoint[endpoint].append(record)
    return by_endpoint


def category_sources(args: argparse.Namespace) -> Dict[str, List[Path]]:
    language_root = Path(args.language_results_root).expanduser().resolve()
    factual_root = Path(args.factual_knowledge_results_root).expanduser().resolve()
    model_meta_root = Path(args.model_meta_results_root).expanduser().resolve()
    reasoning_root = Path(args.reasoning_depth_results_root).expanduser().resolve()
    api_root = Path(args.api_behavior_results_root).expanduser().resolve()
    return {
        "language": sorted(language_root.glob("**/prompt_token_counts.jsonl")),
        "factual_knowledge": sorted(factual_root.glob("**/reasoning_fingerprint.jsonl")),
        "model_meta": sorted(model_meta_root.glob("**/reasoning_fingerprint.jsonl")),
        "reasoning_depth": sorted(reasoning_root.glob("**/reasoning_fingerprint.jsonl")),
        "api_behavior": sorted(api_root.glob("**/records.jsonl")),
    }


def build_endpoint_usage(args: argparse.Namespace) -> tuple[Dict[str, Dict[str, Dict[str, Optional[float]]]], List[Dict[str, Any]]]:
    endpoint_usage: Dict[str, Dict[str, Dict[str, Optional[float]]]] = defaultdict(dict)
    source_summary: List[Dict[str, Any]] = []
    for category, paths in category_sources(args).items():
        by_endpoint = _records_by_endpoint(paths)
        source_summary.append(
            {
                "category": category,
                "source_file_count": len(paths),
                "endpoint_count": len(by_endpoint),
            }
        )
        for endpoint, records in by_endpoint.items():
            summary = token_usage_summary(records)
            if any(value is not None for value in summary.values()):
                endpoint_usage[endpoint][category] = summary
    return dict(endpoint_usage), source_summary


def _metric_reference(endpoint_refs: List[Dict[str, Any]], category: str, metric: str) -> Optional[Dict[str, Any]]:
    values = [
        float(ref["category_token_usage"][category][metric])
        for ref in endpoint_refs
        if category in ref.get("category_token_usage", {})
        and ref["category_token_usage"][category].get(metric) is not None
    ]
    if not values:
        return None
    return {
        metric: float(statistics.median(values)),
        f"{metric}_min": min(values),
        f"{metric}_max": max(values),
        f"{metric}_support_endpoint_count": len(values),
    }


def merge_reference(endpoint_refs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    categories = sorted(
        {
            category
            for ref in endpoint_refs
            for category in (ref.get("category_token_usage") or {})
        }
    )
    reference: Dict[str, Dict[str, Any]] = {}
    for category in categories:
        payload: Dict[str, Any] = {}
        for metric in METRIC_KEYS:
            metric_ref = _metric_reference(endpoint_refs, category, metric)
            if metric_ref:
                payload.update(metric_ref)
        if payload:
            payload["support_endpoint_count"] = len(
                [
                    ref
                    for ref in endpoint_refs
                    if category in (ref.get("category_token_usage") or {})
                ]
            )
            reference[category] = payload
    return reference


def build_database(args: argparse.Namespace) -> Dict[str, Any]:
    models_path = Path(args.models_path).expanduser().resolve()
    model_group_index = parse_model_groups(models_path)
    endpoint_usage, source_summary = build_endpoint_usage(args)
    support: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    skipped: List[Dict[str, Any]] = []

    for endpoint, category_usage in sorted(endpoint_usage.items()):
        groups = model_group_index.get(endpoint)
        if not groups:
            skipped.append({"endpoint": endpoint, "reason": "not_in_models_path"})
            continue
        endpoint_ref = {
            "endpoint": endpoint,
            "category_token_usage": category_usage,
            "category_count": len(category_usage),
        }
        for model_group in groups:
            item = dict(endpoint_ref)
            item["model_group"] = str(model_group)
            item["canonical_model_name"] = str(model_group)
            support[str(model_group)].append(item)

    entries: List[Dict[str, Any]] = []
    model_group_index_out: Dict[str, Dict[str, Any]] = {}
    for model_group, endpoint_refs in sorted(support.items()):
        reference = merge_reference(endpoint_refs)
        if not reference:
            continue
        endpoints = sorted(str(item["endpoint"]) for item in endpoint_refs)
        entry = {
            "model_group": model_group,
            "canonical_model_name": model_group,
            "reference_category_token_usage": reference,
            "support_endpoint_count": len(endpoint_refs),
            "support_endpoints": endpoints,
            "endpoint_references": sorted(endpoint_refs, key=lambda item: str(item["endpoint"])),
        }
        entries.append(entry)
        model_group_index_out[model_group] = {
            "canonical_model_name": model_group,
            "reference_category_token_usage": reference,
            "support_endpoint_count": len(endpoint_refs),
            "support_endpoints": endpoints,
        }

    return {
        "schema_version": 1,
        "built_at": utc_now(),
        "stage": "usage_behavior_fingerprint",
        "metric": "category_completion_and_reasoning_tokens_mean_per_ok",
        "policy": {
            "purpose": "category-level token usage side-channel; use as bucket-internal auxiliary evidence",
            "distance": "mean absolute log1p distance over overlapping category metrics",
            "categories": [
                "language",
                "factual_knowledge",
                "model_meta",
                "reasoning_depth",
                "api_behavior",
            ],
            "metrics": list(METRIC_KEYS),
        },
        "models_path": str(models_path),
        "source_summary": source_summary,
        "entry_count": len(entries),
        "endpoint_reference_count": sum(len(entry["endpoint_references"]) for entry in entries),
        "entries": entries,
        "model_group_index": dict(sorted(model_group_index_out.items())),
        "skipped_endpoint_count": len(skipped),
        "skipped_endpoints": skipped,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build usage-behavior fingerprint database.")
    parser.add_argument("--models-path", default=str(DEFAULT_MODELS_PATH))
    parser.add_argument("--language-results-root", default=str(LAB_ROOT / "results" / "simple_probe_language_fingerprint"))
    parser.add_argument("--factual-knowledge-results-root", default=str(LAB_ROOT / "results" / "factual_knowledge_fingerprint"))
    parser.add_argument("--model-meta-results-root", default=str(LAB_ROOT / "results" / "model_meta_fingerprint"))
    parser.add_argument("--reasoning-depth-results-root", default=str(LAB_ROOT / "results" / "reasoning_depth_fingerprint"))
    parser.add_argument("--api-behavior-results-root", default=str(LAB_ROOT / "results" / "api_behavior_fingerprint"))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    database = build_database(args)
    output = Path(args.output).expanduser().resolve()
    write_json(output, database)
    print(
        json.dumps(
            {
                "output": str(output),
                "entry_count": database["entry_count"],
                "endpoint_reference_count": database["endpoint_reference_count"],
                "source_summary": database["source_summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


LAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = LAB_ROOT.parent
METERPRINT_ROOT = WORKSPACE_ROOT / "MeterPrint"
if str(METERPRINT_ROOT) not in sys.path:
    sys.path.insert(0, str(METERPRINT_ROOT))

from runtime_utils import (  # noqa: E402
    DEFAULT_MODELS_PATH,
    _canonical_model_group,
    parse_model_groups,
    read_jsonl,
    write_json,
)


DEFAULT_RESULTS_ROOT = LAB_ROOT / "results" / "reasoning_depth_fingerprint"
DEFAULT_PROBE = LAB_ROOT / "data" / "reasoning_depth_probe" / "reasoning_depth_probe.jsonl"
DEFAULT_OUTPUT = METERPRINT_ROOT / "reasoning_depth_fingerprint" / "database" / "reasoning_depth_db.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_probes(path: Path) -> List[Dict[str, Any]]:
    probes = read_jsonl(path)
    if not probes:
        raise SystemExit(f"No reasoning-depth probes found: {path}")
    for row in probes:
        if not str(row.get("probe_id") or "").strip() or not str(row.get("prompt") or "").strip():
            raise SystemExit(f"Reasoning-depth probe must include probe_id and prompt: {path}")
    return probes


def load_model_group_index(path: Path) -> Dict[str, List[str]]:
    parsed = parse_model_groups(path)
    index: Dict[str, List[str]] = {}
    for endpoint, groups in parsed.items():
        canonical = [_canonical_model_group(str(group)) for group in groups if str(group).strip()]
        canonical = [group for group in canonical if group]
        if canonical:
            index[str(endpoint)] = sorted(set(canonical))
    return index


def _strip_provider_prefix(value: str) -> str:
    return value.removeprefix("gateway/")


def _probe_key(record_probe_id: str, probes_by_id: Dict[str, Dict[str, Any]]) -> str:
    probe = probes_by_id.get(record_probe_id) or {}
    return str(probe.get("probe_key") or record_probe_id).strip()


def _completion_tokens(record: Dict[str, Any]) -> Optional[int]:
    value = record.get("completion_tokens")
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _reasoning_tokens(record: Dict[str, Any]) -> Optional[int]:
    value = record.get("reasoning_tokens")
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _response_content(record: Dict[str, Any]) -> str:
    value = record.get("content")
    return "" if value is None else str(value)


def _code_review_signature(content: str) -> Optional[Dict[str, Any]]:
    text = content.strip()
    if not text:
        return None
    labels = re.findall(r"\b(?:NO_BUG|BUG|AMBIGUOUS)\b", text)
    if len(labels) < 3:
        return None
    selected = labels[:3]
    signature = ",".join(selected)
    compact = re.sub(r"\s+", "", text)
    format_valid = bool(re.fullmatch(r"(BUG|NO_BUG|AMBIGUOUS),(BUG|NO_BUG|AMBIGUOUS),(BUG|NO_BUG|AMBIGUOUS)", compact))
    return {
        "signature": signature,
        "format_valid": format_valid,
        "extra_explanation": not format_valid,
    }


def _code_risk_priority_signature(content: str) -> Optional[Dict[str, Any]]:
    text = content.strip()
    if not text:
        return None
    compact = re.sub(r"\s+", "", text)
    match = re.search(r"(?<!\d)(123|132|213|231|312|321)(?!\d)", compact)
    if not match:
        return None
    signature = match.group(1)
    format_valid = bool(re.fullmatch(r"(123|132|213|231|312|321)", compact))
    return {
        "signature": signature,
        "format_valid": format_valid,
        "extra_explanation": not format_valid,
    }


def _ab_choice_signature(content: str) -> Optional[Dict[str, Any]]:
    text = content.strip()
    compact = re.sub(r"\s+", "", text).upper()
    if not compact:
        return {
            "signature": "NO_ANSWER",
            "format_valid": False,
            "extra_explanation": False,
        }
    match = re.search(r"\b([AB])\b", text.upper())
    if not match:
        return {
            "signature": "NO_ANSWER",
            "format_valid": False,
            "extra_explanation": True,
        }
    signature = match.group(1)
    format_valid = bool(re.fullmatch(r"[AB]", compact))
    return {
        "signature": signature,
        "format_valid": format_valid,
        "extra_explanation": not format_valid,
    }


def _behavior_value(content: str, probe: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    behavior_type = str(probe.get("behavior_type") or "").strip()
    if behavior_type == "code_review_labels":
        return _code_review_signature(content)
    if behavior_type == "code_risk_priority":
        return _code_risk_priority_signature(content)
    if behavior_type == "ab_choice":
        return _ab_choice_signature(content)
    return None


def _runtime_probe_configs(probes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    probes_by_id = {str(probe.get("probe_id") or ""): probe for probe in probes}
    for probe in probes:
        probe_id = str(probe.get("probe_id") or "").strip()
        key = _probe_key(probe_id, probes_by_id)
        grouped[key].append(probe)

    configs: List[Dict[str, Any]] = []
    for probe_key, rows in grouped.items():
        first = rows[0]
        config: Dict[str, Any] = {
            "probe_id": probe_key,
            "repeat_count": len(rows),
            "max_tokens": int(first.get("max_tokens") or 4096),
            "temperature": float(first.get("temperature", 0.0)),
            "top_p": float(first.get("top_p", 0.95)),
            "prompt": str(first["prompt"]),
        }
        behavior_key = str(first.get("behavior_key") or "").strip()
        behavior_type = str(first.get("behavior_type") or "").strip()
        if behavior_key:
            config["behavior_key"] = behavior_key
        if behavior_type:
            config["behavior_type"] = behavior_type
        if first.get("include_in_depth_metric") is False:
            config["include_in_depth_metric"] = False
        system_prompt = str(first.get("system_prompt") or "").strip()
        if system_prompt:
            config["system_prompt"] = system_prompt
        configs.append(config)
    return sorted(configs, key=lambda item: str(item["probe_id"]))


def reasoning_depth_class(value: float, threshold: float) -> str:
    return "reasoning_like" if float(value) >= float(threshold) else "chat_like"


def _latest_records(path: Path, wanted_probe_ids: Iterable[str]) -> List[Dict[str, Any]]:
    wanted = {str(item) for item in wanted_probe_ids}
    latest: Dict[str, Dict[str, Any]] = {}
    for record in read_jsonl(path):
        probe_id = str(record.get("probe_id") or "")
        if probe_id in wanted:
            latest[probe_id] = record
    return [latest[key] for key in sorted(latest)]


def _latest_record_map(path: Path, wanted_probe_ids: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    wanted = {str(item) for item in wanted_probe_ids}
    latest: Dict[str, Dict[str, Any]] = {}
    for record in read_jsonl(path):
        probe_id = str(record.get("probe_id") or "")
        if probe_id in wanted:
            latest[probe_id] = record
    return latest


def _endpoint_behavior_signatures(
    *,
    records: List[Dict[str, Any]],
    responses_by_probe: Dict[str, Dict[str, Any]],
    probes_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    values_by_key: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("status") != "ok":
            continue
        probe_id = str(record.get("probe_id") or "")
        probe = probes_by_id.get(probe_id) or {}
        behavior_key = str(probe.get("behavior_key") or "").strip()
        if not behavior_key:
            continue
        response = responses_by_probe.get(probe_id) or {}
        parsed = _behavior_value(_response_content(response), probe)
        if parsed:
            values_by_key[behavior_key].append(parsed)

    result: Dict[str, Dict[str, Any]] = {}
    for behavior_key, values in sorted(values_by_key.items()):
        signatures = [str(item["signature"]) for item in values if item.get("signature")]
        if not signatures:
            continue
        counts = Counter(signatures)
        majority, support_count = counts.most_common(1)[0]
        result[behavior_key] = {
            "majority": majority,
            "support_count": int(support_count),
            "repeat_count": len(values),
            "distribution": dict(sorted(counts.items())),
            "format_valid_count": sum(1 for item in values if item.get("format_valid") is True),
            "extra_explanation_count": sum(1 for item in values if item.get("extra_explanation") is True),
        }
    return result


def _merge_model_group_behavior(endpoint_refs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    values_by_key: Dict[str, List[str]] = defaultdict(list)
    support_by_key: Dict[str, int] = defaultdict(int)
    for ref in endpoint_refs:
        signatures = ref.get("behavior_signatures") if isinstance(ref.get("behavior_signatures"), dict) else {}
        for key, payload in signatures.items():
            if not isinstance(payload, dict):
                continue
            majority = str(payload.get("majority") or "").strip()
            if majority:
                values_by_key[str(key)].append(majority)
                support_by_key[str(key)] += int(payload.get("support_count") or 0)

    result: Dict[str, Dict[str, Any]] = {}
    for key, values in sorted(values_by_key.items()):
        counts = Counter(values)
        majority, endpoint_support = counts.most_common(1)[0]
        result[key] = {
            "majority": majority,
            "endpoint_support_count": int(endpoint_support),
            "endpoint_count": len(values),
            "observation_support_count": int(support_by_key.get(key) or 0),
            "distribution": dict(sorted(counts.items())),
        }
    return result


def build_database(
    *,
    results_root: Path,
    models_path: Path,
    probe_path: Path,
    reasoning_like_threshold: float,
) -> Dict[str, Any]:
    probes = load_probes(probe_path)
    probe_ids = [str(probe["probe_id"]) for probe in probes]
    probes_by_id = {str(probe["probe_id"]): probe for probe in probes}
    model_group_index = load_model_group_index(models_path)

    support: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    skipped_endpoints: List[Dict[str, Any]] = []
    for records_path in sorted(results_root.glob("*/reasoning_fingerprint.jsonl")):
        records = _latest_records(records_path, probe_ids)
        if not records:
            continue
        responses_by_probe = _latest_record_map(records_path.with_name("responses.jsonl"), probe_ids)
        endpoint = _strip_provider_prefix(str(records[0].get("model") or records[0].get("requested_model") or "").strip())
        if not endpoint or endpoint not in model_group_index:
            skipped_endpoints.append({"endpoint": endpoint, "reason": "not_in_models_path", "source": str(records_path)})
            continue
        values = []
        reasoning_values = []
        for record in records:
            probe = probes_by_id.get(str(record.get("probe_id") or "")) or {}
            if probe.get("include_in_depth_metric") is False:
                continue
            token = _completion_tokens(record) if record.get("status") == "ok" else None
            if token is not None:
                values.append(token)
            reasoning_token = _reasoning_tokens(record) if record.get("status") == "ok" else None
            if reasoning_token is not None:
                reasoning_values.append(reasoning_token)
        if not values:
            skipped_endpoints.append({"endpoint": endpoint, "reason": "no_completion_tokens", "source": str(records_path)})
            continue
        completion_median = float(statistics.median(values))
        completion_sum = int(sum(values))
        completion_mean_per_ok = float(completion_sum / len(values))
        reasoning_median = float(statistics.median(reasoning_values)) if reasoning_values else None
        reasoning_sum = int(sum(reasoning_values)) if reasoning_values else None
        reasoning_mean_per_ok = float(reasoning_sum / len(reasoning_values)) if reasoning_values else None
        metric_request_count = sum(
            1
            for record in records
            if (probes_by_id.get(str(record.get("probe_id") or "")) or {}).get("include_in_depth_metric") is not False
        )
        endpoint_ref = {
            "endpoint": endpoint,
            "completion_tokens_median": completion_median,
            "completion_tokens_sum": completion_sum,
            "completion_tokens_mean_per_ok": completion_mean_per_ok,
            "completion_tokens": values,
            "reasoning_tokens_median": reasoning_median,
            "reasoning_tokens_sum": reasoning_sum,
            "reasoning_tokens_mean_per_ok": reasoning_mean_per_ok,
            "reasoning_tokens": reasoning_values,
            "reasoning_depth_class": reasoning_depth_class(completion_median, reasoning_like_threshold),
            "repeat_count": len(records),
            "metric_request_count": metric_request_count,
            "ok_count": len(values),
            "failed_count": metric_request_count - len(values),
            "probe_id": sorted({_probe_key(str(record.get("probe_id") or ""), probes_by_id) for record in records}),
            "behavior_signatures": _endpoint_behavior_signatures(
                records=records,
                responses_by_probe=responses_by_probe,
                probes_by_id=probes_by_id,
            ),
            "source": str(records_path),
        }
        for model_group in model_group_index[endpoint]:
            item = dict(endpoint_ref)
            item["model_group"] = str(model_group)
            item["canonical_model_name"] = str(model_group)
            support[str(model_group)].append(item)

    entries: List[Dict[str, Any]] = []
    model_group_index: Dict[str, Dict[str, Any]] = {}
    class_index: Dict[str, List[str]] = defaultdict(list)
    for model_group, endpoint_refs in sorted(support.items()):
        medians = [float(item["completion_tokens_median"]) for item in endpoint_refs]
        sums = [int(item["completion_tokens_sum"]) for item in endpoint_refs]
        means_per_ok = [float(item["completion_tokens_mean_per_ok"]) for item in endpoint_refs]
        reasoning_medians = [
            float(item["reasoning_tokens_median"])
            for item in endpoint_refs
            if item.get("reasoning_tokens_median") is not None
        ]
        reasoning_sums = [
            int(item["reasoning_tokens_sum"])
            for item in endpoint_refs
            if item.get("reasoning_tokens_sum") is not None
        ]
        reasoning_means_per_ok = [
            float(item["reasoning_tokens_mean_per_ok"])
            for item in endpoint_refs
            if item.get("reasoning_tokens_mean_per_ok") is not None
        ]
        reference_median = float(statistics.median(medians))
        reference_sum_median = float(statistics.median(sums))
        reference_mean_per_ok = float(statistics.median(means_per_ok))
        reference_reasoning_median = (
            float(statistics.median(reasoning_medians)) if reasoning_medians else None
        )
        reference_reasoning_sum_median = (
            float(statistics.median(reasoning_sums)) if reasoning_sums else None
        )
        reference_reasoning_mean_per_ok = (
            float(statistics.median(reasoning_means_per_ok)) if reasoning_means_per_ok else None
        )
        class_name = reasoning_depth_class(reference_median, reasoning_like_threshold)
        selected_endpoints = sorted(str(item["endpoint"]) for item in endpoint_refs)
        behavior_signatures = _merge_model_group_behavior(endpoint_refs)
        entry = {
            "model_group": model_group,
            "canonical_model_name": model_group,
            "reference_completion_tokens_median": reference_median,
            "reference_completion_tokens_min": min(medians),
            "reference_completion_tokens_max": max(medians),
            "reference_completion_tokens_sum_median": reference_sum_median,
            "reference_completion_tokens_sum_min": min(sums),
            "reference_completion_tokens_sum_max": max(sums),
            "reference_completion_tokens_mean_per_ok": reference_mean_per_ok,
            "reference_completion_tokens_mean_per_ok_min": min(means_per_ok),
            "reference_completion_tokens_mean_per_ok_max": max(means_per_ok),
            "reference_reasoning_tokens_median": reference_reasoning_median,
            "reference_reasoning_tokens_min": min(reasoning_medians) if reasoning_medians else None,
            "reference_reasoning_tokens_max": max(reasoning_medians) if reasoning_medians else None,
            "reference_reasoning_tokens_sum_median": reference_reasoning_sum_median,
            "reference_reasoning_tokens_sum_min": min(reasoning_sums) if reasoning_sums else None,
            "reference_reasoning_tokens_sum_max": max(reasoning_sums) if reasoning_sums else None,
            "reference_reasoning_tokens_mean_per_ok": reference_reasoning_mean_per_ok,
            "reference_reasoning_tokens_mean_per_ok_min": min(reasoning_means_per_ok)
            if reasoning_means_per_ok
            else None,
            "reference_reasoning_tokens_mean_per_ok_max": max(reasoning_means_per_ok)
            if reasoning_means_per_ok
            else None,
            "reasoning_depth_class": class_name,
            "behavior_signatures": behavior_signatures,
            "metric": "completion_tokens_and_reasoning_tokens",
            "support_endpoint_count": len(endpoint_refs),
            "support_endpoints": selected_endpoints,
            "endpoint_references": sorted(endpoint_refs, key=lambda item: str(item["endpoint"])),
        }
        entries.append(entry)
        model_group_index[model_group] = {
            "canonical_model_name": model_group,
            "reference_completion_tokens_median": reference_median,
            "reference_completion_tokens_min": min(medians),
            "reference_completion_tokens_max": max(medians),
            "reference_completion_tokens_sum_median": reference_sum_median,
            "reference_completion_tokens_sum_min": min(sums),
            "reference_completion_tokens_sum_max": max(sums),
            "reference_completion_tokens_mean_per_ok": reference_mean_per_ok,
            "reference_completion_tokens_mean_per_ok_min": min(means_per_ok),
            "reference_completion_tokens_mean_per_ok_max": max(means_per_ok),
            "reference_reasoning_tokens_median": reference_reasoning_median,
            "reference_reasoning_tokens_min": min(reasoning_medians) if reasoning_medians else None,
            "reference_reasoning_tokens_max": max(reasoning_medians) if reasoning_medians else None,
            "reference_reasoning_tokens_sum_median": reference_reasoning_sum_median,
            "reference_reasoning_tokens_sum_min": min(reasoning_sums) if reasoning_sums else None,
            "reference_reasoning_tokens_sum_max": max(reasoning_sums) if reasoning_sums else None,
            "reference_reasoning_tokens_mean_per_ok": reference_reasoning_mean_per_ok,
            "reference_reasoning_tokens_mean_per_ok_min": min(reasoning_means_per_ok)
            if reasoning_means_per_ok
            else None,
            "reference_reasoning_tokens_mean_per_ok_max": max(reasoning_means_per_ok)
            if reasoning_means_per_ok
            else None,
            "reasoning_depth_class": class_name,
            "behavior_signatures": behavior_signatures,
            "support_endpoint_count": len(endpoint_refs),
            "support_endpoints": selected_endpoints,
        }
        class_index[class_name].append(model_group)

    runtime_probes = _runtime_probe_configs(probes)
    return {
        "schema_version": 1,
        "built_at": utc_now(),
        "stage": "reasoning_depth_fingerprint",
        "metric": "completion_tokens_and_reasoning_tokens",
        "probes": runtime_probes,
        "policy": {
            "purpose": "reasoning_depth is only an auxiliary signal for reasoning-specialized siblings vs chat siblings",
            "reasoning_like_threshold": float(reasoning_like_threshold),
            "class_labels": ["chat_like", "reasoning_like"],
        },
        "results_root": str(results_root),
        "models_path": str(models_path),
        "entry_count": len(entries),
        "endpoint_reference_count": sum(len(entry["endpoint_references"]) for entry in entries),
        "entries": sorted(entries, key=lambda item: item["model_group"]),
        "model_group_index": dict(sorted(model_group_index.items(), key=lambda item: item[0])),
        "class_index": {key: sorted(values) for key, values in sorted(class_index.items())},
        "skipped_endpoint_count": len(skipped_endpoints),
        "skipped_endpoints": skipped_endpoints,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the reasoning-depth fingerprint database.")
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--models-path", default=str(DEFAULT_MODELS_PATH))
    parser.add_argument("--probe", default=str(DEFAULT_PROBE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--reasoning-like-threshold", type=float, default=700.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    database = build_database(
        results_root=Path(args.results_root).resolve(),
        models_path=Path(args.models_path).resolve(),
        probe_path=Path(args.probe).resolve(),
        reasoning_like_threshold=float(args.reasoning_like_threshold),
    )
    output = Path(args.output).resolve()
    write_json(output, database)
    print(
        json.dumps(
            {
                "output": str(output),
                "entry_count": database["entry_count"],
                "endpoint_reference_count": database["endpoint_reference_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

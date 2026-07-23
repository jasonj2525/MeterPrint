#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


LAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = LAB_ROOT.parent
METERPRINT_ROOT = WORKSPACE_ROOT / "MeterPrint"
if str(METERPRINT_ROOT) not in sys.path:
    sys.path.insert(0, str(METERPRINT_ROOT))

from runtime_utils import DEFAULT_MODELS_PATH, _canonical_model_group, parse_model_groups, read_jsonl, write_json  # noqa: E402


DEFAULT_RESULTS_ROOT = LAB_ROOT / "results" / "api_behavior_fingerprint"
DEFAULT_PROBE = LAB_ROOT / "data" / "api_behavior_probe" / "api_behavior_probe.jsonl"
DEFAULT_OUTPUT = METERPRINT_ROOT / "api_behavior_fingerprint" / "database" / "api_behavior_db.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_model_group_index(path: Path) -> Dict[str, List[str]]:
    parsed = parse_model_groups(path)
    index: Dict[str, List[str]] = {}
    for endpoint, groups in parsed.items():
        canonical = [_canonical_model_group(str(group)) for group in groups if str(group).strip()]
        canonical = [group for group in canonical if group]
        if canonical:
            index[str(endpoint)] = sorted(set(canonical))
    return index


def stable_status(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    values = [
        str(record.get("signature") or "")
        for record in records
        if str(record.get("signature") or "") and str(record.get("error_class") or "") != "transient"
    ]
    counts = Counter(values)
    if not counts:
        return {
            "stable_status": "no_data",
            "support_count": 0,
            "repeat_count": len(records),
            "transient_count": sum(1 for record in records if record.get("error_class") == "transient"),
            "distribution": {},
        }
    status, support = counts.most_common(1)[0]
    if support < 2 and len(records) >= 3:
        status = "unstable"
    return {
        "stable_status": status,
        "support_count": int(support),
        "repeat_count": len(records),
        "transient_count": sum(1 for record in records if record.get("error_class") == "transient"),
        "distribution": dict(sorted(counts.items())),
    }


def endpoint_signature(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_variant: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        variant_id = str(record.get("variant_id") or "").strip()
        if variant_id:
            by_variant[variant_id].append(record)
    return {variant: stable_status(items) for variant, items in sorted(by_variant.items())}


def merge_signatures(endpoint_refs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    values_by_variant: Dict[str, List[str]] = defaultdict(list)
    for ref in endpoint_refs:
        signature = ref.get("signature") if isinstance(ref.get("signature"), dict) else {}
        for variant, payload in signature.items():
            if not isinstance(payload, dict):
                continue
            status = str(payload.get("stable_status") or "").strip()
            if status:
                values_by_variant[str(variant)].append(status)
    result: Dict[str, Dict[str, Any]] = {}
    for variant, values in sorted(values_by_variant.items()):
        counts = Counter(values)
        status, support = counts.most_common(1)[0]
        result[variant] = {
            "stable_status": status,
            "endpoint_support_count": int(support),
            "endpoint_count": len(values),
            "distribution": dict(sorted(counts.items())),
        }
    return result


def build_database(*, results_root: Path, models_path: Path, probe_path: Path) -> Dict[str, Any]:
    probes = read_jsonl(probe_path)
    model_group_index = load_model_group_index(models_path)
    support: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    skipped: List[Dict[str, Any]] = []

    record_paths = []
    direct_records = results_root / "records.jsonl"
    if direct_records.is_file():
        record_paths.append(direct_records)
    record_paths.extend(sorted(results_root.glob("*/records.jsonl")))

    for records_path in record_paths:
        rows = read_jsonl(records_path)
        by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in rows:
            model = str(row.get("model") or row.get("requested_model") or "").strip()
            if model:
                by_model[model].append(row)
        for endpoint, records in sorted(by_model.items()):
            if endpoint not in model_group_index:
                skipped.append({"endpoint": endpoint, "reason": "not_in_models_path", "source": str(records_path)})
                continue
            ref = {
                "endpoint": endpoint,
                "signature": endpoint_signature(records),
                "record_count": len(records),
                "source": str(records_path),
            }
            for model_group in model_group_index[endpoint]:
                item = dict(ref)
                item["model_group"] = model_group
                item["canonical_model_name"] = model_group
                support[model_group].append(item)

    entries: List[Dict[str, Any]] = []
    model_group_index_out: Dict[str, Dict[str, Any]] = {}
    for model_group, endpoint_refs in sorted(support.items()):
        reference_signature = merge_signatures(endpoint_refs)
        endpoints = sorted(str(item["endpoint"]) for item in endpoint_refs)
        entry = {
            "model_group": model_group,
            "canonical_model_name": model_group,
            "reference_signature": reference_signature,
            "support_endpoint_count": len(endpoint_refs),
            "support_endpoints": endpoints,
            "endpoint_references": sorted(endpoint_refs, key=lambda item: str(item["endpoint"])),
        }
        entries.append(entry)
        model_group_index_out[model_group] = {
            "canonical_model_name": model_group,
            "reference_signature": reference_signature,
            "support_endpoint_count": len(endpoint_refs),
            "support_endpoints": endpoints,
        }

    return {
        "schema_version": 1,
        "built_at": utc_now(),
        "stage": "api_behavior_fingerprint",
        "probes": probes,
        "policy": {
            "purpose": "API request-level behavior evidence; use as weak sibling-disambiguation or route/wrapper evidence, not as a standalone identity proof",
            "observed_error_classes": [
                "keep_unsupported",
                "thinking_budget_required",
                "thinking_enabled_unsupported",
                "unknown_parameter",
            ],
            "collection_failure_error_classes": ["http_error", "permission", "transient"],
        },
        "results_root": str(results_root),
        "models_path": str(models_path),
        "entry_count": len(entries),
        "endpoint_reference_count": sum(len(entry["endpoint_references"]) for entry in entries),
        "entries": entries,
        "model_group_index": dict(sorted(model_group_index_out.items())),
        "skipped_endpoint_count": len(skipped),
        "skipped_endpoints": skipped,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build API behavior fingerprint database.")
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--models-path", default=str(DEFAULT_MODELS_PATH))
    parser.add_argument("--probe", default=str(DEFAULT_PROBE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    database = build_database(
        results_root=Path(args.results_root).expanduser().resolve(),
        models_path=Path(args.models_path).expanduser().resolve(),
        probe_path=Path(args.probe).expanduser().resolve(),
    )
    output = Path(args.output).expanduser().resolve()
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

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


LAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = LAB_ROOT.parent
MIDE_ROOT = WORKSPACE_ROOT / "MeterPrint"
DEFAULT_RESULTS_ROOT = WORKSPACE_ROOT / "fingerprint_lab" / "results" / "simple_probe_language_fingerprint"
DEFAULT_PROBE_SET = MIDE_ROOT / "data" / "probes" / "language" / "simple_en_zh_prompt_pair_1.jsonl"
DEFAULT_MODELS_PATH = MIDE_ROOT / "llm_config" / "models.txt"
DEFAULT_OUTPUT = MIDE_ROOT / "token_fingerprint" / "database" / "fingerprint_db.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = line.strip()
            if payload:
                rows.append(json.loads(payload))
    return rows


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_probe_ids(path: Path) -> List[str]:
    probe_ids: List[str] = []
    for index, row in enumerate(read_jsonl(path), start=1):
        probe_ids.append(str(row.get("id") or f"probe_{index:03d}"))
    return probe_ids


def _canonical_model_group(model_group: str) -> str:
    value = model_group.strip().removeprefix("gateway/").strip("/")
    parts = [part for part in value.split("/") if part]
    if len(parts) >= 3 and parts[0] == parts[1]:
        value = f"{parts[0]}/{'/'.join(parts[2:])}"
        parts = [part for part in value.split("/") if part]
    if len(parts) >= 3 and parts[1] in {
        "anthropic",
        "deepseek",
        "google",
        "minimax",
        "moonshot",
        "moonshotai",
        "openai",
        "qwen",
        "xiaomi",
        "z-ai",
    }:
        value = "/".join(parts[1:])
    elif len(parts) >= 2 and parts[0] == "amazon":
        rest = "/".join(parts[1:])
        value = rest if rest.startswith("anthropic/") else f"anthropic/{rest}"
    elif len(parts) >= 2 and parts[0] in {
        "alibaba",
        "aliyun",
        "bigmodel",
        "supplier-f8a1",
        "supplier-714a",
        "supplier-f690",
        "volcengine",
    }:
        value = "/".join(parts[1:])
    value = re.sub(r"(claude-(?:haiku|opus|sonnet))-([0-9]+)-([0-9]+)$", r"\1-\2.\3", value)
    value = re.sub(r"(anthropic/claude-(?:haiku|opus|sonnet))-([0-9]+)-([0-9]+)$", r"\1-\2.\3", value)
    return value


def _trusted_model_group(endpoint: str) -> str:
    return _canonical_model_group(endpoint)


def parse_model_groups(path: Path) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = defaultdict(list)
    current_group = ""
    section = ""
    if not path.is_file():
        return {}

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            comment = line.lstrip("#").strip()
            normalised = comment.lower().replace("_", "-").replace(" ", "-")
            if normalised == "models-multi":
                section = "multi"
                current_group = ""
            elif normalised == "models-trusted":
                section = "trusted"
                current_group = ""
            elif section == "multi" or not section:
                current_group = _canonical_model_group(comment)
            continue
        group = _trusted_model_group(line) if section == "trusted" else (current_group or _canonical_model_group(line))
        if group not in groups[line]:
            groups[line].append(group)
    return dict(groups)


def parse_model_allowlist(path: Path) -> set[str]:
    allowed: set[str] = set()
    if not path.is_file():
        return allowed

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        allowed.add(line)
        allowed.add(line.removeprefix("gateway/"))
    return allowed


def load_latest_records(path: Path) -> List[Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    for record in read_jsonl(path):
        key = str(record.get("record_key") or f"{record.get('pair_index')}:{record.get('language')}")
        latest[key] = record
    return list(latest.values())


def _int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _records_for_language(records: Iterable[Dict[str, Any]], language: str) -> List[Dict[str, Any]]:
    selected = [
        record
        for record in records
        if record.get("status") == "ok" and str(record.get("language")) == language
    ]
    return sorted(selected, key=lambda item: int(item.get("pair_index") or 0))


def _vector(records: List[Dict[str, Any]], key: str) -> Optional[List[int]]:
    values: List[int] = []
    for record in records:
        value = _int_or_none(record.get(key))
        if value is None:
            return None
        values.append(value)
    return values


def _endpoint_label(records: List[Dict[str, Any]], fallback: str) -> str:
    for record in records:
        value = str(record.get("endpoint_label") or "").strip()
        if value:
            return value
    return fallback


def _canonical_endpoint_label(endpoint_label: str, requested_model: str) -> str:
    if endpoint_label.startswith("gateway/") and requested_model:
        return requested_model
    return endpoint_label


def _requested_model(records: List[Dict[str, Any]], fallback: str) -> str:
    for record in records:
        value = str(record.get("requested_model") or "").strip()
        if value:
            return value
    if fallback.startswith("gateway/"):
        return fallback.removeprefix("gateway/")
    return fallback


def _model_groups_for(requested_model: str, endpoint_label: str, group_map: Dict[str, List[str]]) -> List[str]:
    candidates = [
        requested_model,
        endpoint_label,
        endpoint_label.removeprefix("gateway/"),
    ]
    groups: List[str] = []
    for candidate in candidates:
        for group in group_map.get(candidate, []):
            canonical_group = _canonical_model_group(group)
            if canonical_group not in groups:
                groups.append(canonical_group)
    if not groups:
        groups.append(_canonical_model_group(requested_model or endpoint_label))
    return groups


def _entry_in_allowlist(entry: Dict[str, Any], allowed_endpoints: set[str]) -> bool:
    if not allowed_endpoints:
        return True
    candidates = {
        str(entry.get("endpoint_label") or ""),
        str(entry.get("raw_endpoint_label") or ""),
        str(entry.get("requested_model") or ""),
    }
    candidates |= {candidate.removeprefix("gateway/") for candidate in candidates}
    return bool(candidates & allowed_endpoints)


def build_fingerprint_from_records(
    *,
    records: List[Dict[str, Any]],
    source_label: str,
    probe_set_id: str,
    sample_count: int,
    group_map: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    group_map = group_map or {}
    english = _records_for_language(records, "english")
    chinese = _records_for_language(records, "chinese")
    if len(english) != sample_count or len(chinese) != sample_count:
        return None, f"incomplete records: english={len(english)} chinese={len(chinese)} expected={sample_count}"

    en_prompt = _vector(english, "prompt_tokens")
    zh_prompt = _vector(chinese, "prompt_tokens")
    if en_prompt is None or zh_prompt is None:
        return None, "missing prompt_tokens"

    raw_endpoint_label = _endpoint_label(records, source_label)
    requested_model = _requested_model(records, raw_endpoint_label)
    endpoint_label = _canonical_endpoint_label(raw_endpoint_label, requested_model)
    model_groups = _model_groups_for(requested_model, endpoint_label, group_map)

    en_prompt_total = sum(en_prompt)
    zh_prompt_total = sum(zh_prompt)
    if en_prompt_total <= 0:
        return None, "english prompt token total is zero"

    ratio = zh_prompt_total / en_prompt_total
    ratio_key = f"{ratio:.4f}"
    returned_models = sorted(
        {
            str(record.get("returned_model"))
            for record in records
            if record.get("returned_model") is not None
        }
    )

    return {
        "endpoint_label": endpoint_label,
        "raw_endpoint_label": raw_endpoint_label,
        "provider": str(records[0].get("provider") or ""),
        "requested_model": requested_model,
        "returned_models": returned_models,
        "model_groups": model_groups,
        "primary_model_group": model_groups[0],
        "probe_set_id": probe_set_id,
        "sample_count": sample_count,
        "source": source_label,
        "language_ratio_fingerprint": ratio_key,
        "language_ratio_value": round(ratio, 8),
        "quality_flags": ["complete"],
    }, None


def _build_language_ratio_index(entries: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        ratio_key = str(entry["language_ratio_fingerprint"])
        bucket = index.setdefault(
            ratio_key,
            {
                "endpoint_labels": [],
                "model_groups": [],
            },
        )
        bucket["endpoint_labels"].append(entry["endpoint_label"])
        for group in entry["model_groups"]:
            if group not in bucket["model_groups"]:
                bucket["model_groups"].append(group)

    for bucket in index.values():
        bucket["endpoint_labels"] = sorted(bucket["endpoint_labels"])
        bucket["model_groups"] = sorted(bucket["model_groups"])
    return dict(sorted(index.items(), key=lambda item: item[0]))


def _supplier_from_endpoint_label(endpoint_label: str) -> str:
    value = endpoint_label.removeprefix("gateway/").strip("/")
    if "/" in value:
        return value.split("/", 1)[0]
    return value or endpoint_label


def _annotated_entries(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    support: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for entry in entries:
        key = (str(entry["primary_model_group"]), str(entry["language_ratio_fingerprint"]))
        bucket = support.setdefault(key, {"endpoint_labels": [], "suppliers": set()})
        bucket["endpoint_labels"].append(entry["endpoint_label"])
        bucket["suppliers"].add(_supplier_from_endpoint_label(str(entry["endpoint_label"])))

    for entry in entries:
        key = (str(entry["primary_model_group"]), str(entry["language_ratio_fingerprint"]))
        bucket = support[key]
        supplier_count = len(bucket["suppliers"])
        endpoint_count = len(bucket["endpoint_labels"])
        flags = set(entry.get("quality_flags", [])) | {"models_txt_allowlist"}
        if supplier_count >= 2:
            flags.add("verified_group_ratio")
        entry["quality_flags"] = sorted(flags)
        entry["verification"] = {
            "method": "models_txt_allowlist",
            "primary_model_group": entry["primary_model_group"],
            "language_ratio_fingerprint": entry["language_ratio_fingerprint"],
            "support_endpoint_count": endpoint_count,
            "support_supplier_count": supplier_count,
            "support_endpoints": sorted(bucket["endpoint_labels"]),
            "support_suppliers": sorted(bucket["suppliers"]),
        }
    return entries


def _compact_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    verification = entry.get("verification") if isinstance(entry.get("verification"), dict) else {}
    canonical_model_name = str(entry["primary_model_group"])
    return {
        "endpoint": str(entry["endpoint_label"]),
        "model_group": canonical_model_name,
        "canonical_model_name": canonical_model_name,
        "language_fingerprint": str(entry["language_ratio_fingerprint"]),
        "support_supplier_count": int(verification.get("support_supplier_count") or 0),
        "support_endpoints": list(verification.get("support_endpoints") or []),
    }


def build_database(
    *,
    results_root: Path,
    probe_set_path: Path,
    models_path: Path,
) -> Dict[str, Any]:
    probe_ids = load_probe_ids(probe_set_path)
    sample_count = len(probe_ids)
    group_map = parse_model_groups(models_path)
    allowed_endpoints = parse_model_allowlist(models_path)

    candidate_entries: List[Dict[str, Any]] = []
    for records_path in sorted(results_root.glob("*/prompt_token_counts.jsonl")):
        source_label = records_path.parent.name
        records = load_latest_records(records_path)
        entry, _reason = build_fingerprint_from_records(
            records=records,
            source_label=source_label,
            probe_set_id=probe_set_path.stem,
            sample_count=sample_count,
            group_map=group_map,
        )
        if entry is None:
            continue
        if not _entry_in_allowlist(entry, allowed_endpoints):
            continue
        candidate_entries.append(entry)

    entries = _annotated_entries(candidate_entries)
    for index, entry in enumerate(entries):
        entry["_entry_index"] = index

    ratio_index = _build_language_ratio_index(entries)
    compact_entries = [_compact_entry(entry) for entry in entries]

    return {
        "schema_version": 3,
        "built_at": utc_now(),
        "stage": "language_fingerprint",
        "probe_set": {
            "id": probe_set_path.stem,
            "sample_count": sample_count,
        },
        "policy": {
            "source": "models.txt allowlist",
            "models_multi": "grouped by comment labels",
            "models_trusted": "single trusted endpoints are included",
        },
        "entry_count": len(entries),
        "entries": compact_entries,
        "language_ratio_index": ratio_index,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the language fingerprint database.")
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--probe-set", default=str(DEFAULT_PROBE_SET))
    parser.add_argument("--models-path", default=str(DEFAULT_MODELS_PATH))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    database = build_database(
        results_root=Path(args.results_root).resolve(),
        probe_set_path=Path(args.probe_set).resolve(),
        models_path=Path(args.models_path).resolve(),
    )
    output_path = Path(args.output).resolve()
    write_json(output_path, database)
    print(
        json.dumps(
            {
                "output": str(output_path),
                "entry_count": database["entry_count"],
                "ratio_count": len(database["language_ratio_index"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

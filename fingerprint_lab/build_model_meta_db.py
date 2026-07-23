#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

LAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = LAB_ROOT.parent
METERPRINT_ROOT = WORKSPACE_ROOT / "MeterPrint"
if str(METERPRINT_ROOT) not in sys.path:
    sys.path.insert(0, str(METERPRINT_ROOT))

from model_meta_fingerprint.model_meta_infer import (  # noqa: E402
    bucket_reference_tokens,
    claim_key,
    context_bucket,
    extract_context_limit_claim,
    extract_cutoff_date,
    extract_self_claim,
)
from runtime_utils import (  # noqa: E402
    DEFAULT_MODELS_PATH,
    _canonical_model_group,
    parse_model_groups,
    read_jsonl,
    write_json,
)

DEFAULT_RESULTS_ROOT = LAB_ROOT / "results" / "model_meta_fingerprint"
DEFAULT_PROBE = LAB_ROOT / "data" / "model_meta_probe" / "model_meta_probe.jsonl"
DEFAULT_OUTPUT = METERPRINT_ROOT / "model_meta_fingerprint" / "database" / "model_meta_db.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_probes(path: Path) -> List[Dict[str, Any]]:
    rows = read_jsonl(path)
    if not rows:
        raise SystemExit(f"Model-meta probes are empty: {path}")
    probes: List[Dict[str, Any]] = []
    for row in rows:
        probe_id = str(row.get("probe_id") or "").strip()
        probe_key = str(row.get("probe_key") or "").strip()
        kind = str(row.get("kind") or "").strip()
        prompt = str(row.get("prompt") or "").strip()
        if not probe_id or not probe_key or not kind or not prompt:
            raise SystemExit(f"Model-meta probe rows must include probe_id, probe_key, kind, prompt: {path}")
        if kind not in {"self_claim", "context_limit", "cutoff_date"}:
            raise SystemExit(f"Unsupported model-meta kind={kind!r}: {probe_id}")
        probes.append({"probe_id": probe_id, "probe_key": probe_key, "kind": kind, "prompt": prompt})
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


def _latest_probe_responses(path: Path, probe_ids: Iterable[str]) -> List[Dict[str, Any]]:
    wanted = {str(probe_id) for probe_id in probe_ids}
    latest: Dict[str, Dict[str, Any]] = {}
    for record in read_jsonl(path):
        probe_id = str(record.get("probe_id") or "")
        if probe_id in wanted:
            latest[probe_id] = record
    return [latest[probe_id] for probe_id in sorted(latest)]


def _parse_response(kind: str, raw_answer: str) -> Optional[str]:
    if kind == "self_claim":
        claim = extract_self_claim(raw_answer)
        return claim_key(claim) if claim else None
    if kind == "context_limit":
        return context_bucket(extract_context_limit_claim(raw_answer))
    if kind == "cutoff_date":
        return extract_cutoff_date(raw_answer)
    return None


def _majority(values: List[str], *, min_count: int = 2) -> Optional[Tuple[str, int, Dict[str, int]]]:
    counts = Counter(values)
    if not counts:
        return None
    value, count = counts.most_common(1)[0]
    tied = [item for item, item_count in counts.items() if item_count == count]
    if count < min_count or len(tied) > 1:
        return None
    return value, count, dict(sorted(counts.items()))


def _endpoint_reference(
    *,
    endpoint: str,
    responses: List[Dict[str, Any]],
    probes_by_id: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    values_by_kind: Dict[str, List[str]] = defaultdict(list)
    raw_by_kind: Dict[str, List[str]] = defaultdict(list)
    for response in responses:
        if response.get("status") != "ok":
            continue
        probe = probes_by_id.get(str(response.get("probe_id") or ""))
        if not probe:
            continue
        kind = str(probe["kind"])
        raw_answer = str(response.get("content") or "").strip()
        raw_by_kind[kind].append(raw_answer)
        parsed = _parse_response(kind, raw_answer)
        if parsed:
            values_by_kind[kind].append(str(parsed))

    fields: Dict[str, Any] = {}
    counts: Dict[str, Dict[str, int]] = {}
    support_counts: Dict[str, int] = {}
    for kind in ("self_claim", "context_limit", "cutoff_date"):
        majority = _majority(values_by_kind.get(kind, []), min_count=2)
        if majority is None:
            continue
        value, support_count, value_counts = majority
        counts[kind] = value_counts
        support_counts[kind] = support_count
        fields[kind] = value

    if not fields:
        return None

    reference: Dict[str, Any] = {
        "endpoint": endpoint,
        "counts": counts,
        "support_counts": support_counts,
        "raw_answers_by_kind": {key: values for key, values in sorted(raw_by_kind.items())},
    }
    if fields.get("self_claim"):
        claim_key_value = str(fields["self_claim"])
        claim_text = next(
            (
                extract_self_claim(raw)
                for raw in raw_by_kind.get("self_claim", [])
                if extract_self_claim(raw) and claim_key(extract_self_claim(raw) or "") == claim_key_value
            ),
            claim_key_value,
        )
        reference["reference_self_claim_key"] = claim_key_value
        reference["reference_self_claim"] = claim_text
    if fields.get("context_limit"):
        bucket = str(fields["context_limit"])
        reference["reference_context_bucket"] = bucket
        reference["bucket_reference_tokens"] = bucket_reference_tokens(bucket)
    if fields.get("cutoff_date"):
        reference["reference_cutoff_date"] = str(fields["cutoff_date"])
    return reference


def _select_group_field(endpoint_refs: List[Dict[str, Any]], key: str) -> Optional[Tuple[str, str, List[Dict[str, Any]]]]:
    values = [str(item.get(key) or "") for item in endpoint_refs if str(item.get(key) or "").strip()]
    majority = _majority(values, min_count=1)
    if majority is None:
        return None
    value, count, _ = majority
    selected_refs = [item for item in endpoint_refs if str(item.get(key) or "") == value]
    policy = "multi_endpoint_majority" if count >= 2 else "single_endpoint"
    return value, policy, selected_refs


def build_database(
    *,
    results_root: Path,
    models_path: Path,
    probe_path: Path,
) -> Dict[str, Any]:
    probes = load_probes(probe_path)
    probe_ids = [str(probe["probe_id"]) for probe in probes]
    probes_by_id = {str(probe["probe_id"]): probe for probe in probes}
    model_group_index_by_endpoint = load_model_group_index(models_path)

    support: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    skipped_endpoints: List[Dict[str, Any]] = []
    for responses_path in sorted(results_root.glob("*/responses.jsonl")):
        responses = _latest_probe_responses(responses_path, probe_ids)
        if not responses:
            continue
        endpoint = str(responses[0].get("model") or "").strip()
        if not endpoint or endpoint not in model_group_index_by_endpoint:
            skipped_endpoints.append({"endpoint": endpoint, "reason": "not_in_models_path"})
            continue
        endpoint_ref = _endpoint_reference(endpoint=endpoint, responses=responses, probes_by_id=probes_by_id)
        if endpoint_ref is None:
            skipped_endpoints.append({"endpoint": endpoint, "reason": "no_stable_model_meta"})
            continue
        for model_group in model_group_index_by_endpoint.get(endpoint, []):
            item = dict(endpoint_ref)
            item["model_group"] = str(model_group)
            support[str(model_group)].append(item)

    entries: List[Dict[str, Any]] = []
    model_group_index: Dict[str, Dict[str, Any]] = {}
    self_claim_index: Dict[str, List[str]] = defaultdict(list)
    context_bucket_index: Dict[str, List[str]] = defaultdict(list)
    cutoff_date_index: Dict[str, List[str]] = defaultdict(list)

    for model_group, endpoint_refs in sorted(support.items()):
        self_claim = _select_group_field(endpoint_refs, "reference_self_claim_key")
        context_limit = _select_group_field(endpoint_refs, "reference_context_bucket")
        cutoff_date = _select_group_field(endpoint_refs, "reference_cutoff_date")
        if not any([self_claim, context_limit, cutoff_date]):
            continue

        entry: Dict[str, Any] = {
            "model_group": model_group,
            "canonical_model_name": model_group,
            "support_endpoints": sorted({str(item["endpoint"]) for item in endpoint_refs}),
            "support_endpoint_count": len({str(item["endpoint"]) for item in endpoint_refs}),
            "endpoint_references": sorted(endpoint_refs, key=lambda item: str(item["endpoint"])),
        }
        index_item: Dict[str, Any] = {
            "canonical_model_name": model_group,
            "support_endpoints": entry["support_endpoints"],
            "support_endpoint_count": entry["support_endpoint_count"],
        }
        if self_claim:
            value, policy, selected_refs = self_claim
            entry["reference_self_claim_key"] = value
            entry["reference_self_claim"] = next(
                (str(item.get("reference_self_claim")) for item in selected_refs if item.get("reference_self_claim")),
                value,
            )
            entry["self_claim_support_policy"] = policy
            index_item["reference_self_claim_key"] = value
            index_item["reference_self_claim"] = entry["reference_self_claim"]
            self_claim_index[value].append(model_group)
        if context_limit:
            value, policy, _ = context_limit
            entry["reference_context_bucket"] = value
            entry["bucket_reference_tokens"] = bucket_reference_tokens(value)
            entry["context_limit_support_policy"] = policy
            index_item["reference_context_bucket"] = value
            index_item["bucket_reference_tokens"] = entry["bucket_reference_tokens"]
            context_bucket_index[value].append(model_group)
        if cutoff_date:
            value, policy, _ = cutoff_date
            entry["reference_cutoff_date"] = value
            entry["cutoff_date_support_policy"] = policy
            index_item["reference_cutoff_date"] = value
            cutoff_date_index[value].append(model_group)
        entries.append(entry)
        model_group_index[model_group] = index_item

    return {
        "schema_version": 1,
        "built_at": utc_now(),
        "stage": "model_meta_fingerprint",
        "probes": probes,
        "policy": {
            "definition": "model_meta groups model self-report, self-reported context limit, and self-reported knowledge cutoff date",
            "version_mapping": "each endpoint is assigned to its version from models.txt, independent of language buckets",
            "field_majority": "each field is selected independently; missing or unstable fields do not exclude other stable fields",
            "usage": "weak model metadata signal for candidate reranking, not standalone proof",
        },
        "entry_count": len(entries),
        "entries": sorted(entries, key=lambda item: item["model_group"]),
        "model_group_index": dict(sorted(model_group_index.items(), key=lambda item: item[0])),
        "self_claim_index": {key: sorted(values) for key, values in sorted(self_claim_index.items())},
        "context_bucket_index": {key: sorted(values) for key, values in sorted(context_bucket_index.items())},
        "cutoff_date_index": {key: sorted(values) for key, values in sorted(cutoff_date_index.items())},
        "skipped_endpoint_count": len(skipped_endpoints),
        "skipped_endpoints": skipped_endpoints,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the model-meta fingerprint database.")
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--models-path", default=str(DEFAULT_MODELS_PATH))
    parser.add_argument("--probe", default=str(DEFAULT_PROBE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    database = build_database(
        results_root=Path(args.results_root).resolve(),
        models_path=Path(args.models_path).resolve(),
        probe_path=Path(args.probe).resolve(),
    )
    output = Path(args.output).resolve()
    write_json(output, database)
    print(json.dumps({"output": str(output), "entry_count": database["entry_count"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

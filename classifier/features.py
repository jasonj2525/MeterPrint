from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


ACTIVE_USAGE_CATEGORIES = (
    "language",
    "factual_knowledge",
    "model_meta",
    "api_behavior",
    "reasoning_depth",
)


FEATURE_NAMES = [
    "factual_in_candidates",
    "factual_matched_count",
    "factual_compared_count",
    "factual_match_fraction",
    "factual_rank",
    "meta_self_claim_match",
    "meta_context_match",
    "meta_cutoff_match",
    "meta_score",
    "meta_claim_generic",
    "meta_claim_out_of_pool",
    "meta_missing_count",
    "reasoning_completion_mean_distance",
    "reasoning_reasoning_mean_distance",
    "reasoning_behavior_match_count",
    "reasoning_behavior_mismatch_count",
    "reasoning_rank",
    "reasoning_distance_gap",
    "reasoning_missing",
    "usage_distance",
    "usage_rank",
    "usage_language_rank",
    "usage_distance_gap",
    "usage_compared_metric_count",
    "usage_reasoning_depth_completion_distance",
    "usage_factual_completion_distance",
    "usage_missing_category_count",
    "api_signature_match",
    "api_distance",
    "api_matched_variant_fraction",
    "api_error_status_count",
    "api_repeat_agreement",
    "candidate_reference_endpoint_count",
    "candidate_reference_supplier_count",
    "candidate_reference_missing",
]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                payload = json.loads(text)
                if isinstance(payload, dict):
                    rows.append(payload)
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _num(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            return float(value)
    return default


def _log1p(value: Any) -> float:
    return math.log1p(max(0.0, _num(value)))


def _flag(value: Any) -> float:
    return 1.0 if value is True else 0.0


def _safe_fraction(numerator: Any, denominator: Any) -> float:
    den = _num(denominator)
    if den <= 0:
        return 0.0
    return _num(numerator) / den


def _rank_map(items: Any, key: str = "model") -> Dict[str, int]:
    ranks: Dict[str, int] = {}
    if not isinstance(items, list):
        return ranks
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        model = str(item.get(key) or "").strip()
        if model and model not in ranks:
            ranks[model] = index
    return ranks


def _item_map(items: Any, key: str = "model") -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not isinstance(items, list):
        return out
    for item in items:
        if not isinstance(item, dict):
            continue
        model = str(item.get(key) or "").strip()
        if model and model not in out:
            out[model] = item
    return out


def _inverse_rank(ranks: Dict[str, int], model: str) -> float:
    rank = ranks.get(model)
    if not rank or rank <= 0:
        return 0.0
    return 1.0 / float(rank)


def _minmax(values: List[float], value: float) -> float:
    if not values:
        return 0.0
    low = min(values)
    high = max(values)
    if high <= low:
        return 0.0
    return (value - low) / (high - low)


def load_reference_counts(path: Optional[Path]) -> Dict[str, Dict[str, float]]:
    if path is None or not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("entries") if isinstance(payload.get("entries"), list) else []
    counts: Dict[str, Dict[str, float]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model = str(entry.get("model_group") or entry.get("canonical_model_name") or "").strip()
        if not model:
            continue
        endpoints = entry.get("support_endpoints")
        endpoint_count = len(endpoints) if isinstance(endpoints, list) else 0
        counts[model] = {
            "endpoint_count": float(max(endpoint_count, _num(entry.get("support_endpoint_count")))),
            "supplier_count": _num(entry.get("support_supplier_count")),
        }
    return counts


def _claim_generic(model_meta: Dict[str, Any]) -> float:
    claim = model_meta.get("self_claim") if isinstance(model_meta.get("self_claim"), dict) else {}
    claim_key = str(claim.get("claim_key") or "").strip()
    claim_counts = claim.get("claim_counts") if isinstance(claim.get("claim_counts"), dict) else {}
    if claim_key:
        return 0.0
    return 1.0 if claim_counts else 0.0


def _claim_out_of_pool(model_meta: Dict[str, Any], language_candidates: set[str]) -> float:
    fields = model_meta.get("field_candidates") if isinstance(model_meta.get("field_candidates"), dict) else {}
    candidates = fields.get("self_claim") if isinstance(fields.get("self_claim"), list) else []
    mapped = {str(item).strip() for item in candidates if str(item).strip()}
    if not mapped:
        return 0.0
    return 1.0 if mapped.isdisjoint(language_candidates) else 0.0


def _meta_missing_count(model_meta: Dict[str, Any]) -> float:
    missing = 0
    self_claim = model_meta.get("self_claim") if isinstance(model_meta.get("self_claim"), dict) else {}
    context_limit = model_meta.get("context_limit") if isinstance(model_meta.get("context_limit"), dict) else {}
    cutoff_date = model_meta.get("cutoff_date") if isinstance(model_meta.get("cutoff_date"), dict) else {}
    if not self_claim.get("claim_key"):
        missing += 1
    if not context_limit.get("context_bucket"):
        missing += 1
    if not cutoff_date.get("cutoff_date"):
        missing += 1
    return float(missing)


def _usage_category_distance(item: Dict[str, Any], category: str, metric: str) -> float:
    distances = item.get("category_distances") if isinstance(item.get("category_distances"), dict) else {}
    payload = distances.get(category) if isinstance(distances.get(category), dict) else {}
    return _log1p(payload.get(metric))


def _usage_missing_category_count(item: Dict[str, Any]) -> float:
    distances = item.get("category_distances") if isinstance(item.get("category_distances"), dict) else {}
    return float(sum(1 for category in ACTIVE_USAGE_CATEGORIES if category not in distances))


def _api_status_stats(api_behavior: Dict[str, Any]) -> Tuple[float, float]:
    signature = api_behavior.get("observed_signature")
    if not isinstance(signature, dict):
        return 0.0, 0.0
    error_count = 0
    support_sum = 0.0
    repeat_sum = 0.0
    for payload in signature.values():
        if not isinstance(payload, dict):
            continue
        status = str(payload.get("stable_status") or "")
        if status and not status.startswith("ok"):
            error_count += 1
        support_sum += _num(payload.get("support_count"))
        repeat_sum += _num(payload.get("repeat_count"))
    return float(error_count), (support_sum / repeat_sum if repeat_sum > 0 else 0.0)


def _distance_gap_from_top_candidates(items: Any, model: str) -> float:
    if not isinstance(items, list):
        return 0.0
    clean: List[Tuple[str, float]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        candidate = str(item.get("model") or "").strip()
        if not candidate:
            continue
        distance = _num(item.get("mean_distance"), default=_num(item.get("distance")))
        clean.append((candidate, distance))
    for index, (candidate, distance) in enumerate(clean):
        if candidate != model:
            continue
        if index + 1 >= len(clean):
            return 0.0
        return max(0.0, clean[index + 1][1] - distance)
    return 0.0


def candidate_features(
    *,
    evidence: Dict[str, Any],
    row: Dict[str, Any],
    reference_counts: Dict[str, Dict[str, float]],
    model_meta_scores: List[float],
) -> Dict[str, float]:
    model = str(row.get("model") or "").strip()
    language = evidence.get("language_fingerprint") if isinstance(evidence.get("language_fingerprint"), dict) else {}
    language_candidates = set(
        str(item).strip()
        for item in (language.get("candidates") if isinstance(language.get("candidates"), list) else [])
        if str(item).strip()
    )
    factual = evidence.get("factual_knowledge") if isinstance(evidence.get("factual_knowledge"), dict) else {}
    model_meta = evidence.get("model_meta") if isinstance(evidence.get("model_meta"), dict) else {}
    reasoning = evidence.get("reasoning_depth") if isinstance(evidence.get("reasoning_depth"), dict) else {}
    usage = evidence.get("usage_behavior") if isinstance(evidence.get("usage_behavior"), dict) else {}
    api = evidence.get("api_behavior") if isinstance(evidence.get("api_behavior"), dict) else {}

    factual_ranks = _rank_map(factual.get("top_candidates"))
    reasoning_ranks = _rank_map(reasoning.get("top_candidates"))
    usage_ranks = _rank_map(usage.get("top_candidates"))
    usage_items = _item_map(usage.get("top_candidates"))
    api_items = _item_map(api.get("top_candidates"))

    usage_item = usage_items.get(model) or {}
    api_item = api_items.get(model) or {}
    api_error_count, api_repeat_agreement = _api_status_stats(api)
    reference = reference_counts.get(model) or {}

    factual_matched = _num(row.get("factual_knowledge_matched_answer_count"))
    factual_compared = _num(row.get("factual_knowledge_compared_answer_count"))
    api_matched = _num(api_item.get("matched_variant_count"))
    api_compared = _num(api_item.get("compared_variant_count"))

    values = {
        "factual_in_candidates": _flag(row.get("in_factual_knowledge_candidates")),
        "factual_matched_count": factual_matched,
        "factual_compared_count": factual_compared,
        "factual_match_fraction": _safe_fraction(factual_matched, factual_compared),
        "factual_rank": _inverse_rank(factual_ranks, model),
        "meta_self_claim_match": _flag(row.get("model_meta_self_claim_match")),
        "meta_context_match": _flag(row.get("model_meta_context_limit_match")),
        "meta_cutoff_match": _flag(row.get("model_meta_cutoff_date_match")),
        "meta_score": _minmax(model_meta_scores, _num(row.get("model_meta_score"))),
        "meta_claim_generic": _claim_generic(model_meta),
        "meta_claim_out_of_pool": _claim_out_of_pool(model_meta, language_candidates),
        "meta_missing_count": _meta_missing_count(model_meta),
        "reasoning_completion_mean_distance": _log1p(row.get("reasoning_depth_mean_distance")),
        "reasoning_reasoning_mean_distance": _log1p(row.get("reasoning_depth_reasoning_mean_distance")),
        "reasoning_behavior_match_count": _num(row.get("reasoning_depth_behavior_match_count")),
        "reasoning_behavior_mismatch_count": _num(row.get("reasoning_depth_behavior_mismatch_count")),
        "reasoning_rank": _inverse_rank(reasoning_ranks, model),
        "reasoning_distance_gap": _distance_gap_from_top_candidates(reasoning.get("top_candidates"), model),
        "reasoning_missing": 0.0 if row.get("in_reasoning_depth_candidates") is True else 1.0,
        "usage_distance": _log1p(row.get("usage_behavior_distance")),
        "usage_rank": _inverse_rank(usage_ranks, model),
        "usage_language_rank": _inverse_rank({model: int(row.get("usage_behavior_language_rank") or 0)} if row.get("usage_behavior_language_rank") else {}, model),
        "usage_distance_gap": _num(row.get("usage_behavior_language_distance_gap")),
        "usage_compared_metric_count": _num(row.get("usage_behavior_compared_metric_count")),
        "usage_reasoning_depth_completion_distance": _usage_category_distance(
            usage_item,
            "reasoning_depth",
            "completion_tokens_mean_per_ok",
        ),
        "usage_factual_completion_distance": _usage_category_distance(
            usage_item,
            "factual_knowledge",
            "completion_tokens_mean_per_ok",
        ),
        "usage_missing_category_count": _usage_missing_category_count(usage_item),
        "api_signature_match": _flag(api_item.get("exact_match")),
        "api_distance": _log1p(row.get("api_behavior_distance")),
        "api_matched_variant_fraction": _safe_fraction(api_matched, api_compared),
        "api_error_status_count": api_error_count,
        "api_repeat_agreement": api_repeat_agreement,
        "candidate_reference_endpoint_count": min(5.0, _num(reference.get("endpoint_count"))) / 5.0,
        "candidate_reference_supplier_count": min(5.0, _num(reference.get("supplier_count"))) / 5.0,
        "candidate_reference_missing": 0.0 if reference else 1.0,
    }
    return {name: float(values.get(name, 0.0)) for name in FEATURE_NAMES}


def build_candidate_groups(
    evidence_rows: List[Dict[str, Any]],
    *,
    reference_counts: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[Dict[str, Any]]:
    reference_counts = reference_counts or {}
    groups: List[Dict[str, Any]] = []
    for record in evidence_rows:
        evidence = record.get("evidence") if isinstance(record.get("evidence"), dict) else {}
        table = evidence.get("candidate_table") if isinstance(evidence.get("candidate_table"), list) else []
        candidates = [row for row in table if isinstance(row, dict) and str(row.get("model") or "").strip()]
        if not candidates:
            continue
        expected = {str(item).strip() for item in (record.get("expected_model_groups") or []) if str(item).strip()}
        model_meta_scores = [_num(row.get("model_meta_score")) for row in candidates]
        rows: List[Dict[str, Any]] = []
        for row in candidates:
            model = str(row.get("model") or "").strip()
            features = candidate_features(
                evidence=evidence,
                row=row,
                reference_counts=reference_counts,
                model_meta_scores=model_meta_scores,
            )
            rows.append(
                {
                    "model": model,
                    "label": 1 if model in expected else 0,
                    "features": features,
                }
            )
        if not any(row["label"] for row in rows):
            continue
        groups.append(
            {
                "source_id": record.get("source_id"),
                "endpoint": record.get("endpoint"),
                "expected_model_groups": sorted(expected),
                "rows": rows,
            }
        )
    return groups


def flatten_groups(groups: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for group_index, group in enumerate(groups):
        for row in group["rows"]:
            rows.append(
                {
                    "group_index": group_index,
                    "source_id": group.get("source_id"),
                    "endpoint": group.get("endpoint"),
                    "model": row["model"],
                    "label": row["label"],
                    **{f"feature:{name}": row["features"][name] for name in FEATURE_NAMES},
                }
            )
    return rows

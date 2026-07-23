from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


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


def _safe_unique(values: Any, *, limit: Optional[int] = None) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    if not isinstance(values, list):
        return out
    for value in values:
        item = str(value).strip()
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
        if limit is not None and len(out) >= limit:
            break
    return out


def _num(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else default
    return default


def _float_or_none(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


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


def _field_candidate_set(payload: Dict[str, Any], field: str) -> set[str]:
    field_candidates = payload.get("field_candidates") if isinstance(payload.get("field_candidates"), dict) else {}
    values = field_candidates.get(field) if isinstance(field_candidates, dict) else []
    if not isinstance(values, list):
        return set()
    return {str(value).strip() for value in values if str(value).strip()}


def language_candidate_pool(evidence: Dict[str, Any]) -> List[str]:
    language = evidence.get("language_fingerprint") if isinstance(evidence.get("language_fingerprint"), dict) else {}
    status = str(language.get("status") or "")
    if language.get("exact_match") is True or status == "nearest_match_due_to_possible_drift":
        return _safe_unique(language.get("candidates") if isinstance(language.get("candidates"), list) else [], limit=100)
    return []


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


def _usage_rank_fields(
    *,
    top_candidates: Any,
    language_set: set[str],
) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, Optional[float]]]:
    global_rank: Dict[str, int] = {}
    language_rank: Dict[str, int] = {}
    language_gap: Dict[str, Optional[float]] = {}
    language_items: List[Tuple[str, Optional[float]]] = []
    if isinstance(top_candidates, list):
        for index, item in enumerate(top_candidates, start=1):
            if not isinstance(item, dict):
                continue
            model = str(item.get("model") or "").strip()
            if not model:
                continue
            global_rank.setdefault(model, index)
            if model in language_set:
                language_items.append((model, _float_or_none(item.get("distance"))))
    for index, (model, distance) in enumerate(language_items, start=1):
        language_rank.setdefault(model, index)
        next_distance = None
        for _, candidate_distance in language_items[index:]:
            if candidate_distance is not None:
                next_distance = candidate_distance
                break
        if distance is not None and next_distance is not None:
            language_gap[model] = max(0.0, next_distance - distance)
    return global_rank, language_rank, language_gap


def build_raw_candidate_rows(evidence: Dict[str, Any]) -> List[Dict[str, Any]]:
    language = evidence.get("language_fingerprint") if isinstance(evidence.get("language_fingerprint"), dict) else {}
    factual = evidence.get("factual_knowledge") if isinstance(evidence.get("factual_knowledge"), dict) else {}
    model_meta = evidence.get("model_meta") if isinstance(evidence.get("model_meta"), dict) else {}
    reasoning_depth = evidence.get("reasoning_depth") if isinstance(evidence.get("reasoning_depth"), dict) else {}
    api_behavior = evidence.get("api_behavior") if isinstance(evidence.get("api_behavior"), dict) else {}
    usage_behavior = evidence.get("usage_behavior") if isinstance(evidence.get("usage_behavior"), dict) else {}

    language_candidates = language_candidate_pool(evidence)
    language_set = set(language_candidates)
    if not language_candidates:
        return []

    factual_candidates = _safe_unique(factual.get("candidates") if isinstance(factual.get("candidates"), list) else [])
    model_meta_candidates = _safe_unique(model_meta.get("candidates") if isinstance(model_meta.get("candidates"), list) else [])
    reasoning_candidates = _safe_unique(reasoning_depth.get("candidates") if isinstance(reasoning_depth.get("candidates"), list) else [])
    api_candidates = _safe_unique(api_behavior.get("candidates") if isinstance(api_behavior.get("candidates"), list) else [])
    api_exact_candidates = _safe_unique(
        api_behavior.get("exact_candidates") if isinstance(api_behavior.get("exact_candidates"), list) else []
    )
    usage_candidates = _safe_unique(usage_behavior.get("candidates") if isinstance(usage_behavior.get("candidates"), list) else [])

    factual_by_model = _item_map(factual.get("top_candidates"))
    model_meta_by_model = _item_map(model_meta.get("top_candidates"))
    reasoning_by_model = _item_map(reasoning_depth.get("top_candidates"))
    api_by_model = _item_map(api_behavior.get("top_candidates"))
    usage_top_candidates = usage_behavior.get("top_candidates") if isinstance(usage_behavior.get("top_candidates"), list) else []
    usage_by_model = _item_map(usage_top_candidates)

    factual_set = set(factual_candidates)
    model_meta_set = set(model_meta_candidates)
    model_meta_self_claim_set = _field_candidate_set(model_meta, "self_claim")
    model_meta_context_limit_set = _field_candidate_set(model_meta, "context_limit")
    model_meta_cutoff_date_set = _field_candidate_set(model_meta, "cutoff_date")
    reasoning_set = set(reasoning_candidates)
    api_set = set(api_candidates)
    api_exact_set = set(api_exact_candidates)
    usage_set = set(usage_candidates)

    factual_language_intersection = sorted(language_set & factual_set)
    model_meta_language_intersection = sorted(language_set & model_meta_set)
    model_meta_self_claim_language_intersection = sorted(language_set & model_meta_self_claim_set)
    model_meta_context_limit_language_intersection = sorted(language_set & model_meta_context_limit_set)
    model_meta_cutoff_date_language_intersection = sorted(language_set & model_meta_cutoff_date_set)
    reasoning_language_intersection = sorted(language_set & reasoning_set)
    api_language_intersection = sorted(language_set & api_set)
    usage_language_intersection = sorted(language_set & usage_set)
    usage_global_rank, usage_language_rank, usage_language_gap = _usage_rank_fields(
        top_candidates=usage_top_candidates,
        language_set=language_set,
    )

    rows: List[Dict[str, Any]] = []
    for model in language_candidates:
        row: Dict[str, Any] = {
            "model": model,
            "in_language_candidates": True,
            "language_exact_bucket": bool(language.get("exact_match") is True),
            "language_candidate_count": len(language_candidates),
        }

        if "factual_knowledge" in evidence:
            factual_item = factual_by_model.get(model) or {}
            row.update(
                {
                    "in_factual_knowledge_candidates": model in factual_set,
                    "factual_knowledge_matched_answer_count": int(factual_item.get("matched_answer_count") or 0),
                    "factual_knowledge_compared_answer_count": int(factual_item.get("compared_answer_count") or 0),
                    "factual_knowledge_language_intersection_unique": bool(
                        model in factual_set and len(factual_language_intersection) == 1
                    ),
                    "factual_knowledge_language_intersection_count": len(factual_language_intersection),
                }
            )

        if "model_meta" in evidence:
            model_meta_item = model_meta_by_model.get(model) or {}
            model_meta_score = _num(model_meta_item.get("score"))
            self_claim_match = bool(model_meta_item.get("self_claim_match")) or model in model_meta_self_claim_set
            context_match = bool(model_meta_item.get("context_limit_match")) or model in model_meta_context_limit_set
            cutoff_match = bool(model_meta_item.get("cutoff_date_match")) or model in model_meta_cutoff_date_set
            row.update(
                {
                    "in_model_meta_candidates": model in model_meta_set,
                    "model_meta_score": round(model_meta_score, 4),
                    "model_meta_self_claim_match": bool(self_claim_match),
                    "model_meta_self_claim_language_intersection_unique": bool(
                        self_claim_match and len(model_meta_self_claim_language_intersection) == 1
                    ),
                    "model_meta_self_claim_language_intersection_count": len(model_meta_self_claim_language_intersection),
                    "model_meta_context_limit_match": bool(context_match),
                    "model_meta_context_limit_language_intersection_unique": bool(
                        context_match and len(model_meta_context_limit_language_intersection) == 1
                    ),
                    "model_meta_context_limit_language_intersection_count": len(
                        model_meta_context_limit_language_intersection
                    ),
                    "model_meta_cutoff_date_match": bool(cutoff_match),
                    "model_meta_cutoff_date_language_intersection_unique": bool(
                        cutoff_match and len(model_meta_cutoff_date_language_intersection) == 1
                    ),
                    "model_meta_cutoff_date_language_intersection_count": len(
                        model_meta_cutoff_date_language_intersection
                    ),
                    "model_meta_language_intersection_unique": bool(
                        model in model_meta_set and len(model_meta_language_intersection) == 1
                    ),
                    "model_meta_language_intersection_count": len(model_meta_language_intersection),
                }
            )

        if "reasoning_depth" in evidence:
            reasoning_item = reasoning_by_model.get(model) or {}
            row.update(
                {
                    "in_reasoning_depth_candidates": model in reasoning_set,
                    "reasoning_depth_language_intersection_unique": bool(
                        model in reasoning_set and len(reasoning_language_intersection) == 1
                    ),
                    "reasoning_depth_language_intersection_count": len(reasoning_language_intersection),
                    "reasoning_depth_class": reasoning_item.get("reasoning_depth_class"),
                    "reasoning_depth_distance": reasoning_item.get("distance"),
                    "reasoning_depth_mean_distance": reasoning_item.get("mean_distance"),
                    "reasoning_depth_reference_completion_tokens_mean_per_ok": reasoning_item.get(
                        "reference_completion_tokens_mean_per_ok"
                    ),
                    "reasoning_depth_sum_distance": reasoning_item.get("sum_distance"),
                    "reasoning_depth_reference_completion_tokens_sum": reasoning_item.get(
                        "reference_completion_tokens_sum_median"
                    ),
                    "reasoning_depth_reasoning_distance": reasoning_item.get("reasoning_distance"),
                    "reasoning_depth_reference_reasoning_tokens_median": reasoning_item.get(
                        "reference_reasoning_tokens_median"
                    ),
                    "reasoning_depth_reasoning_mean_distance": reasoning_item.get("reasoning_mean_distance"),
                    "reasoning_depth_reference_reasoning_tokens_mean_per_ok": reasoning_item.get(
                        "reference_reasoning_tokens_mean_per_ok"
                    ),
                    "reasoning_depth_reasoning_sum_distance": reasoning_item.get("reasoning_sum_distance"),
                    "reasoning_depth_reference_reasoning_tokens_sum": reasoning_item.get(
                        "reference_reasoning_tokens_sum_median"
                    ),
                    "reasoning_depth_behavior_match_count": int(reasoning_item.get("behavior_match_count") or 0),
                    "reasoning_depth_behavior_mismatch_count": int(reasoning_item.get("behavior_mismatch_count") or 0),
                }
            )

        if "api_behavior" in evidence:
            api_item = api_by_model.get(model) or {}
            row.update(
                {
                    "in_api_behavior_candidates": model in api_set,
                    "api_behavior_exact_unique": bool(model in api_exact_set and len(api_exact_candidates) == 1),
                    "api_behavior_exact_ambiguous": bool(model in api_exact_set and len(api_exact_candidates) > 1),
                    "api_behavior_language_intersection_unique": bool(
                        model in api_set and len(api_language_intersection) == 1
                    ),
                    "api_behavior_language_intersection_count": len(api_language_intersection),
                    "api_behavior_distance": api_item.get("distance"),
                }
            )

        if "usage_behavior" in evidence:
            usage_item = usage_by_model.get(model) or {}
            gap = usage_language_gap.get(model)
            row.update(
                {
                    "in_usage_behavior_candidates": model in usage_set,
                    "usage_behavior_language_intersection_unique": bool(
                        model in usage_set and len(usage_language_intersection) == 1
                    ),
                    "usage_behavior_language_intersection_count": len(usage_language_intersection),
                    "usage_behavior_rank": usage_global_rank.get(model),
                    "usage_behavior_language_rank": usage_language_rank.get(model),
                    "usage_behavior_distance": usage_item.get("distance"),
                    "usage_behavior_language_distance_gap": round(gap, 6) if gap is not None else None,
                    "usage_behavior_compared_metric_count": usage_item.get("compared_metric_count"),
                }
            )

        rows.append(row)
    return rows


def candidate_features(
    *,
    evidence: Dict[str, Any],
    row: Dict[str, Any],
    reference_counts: Dict[str, Dict[str, float]],
    model_meta_scores: List[float],
) -> Dict[str, float]:
    model = str(row.get("model") or "").strip()
    language_candidates = set(language_candidate_pool(evidence))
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

    usage_language_rank = int(row.get("usage_behavior_language_rank") or 0)
    usage_language_rank_map = {model: usage_language_rank} if usage_language_rank else {}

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
        "usage_language_rank": _inverse_rank(usage_language_rank_map, model),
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


def build_candidate_feature_rows(
    evidence: Dict[str, Any],
    *,
    reference_counts: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[Dict[str, Any]]:
    reference_counts = reference_counts or {}
    raw_rows = build_raw_candidate_rows(evidence)
    model_meta_scores = [_num(row.get("model_meta_score")) for row in raw_rows]
    rows: List[Dict[str, Any]] = []
    for row in raw_rows:
        features = candidate_features(
            evidence=evidence,
            row=row,
            reference_counts=reference_counts,
            model_meta_scores=model_meta_scores,
        )
        rows.append({"row": row, "features": features})
    return rows


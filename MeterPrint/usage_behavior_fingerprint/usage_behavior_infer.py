from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_USAGE_BEHAVIOR_DATABASE = APP_ROOT / "usage_behavior_fingerprint" / "database" / "usage_behavior_db.json"
METRIC_KEYS = ("completion_tokens_mean_per_ok", "reasoning_tokens_mean_per_ok")


def load_usage_behavior_database(path: Path = DEFAULT_USAGE_BEHAVIOR_DATABASE) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _numeric(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _log_distance(left: Any, right: Any) -> Optional[float]:
    left_value = _numeric(left)
    right_value = _numeric(right)
    if left_value is None or right_value is None:
        return None
    return abs(math.log1p(max(0.0, left_value)) - math.log1p(max(0.0, right_value)))


def rank_usage_behavior_candidates(
    *,
    category_token_usage: Dict[str, Any],
    database: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if not isinstance(category_token_usage, dict) or not category_token_usage:
        return []
    entries = database.get("entries") if isinstance(database.get("entries"), list) else []
    ranked: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model_group = str(entry.get("model_group") or entry.get("canonical_model_name") or "").strip()
        reference = entry.get("reference_category_token_usage")
        if not model_group or not isinstance(reference, dict):
            continue

        compared = 0
        distance_sum = 0.0
        category_distances: Dict[str, Dict[str, float]] = {}
        for category, observed_payload in sorted(category_token_usage.items()):
            if not isinstance(observed_payload, dict):
                continue
            reference_payload = reference.get(category) if isinstance(reference.get(category), dict) else {}
            if not reference_payload:
                continue
            metric_distances: Dict[str, float] = {}
            for metric in METRIC_KEYS:
                distance = _log_distance(observed_payload.get(metric), reference_payload.get(metric))
                if distance is None:
                    continue
                metric_distances[metric] = round(float(distance), 6)
                distance_sum += float(distance)
                compared += 1
            if metric_distances:
                category_distances[str(category)] = metric_distances

        if compared <= 0:
            continue
        mean_distance = distance_sum / compared
        ranked.append(
            {
                "model": model_group,
                "distance": round(float(mean_distance), 6),
                "distance_sum": round(float(distance_sum), 6),
                "compared_metric_count": int(compared),
                "category_distances": category_distances,
                "support_endpoint_count": entry.get("support_endpoint_count"),
            }
        )

    ranked.sort(
        key=lambda item: (
            float(item.get("distance") if item.get("distance") is not None else 1e9),
            -int(item.get("compared_metric_count") or 0),
            str(item.get("model") or ""),
        )
    )
    return ranked


def usage_behavior_candidates(
    *,
    category_token_usage: Dict[str, Any],
    database: Dict[str, Any],
    limit: int = 8,
) -> List[str]:
    ranked = rank_usage_behavior_candidates(
        category_token_usage=category_token_usage,
        database=database,
    )
    if not ranked:
        return []
    best_distance = float(ranked[0].get("distance") or 0.0)
    candidates: List[str] = []
    for item in ranked:
        distance = float(item.get("distance") if item.get("distance") is not None else 1e9)
        model = str(item.get("model") or "").strip()
        if model and (distance <= best_distance + 0.05 or len(candidates) < 3):
            candidates.append(model)
        if len(candidates) >= limit:
            break
    return candidates

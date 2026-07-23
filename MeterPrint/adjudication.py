from __future__ import annotations

from typing import Any, Dict, List, Optional

try:
    from runtime_utils import canonical_model_group
except ImportError:  # pragma: no cover - package import fallback.
    from .runtime_utils import canonical_model_group  # type: ignore


def _dedupe(values: List[Any], *, limit: int) -> List[str]:
    result: List[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in result:
            result.append(text)
        if len(result) >= limit:
            break
    return result


def _language_candidates(evidence: Dict[str, Any]) -> List[str]:
    language = evidence.get("language_fingerprint") if isinstance(evidence.get("language_fingerprint"), dict) else {}
    if language.get("exact_match") is not True:
        return []
    values = language.get("candidates") if isinstance(language.get("candidates"), list) else []
    return _dedupe(values, limit=100)


def _unique_language_intersection_votes(
    evidence: Dict[str, Any],
    language_candidates: List[str],
) -> Dict[str, List[str]]:
    language_set = set(language_candidates)
    votes: Dict[str, List[str]] = {}
    source_fields = {
        "factual_knowledge": (
            "factual_knowledge_language_intersection_unique",
            "in_factual_knowledge_candidates",
        ),
        "model_meta": (
            "model_meta_language_intersection_unique",
            "in_model_meta_candidates",
        ),
        "api_behavior": (
            "api_behavior_language_intersection_unique",
            "in_api_behavior_candidates",
        ),
    }
    table = evidence.get("candidate_table") if isinstance(evidence.get("candidate_table"), list) else []
    for source, (unique_key, candidate_key) in source_fields.items():
        source_candidates: List[str] = []
        for row in table:
            if not isinstance(row, dict):
                continue
            model = str(row.get("model") or "").strip()
            if (
                model
                and model in language_set
                and row.get("in_language_candidates") is True
                and row.get(unique_key) is True
                and row.get(candidate_key) is True
            ):
                source_candidates.append(model)
        source_candidates = _dedupe(source_candidates, limit=2)
        if len(source_candidates) == 1:
            votes.setdefault(source_candidates[0], []).append(source)
    return votes


def deterministic_shortcut_decision(evidence: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    language_candidates = _language_candidates(evidence)
    if not language_candidates:
        return None

    if len(language_candidates) == 1:
        model = language_candidates[0]
        return {
            "verdict": "exact_match",
            "model_identity": model,
            "candidate_model_groups": [model],
            "reason": "deterministic shortcut: exact language fingerprint bucket contains one candidate",
            "shortcut": {
                "rule": "language_exact_singleton",
                "language_candidates": language_candidates,
            },
        }

    votes = _unique_language_intersection_votes(evidence, language_candidates)
    deterministic_candidates = [
        (model, sorted(set(sources)))
        for model, sources in votes.items()
        if len(set(sources)) >= 3
    ]
    deterministic_candidates.sort(key=lambda item: (len(item[1]), item[0]), reverse=True)
    if len(deterministic_candidates) != 1:
        return None

    model, sources = deterministic_candidates[0]
    if model not in language_candidates:
        return None
    return {
        "verdict": "exact_match",
        "model_identity": model,
        "candidate_model_groups": [model],
        "reason": (
            "deterministic shortcut: exact language fingerprint bucket narrowed "
            f"to one candidate by {', '.join(sources)}"
        ),
        "shortcut": {
            "rule": "language_exact_multi_evidence_intersection",
            "language_candidates": language_candidates,
            "supporting_sources": sources,
        },
    }


def classifier_top1_decision(evidence: Dict[str, Any]) -> Dict[str, Any]:
    table = evidence.get("candidate_table") if isinstance(evidence.get("candidate_table"), list) else []
    if not table:
        return {
            "verdict": "unrecognized",
            "model_identity": None,
            "candidate_model_groups": [],
            "reason": "empty_classifier_candidate_table",
            "decision": {
                "method": "classifier_top1",
                "matched": False,
            },
        }

    top = table[0] if isinstance(table[0], dict) else {}
    model = canonical_model_group(str(top.get("model") or ""))
    if not model:
        return {
            "verdict": "unrecognized",
            "model_identity": None,
            "candidate_model_groups": [],
            "reason": "missing_classifier_top1_model",
            "decision": {
                "method": "classifier_top1",
                "matched": False,
            },
        }

    return {
        "verdict": "exact_match",
        "model_identity": model,
        "candidate_model_groups": [model],
        "reason": "classifier_top1",
        "classifier_top1": {
            "model": model,
            "rank": top.get("classifier_rank"),
            "score": top.get("classifier_score"),
            "probability": top.get("classifier_probability"),
            "top1_top2_margin": top.get("top1_top2_margin"),
        },
        "decision": {
            "method": "classifier_top1",
            "matched": True,
        },
    }


def adjudicate_evidence(evidence: Dict[str, Any]) -> Dict[str, Any]:
    shortcut = deterministic_shortcut_decision(evidence)
    if shortcut is not None:
        return shortcut
    return classifier_top1_decision(evidence)

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from runtime_utils import DEFAULT_TOKEN_DATABASE
except ImportError:  # pragma: no cover - direct script execution fallback.
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from runtime_utils import DEFAULT_TOKEN_DATABASE  # type: ignore

from .candidate_features import (
    build_candidate_feature_rows,
    load_reference_counts,
)
from .conditional_logit import load_ranker, score_feature_rows


METERPRINT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATE_RANKER_MODEL = METERPRINT_ROOT / "candidate_ranker" / "database" / "candidate_ranker_model.json"


def build_classifier_candidate_table(
    evidence: Dict[str, Any],
    *,
    model_path: Optional[Path] = None,
    reference_database_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    configured_model = os.environ.get("METERPRINT_CLASSIFIER_MODEL")
    model_path = (
        model_path
        or (Path(configured_model) if configured_model else DEFAULT_CANDIDATE_RANKER_MODEL)
    ).resolve()
    reference_database_path = (reference_database_path or DEFAULT_TOKEN_DATABASE).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"candidate ranker model not found: {model_path}")

    reference_counts = load_reference_counts(reference_database_path)
    feature_rows = build_candidate_feature_rows(evidence, reference_counts=reference_counts)
    if not feature_rows:
        return []

    ranker = load_ranker(model_path)
    scored = score_feature_rows(ranker, feature_rows)
    ordered = sorted(
        scored,
        key=lambda item: (
            -float(item.get("classifier_probability") or 0.0),
            -float(item.get("classifier_score") or 0.0),
            str((item.get("row") or {}).get("model") or ""),
        ),
    )
    if len(ordered) > 1:
        margin = float(ordered[0]["classifier_probability"]) - float(ordered[1]["classifier_probability"])
    else:
        margin = float(ordered[0]["classifier_probability"])

    table: List[Dict[str, Any]] = []
    for index, item in enumerate(ordered, start=1):
        row = dict(item.get("row") or {})
        row["classifier_rank"] = index
        row["classifier_score"] = round(float(item.get("classifier_score") or 0.0), 6)
        row["classifier_probability"] = round(float(item.get("classifier_probability") or 0.0), 6)
        row["top1_top2_margin"] = round(margin, 6)
        table.append(row)
    return table[:20]

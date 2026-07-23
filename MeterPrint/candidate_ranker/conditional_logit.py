from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


@dataclass(frozen=True)
class TrainedRanker:
    feature_names: List[str]
    weights: List[float]
    mean: List[float]
    std: List[float]
    temperature: float

    @classmethod
    def from_json(cls, payload: Dict[str, Any]) -> "TrainedRanker":
        return cls(
            feature_names=[str(item) for item in payload["feature_names"]],
            weights=[float(item) for item in payload["weights"]],
            mean=[float(item) for item in payload["mean"]],
            std=[float(item) if abs(float(item)) > 1e-8 else 1.0 for item in payload["std"]],
            temperature=float(payload.get("temperature") or 1.0),
        )


def load_ranker(path: Path) -> TrainedRanker:
    return TrainedRanker.from_json(json.loads(path.read_text(encoding="utf-8")))


def _standardized_score(ranker: TrainedRanker, features: Dict[str, float]) -> float:
    total = 0.0
    for index, name in enumerate(ranker.feature_names):
        value = float(features.get(name, 0.0))
        mean = ranker.mean[index] if index < len(ranker.mean) else 0.0
        std = ranker.std[index] if index < len(ranker.std) and abs(ranker.std[index]) > 1e-8 else 1.0
        weight = ranker.weights[index] if index < len(ranker.weights) else 0.0
        total += ((value - mean) / std) * weight
    return total / max(ranker.temperature, 1e-8)


def _softmax(scores: List[float]) -> List[float]:
    if not scores:
        return []
    shifted = [score - max(scores) for score in scores]
    values = [math.exp(score) for score in shifted]
    total = sum(values)
    if total <= 0:
        return [1.0 / len(scores) for _ in scores]
    return [value / total for value in values]


def score_feature_rows(ranker: TrainedRanker, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    scores = [_standardized_score(ranker, row.get("features") or {}) for row in rows]
    probabilities = _softmax(scores)
    out: List[Dict[str, Any]] = []
    for row, score, probability in zip(rows, scores, probabilities):
        item = dict(row)
        item["classifier_score"] = float(score)
        item["classifier_probability"] = float(probability)
        out.append(item)
    return out


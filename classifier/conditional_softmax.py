from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from features import FEATURE_NAMES


@dataclass
class TrainedRanker:
    feature_names: List[str]
    weights: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    l1: float
    l2: float
    temperature: float

    def to_json(self) -> Dict[str, Any]:
        return {
            "model_type": "grouped_conditional_softmax",
            "feature_names": self.feature_names,
            "weights": [float(x) for x in self.weights],
            "mean": [float(x) for x in self.mean],
            "std": [float(x) for x in self.std],
            "l1": float(self.l1),
            "l2": float(self.l2),
            "temperature": float(self.temperature),
        }

def save_ranker(path: Path, ranker: TrainedRanker) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ranker.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
def _matrix(groups: Sequence[Dict[str, Any]], feature_names: Sequence[str]) -> np.ndarray:
    rows: List[List[float]] = []
    for group in groups:
        for row in group["rows"]:
            rows.append([float(row["features"].get(name, 0.0)) for name in feature_names])
    if not rows:
        return np.zeros((0, len(feature_names)), dtype=float)
    return np.asarray(rows, dtype=float)


def _standardizer(groups: Sequence[Dict[str, Any]], feature_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    x = _matrix(groups, feature_names)
    if x.shape[0] == 0:
        return np.zeros(len(feature_names), dtype=float), np.ones(len(feature_names), dtype=float)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1.0
    return mean, std


def _group_arrays(group: Dict[str, Any], feature_names: Sequence[str], mean: np.ndarray, std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(
        [[float(row["features"].get(name, 0.0)) for name in feature_names] for row in group["rows"]],
        dtype=float,
    )
    y = np.asarray([float(row["label"]) for row in group["rows"]], dtype=float)
    return (x - mean) / std, y


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def train_ranker(
    groups: Sequence[Dict[str, Any]],
    *,
    feature_names: Sequence[str] = FEATURE_NAMES,
    l1: float = 0.0,
    l2: float = 0.1,
    lr: float = 0.05,
    max_iter: int = 2000,
    temperature: float = 1.0,
    seed: int = 0,
) -> TrainedRanker:
    feature_names = list(feature_names)
    mean, std = _standardizer(groups, feature_names)
    weights = np.zeros(len(feature_names), dtype=float)
    rng = np.random.default_rng(seed)
    weights += rng.normal(0.0, 1e-4, size=len(feature_names))

    train_groups = [group for group in groups if len(group.get("rows", [])) > 1]
    if not train_groups:
        return TrainedRanker(feature_names, weights, mean, std, l1, l2, temperature)

    for step in range(max_iter):
        grad = np.zeros_like(weights)
        total_loss = 0.0
        for group in train_groups:
            x, y = _group_arrays(group, feature_names, mean, std)
            if y.sum() != 1.0:
                continue
            logits = (x @ weights) / max(temperature, 1e-8)
            probs = _softmax(logits)
            target_index = int(np.argmax(y))
            total_loss += -math.log(max(float(probs[target_index]), 1e-12))
            grad += (x.T @ (probs - y)) / max(temperature, 1e-8)
        grad /= max(1, len(train_groups))
        grad += l2 * weights
        step_size = lr / math.sqrt(1.0 + step / 200.0)
        weights -= step_size * grad
        if l1 > 0:
            weights = np.sign(weights) * np.maximum(0.0, np.abs(weights) - step_size * l1)
        if not np.isfinite(total_loss):
            raise RuntimeError("training diverged")

    return TrainedRanker(feature_names, weights, mean, std, l1, l2, temperature)


def score_group(ranker: TrainedRanker, group: Dict[str, Any]) -> Dict[str, Any]:
    x, _ = _group_arrays(group, ranker.feature_names, ranker.mean, ranker.std)
    logits = (x @ ranker.weights) / max(ranker.temperature, 1e-8)
    probs = _softmax(logits)
    order = sorted(range(len(group["rows"])), key=lambda i: (-float(probs[i]), str(group["rows"][i]["model"])))
    predictions = [
        {
            "model": group["rows"][i]["model"],
            "probability": float(probs[i]),
            "score": float(logits[i]),
            "label": int(group["rows"][i]["label"]),
        }
        for i in order
    ]
    margin = 0.0
    if len(order) > 1:
        margin = float(probs[order[0]] - probs[order[1]])
    elif order:
        margin = float(probs[order[0]])
    return {
        "endpoint": group.get("endpoint"),
        "expected_model_groups": group.get("expected_model_groups") or [],
        "prediction": predictions[0]["model"] if predictions else None,
        "correct": bool(predictions and predictions[0]["label"] == 1),
        "top1_top2_margin": margin,
        "predictions": predictions,
    }


def evaluate_ranker(ranker: TrainedRanker, groups: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    results = [score_group(ranker, group) for group in groups]
    total = len(results)
    correct = sum(1 for row in results if row["correct"])
    non_singleton = [row for row, group in zip(results, groups) if len(group.get("rows", [])) > 1]
    non_singleton_correct = sum(1 for row in non_singleton if row["correct"])
    nll = 0.0
    for group in groups:
        scored = score_group(ranker, group)
        true_prob = 0.0
        for item in scored["predictions"]:
            if item["label"] == 1:
                true_prob = float(item["probability"])
                break
        nll += -math.log(max(true_prob, 1e-12))
    return {
        "endpoint_count": total,
        "correct_count": correct,
        "accuracy": correct / total if total else 0.0,
        "non_singleton_endpoint_count": len(non_singleton),
        "non_singleton_correct_count": non_singleton_correct,
        "non_singleton_accuracy": non_singleton_correct / len(non_singleton) if non_singleton else 0.0,
        "negative_log_likelihood": nll / total if total else 0.0,
        "results": results,
    }

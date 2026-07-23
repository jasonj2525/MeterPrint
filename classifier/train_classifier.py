#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from conditional_softmax import evaluate_ranker, save_ranker, train_ranker
from features import (
    FEATURE_NAMES,
    build_candidate_groups,
    flatten_groups,
    load_reference_counts,
    read_jsonl,
    write_jsonl,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE_ROOT = REPO_ROOT / "data" / "evidence" / "reference_fit"
DEFAULT_EVIDENCE_FILES = [
    DEFAULT_EVIDENCE_ROOT / "20260706_120012" / "evidence_snapshot.jsonl",
    DEFAULT_EVIDENCE_ROOT / "20260710_114725" / "evidence_snapshot.jsonl",
    DEFAULT_EVIDENCE_ROOT / "20260710_115553" / "evidence_snapshot.jsonl",
    DEFAULT_EVIDENCE_ROOT / "20260710_134135" / "evidence_snapshot.jsonl",
]
DEFAULT_FINGERPRINT_DB = REPO_ROOT / "MeterPrint" / "token_fingerprint" / "database" / "fingerprint_db.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "classifier" / "results" / "latest"


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def source_id_for(path: Path) -> str:
    parent = path.parent.name
    if parent:
        return parent
    return path.stem


def read_evidence_files(paths: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path_text in paths:
        path = Path(path_text).resolve()
        source_id = source_id_for(path)
        for row in read_jsonl(path):
            row = dict(row)
            row["source_id"] = source_id
            rows.append(row)
    return rows


def write_weights_csv(path: Path, feature_names: List[str], weights: List[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["feature", "weight", "abs_weight"])
        writer.writeheader()
        for name, weight in sorted(zip(feature_names, weights), key=lambda item: -abs(item[1])):
            writer.writerow({"feature": name, "weight": weight, "abs_weight": abs(weight)})


def command_train_eval(args: argparse.Namespace) -> int:
    evidence_files = [str(Path(path).resolve()) for path in args.evidence_file]
    evidence_rows = read_evidence_files(evidence_files)
    reference_counts = load_reference_counts(Path(args.fingerprint_db).resolve())
    groups = build_candidate_groups(evidence_rows, reference_counts=reference_counts)
    if not groups:
        raise SystemExit("no candidate groups generated")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(output_dir / "candidate_feature_rows.jsonl", flatten_groups(groups))
    write_json(output_dir / "candidate_groups.json", {"feature_names": FEATURE_NAMES, "groups": groups})

    ranker = train_ranker(
        groups,
        feature_names=FEATURE_NAMES,
        l1=float(args.l1),
        l2=float(args.l2),
        lr=float(args.lr),
        max_iter=int(args.max_iter),
        temperature=float(args.temperature),
        seed=int(args.seed),
    )
    save_ranker(output_dir / "model.json", ranker)

    eval_summary = evaluate_ranker(ranker, groups)
    predictions = eval_summary.pop("results")
    write_jsonl(output_dir / "predictions.jsonl", predictions)
    write_weights_csv(output_dir / "weights.csv", ranker.feature_names, [float(x) for x in ranker.weights])

    classifier_by_source: Dict[str, Any] = {}
    for source_id in sorted({str(group.get("source_id") or "") for group in groups}):
        source_groups = [group for group in groups if str(group.get("source_id") or "") == source_id]
        if not source_groups:
            continue
        source_eval = evaluate_ranker(ranker, source_groups)
        source_eval.pop("results", None)
        classifier_by_source[source_id] = source_eval

    summary = {
        "evidence_files": evidence_files,
        "fingerprint_db": str(Path(args.fingerprint_db).resolve()),
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "group_count": len(groups),
        "candidate_row_count": sum(len(group["rows"]) for group in groups),
        "model": {
            "type": "grouped_conditional_softmax",
            "l1": float(args.l1),
            "l2": float(args.l2),
            "lr": float(args.lr),
            "max_iter": int(args.max_iter),
            "temperature": float(args.temperature),
            "seed": int(args.seed),
        },
        "classifier": eval_summary,
        "classifier_by_source": classifier_by_source,
    }
    write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate standalone MeterPrint candidate classifier.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_eval = subparsers.add_parser("train-eval", help="Build features and train/evaluate grouped softmax ranker.")
    train_eval.add_argument(
        "--evidence-file",
        action="append",
        default=None,
        help="Evidence snapshot JSONL. Repeat to train on multiple evidence groups.",
    )
    train_eval.add_argument("--fingerprint-db", default=str(DEFAULT_FINGERPRINT_DB))
    train_eval.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    train_eval.add_argument("--l1", type=float, default=0.001)
    train_eval.add_argument("--l2", type=float, default=0.1)
    train_eval.add_argument("--lr", type=float, default=0.05)
    train_eval.add_argument("--max-iter", type=int, default=2000)
    train_eval.add_argument("--temperature", type=float, default=1.0)
    train_eval.add_argument("--seed", type=int, default=0)
    train_eval.set_defaults(func=command_train_eval)

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if getattr(args, "evidence_file", None) is None:
        args.evidence_file = [str(path) for path in DEFAULT_EVIDENCE_FILES]
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

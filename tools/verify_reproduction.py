#!/usr/bin/env python3
"""Verify the offline MeterPrint reproduction against the paper results."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "reference/full": (55, 56),
    "reference/ablation/factual_knowledge": (51, 56),
    "reference/ablation/model_meta": (52, 56),
    "reference/ablation/reasoning_depth": (53, 56),
    "reference/ablation/usage_behavior": (53, 56),
    "reference/ablation/api_behavior": (53, 56),
    "heldout/full": (26, 27),
    "heldout/ablation/factual_knowledge": (23, 27),
    "heldout/ablation/model_meta": (24, 27),
    "heldout/ablation/reasoning_depth": (24, 27),
    "heldout/ablation/usage_behavior": (23, 27),
    "heldout/ablation/api_behavior": (26, 27),
}

def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    failures: list[str] = []
    observed: dict[str, tuple[int, int]] = {}
    training = read_json(ROOT / "reproduced/classifier/training/summary.json")
    if int(training.get("group_count", 0)) != 224:
        failures.append(f"training groups: expected 224, got {training.get('group_count')}")
    if int(training.get("feature_count", 0)) != 35:
        failures.append(f"features: expected 35, got {training.get('feature_count')}")

    print("Verification details")
    print("-" * 48)
    current_split = ""

    for name, (expected_correct, expected_total) in EXPECTED.items():
        split = name.split("/", 1)[0]
        if split != current_split:
            if current_split:
                print()
            split_label = "Held-out" if split == "heldout" else "Reference"
            print(f"{split_label} split")
            current_split = split

        path = ROOT / "reproduced" / "classifier" / name / "summary.json"
        if not path.exists():
            failures.append(f"missing {path.relative_to(ROOT)}")
            print(f"  [ -- ] {name.split('/')[-1].replace('_', ' '):<28} missing")
            continue
        summary = read_json(path)
        actual = (
            int(summary.get("exact_correct_count", -1)),
            int(summary.get("completed_count", -1)),
        )
        observed[name] = actual
        component = name.split("/")[-1].replace("_", " ")
        label = "full" if component == "full" else f"without {component}"
        if actual != (expected_correct, expected_total):
            failures.append(
                f"{name}: expected {expected_correct}/{expected_total}, "
                f"got {actual[0]}/{actual[1]}"
            )
            status = "FAIL"
        else:
            status = "OK"
        marker = "[ OK ]" if status == "OK" else "[FAIL]"
        print(f"  {marker} {label:<28} {actual[0]:>2}/{actual[1]}")

    if failures:
        print("\n" + "-" * 48)
        print("Verification failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    reference = observed["reference/full"]
    heldout = observed["heldout/full"]
    print("\n" + "-" * 48)
    print(f"reference: {reference[0]}/{reference[1]} ({reference[0] / reference[1]:.1%})")
    print(f"held-out:  {heldout[0]}/{heldout[1]} ({heldout[0] / heldout[1]:.1%})")
    print("verification passed: classifier and ablations match the paper")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

LAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = LAB_ROOT.parent
MIDE_ROOT = WORKSPACE_ROOT / "MeterPrint"
if str(MIDE_ROOT) not in sys.path:
    sys.path.insert(0, str(MIDE_ROOT))

from runtime_utils import (  # noqa: E402
    DEFAULT_MODELS_PATH,
    _canonical_model_group,
    parse_model_groups,
    read_jsonl,
    write_json,
)

DEFAULT_RESULTS_ROOT = WORKSPACE_ROOT / "fingerprint_lab" / "results" / "factual_knowledge_fingerprint"
DEFAULT_PROBE = WORKSPACE_ROOT / "fingerprint_lab" / "data" / "factual_knowledge_probe" / "factual_knowledge_probe.jsonl"
DEFAULT_OUTPUT = MIDE_ROOT / "factual_knowledge_fingerprint" / "database" / "factual_knowledge_db.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _probe_key(probe_id: str, row: Dict[str, Any]) -> str:
    explicit = str(row.get("probe_key") or "").strip()
    if explicit:
        return explicit
    return re.sub(r"_r\d+$", "", probe_id)


def load_probes(path: Path) -> List[Dict[str, Any]]:
    rows = read_jsonl(path)
    if not rows:
        raise SystemExit(f"Factual-knowledge fingerprint expects at least one probe row: {path}")
    probes: List[Dict[str, Any]] = []
    for row in rows:
        probe_id = str(row.get("probe_id") or "").strip()
        prompt = str(row.get("prompt") or "").strip()
        if not probe_id or not prompt:
            raise SystemExit(f"Knowledge probe must include probe_id and prompt: {path}")
        kind = str(row.get("kind") or "choice").strip()
        if kind != "choice":
            raise SystemExit(f"Unsupported factual-knowledge probe kind={kind!r}: {probe_id}")
        probe = {
            "probe_id": probe_id,
            "probe_key": _probe_key(probe_id, row),
            "kind": kind,
            "prompt": prompt,
        }
        if kind == "choice":
            choices = [str(item).strip() for item in row.get("choices") or [] if str(item).strip()]
            if not choices:
                raise SystemExit(f"Choice factual-knowledge probe must include choices: {probe_id}")
            probe["choices"] = choices
            if row.get("expected_answer") is not None:
                probe["expected_answer"] = str(row.get("expected_answer")).strip()
            if row.get("event_date") is not None:
                probe["event_date"] = str(row.get("event_date")).strip()
        probes.append(probe)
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


def _normalise_choice(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.strip().lower())


def extract_choice_answer(text: str, choices: List[str]) -> Optional[str]:
    value = re.sub(r"<think>.*?</think>", "", text.strip(), flags=re.I | re.S)
    value = re.sub(r"</?think>", "", value, flags=re.I).strip()
    if not value:
        return None

    try:
        payload = json.loads(value)
        if isinstance(payload, dict) and payload.get("answer") is not None:
            value = str(payload.get("answer") or "").strip()
    except json.JSONDecodeError:
        pass

    first_line = value.splitlines()[0].strip() if value.splitlines() else value
    stripped = re.sub(r"^[\"'`\s]+|[\"'`\s.,;:!?]+$", "", first_line)
    stripped_key = _normalise_choice(stripped)
    for choice in choices:
        if stripped_key == _normalise_choice(choice):
            return choice

    found: List[str] = []
    for choice in choices:
        if re.search(rf"\b{re.escape(choice)}\b", value, flags=re.IGNORECASE):
            found.append(choice)
    return found[0] if len(found) == 1 else None


def parse_probe_answer(probe: Dict[str, Any], raw_answer: str) -> Optional[str]:
    choices = [str(item) for item in probe.get("choices") or []]
    return extract_choice_answer(raw_answer, choices)


def _majority_answer(values: List[str], *, min_count: int = 1, allow_tie: bool = False) -> Optional[Dict[str, Any]]:
    counts = Counter(values)
    if not counts:
        return None
    ordered = counts.most_common()
    top_answer, top_count = ordered[0]
    tied = [answer for answer, count in ordered if count == top_count]
    if top_count < min_count or (len(tied) > 1 and not allow_tie):
        return None
    answer = sorted(tied)[-1] if len(tied) > 1 else top_answer
    return {
        "answer": answer,
        "answer_counts": dict(sorted(counts.items())),
        "support_count": top_count,
        "ambiguous": len(tied) > 1,
    }


def _endpoint_reference_answers(
    *,
    endpoint: str,
    answers_by_probe: Dict[str, List[str]],
    invalid_answers_by_probe: Dict[str, List[str]],
) -> Optional[Dict[str, Any]]:
    factual_answers: Dict[str, str] = {}
    answer_counts: Dict[str, Dict[str, int]] = {}
    support_counts: Dict[str, int] = {}
    ambiguous_probes: List[str] = []

    for probe_key in sorted(answers_by_probe):
        majority = _majority_answer(
            [str(value) for value in answers_by_probe[probe_key]],
            min_count=2,
            allow_tie=False,
        )
        if majority is None:
            continue
        factual_answers[probe_key] = str(majority["answer"])
        answer_counts[probe_key] = dict(majority["answer_counts"])
        support_counts[probe_key] = int(majority["support_count"])
        if majority.get("ambiguous"):
            ambiguous_probes.append(probe_key)

    if not factual_answers:
        return None
    return {
        "endpoint": endpoint,
        "factual_answers": factual_answers,
        "answer_counts": answer_counts,
        "support_counts": support_counts,
        "support_count": sum(support_counts.values()),
        "ambiguous": bool(ambiguous_probes),
        "ambiguous_probes": ambiguous_probes,
        "invalid_answer_count_by_probe": {
            key: len(values) for key, values in sorted(invalid_answers_by_probe.items())
        },
    }


def _select_group_answers(
    *,
    endpoint_refs: List[Dict[str, Any]],
    probe_order: List[str],
) -> Tuple[Dict[str, str], Dict[str, Dict[str, int]], Dict[str, int], List[str]]:
    answers: Dict[str, str] = {}
    answer_counts: Dict[str, Dict[str, int]] = {}
    support_counts: Dict[str, int] = {}
    ambiguous_probes: List[str] = []

    for probe_key in probe_order:
        values = [
            str((item.get("factual_answers") or {}).get(probe_key))
            for item in endpoint_refs
            if (item.get("factual_answers") or {}).get(probe_key)
        ]
        majority = _majority_answer(values, min_count=1, allow_tie=False)
        if majority is None:
            continue
        answers[probe_key] = str(majority["answer"])
        answer_counts[probe_key] = dict(majority["answer_counts"])
        support_counts[probe_key] = int(majority["support_count"])
        if majority.get("ambiguous"):
            ambiguous_probes.append(probe_key)

    return answers, answer_counts, support_counts, ambiguous_probes


def _latest_probe_responses(path: Path, probe_ids: Iterable[str]) -> List[Dict[str, Any]]:
    wanted = {str(probe_id) for probe_id in probe_ids}
    latest: Dict[str, Dict[str, Any]] = {}
    for record in read_jsonl(path):
        probe_id = str(record.get("probe_id") or "")
        if probe_id in wanted:
            latest[probe_id] = record
    return [latest[probe_id] for probe_id in sorted(latest)]


def build_database(
    *,
    results_root: Path,
    models_path: Path,
    probe_path: Path,
) -> Dict[str, Any]:
    probes = load_probes(probe_path)
    probe_ids = [probe["probe_id"] for probe in probes]
    probes_by_id = {str(probe["probe_id"]): probe for probe in probes}
    probe_order: List[str] = []
    for probe in probes:
        probe_key = str(probe.get("probe_key") or "")
        if probe_key and probe_key not in probe_order:
            probe_order.append(probe_key)
    model_group_index_by_endpoint = load_model_group_index(models_path)

    endpoint_observations: Dict[str, Dict[str, Any]] = {}
    for responses_path in sorted(results_root.glob("*/responses.jsonl")):
        responses = _latest_probe_responses(responses_path, probe_ids)
        if not responses:
            continue

        endpoint = str(responses[0].get("model") or "").strip()
        if not endpoint or endpoint not in model_group_index_by_endpoint:
            continue

        model_groups = [
            _canonical_model_group(str(group))
            for group in model_group_index_by_endpoint.get(endpoint, [])
            if str(group or "").strip()
        ]
        observation = endpoint_observations.setdefault(
            endpoint,
            {
                "endpoint": endpoint,
                "model_groups": sorted(set(model_groups)),
                "raw_answers_by_probe": defaultdict(list),
                "answers_by_probe": defaultdict(list),
                "invalid_answers_by_probe": defaultdict(list),
            },
        )
        for response in responses:
            if response.get("status") != "ok":
                continue
            probe_id = str(response.get("probe_id") or "")
            probe = probes_by_id.get(probe_id)
            if not probe:
                continue
            probe_key = str(probe.get("probe_key") or probe_id)
            raw_answer = str(response.get("content") or "").strip()
            parsed_answer = parse_probe_answer(probe, raw_answer)
            observation["raw_answers_by_probe"][probe_key].append(raw_answer)
            if parsed_answer:
                observation["answers_by_probe"][probe_key].append(parsed_answer)
            else:
                observation["invalid_answers_by_probe"][probe_key].append(raw_answer)

    model_group_index: Dict[str, Dict[str, Any]] = {}
    entries: List[Dict[str, Any]] = []
    excluded_model_groups: List[Dict[str, Any]] = []
    support: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for observation in endpoint_observations.values():
        endpoint_ref = _endpoint_reference_answers(
            endpoint=str(observation["endpoint"]),
            answers_by_probe=observation["answers_by_probe"],
            invalid_answers_by_probe=observation["invalid_answers_by_probe"],
        )
        if endpoint_ref is None:
            continue
        for model_group in observation["model_groups"]:
            item = dict(endpoint_ref)
            item.update(
                {
                    "model_group": str(model_group),
                    "canonical_model_name": str(model_group),
                    "invalid_answer_count": sum(
                        len(values) for values in observation["invalid_answers_by_probe"].values()
                    ),
                }
            )
            support[str(model_group)].append(item)

    for model_group, endpoint_refs in sorted(support.items()):
        factual_answers, knowledge_answer_counts, knowledge_support_counts, ambiguous_probe_keys = _select_group_answers(
            endpoint_refs=endpoint_refs,
            probe_order=probe_order,
        )

        if not factual_answers:
            excluded_model_groups.append(
                {
                    "model_group": model_group,
                    "reason": "no_stable_factual_answers",
                    "endpoint_references": sorted(endpoint_refs, key=lambda item: str(item["endpoint"])),
                }
            )
            continue
        selected_endpoints = sorted(str(item["endpoint"]) for item in endpoint_refs)
        entry = {
            "model_group": model_group,
            "canonical_model_name": model_group,
            "factual_answers": factual_answers,
            "knowledge_answer_counts": knowledge_answer_counts,
            "knowledge_support_counts": knowledge_support_counts,
            "ambiguous_probe_keys": ambiguous_probe_keys,
            "support_policy": "per_probe_endpoint_majority",
            "support_endpoint_count": len(selected_endpoints),
            "support_endpoints": selected_endpoints,
            "endpoint_references": sorted(endpoint_refs, key=lambda item: str(item["endpoint"])),
        }
        entries.append(entry)
        model_group_index[model_group] = {
            "canonical_model_name": model_group,
            "factual_answers": factual_answers,
            "knowledge_answer_counts": knowledge_answer_counts,
            "knowledge_support_counts": knowledge_support_counts,
            "support_policy": "per_probe_endpoint_majority",
            "support_endpoint_count": len(selected_endpoints),
            "support_endpoints": selected_endpoints,
        }

    return {
        "schema_version": 1,
        "built_at": utc_now(),
        "stage": "factual_knowledge_fingerprint",
        "probe": probes[0],
        "probes": probes,
        "policy": {
            "factual_answers": "each endpoint is assigned to its version from models.txt, then each factual-knowledge probe is independently majority-voted per version",
            "invalid_answers": "answers outside the choice sets are ignored",
            "ambiguous_versions": "excluded only when no factual-knowledge probe has a stable version-level answer",
        },
        "entry_count": len(entries),
        "entries": sorted(entries, key=lambda item: item["model_group"]),
        "excluded_model_group_count": len(excluded_model_groups),
        "excluded_model_groups": excluded_model_groups,
        "model_group_index": dict(sorted(model_group_index.items(), key=lambda item: item[0])),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the factual-knowledge fingerprint database.")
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

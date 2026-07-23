#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import time
import urllib.error
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from runtime_utils import load_probe_json
except ImportError:  # pragma: no cover - allows direct script execution.
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from runtime_utils import load_probe_json  # type: ignore


DEFAULT_FACTUAL_KNOWLEDGE_DATABASE = Path(__file__).resolve().parent / "database" / "factual_knowledge_db.json"
DEFAULT_FACTUAL_KNOWLEDGE_PROBE_PATH = "factual_knowledge/factual_knowledge_probe.json"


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


def parse_probe_answer(probe: Dict[str, Any], content: str) -> Optional[str]:
    choices = [str(item) for item in probe.get("choices") or []]
    return extract_choice_answer(content, choices)


def _majority(values: List[str]) -> tuple[Optional[str], int, Dict[str, int]]:
    counts = Counter(values)
    if not counts:
        return None, 0, {}
    answer, count = counts.most_common(1)[0]
    if count < 2:
        return None, 0, dict(sorted(counts.items()))
    return answer, count, dict(sorted(counts.items()))


def _probe_key(probe: Dict[str, Any]) -> str:
    return str(probe.get("probe_key") or probe.get("probe_id") or "").strip()


def load_factual_knowledge_database(path: Path = DEFAULT_FACTUAL_KNOWLEDGE_DATABASE) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_factual_knowledge_probe(database: Dict[str, Any]) -> Dict[str, Any]:
    _ = database
    return load_probe_json(DEFAULT_FACTUAL_KNOWLEDGE_PROBE_PATH)


def _reference_answers(item: Dict[str, Any]) -> Dict[str, str]:
    answers = item.get("factual_answers") if isinstance(item.get("factual_answers"), dict) else {}
    return {str(key): str(value) for key, value in answers.items() if str(value).strip()}


def rank_factual_knowledge_candidates(
    *,
    factual_answers: Dict[str, str],
    database: Dict[str, Any],
) -> List[Dict[str, Any]]:
    observed = {str(key): str(value) for key, value in factual_answers.items() if str(value).strip()}
    if not observed:
        return []
    index = database.get("model_group_index") if isinstance(database.get("model_group_index"), dict) else {}
    ranked: List[Dict[str, Any]] = []
    for model_group, item in index.items():
        if not isinstance(item, dict):
            continue
        reference = _reference_answers(item)
        matched_keys = [
            key for key, value in observed.items()
            if key in reference and _normalise_choice(value) == _normalise_choice(reference[key])
        ]
        compared_keys = sorted(key for key in observed if key in reference)
        if not matched_keys:
            continue
        ranked.append(
            {
                "model": str(model_group),
                "matched_answer_count": len(matched_keys),
                "compared_answer_count": len(compared_keys),
                "matched_probe_keys": sorted(matched_keys),
            }
        )
    return sorted(
        ranked,
        key=lambda item: (
            -int(item.get("matched_answer_count") or 0),
            -int(item.get("compared_answer_count") or 0),
            str(item.get("model") or ""),
        ),
    )


def factual_knowledge_candidates_by_answers(
    *,
    factual_answers: Dict[str, str],
    database: Dict[str, Any],
) -> List[str]:
    ranked = rank_factual_knowledge_candidates(factual_answers=factual_answers, database=database)
    if not ranked:
        return []
    top_score = int(ranked[0].get("matched_answer_count") or 0)
    return [str(item["model"]) for item in ranked if int(item.get("matched_answer_count") or 0) == top_score]


def run_factual_knowledge_probe(
    *,
    api_config: Dict[str, Any],
    output_dir: Path,
    post_json,
    response_text,
    usage_value,
    param_profile,
) -> Dict[str, Any]:
    database = load_factual_knowledge_database()
    probe_set = load_factual_knowledge_probe(database)
    probes = probe_set["probes"]
    repeat_default = int(probe_set.get("repeat_count") or 3)
    max_tokens_default = int(probe_set.get("max_tokens") or 2048)

    probe_dir = output_dir / "factual_knowledge_fingerprint"
    probe_dir.mkdir(parents=True, exist_ok=True)
    messages_dir = probe_dir / "messages"
    messages_dir.mkdir(parents=True, exist_ok=True)

    attempts: List[Dict[str, Any]] = []
    profile = param_profile(str(api_config["model"]))

    for probe_index, probe in enumerate(probes, start=1):
        probe_id = str(probe["probe_id"])
        probe_key = _probe_key(probe)
        prompt = str(probe["prompt"])
        repeat_count = int(probe.get("repeat_count") or repeat_default)
        max_tokens = int(probe.get("max_tokens") or max_tokens_default)
        request_body: Dict[str, Any] = {
            "model": api_config["model"],
            "messages": [{"role": "user", "content": prompt}],
        }
        if not profile["omit_temperature"]:
            request_body["temperature"] = float(api_config["temperature"])
        if profile["max_tokens_field"] == "max_completion_tokens":
            request_body["max_completion_tokens"] = max_tokens
        else:
            request_body["max_tokens"] = max_tokens
        if api_config.get("top_p") is not None and not profile["omit_top_p"]:
            request_body["top_p"] = float(api_config["top_p"])
        request_body.update(profile["extra_body"])
        request_body.update(api_config["extra_body"])

        (messages_dir / f"{probe_index:03d}_{probe_id}.json").write_text(
            json.dumps(request_body["messages"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        for repeat in range(1, repeat_count + 1):
            started = time.perf_counter()
            try:
                payload = post_json(
                    url=api_config["chat_completions_url"],
                    api_key=api_config["api_key"],
                    org_id=api_config["org_id"],
                    headers=api_config["headers"],
                    request_body=request_body,
                    timeout=float(api_config["timeout"]),
                )
                latency_seconds = time.perf_counter() - started
                usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
                content = response_text(payload)
                answer = parse_probe_answer(probe, content)
                attempts.append(
                    {
                        "probe_id": probe_id,
                        "probe_key": probe_key,
                        "kind": probe.get("kind"),
                        "repeat": repeat,
                        "status": "ok",
                        "answer": answer,
                        "raw_answer": content,
                        "prompt_tokens": usage_value(usage, "prompt_tokens"),
                        "completion_tokens": usage_value(usage, "completion_tokens"),
                        "reasoning_tokens": usage_value(usage, "reasoning_tokens"),
                        "total_tokens": usage_value(usage, "total_tokens"),
                        "latency_seconds": latency_seconds,
                        "error": None,
                    }
                )
            except urllib.error.HTTPError as exc:
                error = exc.read().decode("utf-8", "replace")
                attempts.append(
                    {
                        "probe_id": probe_id,
                        "probe_key": probe_key,
                        "kind": probe.get("kind"),
                        "repeat": repeat,
                        "status": "http_error",
                        "answer": None,
                        "raw_answer": "",
                        "latency_seconds": time.perf_counter() - started,
                        "error": error,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - surfaced as probe failure.
                attempts.append(
                    {
                        "probe_id": probe_id,
                        "probe_key": probe_key,
                        "kind": probe.get("kind"),
                        "repeat": repeat,
                        "status": "runtime_error",
                        "answer": None,
                        "raw_answer": "",
                        "latency_seconds": time.perf_counter() - started,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    answers_by_probe: Dict[str, List[str]] = {}
    for attempt in attempts:
        answer = str(attempt.get("answer") or "").strip()
        probe_key = str(attempt.get("probe_key") or "").strip()
        if answer and probe_key:
            answers_by_probe.setdefault(probe_key, []).append(answer)

    factual_answers: Dict[str, str] = {}
    answer_counts_by_probe: Dict[str, Dict[str, int]] = {}
    majority_counts_by_probe: Dict[str, int] = {}
    probe_results: List[Dict[str, Any]] = []
    for probe in probes:
        probe_key = _probe_key(probe)
        answer, majority_count, counts = _majority(answers_by_probe.get(probe_key, []))
        if answer:
            factual_answers[probe_key] = answer
        answer_counts_by_probe[probe_key] = counts
        majority_counts_by_probe[probe_key] = majority_count
        probe_results.append(
            {
                "probe_id": probe.get("probe_id"),
                "probe_key": probe_key,
                "kind": probe.get("kind"),
                "answer": answer,
                "answer_counts": counts,
                "majority_count": majority_count,
            }
        )

    selected_attempt = next((item for item in attempts if item.get("status") == "ok"), attempts[0])
    ok_count = sum(1 for item in attempts if item.get("status") == "ok")
    result = {
        "enabled": True,
        "status": "ok" if factual_answers else ("no_majority" if ok_count else "failed"),
        "probe_id": str(probe_set.get("probe_id") or "factual_knowledge"),
        "factual_answers": factual_answers,
        "answer_counts_by_probe": answer_counts_by_probe,
        "majority_counts_by_probe": majority_counts_by_probe,
        "probe_results": probe_results,
        "raw_answer": selected_attempt.get("raw_answer") or "",
        "raw_answers": [item.get("raw_answer") or "" for item in attempts],
        "repeat_count": repeat_default,
        "ok_count": ok_count,
        "prompt_tokens": selected_attempt.get("prompt_tokens"),
        "completion_tokens": selected_attempt.get("completion_tokens"),
        "reasoning_tokens": selected_attempt.get("reasoning_tokens"),
        "total_tokens": selected_attempt.get("total_tokens"),
        "latency_seconds": sum(float(item.get("latency_seconds") or 0.0) for item in attempts),
        "error": None if ok_count else selected_attempt.get("error"),
        "attempts": attempts,
    }

    with (probe_dir / "attempts.jsonl").open("w", encoding="utf-8") as handle:
        for attempt in attempts:
            handle.write(json.dumps(attempt, ensure_ascii=False) + "\n")
    (probe_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result

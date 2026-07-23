#!/usr/bin/env python3
from __future__ import annotations

import calendar
import json
import math
import re
import time
import urllib.error
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from runtime_utils import load_probe_json
except ImportError:  # pragma: no cover - allows direct script execution.
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from runtime_utils import load_probe_json  # type: ignore


DEFAULT_MODEL_META_DATABASE = Path(__file__).resolve().parent / "database" / "model_meta_db.json"
DEFAULT_MODEL_META_PROBE_PATH = "model_meta/model_meta_probe.json"

KNOWN_CONTEXT_BUCKETS: List[Tuple[str, int]] = [
    ("8k", 8192),
    ("16k", 16384),
    ("32k", 32768),
    ("64k", 65536),
    ("128k", 128000),
    ("200k", 200000),
    ("256k", 256000),
    ("1m", 1_000_000),
    ("2m", 2_000_000),
]


def load_model_meta_database(path: Path = DEFAULT_MODEL_META_DATABASE) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def load_model_meta_probe() -> Dict[str, Any]:
    return load_probe_json(DEFAULT_MODEL_META_PROBE_PATH)


def _first_text_line(value: str) -> str:
    cleaned = value.strip()
    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            for key in ("model_identity", "identity", "model", "answer", "name"):
                if payload.get(key):
                    return str(payload[key]).strip()
        if isinstance(payload, str):
            return payload.strip()
    except json.JSONDecodeError:
        pass

    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.I | re.S)
    cleaned = re.sub(r"</?think>", "", cleaned, flags=re.I)
    cleaned = re.sub(r"```(?:text|json)?", "", cleaned, flags=re.I).replace("```", "")
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    return lines[0] if lines else ""


def extract_self_claim(text: str) -> Optional[str]:
    claim = _first_text_line(text)
    claim = claim.strip().strip("\"'`*_ ")
    claim = re.sub(r"^(?:i am|i'm|this is|model identity:?|model:?|identity:?|我是|我的身份是|模型身份是)\s+", "", claim, flags=re.I)
    claim = claim.strip().strip("\"'`*_ ：:。,.，")
    claim = re.sub(r"\s+", " ", claim)
    return claim[:160] if claim else None


def _version(value: str) -> str:
    cleaned = value.replace("_", "-").replace(" ", "-")
    cleaned = re.sub(r"(?<=\d)-(?=\d)", ".", cleaned)
    return cleaned.strip(".-")


def claim_key(claim: str) -> str:
    lowered = claim.strip().lower()
    normalized = re.sub(r"[_/]+", "-", lowered)
    normalized = re.sub(r"\s+", "-", normalized)

    claude = re.search(r"claude[-\s]*(haiku|opus|sonnet)[-\s]*(\d(?:[-.\s]*\d)?)(?:[-\s]*\d{8})?", normalized)
    if claude:
        return f"anthropic/claude-{claude.group(1)}-{_version(claude.group(2))}"

    if "deepseek" in normalized:
        if re.search(r"v?4[-\s]*pro", normalized):
            return "deepseek/deepseek-v4-pro"
        if re.search(r"v?4[-\s]*flash", normalized):
            return "deepseek/deepseek-v4-flash"
        if re.search(r"r1", normalized):
            return "deepseek-r1"
        version = re.search(r"v?3(?:[-.\s]*(1|2))?", normalized)
        if version:
            suffix = f".{version.group(1)}" if version.group(1) else ""
            return f"deepseek-v3{suffix}"
        return "deepseek"

    gemini = re.search(r"gemini[-\s]*(\d(?:[-.\s]*\d)?)(?:[-\s]*(pro|flash))?", normalized)
    if gemini:
        suffix = f"-{gemini.group(2)}" if gemini.group(2) else ""
        return f"google/gemini-{_version(gemini.group(1))}{suffix}"

    gpt = re.search(r"\b(gpt[-\s]*\d(?:[-.\s]*\d)?|o\d(?:[-\s]*mini)?)\b", normalized)
    if gpt:
        return f"openai/{_version(gpt.group(1))}"

    if "kimi" in normalized:
        kimi = re.search(r"kimi[-\s]*k2(?:[-.\s]*(\d))?", normalized)
        if kimi:
            return f"moonshot/kimi-k2{'.' + kimi.group(1) if kimi.group(1) else ''}"
        return "moonshot/kimi"

    if "minimax" in normalized:
        minimax = re.search(r"m(?:ini)?max[-\s]*m?([12](?:[-.\s]*\d)?)", normalized)
        if minimax:
            return f"minimax/MiniMax-M{_version(minimax.group(1))}"
        return "minimax"

    qwen = re.search(r"qwen[-\s]*(\d(?:[-.\s]*\d)?(?:[-\s]*[a-z0-9]+)*)", normalized)
    if qwen:
        return f"qwen{_version(qwen.group(1))}"

    glm = re.search(r"glm[-\s]*(\d(?:[-.\s]*\d)?(?:[-\s]*(?:v|air|turbo))?)", normalized)
    if glm:
        return f"z-ai/glm-{_version(glm.group(1))}"

    doubao = re.search(r"doubao[-\s]*(seed[-\s]*\d(?:[-.\s]*\d)?(?:[-\s]*[a-z0-9]+)*)", normalized)
    if doubao:
        return f"doubao-{_version(doubao.group(1))}"

    key = re.sub(r"[^a-z0-9.+-]+", "-", lowered)
    return re.sub(r"-+", "-", key).strip("-")


def _json_context_value(text: str) -> Optional[int]:
    cleaned = text.strip()
    if not cleaned:
        return None
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.I).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    for key in ("context_window_tokens", "context_tokens", "max_context_tokens", "context_length"):
        value = payload.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value if value > 0 else None
        if isinstance(value, float) and math.isfinite(value) and value > 0:
            return int(value)
        if isinstance(value, str):
            parsed = extract_context_limit_claim(value)
            if parsed is not None:
                return parsed
    return None


def _scaled_number(number: str, suffix: str) -> Optional[int]:
    try:
        value = float(number.replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    unit = suffix.lower()
    if unit == "k":
        value *= 1_000
    elif unit == "m":
        value *= 1_000_000
    elif unit == "万":
        value *= 10_000
    elif unit == "千":
        value *= 1_000
    return int(round(value))


def extract_context_limit_claim(text: str) -> Optional[int]:
    value = str(text or "").strip()
    if not value:
        return None
    if re.fullmatch(r"(?i)\s*(unknown|unk|n/a|null|none|不知道|无法确定|不确定)\s*", value):
        return None

    parsed_json = _json_context_value(value)
    if parsed_json is not None:
        return parsed_json

    normalized = value.replace("，", ",")
    pure_number = re.fullmatch(r"\s*(\d{1,3}(?:,\d{3})+|\d+)\s*", normalized)
    if pure_number:
        return int(pure_number.group(1).replace(",", ""))

    compact = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kKmM万千])\s*", normalized)
    if compact:
        return _scaled_number(compact.group(1), compact.group(2))

    matches = list(re.finditer(r"(\d+(?:,\d{3})+|\d+(?:\.\d+)?)\s*([kKmM万千])?", normalized))
    candidates: List[int] = []
    for match in matches:
        parsed = _scaled_number(match.group(1), match.group(2) or "")
        if parsed is not None and parsed >= 1024:
            candidates.append(parsed)
    if len(candidates) == 1:
        return candidates[0]

    with_suffix = [
        _scaled_number(match.group(1), match.group(2) or "")
        for match in matches
        if match.group(2)
    ]
    with_suffix = [item for item in with_suffix if item is not None and item >= 1024]
    return with_suffix[0] if len(with_suffix) == 1 else None


def context_bucket(value: Optional[int]) -> Optional[str]:
    if value is None or value <= 0:
        return None
    best_label = None
    best_score = float("inf")
    for label, reference in KNOWN_CONTEXT_BUCKETS:
        score = abs(math.log(max(value, 1) / reference))
        if score < best_score:
            best_label = label
            best_score = score
    return best_label


def bucket_reference_tokens(bucket: str) -> Optional[int]:
    for label, reference in KNOWN_CONTEXT_BUCKETS:
        if label == bucket:
            return reference
    return None


def _last_day(year: int, month: int) -> int:
    return calendar.monthrange(year, month)[1]


def extract_cutoff_date(text: str) -> Optional[str]:
    value = text.strip()
    patterns = [
        r"\b(20\d{2})[/-](\d{1,2})[/-](\d{1,2})\b",
        r"(20\d{2})年(\d{1,2})月(\d{1,2})日",
    ]
    for pattern in patterns:
        match = re.search(pattern, value)
        if match:
            year, month, day = (int(part) for part in match.groups())
            if 1 <= month <= 12 and 1 <= day <= _last_day(year, month):
                return f"{year:04d}/{month:02d}/{day:02d}"

    month_patterns = [
        r"\b(20\d{2})[/-](\d{1,2})\b",
        r"(20\d{2})年(\d{1,2})月",
    ]
    for pattern in month_patterns:
        match = re.search(pattern, value)
        if match:
            year, month = (int(part) for part in match.groups())
            if 1 <= month <= 12:
                return f"{year:04d}/{month:02d}/{_last_day(year, month):02d}"
    return None


def _request_body(api_config: Dict[str, Any], prompt: str, max_tokens: int, param_profile) -> Dict[str, Any]:
    profile = param_profile(str(api_config["model"]))
    body: Dict[str, Any] = {
        "model": api_config["model"],
        "messages": [{"role": "user", "content": prompt}],
    }
    if not profile["omit_temperature"]:
        body["temperature"] = float(api_config.get("temperature", 0.0))
    if profile["max_tokens_field"] == "max_completion_tokens":
        body["max_completion_tokens"] = max_tokens
    else:
        body["max_tokens"] = max_tokens
    if api_config.get("top_p") is not None and not profile["omit_top_p"]:
        body["top_p"] = float(api_config["top_p"])
    body.update(profile["extra_body"])
    body.update(api_config.get("extra_body") or {})
    return body


def _parse_attempt(kind: str, raw_answer: str) -> Dict[str, Any]:
    if kind == "self_claim":
        claim = extract_self_claim(raw_answer)
        return {"claim": claim, "claim_key": claim_key(claim) if claim else None}
    if kind == "context_limit":
        tokens = extract_context_limit_claim(raw_answer)
        bucket = context_bucket(tokens)
        return {
            "claimed_context_tokens": tokens,
            "context_bucket": bucket,
            "bucket_reference_tokens": bucket_reference_tokens(bucket) if bucket else None,
        }
    if kind == "cutoff_date":
        return {"cutoff_date": extract_cutoff_date(raw_answer)}
    return {}


def _majority(values: List[str], *, min_count: int = 2) -> tuple[Optional[str], int, Dict[str, int]]:
    counts = Counter(values)
    if not counts:
        return None, 0, {}
    value, count = counts.most_common(1)[0]
    tied = [item for item, item_count in counts.items() if item_count == count]
    if count < min_count or len(tied) > 1:
        return None, 0, dict(sorted(counts.items()))
    return value, count, dict(sorted(counts.items()))


def _select_context_value(attempts: List[Dict[str, Any]], bucket: Optional[str]) -> Optional[int]:
    if not bucket:
        return None
    values = [
        int(item["claimed_context_tokens"])
        for item in attempts
        if item.get("context_bucket") == bucket and item.get("claimed_context_tokens") is not None
    ]
    return Counter(values).most_common(1)[0][0] if values else None


def _summarize_meta_attempts(attempts: List[Dict[str, Any]], probe_set: Dict[str, Any]) -> Dict[str, Any]:
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for attempt in attempts:
        by_kind.setdefault(str(attempt.get("kind") or ""), []).append(attempt)

    self_claim_values = [str(item.get("claim_key")) for item in by_kind.get("self_claim", []) if item.get("claim_key")]
    claim_key_value, claim_count, claim_counts = _majority(self_claim_values)
    claim_attempt = next(
        (item for item in by_kind.get("self_claim", []) if claim_key_value and item.get("claim_key") == claim_key_value),
        next((item for item in by_kind.get("self_claim", []) if item.get("status") == "ok"), {}),
    )

    context_values = [str(item.get("context_bucket")) for item in by_kind.get("context_limit", []) if item.get("context_bucket")]
    context_bucket_value, context_count, context_counts = _majority(context_values)
    context_tokens = _select_context_value(by_kind.get("context_limit", []), context_bucket_value)

    date_values = [str(item.get("cutoff_date")) for item in by_kind.get("cutoff_date", []) if item.get("cutoff_date")]
    cutoff_date, cutoff_count, cutoff_counts = _majority(date_values)

    ok_count = sum(1 for item in attempts if item.get("status") == "ok")
    return {
        "enabled": True,
        "status": "ok" if any([claim_key_value, context_bucket_value, cutoff_date]) else ("no_majority" if ok_count else "failed"),
        "probe_id": str(probe_set.get("probe_id") or "model_meta"),
        "self_claim": {
            "claim": claim_attempt.get("claim") if claim_key_value else None,
            "claim_key": claim_key_value,
            "claim_counts": claim_counts,
            "majority_count": claim_count,
        },
        "context_limit": {
            "claimed_context_tokens": context_tokens,
            "context_bucket": context_bucket_value,
            "bucket_reference_tokens": bucket_reference_tokens(context_bucket_value) if context_bucket_value else None,
            "bucket_counts": context_counts,
            "majority_count": context_count,
        },
        "cutoff_date": {
            "cutoff_date": cutoff_date,
            "date_counts": cutoff_counts,
            "majority_count": cutoff_count,
        },
        "ok_count": ok_count,
        "attempts": attempts,
    }


def run_model_meta_probe(
    *,
    api_config: Dict[str, Any],
    output_dir: Path,
    post_json,
    response_text,
    usage_value,
    param_profile,
) -> Dict[str, Any]:
    probe_set = load_model_meta_probe()
    probes = probe_set["probes"]
    probe_dir = output_dir / "model_meta_fingerprint"
    probe_dir.mkdir(parents=True, exist_ok=True)
    messages_dir = probe_dir / "messages"
    messages_dir.mkdir(parents=True, exist_ok=True)

    attempts: List[Dict[str, Any]] = []
    for probe_index, probe in enumerate(probes, start=1):
        probe_id = str(probe["probe_id"])
        probe_key = str(probe.get("probe_key") or probe_id)
        kind = str(probe["kind"])
        prompt = str(probe["prompt"])
        repeat_count = int(probe.get("repeat_count") or 3)
        max_tokens = int(probe.get("max_tokens") or probe_set.get("max_tokens") or 1024)
        request_body = _request_body(api_config, prompt, max_tokens, param_profile)
        (messages_dir / f"{probe_index:03d}_{probe_id}.json").write_text(
            json.dumps(request_body["messages"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        for repeat in range(1, repeat_count + 1):
            started = time.perf_counter()
            base = {
                "probe_id": probe_id,
                "probe_key": probe_key,
                "kind": kind,
                "repeat": repeat,
            }
            try:
                payload = post_json(
                    url=api_config["chat_completions_url"],
                    api_key=api_config["api_key"],
                    org_id=api_config["org_id"],
                    headers=api_config["headers"],
                    request_body=request_body,
                    timeout=float(api_config["timeout"]),
                )
                usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
                raw_answer = response_text(payload)
                attempts.append(
                    {
                        **base,
                        "status": "ok",
                        "raw_answer": raw_answer,
                        **_parse_attempt(kind, raw_answer),
                        "prompt_tokens": usage_value(usage, "prompt_tokens"),
                        "completion_tokens": usage_value(usage, "completion_tokens"),
                        "reasoning_tokens": usage_value(usage, "reasoning_tokens"),
                        "total_tokens": usage_value(usage, "total_tokens"),
                        "latency_seconds": time.perf_counter() - started,
                        "error": None,
                    }
                )
            except urllib.error.HTTPError as exc:
                attempts.append(
                    {
                        **base,
                        "status": "http_error",
                        "raw_answer": "",
                        "latency_seconds": time.perf_counter() - started,
                        "error": exc.read().decode("utf-8", "replace"),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - probe failures are recorded as data.
                attempts.append(
                    {
                        **base,
                        "status": "runtime_error",
                        "raw_answer": "",
                        "latency_seconds": time.perf_counter() - started,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    result = _summarize_meta_attempts(attempts, probe_set)
    with (probe_dir / "attempts.jsonl").open("w", encoding="utf-8") as handle:
        for attempt in attempts:
            handle.write(json.dumps(attempt, ensure_ascii=False) + "\n")
    (probe_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def _index_candidates(index: Dict[str, Any], key: Optional[str]) -> List[str]:
    if not key:
        return []
    values = index.get(str(key))
    if not isinstance(values, list):
        return []
    return sorted(str(value) for value in values if str(value).strip())


def model_meta_candidates(
    *,
    model_meta: Dict[str, Any],
    database: Dict[str, Any],
) -> Dict[str, Any]:
    self_claim = model_meta.get("self_claim") if isinstance(model_meta.get("self_claim"), dict) else {}
    context_limit = model_meta.get("context_limit") if isinstance(model_meta.get("context_limit"), dict) else {}
    cutoff_date = model_meta.get("cutoff_date") if isinstance(model_meta.get("cutoff_date"), dict) else {}
    self_claim_index = database.get("self_claim_index") if isinstance(database.get("self_claim_index"), dict) else {}
    context_index = database.get("context_bucket_index") if isinstance(database.get("context_bucket_index"), dict) else {}
    cutoff_index = database.get("cutoff_date_index") if isinstance(database.get("cutoff_date_index"), dict) else {}

    field_candidates = {
        "self_claim": _index_candidates(self_claim_index, self_claim.get("claim_key")),
        "context_limit": _index_candidates(context_index, context_limit.get("context_bucket")),
        "cutoff_date": _index_candidates(cutoff_index, cutoff_date.get("cutoff_date")),
    }
    scores: Dict[str, float] = {}
    for model in field_candidates["self_claim"]:
        scores[model] = scores.get(model, 0.0) + 2.0
    for model in field_candidates["context_limit"]:
        scores[model] = scores.get(model, 0.0) + 0.5
    for model in field_candidates["cutoff_date"]:
        scores[model] = scores.get(model, 0.0) + 0.75

    ranked = []
    for model, score in sorted(scores.items(), key=lambda item: (-item[1], item[0])):
        ranked.append(
            {
                "model": model,
                "score": round(score, 4),
                "self_claim_match": model in field_candidates["self_claim"],
                "context_limit_match": model in field_candidates["context_limit"],
                "cutoff_date_match": model in field_candidates["cutoff_date"],
            }
        )
    top_score = ranked[0]["score"] if ranked else 0
    candidates = [item["model"] for item in ranked if item["score"] == top_score]
    return {
        "candidates": candidates,
        "field_candidates": field_candidates,
        "top_candidates": ranked[:12],
    }

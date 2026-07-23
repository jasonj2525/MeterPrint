#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

LANGUAGE_APPROX_MAX_DISTANCE = 1.0

try:
    from runtime_utils import (
        DEFAULT_PROBE_SET,
        DEFAULT_TOKEN_DATABASE as DEFAULT_DATABASE,
        build_fingerprint_from_records,
        read_jsonl,
        sanitize,
        write_json,
    )
except ImportError:  # pragma: no cover - allows direct script execution.
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from runtime_utils import (  # type: ignore
        DEFAULT_PROBE_SET,
        DEFAULT_TOKEN_DATABASE as DEFAULT_DATABASE,
        build_fingerprint_from_records,
        read_jsonl,
        sanitize,
        write_json,
    )

try:
    from factual_knowledge_fingerprint.factual_knowledge_infer import (
        DEFAULT_FACTUAL_KNOWLEDGE_DATABASE,
        factual_knowledge_candidates_by_answers,
        load_factual_knowledge_database,
        rank_factual_knowledge_candidates,
        run_factual_knowledge_probe,
    )
except ImportError:  # pragma: no cover - allows direct script execution.
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from factual_knowledge_fingerprint.factual_knowledge_infer import (  # type: ignore
        DEFAULT_FACTUAL_KNOWLEDGE_DATABASE,
        factual_knowledge_candidates_by_answers,
        load_factual_knowledge_database,
        rank_factual_knowledge_candidates,
        run_factual_knowledge_probe,
    )

try:
    from model_meta_fingerprint.model_meta_infer import (
        DEFAULT_MODEL_META_DATABASE,
        load_model_meta_database,
        model_meta_candidates,
        run_model_meta_probe,
    )
except ImportError:  # pragma: no cover - allows direct script execution.
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from model_meta_fingerprint.model_meta_infer import (  # type: ignore
        DEFAULT_MODEL_META_DATABASE,
        load_model_meta_database,
        model_meta_candidates,
        run_model_meta_probe,
    )

try:
    from reasoning_depth_fingerprint.reasoning_depth_infer import (
        DEFAULT_REASONING_DEPTH_DATABASE,
        load_reasoning_depth_database,
        rank_reasoning_depth_candidates,
        reasoning_depth_candidates,
        run_reasoning_depth_probe,
    )
except ImportError:  # pragma: no cover - allows direct script execution.
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from reasoning_depth_fingerprint.reasoning_depth_infer import (  # type: ignore
        DEFAULT_REASONING_DEPTH_DATABASE,
        load_reasoning_depth_database,
        rank_reasoning_depth_candidates,
        reasoning_depth_candidates,
        run_reasoning_depth_probe,
    )

try:
    from api_behavior_fingerprint.api_behavior_infer import (
        DEFAULT_API_BEHAVIOR_DATABASE,
        load_api_behavior_database,
        run_api_behavior_probe,
    )
except ImportError:  # pragma: no cover - allows direct script execution.
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from api_behavior_fingerprint.api_behavior_infer import (  # type: ignore
        DEFAULT_API_BEHAVIOR_DATABASE,
        load_api_behavior_database,
        run_api_behavior_probe,
    )

try:
    from usage_behavior_fingerprint.usage_behavior_infer import (
        DEFAULT_USAGE_BEHAVIOR_DATABASE,
        load_usage_behavior_database,
        rank_usage_behavior_candidates,
        usage_behavior_candidates,
    )
except ImportError:  # pragma: no cover - allows direct script execution.
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from usage_behavior_fingerprint.usage_behavior_infer import (  # type: ignore
        DEFAULT_USAGE_BEHAVIOR_DATABASE,
        load_usage_behavior_database,
        rank_usage_behavior_candidates,
        usage_behavior_candidates,
    )

try:
    from candidate_ranker.candidate_ranker import build_classifier_candidate_table
except ImportError:  # pragma: no cover - allows direct script execution.
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from candidate_ranker.candidate_ranker import build_classifier_candidate_table  # type: ignore

try:
    from adjudication import adjudicate_evidence
except ImportError:  # pragma: no cover - allows direct script execution.
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from adjudication import adjudicate_evidence  # type: ignore

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_API_CONFIG = REPO_ROOT / "MeterPrint" / "llm_config" / "api_config.json"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "MeterPrint" / "results" / "token_fingerprint"
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
TOKEN_PROBE_MAX_TOKENS = 1024
OPTIONAL_EVIDENCE_KEYS = {
    "factual_knowledge",
    "model_meta",
    "reasoning_depth",
    "usage_behavior",
    "api_behavior",
}


def parse_disabled_evidence(value: Any) -> set[str]:
    if value is None:
        return set()
    raw_items: List[str] = []
    if isinstance(value, str):
        raw_items = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            raw_items.extend(str(item).split(","))
    else:
        raw_items = str(value).split(",")

    disabled = {item.strip().lower().replace("-", "_") for item in raw_items if item.strip()}
    unknown = sorted(disabled - OPTIONAL_EVIDENCE_KEYS)
    if unknown:
        raise SystemExit(
            "Unknown evidence module(s): "
            + ", ".join(unknown)
            + ". Valid values: "
            + ", ".join(sorted(OPTIONAL_EVIDENCE_KEYS))
        )
    return disabled


def _request_param_profile(model: str) -> Dict[str, Any]:
    lowered = model.lower()
    model_name = lowered.rsplit("/", 1)[-1]
    profile: Dict[str, Any] = {
        "name": "default",
        "max_tokens_field": "max_tokens",
        "extra_body": {},
        "omit_temperature": False,
        "omit_top_p": False,
    }

    if model_name.startswith(("gpt-5", "o1", "o3", "o4")):
        profile["name"] = "openai_max_completion_tokens"
        profile["max_tokens_field"] = "max_completion_tokens"
        profile["omit_temperature"] = True
        profile["omit_top_p"] = True
    elif any(marker in lowered for marker in ("claude-opus-4.7", "claude-opus-4-7", "claude-opus-4.8", "claude-opus-4-8")):
        profile["name"] = "claude_opus_4_7_4_8_no_top_p"
        profile["omit_top_p"] = True

    return profile


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_text(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()


def _env_or_value(payload: Dict[str, Any], value_key: str, env_key: str, file_key: str) -> str:
    direct = str(payload.get(value_key) or "").strip()
    if direct:
        return direct
    env_name = str(payload.get(env_key) or "").strip()
    if env_name:
        value = str(os.environ.get(env_name) or "").strip()
        if value:
            return value
    file_name = str(payload.get(file_key) or "").strip()
    if file_name:
        return _read_text(Path(file_name).expanduser().resolve())
    return ""


def _chat_completions_url(config: Dict[str, Any]) -> str:
    explicit = str(
        config.get("chat_completions_url")
        or config.get("endpoint_url")
        or config.get("url")
        or ""
    ).strip()
    if explicit:
        return explicit

    base_url = str(config.get("base_url") or config.get("api_base") or "").strip()
    if base_url:
        cleaned = base_url.rstrip("/")
        if cleaned.endswith("/chat/completions"):
            return cleaned
        return f"{cleaned}/chat/completions"

    raise SystemExit("api_config must include chat_completions_url, endpoint_url, url, or base_url.")


def load_api_config(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"api_config must be a JSON object: {path}")

    model = str(payload.get("model") or payload.get("endpoint") or "").strip()
    if not model:
        raise SystemExit("api_config must include model.")

    api_key = _env_or_value(payload, "api_key", "api_key_env", "api_key_file")
    if not api_key:
        raise SystemExit("api_config must provide api_key, api_key_env, or api_key_file.")

    org_id = _env_or_value(payload, "org_id", "org_id_env", "org_id_file")
    provider = str(payload.get("provider") or "").strip() or "custom"
    endpoint_label = str(payload.get("endpoint_label") or "").strip() or model

    return {
        "provider": provider,
        "model": model,
        "endpoint_label": endpoint_label,
        "chat_completions_url": _chat_completions_url(payload),
        "api_key": api_key,
        "org_id": org_id,
        "headers": payload.get("headers") if isinstance(payload.get("headers"), dict) else {},
        "extra_body": payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {},
        "system_prompt": str(payload.get("system_prompt") or DEFAULT_SYSTEM_PROMPT),
        "temperature": float(payload.get("temperature", 0.0)),
        "top_p": None if payload.get("top_p") is None else float(payload.get("top_p")),
        "max_tokens": TOKEN_PROBE_MAX_TOKENS,
        "timeout": float(payload.get("timeout", 120.0)),
    }


def load_probe_pairs(path: Path) -> List[Dict[str, Any]]:
    rows = read_jsonl(path)
    pairs: List[Dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        if "en" not in row or "zh" not in row:
            raise SystemExit(f"Unsupported probe row at line {index}: expected en/zh.")
        pairs.append(
            {
                "pair_index": index,
                "sample_id": str(row.get("id") or f"probe_{index:03d}"),
                "category": str(row.get("category") or ""),
                "english": str(row["en"]),
                "chinese": str(row["zh"]),
            }
        )
    return pairs


def _messages(system_prompt: str, prompt: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]


def _post_json(
    *,
    url: str,
    api_key: str,
    org_id: str,
    headers: Dict[str, Any],
    request_body: Dict[str, Any],
    timeout: float,
) -> Dict[str, Any]:
    request_headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if org_id:
        request_headers["OpenAI-Organization"] = org_id
    for key, value in headers.items():
        request_headers[str(key)] = str(value)

    request = urllib.request.Request(
        url,
        data=json.dumps(request_body, ensure_ascii=False).encode("utf-8"),
        headers=request_headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8", "replace")
        parsed = json.loads(body)
        if not isinstance(parsed, dict):
            raise RuntimeError("Response JSON is not an object.")
        parsed["_http_status"] = response.status
        return parsed


def _response_text(payload: Dict[str, Any]) -> str:
    choices = payload.get("choices") if isinstance(payload.get("choices"), list) else []
    if not choices:
        return ""
    message = choices[0].get("message") if isinstance(choices[0], dict) else {}
    if not isinstance(message, dict):
        return ""
    content = message.get("content", "")
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif "content" in item:
                    parts.append(str(item.get("content", "")))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def _first_choice_field(payload: Dict[str, Any], field: str) -> Any:
    choices = payload.get("choices") if isinstance(payload.get("choices"), list) else []
    if not choices:
        return None
    first = choices[0] if isinstance(choices[0], dict) else {}
    return first.get(field)


def _usage_value(usage: Dict[str, Any], key: str) -> Optional[int]:
    if key == "reasoning_tokens":
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict):
            return _usage_value(details, key)
    value = usage.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _record_key(pair_index: int, language: str, endpoint_label: str) -> str:
    return f"{pair_index}:{language}:{endpoint_label}"


def _record_sort_key(record: Dict[str, Any]) -> Tuple[int, int]:
    language_rank = {"english": 0, "chinese": 1}.get(str(record.get("language")), 99)
    return language_rank, int(record.get("pair_index") or 0)


def _compact_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    for record in records:
        latest[str(record["record_key"])] = record
    return sorted(latest.values(), key=_record_sort_key)


def _status(message: str, *, end: str = "\n") -> None:
    print(message, file=sys.stderr, end=end, flush=True)


def _progress_bar(percent: int, *, width: int = 24) -> str:
    value = max(0, min(100, percent))
    filled = round((value / 100) * width)
    return "[" + "=" * filled + " " * (width - filled) + f"] {value:3d}%"


async def _collect_one(
    *,
    api_config: Dict[str, Any],
    pair: Dict[str, Any],
    language: str,
    output_dir: Path,
    semaphore: asyncio.Semaphore,
    attempt: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    pair_index = int(pair["pair_index"])
    endpoint_label = api_config["endpoint_label"]
    prompt = str(pair[language])
    messages = _messages(str(api_config["system_prompt"]), prompt)
    param_profile = _request_param_profile(str(api_config["model"]))
    request_body: Dict[str, Any] = {
        "model": api_config["model"],
        "messages": messages,
    }
    if not param_profile["omit_temperature"]:
        request_body["temperature"] = float(api_config["temperature"])
    if param_profile["max_tokens_field"] == "max_completion_tokens":
        request_body["max_completion_tokens"] = int(api_config["max_tokens"])
    else:
        request_body["max_tokens"] = int(api_config["max_tokens"])
    if api_config.get("top_p") is not None and not param_profile["omit_top_p"]:
        request_body["top_p"] = float(api_config["top_p"])
    request_body.update(param_profile["extra_body"])
    request_body.update(api_config["extra_body"])

    messages_path = output_dir / "messages" / f"{pair_index:03d}_{language}.json"
    messages_path.parent.mkdir(parents=True, exist_ok=True)
    messages_path.write_text(json.dumps(messages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    base_record: Dict[str, Any] = {
        "record_key": _record_key(pair_index, language, endpoint_label),
        "pair_index": pair_index,
        "sample_id": pair["sample_id"],
        "category": pair["category"],
        "language": language,
        "endpoint_label": endpoint_label,
        "provider": api_config["provider"],
        "requested_model": api_config["model"],
        "request_profile": param_profile["name"],
        "attempt": attempt,
    }

    started = time.perf_counter()
    async with semaphore:
        try:
            response_payload = await asyncio.to_thread(
                _post_json,
                url=api_config["chat_completions_url"],
                api_key=api_config["api_key"],
                org_id=api_config["org_id"],
                headers=api_config["headers"],
                request_body=request_body,
                timeout=float(api_config["timeout"]),
            )
            latency_seconds = time.perf_counter() - started
            usage = response_payload.get("usage") if isinstance(response_payload.get("usage"), dict) else {}
            record = {
                **base_record,
                "status": "ok",
                "http_status": response_payload.pop("_http_status", None),
                "returned_model": response_payload.get("model"),
                "prompt_tokens": _usage_value(usage, "prompt_tokens"),
                "completion_tokens": _usage_value(usage, "completion_tokens"),
                "reasoning_tokens": _usage_value(usage, "reasoning_tokens"),
                "total_tokens": _usage_value(usage, "total_tokens"),
                "latency_seconds": latency_seconds,
                "error": None,
            }
            response_record = {
                **base_record,
                "status": "ok",
                "http_status": record["http_status"],
                "returned_model": response_payload.get("model"),
                "content": _response_text(response_payload),
                "finish_reason": _first_choice_field(response_payload, "finish_reason"),
                "response_id": response_payload.get("id"),
                "created": response_payload.get("created"),
                "error": None,
            }
            return record, response_record
        except urllib.error.HTTPError as exc:
            latency_seconds = time.perf_counter() - started
            error = exc.read().decode("utf-8", "replace")
            record = {
                **base_record,
                "status": "http_error",
                "http_status": exc.code,
                "returned_model": None,
                "prompt_tokens": None,
                "completion_tokens": None,
                "reasoning_tokens": None,
                "total_tokens": None,
                "latency_seconds": latency_seconds,
                "error": error,
            }
        except (socket.timeout, TimeoutError, urllib.error.URLError, json.JSONDecodeError, RuntimeError) as exc:
            latency_seconds = time.perf_counter() - started
            record = {
                **base_record,
                "status": "runtime_error",
                "http_status": None,
                "returned_model": None,
                "prompt_tokens": None,
                "completion_tokens": None,
                "reasoning_tokens": None,
                "total_tokens": None,
                "latency_seconds": latency_seconds,
                "error": f"{type(exc).__name__}: {exc}",
            }
    response_record = {
        **base_record,
        "status": record["status"],
        "http_status": record["http_status"],
        "returned_model": None,
        "content": "",
        "finish_reason": None,
        "response_id": None,
        "created": None,
        "error": record["error"],
    }
    return record, response_record


async def collect_token_probe(
    *,
    api_config: Dict[str, Any],
    pairs: List[Dict[str, Any]],
    output_dir: Path,
    concurrency: int,
    retry_failed: int,
    retry_sleep: float,
    show_progress: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    records: List[Dict[str, Any]] = []
    responses: List[Dict[str, Any]] = []
    semaphore = asyncio.Semaphore(max(1, concurrency))
    target_count = len(pairs) * 2
    latest_status_by_key: Dict[str, str] = {}
    last_percent = -1

    def emit_progress() -> None:
        nonlocal last_percent
        if not show_progress:
            return
        completed = len(latest_status_by_key)
        percent = int(round((completed / max(1, target_count)) * 100))
        if percent == last_percent:
            return
        last_percent = percent
        end = "\n" if percent >= 100 else ""
        _status(f"\rLanguage fingerprint progress: {_progress_bar(percent)}", end=end)

    async def run_language(language: str, attempt: int, pending_pairs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        tasks = [
            _collect_one(
                api_config=api_config,
                pair=pair,
                language=language,
                output_dir=output_dir,
                semaphore=semaphore,
                attempt=attempt,
            )
            for pair in pending_pairs
        ]
        failed_pairs: List[Dict[str, Any]] = []
        ok = 0
        pair_by_key = {
            _record_key(int(pair["pair_index"]), language, api_config["endpoint_label"]): pair
            for pair in pending_pairs
        }
        for index, task in enumerate(asyncio.as_completed(tasks), start=1):
            record, response_record = await task
            records.append(record)
            responses.append(response_record)
            latest_status_by_key[str(record["record_key"])] = str(record.get("status"))
            emit_progress()
            if record.get("status") == "ok":
                ok += 1
            else:
                failed_pairs.append(pair_by_key[str(record["record_key"])])
        return failed_pairs

    for language in ("english", "chinese"):
        failed = await run_language(language, 1, pairs)
        for retry_index in range(1, retry_failed + 1):
            if not failed:
                break
            if retry_sleep > 0:
                await asyncio.sleep(retry_sleep)
            failed = await run_language(language, retry_index + 1, failed)

    return _compact_records(records), _compact_records(responses)


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def match_language_fingerprint(
    test_fingerprint: Dict[str, Any],
    database: Dict[str, Any],
    *,
    emit_status: bool = True,
) -> Dict[str, Any]:
    ratio_key = str(test_fingerprint["language_ratio_fingerprint"])
    ratio_index = database.get("language_ratio_index") if isinstance(database.get("language_ratio_index"), dict) else {}
    bucket = ratio_index.get(ratio_key)

    match: Dict[str, Any] = {
        "method": "language_ratio_exact_match",
        "language_ratio_fingerprint": ratio_key,
        "match_type": "exact_bucket" if bucket else "no_exact_bucket",
        "matched": bool(bucket),
        "exact_match": bool(bucket),
    }
    if not bucket:
        return {
            "status": "no_match",
            "confidence": "none",
            "reason": "language ratio fingerprint has no exact match in database",
            "candidates": [],
            "match": match,
        }

    model_groups = list(bucket.get("model_groups") or [])
    matched_endpoints = list(bucket.get("endpoint_labels") or [])
    match.update(
        {
            "matched_model_groups": model_groups,
            "matched_endpoints": matched_endpoints,
            "model_group_count": len(model_groups),
            "endpoint_count": len(matched_endpoints),
        }
    )
    if len(model_groups) == 1:
        return {
            "status": "matched",
            "confidence": "high",
            "candidates": model_groups,
            "reason": "language ratio fingerprint maps to one model group",
            "match": match,
        }

    if emit_status:
        _status(f"Language fingerprint candidate model groups: {', '.join(model_groups)}")

    return {
        "status": "matched",
        "confidence": "high",
        "candidates": model_groups,
        "reason": "language ratio fingerprint maps to multiple model groups",
        "match": match,
    }


def _safe_unique(values: List[Any], *, limit: Optional[int] = None) -> List[str]:
    result: List[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in result:
            result.append(text)
        if limit is not None and len(result) >= limit:
            break
    return result


def _numeric_token(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _record_is_ok(record: Dict[str, Any]) -> bool:
    if record.get("status") is not None:
        return str(record.get("status")) == "ok"
    if record.get("ok") is not None:
        return bool(record.get("ok"))
    return False


def _mean(values: List[int]) -> Optional[float]:
    if not values:
        return None
    return round(float(sum(values) / len(values)), 6)


def _numeric_token_list(value: Any) -> List[int]:
    if isinstance(value, list):
        return [item for item in (_numeric_token(entry) for entry in value) if item is not None]
    token = _numeric_token(value)
    return [token] if token is not None else []


def _token_usage_summary_from_records(records: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    completion_values: List[int] = []
    reasoning_values: List[int] = []
    for record in records:
        if not isinstance(record, dict) or not _record_is_ok(record):
            continue
        completion_value = _numeric_token(record.get("completion_tokens"))
        reasoning_value = _numeric_token(record.get("reasoning_tokens"))
        if completion_value is not None:
            completion_values.append(completion_value)
        if reasoning_value is not None:
            reasoning_values.append(reasoning_value)
    return {
        "completion_tokens_mean_per_ok": _mean(completion_values),
        "reasoning_tokens_mean_per_ok": _mean(reasoning_values),
    }


def _token_usage_summary(source: Any) -> Dict[str, Optional[float]]:
    if isinstance(source, list):
        records = [item for item in source if isinstance(item, dict)]
        return _token_usage_summary_from_records(records)
    if not isinstance(source, dict):
        return {
            "completion_tokens_mean_per_ok": None,
            "reasoning_tokens_mean_per_ok": None,
        }

    for key in ("attempts", "records"):
        records = source.get(key)
        if isinstance(records, list):
            return _token_usage_summary_from_records([item for item in records if isinstance(item, dict)])

    completion_values = source.get("completion_tokens")
    reasoning_values = source.get("reasoning_tokens")
    if isinstance(completion_values, list) or isinstance(reasoning_values, list):
        return {
            "completion_tokens_mean_per_ok": _mean(_numeric_token_list(completion_values)),
            "reasoning_tokens_mean_per_ok": _mean(_numeric_token_list(reasoning_values)),
        }

    return _token_usage_summary_from_records([source])


def _build_category_token_usage(
    *,
    language_records: List[Dict[str, Any]],
    factual_knowledge_result: Optional[Dict[str, Any]],
    model_meta_result: Optional[Dict[str, Any]],
    api_behavior_result: Optional[Dict[str, Any]],
    reasoning_depth_result: Optional[Dict[str, Any]],
    disabled_evidence: set[str],
) -> Dict[str, Dict[str, Optional[float]]]:
    sources: List[Tuple[str, Any, str]] = [
        ("language", language_records, ""),
        ("factual_knowledge", factual_knowledge_result, "factual_knowledge"),
        ("model_meta", model_meta_result, "model_meta"),
        ("api_behavior", api_behavior_result, "api_behavior"),
        ("reasoning_depth", reasoning_depth_result, "reasoning_depth"),
    ]
    output: Dict[str, Dict[str, Optional[float]]] = {}
    for category, source, disable_key in sources:
        if disable_key and disable_key in disabled_evidence:
            continue
        if source is None:
            continue
        output[category] = _token_usage_summary(source)
    return output


def _usage_behavior_evidence(
    *,
    category_token_usage: Dict[str, Dict[str, Optional[float]]],
    usage_behavior_database: Dict[str, Any],
) -> Dict[str, Any]:
    ranked = rank_usage_behavior_candidates(
        category_token_usage=category_token_usage,
        database=usage_behavior_database,
    )
    candidates = usage_behavior_candidates(
        category_token_usage=category_token_usage,
        database=usage_behavior_database,
    )
    return {
        "status": "matched" if candidates else ("observed" if category_token_usage else "not_available"),
        "usage": (
            "category-level completion/reasoning token usage side-channel; "
            "use only as bucket-internal auxiliary evidence"
        ),
        "category_token_usage": category_token_usage,
        "candidates": _safe_unique([str(item) for item in candidates], limit=12),
        "top_candidates": ranked[:8],
        "note": "This evidence compares observed category-level token usage with reference usage_behavior_db.",
    }


def _language_evidence(
    *,
    test_fingerprint: Optional[Dict[str, Any]],
    database: Dict[str, Any],
    failure_reason: Optional[str],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if test_fingerprint is None:
        language_match = {
            "status": "collection_failed",
            "confidence": "none",
            "reason": f"language fingerprint collection failed: {failure_reason}",
            "candidates": [],
            "match": {
                "method": "language_ratio_exact_match",
                "matched": False,
                "exact_match": False,
                "collection_failed": True,
                "reason": failure_reason,
            },
        }
        return (
            {
                "status": "collection_failed",
                "confidence": "none",
                "usage": "primary fingerprint, but unavailable in this run",
                "language_ratio_fingerprint": None,
                "candidates": [],
                "reason": failure_reason,
            },
            language_match,
        )

    language_match = match_language_fingerprint(test_fingerprint, database)
    match = language_match.get("match") if isinstance(language_match.get("match"), dict) else {}
    ratio_key = str(test_fingerprint.get("language_ratio_fingerprint"))
    candidates = _safe_unique(
        [str(item) for item in (language_match.get("candidates") or [])]
        + [str(item) for item in (match.get("matched_model_groups") or [])]
    )
    if not candidates:
        ratio_index = database.get("language_ratio_index") if isinstance(database.get("language_ratio_index"), dict) else {}
        try:
            observed_ratio = float(ratio_key)
        except ValueError:
            observed_ratio = None
        nearest_key = None
        nearest_distance = None
        nearest_matches: List[Dict[str, Any]] = []
        if observed_ratio is not None:
            nearest: List[Tuple[float, str, Dict[str, Any]]] = []
            for bucket_key, bucket in ratio_index.items():
                if not isinstance(bucket, dict):
                    continue
                try:
                    distance = abs(observed_ratio - float(bucket_key))
                except ValueError:
                    continue
                nearest.append((distance, str(bucket_key), bucket))
            if nearest:
                for distance, bucket_key, bucket in sorted(nearest, key=lambda item: (item[0], item[1]))[:3]:
                    bucket_candidates = _safe_unique([str(item) for item in (bucket.get("model_groups") or [])])
                    if not bucket_candidates:
                        continue
                    nearest_matches.append(
                        {
                            "language_ratio_fingerprint": bucket_key,
                            "language_ratio_distance": round(float(distance), 6),
                            "candidates": bucket_candidates,
                        }
                    )
                if nearest_matches:
                    nearest_key = str(nearest_matches[0]["language_ratio_fingerprint"])
                    nearest_distance = float(nearest_matches[0]["language_ratio_distance"])
                    candidates = _safe_unique(
                        [
                            candidate
                            for match in nearest_matches
                            for candidate in (match.get("candidates") or [])
                        ]
                    )
        if candidates and nearest_distance is not None and nearest_distance <= LANGUAGE_APPROX_MAX_DISTANCE:
            language_match = {
                **language_match,
                "status": "nearest_match_due_to_possible_drift",
                "confidence": "medium",
                "candidates": candidates,
                "reason": "language ratio fingerprint has no exact match; nearest buckets used as drift fallback",
                "match": {
                    **match,
                    "match_type": "nearest_bucket",
                    "matched": True,
                    "exact_match": False,
                    "matched_language_ratio_fingerprint": nearest_key,
                    "language_ratio_distance": round(float(nearest_distance), 6)
                    if nearest_distance is not None
                    else None,
                    "nearest_matches": nearest_matches,
                    "max_language_ratio_distance": LANGUAGE_APPROX_MAX_DISTANCE,
                },
            }
            return (
                {
                    "status": "nearest_match_due_to_possible_drift",
                    "confidence": "medium",
                    "usage": "high-weight tokenizer/model-family evidence based on zh/en prompt token ratio; exact ratio did not match, so nearest language fingerprint buckets are used as drift fallback",
                    "warning": "No exact language fingerprint match; possible drift, so the 3 nearest language fingerprint buckets are used.",
                    "language_ratio_fingerprint": ratio_key,
                    "matched_language_ratio_fingerprint": nearest_key,
                    "language_ratio_distance": round(float(nearest_distance), 6) if nearest_distance is not None else None,
                    "max_language_ratio_distance": LANGUAGE_APPROX_MAX_DISTANCE,
                    "nearest_matches": nearest_matches,
                    "candidate_count": len(candidates),
                    "candidates": candidates,
                },
                language_match,
            )
    status = "matched" if candidates else "no_match"
    confidence = "high" if candidates else "none"
    evidence = {
        "status": status,
        "confidence": confidence,
        "usage": "high-weight tokenizer/model-family evidence based on zh/en prompt token ratio",
        "exact_match": bool(candidates),
        "language_ratio_fingerprint": ratio_key,
        "candidate_count": len(candidates),
        "candidates": candidates,
    }
    if not candidates and "nearest_matches" in locals() and nearest_matches:
        evidence["nearest_matches"] = nearest_matches
        evidence["max_language_ratio_distance"] = LANGUAGE_APPROX_MAX_DISTANCE
        evidence["note"] = "No reliable language match: nearest buckets exceed the allowed distance threshold."
    if candidates:
        evidence["note"] = "Exact language fingerprint match: high-weight evidence; with a multi-candidate bucket, other evidence still adjudicates within the candidate pool."
    return (evidence, language_match)


def _factual_knowledge_evidence(
    *,
    factual_result: Optional[Dict[str, Any]],
    factual_database: Dict[str, Any],
) -> Dict[str, Any]:
    factual_answers = (
        (factual_result or {}).get("factual_answers")
        if isinstance((factual_result or {}).get("factual_answers"), dict)
        else {}
    )
    factual_answers = {
        str(key): str(value)
        for key, value in factual_answers.items()
        if str(key).strip() and str(value).strip()
    }
    if not factual_answers:
        return {
            "status": "not_available",
            "usage": "factual event-answer evidence for model-version disambiguation inside the language bucket",
            "factual_answers": {},
            "candidates": [],
        }
    ranked = rank_factual_knowledge_candidates(factual_answers=factual_answers, database=factual_database)
    candidates = factual_knowledge_candidates_by_answers(factual_answers=factual_answers, database=factual_database)
    matched_probe_count = int(ranked[0].get("matched_answer_count") or 0) if ranked else 0
    return {
        "status": "matched" if candidates else "no_match",
        "usage": "factual event-answer evidence; mainly narrows versions inside a family/language bucket",
        "factual_answers": factual_answers,
        "matched_probe_count": matched_probe_count,
        "observed_probe_count": len(factual_answers),
        "answer_counts_by_probe": (factual_result or {}).get("answer_counts_by_probe") or {},
        "candidates": _safe_unique([str(item) for item in candidates], limit=100),
        "top_candidates": ranked[:8],
    }


def _model_meta_evidence(
    *,
    model_meta_result: Optional[Dict[str, Any]],
    model_meta_database: Dict[str, Any],
) -> Dict[str, Any]:
    if not isinstance(model_meta_result, dict):
        return {
            "status": "not_available",
            "usage": "model self-reported metadata; weak auxiliary evidence",
            "self_claim": {},
            "context_limit": {},
            "cutoff_date": {},
            "candidates": [],
        }

    matches = model_meta_candidates(model_meta=model_meta_result, database=model_meta_database)
    candidates = _safe_unique([str(item) for item in matches.get("candidates") or []], limit=12)
    self_claim = model_meta_result.get("self_claim") if isinstance(model_meta_result.get("self_claim"), dict) else {}
    context_limit = model_meta_result.get("context_limit") if isinstance(model_meta_result.get("context_limit"), dict) else {}
    cutoff_date = model_meta_result.get("cutoff_date") if isinstance(model_meta_result.get("cutoff_date"), dict) else {}
    return {
        "status": "matched" if candidates else "no_match",
        "usage": "model self-reported metadata; useful as weak corroboration but not standalone proof",
        "self_claim": {
            "claim": self_claim.get("claim"),
            "claim_key": self_claim.get("claim_key"),
            "claim_counts": self_claim.get("claim_counts") or {},
        },
        "context_limit": {
            "claimed_context_tokens": context_limit.get("claimed_context_tokens"),
            "context_bucket": context_limit.get("context_bucket"),
            "bucket_reference_tokens": context_limit.get("bucket_reference_tokens"),
            "bucket_counts": context_limit.get("bucket_counts") or {},
        },
        "cutoff_date": {
            "cutoff_date": cutoff_date.get("cutoff_date"),
            "date_counts": cutoff_date.get("date_counts") or {},
        },
        "field_candidates": matches.get("field_candidates") or {},
        "candidates": candidates,
        "top_candidates": matches.get("top_candidates") or [],
    }


def _reasoning_depth_evidence(
    *,
    reasoning_result: Optional[Dict[str, Any]],
    reasoning_database: Dict[str, Any],
) -> Dict[str, Any]:
    if not isinstance(reasoning_result, dict):
        return {
            "status": "not_available",
            "usage": "reasoning-depth evidence for reasoning-specialized sibling disambiguation",
            "candidates": [],
            "top_candidates": [],
        }

    median = reasoning_result.get("completion_tokens_median")
    if isinstance(median, bool):
        median = None
    if isinstance(median, (int, float)):
        median_value: Optional[float] = float(median)
    else:
        median_value = None
    completion_sum = reasoning_result.get("completion_tokens_sum")
    if isinstance(completion_sum, bool):
        completion_sum = None
    if isinstance(completion_sum, int):
        completion_sum_value: Optional[int] = int(completion_sum)
    elif isinstance(completion_sum, float):
        completion_sum_value = int(completion_sum)
    else:
        tokens = reasoning_result.get("completion_tokens")
        if isinstance(tokens, list) and all(isinstance(item, int) and not isinstance(item, bool) for item in tokens):
            completion_sum_value = int(sum(tokens))
        else:
            completion_sum_value = None
    completion_mean = reasoning_result.get("completion_tokens_mean_per_ok")
    if isinstance(completion_mean, bool):
        completion_mean = None
    if isinstance(completion_mean, (int, float)):
        completion_mean_value: Optional[float] = float(completion_mean)
    elif completion_sum_value is not None:
        tokens = reasoning_result.get("completion_tokens")
        if isinstance(tokens, list) and tokens:
            completion_mean_value = float(completion_sum_value / len(tokens))
        else:
            completion_mean_value = None
    else:
        completion_mean_value = None

    reasoning_median = reasoning_result.get("reasoning_tokens_median")
    if isinstance(reasoning_median, bool):
        reasoning_median = None
    if isinstance(reasoning_median, (int, float)):
        reasoning_median_value: Optional[float] = float(reasoning_median)
    else:
        reasoning_median_value = None
    reasoning_sum = reasoning_result.get("reasoning_tokens_sum")
    if isinstance(reasoning_sum, bool):
        reasoning_sum = None
    if isinstance(reasoning_sum, int):
        reasoning_sum_value: Optional[int] = int(reasoning_sum)
    elif isinstance(reasoning_sum, float):
        reasoning_sum_value = int(reasoning_sum)
    else:
        tokens = reasoning_result.get("reasoning_tokens")
        if isinstance(tokens, list) and all(isinstance(item, int) and not isinstance(item, bool) for item in tokens):
            reasoning_sum_value = int(sum(tokens))
        else:
            reasoning_sum_value = None
    reasoning_mean = reasoning_result.get("reasoning_tokens_mean_per_ok")
    if isinstance(reasoning_mean, bool):
        reasoning_mean = None
    if isinstance(reasoning_mean, (int, float)):
        reasoning_mean_value: Optional[float] = float(reasoning_mean)
    elif reasoning_sum_value is not None:
        tokens = reasoning_result.get("reasoning_tokens")
        if isinstance(tokens, list) and tokens:
            reasoning_mean_value = float(reasoning_sum_value / len(tokens))
        else:
            reasoning_mean_value = None
    else:
        reasoning_mean_value = None

    behavior_signatures = (
        reasoning_result.get("behavior_signatures")
        if isinstance(reasoning_result.get("behavior_signatures"), dict)
        else {}
    )
    if (
        median_value is None
        and completion_sum_value is None
        and completion_mean_value is None
        and reasoning_median_value is None
        and reasoning_sum_value is None
        and reasoning_mean_value is None
        and not behavior_signatures
    ):
        return {
            "status": "not_available",
            "usage": "reasoning-depth evidence for reasoning-specialized sibling disambiguation",
            "completion_tokens": reasoning_result.get("completion_tokens") or [],
            "completion_tokens_sum": completion_sum_value,
            "completion_tokens_mean_per_ok": completion_mean_value,
            "reasoning_tokens": reasoning_result.get("reasoning_tokens") or [],
            "reasoning_tokens_sum": reasoning_sum_value,
            "reasoning_tokens_mean_per_ok": reasoning_mean_value,
            "candidates": [],
            "top_candidates": [],
        }

    ranked = rank_reasoning_depth_candidates(
        completion_tokens_median=median_value,
        completion_tokens_sum=completion_sum_value,
        completion_tokens_mean_per_ok=completion_mean_value,
        reasoning_tokens_median=reasoning_median_value,
        reasoning_tokens_sum=reasoning_sum_value,
        reasoning_tokens_mean_per_ok=reasoning_mean_value,
        database=reasoning_database,
        behavior_signatures=behavior_signatures,
    )
    candidates = reasoning_depth_candidates(
        completion_tokens_median=median_value,
        completion_tokens_sum=completion_sum_value,
        completion_tokens_mean_per_ok=completion_mean_value,
        reasoning_tokens_median=reasoning_median_value,
        reasoning_tokens_sum=reasoning_sum_value,
        reasoning_tokens_mean_per_ok=reasoning_mean_value,
        database=reasoning_database,
        behavior_signatures=behavior_signatures,
    )
    return {
        "status": "matched" if candidates else "no_match",
        "usage": (
            "reasoning-depth evidence; use only inside a language bucket to separate "
            "reasoning-specialized siblings from chat-like siblings"
        ),
        "probe_ids": reasoning_result.get("probe_ids") or [reasoning_result.get("probe_id")],
        "completion_tokens": reasoning_result.get("completion_tokens") or [],
        "completion_tokens_median": median_value,
        "completion_tokens_sum": completion_sum_value,
        "completion_tokens_mean_per_ok": completion_mean_value,
        "reasoning_tokens": reasoning_result.get("reasoning_tokens") or [],
        "reasoning_tokens_median": reasoning_median_value,
        "reasoning_tokens_sum": reasoning_sum_value,
        "reasoning_tokens_mean_per_ok": reasoning_mean_value,
        "reasoning_depth_class": reasoning_result.get("reasoning_depth_class"),
        "behavior_signatures": behavior_signatures,
        "reasoning_like_threshold": reasoning_result.get("reasoning_like_threshold"),
        "candidates": _safe_unique([str(item) for item in candidates], limit=12),
        "top_candidates": ranked[:8],
        "note": "This is not a general version fingerprint; it is auxiliary evidence for R1/thinking-style siblings.",
    }


def _api_behavior_evidence(api_behavior_result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(api_behavior_result, dict):
        return {
            "status": "not_available",
            "usage": "API request-level behavior evidence; diagnostic route/protocol signal only",
            "candidates": [],
            "top_candidates": [],
        }
    exact_candidates = _safe_unique(api_behavior_result.get("exact_candidates") if isinstance(api_behavior_result.get("exact_candidates"), list) else [])
    candidates = _safe_unique(api_behavior_result.get("candidates") if isinstance(api_behavior_result.get("candidates"), list) else exact_candidates)
    return {
        "status": "matched" if exact_candidates else "no_match",
        "usage": (
            "API request-level behavior evidence such as thinking parameter support; "
            "use only inside the language candidate pool as route/API-mode corroboration"
        ),
        "observed_signature": api_behavior_result.get("observed_signature") or {},
        "exact_candidates": exact_candidates,
        "candidates": candidates,
        "top_candidates": api_behavior_result.get("top_candidates") or [],
        "request_count": api_behavior_result.get("request_count"),
        "ok_count": api_behavior_result.get("ok_count"),
        "observed_count": api_behavior_result.get("observed_count"),
        "observed_error_classes": api_behavior_result.get("observed_error_classes") or {},
        "collection_failed_count": api_behavior_result.get("collection_failed_count"),
    }


def _candidate_table(evidence: Dict[str, Any]) -> List[Dict[str, Any]]:
    return build_classifier_candidate_table(evidence)


async def run_investigation(args: argparse.Namespace) -> Dict[str, Any]:
    disabled_evidence = parse_disabled_evidence(getattr(args, "disable_evidence", ""))

    api_config_path = Path(args.api_config).expanduser().resolve()
    api_config = load_api_config(api_config_path)
    pairs = load_probe_pairs(Path(args.probe_set).resolve())
    database_path = Path(args.database).resolve()
    if not database_path.is_file():
        raise SystemExit(f"Fingerprint database not found: {database_path}")
    database = json.loads(database_path.read_text(encoding="utf-8"))
    factual_database_path = Path(args.factual_knowledge_database).resolve()
    factual_database = (
        load_factual_knowledge_database(factual_database_path)
        if "factual_knowledge" not in disabled_evidence
        else {}
    )
    model_meta_database_path = Path(args.model_meta_database).resolve()
    model_meta_database = (
        load_model_meta_database(model_meta_database_path)
        if "model_meta" not in disabled_evidence
        else {}
    )
    reasoning_depth_database_path = Path(getattr(args, "reasoning_depth_database", DEFAULT_REASONING_DEPTH_DATABASE)).resolve()
    reasoning_depth_database = (
        load_reasoning_depth_database(reasoning_depth_database_path)
        if "reasoning_depth" not in disabled_evidence
        else {}
    )
    api_behavior_database_path = Path(getattr(args, "api_behavior_database", DEFAULT_API_BEHAVIOR_DATABASE)).resolve()
    api_behavior_database = (
        load_api_behavior_database(api_behavior_database_path)
        if "api_behavior" not in disabled_evidence
        else {}
    )
    usage_behavior_database_path = Path(getattr(args, "usage_behavior_database", DEFAULT_USAGE_BEHAVIOR_DATABASE)).resolve()
    usage_behavior_database = (
        load_usage_behavior_database(usage_behavior_database_path)
        if "usage_behavior" not in disabled_evidence
        else {}
    )

    output_dir = (
        Path(args.output_dir).resolve()
        / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{sanitize(api_config['endpoint_label'])}"
    )
    plan = {
        "api_config_path": str(api_config_path),
        "database": str(database_path),
        "probe_set": str(Path(args.probe_set).resolve()),
        "output_dir": str(output_dir),
        "endpoint_label": api_config["endpoint_label"],
        "model": api_config["model"],
        "sample_count": len(pairs),
        "concurrency": int(args.concurrency),
        "factual_knowledge_database": str(factual_database_path),
        "model_meta_database": str(model_meta_database_path),
        "reasoning_depth_database": str(reasoning_depth_database_path),
        "api_behavior_database": str(api_behavior_database_path),
        "usage_behavior_database": str(usage_behavior_database_path),
        "disabled_evidence": sorted(disabled_evidence),
        "stage": "identify",
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return plan

    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()

    records, responses = await collect_token_probe(
        api_config=api_config,
        pairs=pairs,
        output_dir=output_dir,
        concurrency=int(args.concurrency),
        retry_failed=int(args.retry_failed),
        retry_sleep=float(args.retry_sleep),
    )
    _write_jsonl(output_dir / "records.jsonl", records)
    _write_jsonl(output_dir / "responses.jsonl", responses)

    test_fingerprint, reason = build_fingerprint_from_records(
        records=records,
        source_label=api_config["endpoint_label"],
        probe_set_id=Path(args.probe_set).stem,
        sample_count=len(pairs),
    )
    language_evidence, language_match = _language_evidence(
        test_fingerprint=test_fingerprint,
        database=database,
        failure_reason=reason,
    )
    factual_knowledge_fingerprint: Optional[Dict[str, Any]] = None
    model_meta_fingerprint: Optional[Dict[str, Any]] = None
    reasoning_depth_fingerprint: Optional[Dict[str, Any]] = None
    api_behavior_fingerprint: Optional[Dict[str, Any]] = None

    factual_knowledge_evidence: Optional[Dict[str, Any]] = None
    if "factual_knowledge" in disabled_evidence:
        _status("Factual-knowledge evidence disabled.")
    else:
        _status("Collecting factual-knowledge evidence...")
        factual_knowledge_fingerprint = await asyncio.to_thread(
            run_factual_knowledge_probe,
            api_config=api_config,
            output_dir=output_dir,
            post_json=_post_json,
            response_text=_response_text,
            usage_value=_usage_value,
            param_profile=_request_param_profile,
        )
        answer_count = len(factual_knowledge_fingerprint.get("factual_answers") or {})
        _status(f"Factual-knowledge fingerprint: answers={answer_count}" if answer_count else "Factual-knowledge fingerprint: no majority formed.")
        factual_knowledge_evidence = _factual_knowledge_evidence(
            factual_result=factual_knowledge_fingerprint,
            factual_database=factual_database,
        )

    model_meta_evidence: Optional[Dict[str, Any]] = None
    if "model_meta" in disabled_evidence:
        _status("Model-meta evidence disabled.")
    else:
        _status("Collecting model-meta evidence...")
        model_meta_fingerprint = await asyncio.to_thread(
            run_model_meta_probe,
            api_config=api_config,
            output_dir=output_dir,
            post_json=_post_json,
            response_text=_response_text,
            usage_value=_usage_value,
            param_profile=_request_param_profile,
        )
        model_meta_evidence = _model_meta_evidence(
            model_meta_result=model_meta_fingerprint,
            model_meta_database=model_meta_database,
        )
        meta_bits = []
        self_claim = model_meta_evidence.get("self_claim") or {}
        context_limit = model_meta_evidence.get("context_limit") or {}
        cutoff_date = model_meta_evidence.get("cutoff_date") or {}
        if self_claim.get("claim_key"):
            meta_bits.append(f"claim={self_claim['claim_key']}")
        if context_limit.get("context_bucket"):
            meta_bits.append(f"context={context_limit['context_bucket']}")
        if cutoff_date.get("cutoff_date"):
            meta_bits.append(f"cutoff={cutoff_date['cutoff_date']}")
        _status("Model-meta fingerprint: " + ", ".join(meta_bits) if meta_bits else "Model-meta fingerprint: no majority formed.")

    reasoning_depth_evidence: Optional[Dict[str, Any]] = None
    if "reasoning_depth" in disabled_evidence:
        _status("Reasoning-depth evidence disabled.")
    else:
        _status("Collecting reasoning-depth evidence...")
        reasoning_depth_fingerprint = await asyncio.to_thread(
            run_reasoning_depth_probe,
            api_config=api_config,
            output_dir=output_dir,
            database=reasoning_depth_database,
            post_json=_post_json,
            response_text=_response_text,
            usage_value=_usage_value,
            param_profile=_request_param_profile,
        )
        reasoning_depth_evidence = _reasoning_depth_evidence(
            reasoning_result=reasoning_depth_fingerprint,
            reasoning_database=reasoning_depth_database,
        )
        median = reasoning_depth_evidence.get("completion_tokens_median")
        reasoning_median = reasoning_depth_evidence.get("reasoning_tokens_median")
        class_name = reasoning_depth_evidence.get("reasoning_depth_class")
        _status(
            f"Reasoning-depth fingerprint: median_completion_tokens={median}, "
            f"median_reasoning_tokens={reasoning_median}, class={class_name}"
            if median is not None or reasoning_median is not None
            else "Reasoning-depth fingerprint: no token usage measured."
        )

    api_behavior_evidence: Optional[Dict[str, Any]] = None
    if "api_behavior" in disabled_evidence:
        _status("API-behavior evidence disabled.")
    else:
        _status("Collecting api-behavior evidence...")
        api_behavior_fingerprint = await asyncio.to_thread(
            run_api_behavior_probe,
            api_config=api_config,
            output_dir=output_dir,
            database=api_behavior_database,
            post_json=_post_json,
            response_text=_response_text,
            param_profile=_request_param_profile,
        )
        api_behavior_evidence = _api_behavior_evidence(api_behavior_fingerprint)
        exact = api_behavior_evidence.get("exact_candidates") or []
        _status(
            f"API-behavior fingerprint exact match: {', '.join(exact[:4])}"
            if exact
            else "API-behavior fingerprint: no unique strong match."
        )

    usage_behavior_evidence: Optional[Dict[str, Any]] = None
    if "usage_behavior" not in disabled_evidence:
        category_token_usage = _build_category_token_usage(
            language_records=records,
            factual_knowledge_result=factual_knowledge_fingerprint,
            model_meta_result=model_meta_fingerprint,
            api_behavior_result=api_behavior_fingerprint,
            reasoning_depth_result=reasoning_depth_fingerprint,
            disabled_evidence=disabled_evidence,
        )
        usage_behavior_evidence = _usage_behavior_evidence(
            category_token_usage=category_token_usage,
            usage_behavior_database=usage_behavior_database,
        )

    evidence = {
        "schema_version": 1,
        "language_fingerprint": language_evidence,
    }
    if factual_knowledge_evidence is not None:
        evidence["factual_knowledge"] = factual_knowledge_evidence
    if model_meta_evidence is not None:
        evidence["model_meta"] = model_meta_evidence
    if reasoning_depth_evidence is not None:
        evidence["reasoning_depth"] = reasoning_depth_evidence
    if usage_behavior_evidence is not None:
        evidence["usage_behavior"] = usage_behavior_evidence
    if api_behavior_evidence is not None:
        evidence["api_behavior"] = api_behavior_evidence
    evidence["candidate_table"] = _candidate_table(evidence)
    write_json(output_dir / "evidence.json", evidence)
    final_decision = adjudicate_evidence(evidence)
    write_json(output_dir / "final_decision_result.json", final_decision)

    investigation = {
        "started_at": started_at,
        "finished_at": utc_now(),
        "endpoint_label": api_config["endpoint_label"],
        "database": str(database_path),
        "factual_knowledge_database": str(factual_database_path),
        "model_meta_database": str(model_meta_database_path),
        "reasoning_depth_database": str(reasoning_depth_database_path),
        "api_behavior_database": str(api_behavior_database_path),
        "usage_behavior_database": str(usage_behavior_database_path),
        "disabled_evidence": sorted(disabled_evidence),
        "factual_knowledge_fingerprint": factual_knowledge_fingerprint,
        "model_meta_fingerprint": model_meta_fingerprint,
        "reasoning_depth_fingerprint": reasoning_depth_fingerprint,
        "api_behavior_fingerprint": api_behavior_fingerprint,
        "evidence": evidence,
        "final_decision": final_decision,
        "language_match": language_match,
        "test_fingerprint": test_fingerprint,
        "stage": "identify",
    }

    write_json(output_dir / "investigation.json", investigation)
    if investigation.get("test_fingerprint"):
        write_json(output_dir / "fingerprint.json", investigation["test_fingerprint"])
    print(
        json.dumps(
            {
                "stage": "identify",
                "verdict": final_decision.get("verdict"),
                "model_identity": final_decision.get("model_identity"),
                "evidence": str(output_dir / "evidence.json"),
                "final_decision": str(output_dir / "final_decision_result.json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return investigation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MeterPrint.")
    parser.add_argument("--api-config", default=str(DEFAULT_API_CONFIG))
    parser.add_argument("--database", default=str(DEFAULT_DATABASE))
    parser.add_argument("--factual-knowledge-database", default=str(DEFAULT_FACTUAL_KNOWLEDGE_DATABASE))
    parser.add_argument("--model-meta-database", default=str(DEFAULT_MODEL_META_DATABASE))
    parser.add_argument("--reasoning-depth-database", default=str(DEFAULT_REASONING_DEPTH_DATABASE))
    parser.add_argument("--api-behavior-database", default=str(DEFAULT_API_BEHAVIOR_DATABASE))
    parser.add_argument("--usage-behavior-database", default=str(DEFAULT_USAGE_BEHAVIOR_DATABASE))
    parser.add_argument("--probe-set", default=str(DEFAULT_PROBE_SET))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--retry-failed", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument(
        "--disable-evidence",
        default="",
        help=(
            "Comma-separated optional evidence modules to skip: "
            "factual_knowledge,model_meta,reasoning_depth,usage_behavior,api_behavior."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    asyncio.run(run_investigation(parse_args()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

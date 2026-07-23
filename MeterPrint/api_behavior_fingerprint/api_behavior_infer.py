from __future__ import annotations

import json
import time
import urllib.error
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_API_BEHAVIOR_DATABASE = APP_ROOT / "api_behavior_fingerprint" / "database" / "api_behavior_db.json"
OBSERVED_ERROR_CLASSES = {
    "keep_unsupported",
    "thinking_budget_required",
    "thinking_enabled_unsupported",
    "unknown_parameter",
}


def _is_claude_model(model: str) -> bool:
    return "claude" in model.lower()


def load_api_behavior_database(path: Path = DEFAULT_API_BEHAVIOR_DATABASE) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _probe_list(database: Dict[str, Any]) -> List[Dict[str, Any]]:
    probes = database.get("probes")
    return [probe for probe in probes if isinstance(probe, dict)] if isinstance(probes, list) else []


def _first_choice(payload: Dict[str, Any]) -> Dict[str, Any]:
    choices = payload.get("choices") if isinstance(payload.get("choices"), list) else []
    if not choices:
        return {}
    first = choices[0]
    return first if isinstance(first, dict) else {}


def _message(payload: Dict[str, Any]) -> Dict[str, Any]:
    message = _first_choice(payload).get("message")
    return message if isinstance(message, dict) else {}


def _content_text(message: Dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
        return "\n".join(part for part in parts if part)
    return "" if content is None else str(content)


def _usage_int(usage: Dict[str, Any], key: str) -> Optional[int]:
    if key == "reasoning_tokens":
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict):
            return _usage_int(details, key)
    value = usage.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _error_class(error: str, status: str) -> str:
    lowered = error.lower()
    if status == "runtime_error":
        return "transient"
    if "rate" in lowered and "limit" in lowered:
        return "transient"
    if "timeout" in lowered or "timed out" in lowered:
        return "transient"
    if "resource_exhausted" in lowered or "resource exhausted" in lowered or '"code": 429' in lowered:
        return "transient"
    if "service temporarily unavailable" in lowered or "upstream_error" in lowered:
        return "transient"
    if "permission_denied" in lowered or "forbidden" in lowered or "permission" in lowered:
        return "permission"
    if "thinking.keep is not supported" in lowered or "keep is not supported" in lowered:
        return "keep_unsupported"
    if "invalid thinking.type" in lowered or ("enabled" in lowered and "is not supported for this model" in lowered):
        return "thinking_enabled_unsupported"
    if "budget_tokens" in lowered and "field required" in lowered:
        return "thinking_budget_required"
    if "unknown parameter" in lowered or "unrecognized request argument" in lowered:
        return "unknown_parameter"
    return "http_error"


def _is_observed_record(record: Dict[str, Any]) -> bool:
    if record.get("status") == "ok":
        return True
    return str(record.get("error_class") or "") in OBSERVED_ERROR_CLASSES


def _stable_status(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    stable_values = [
        str(record.get("signature") or "")
        for record in records
        if str(record.get("signature") or "") and str(record.get("error_class") or "") != "transient"
    ]
    counts = Counter(stable_values)
    if not counts:
        return {
            "stable_status": "no_data",
            "support_count": 0,
            "repeat_count": len(records),
            "transient_count": sum(1 for record in records if record.get("error_class") == "transient"),
            "distribution": {},
        }
    status, support = counts.most_common(1)[0]
    if support < 2 and len(records) >= 3:
        status = "unstable"
    return {
        "stable_status": status,
        "support_count": int(support),
        "repeat_count": len(records),
        "transient_count": sum(1 for record in records if record.get("error_class") == "transient"),
        "distribution": dict(sorted(counts.items())),
    }


def _signature_for_ok(payload: Dict[str, Any], expected_answer: str) -> Dict[str, Any]:
    message = _message(payload)
    content = _content_text(message).strip()
    reasoning_content = message.get("reasoning_content")
    visible_answer_exact = content.strip().rstrip(".") == expected_answer
    if reasoning_content:
        signature = "ok_reasoning_present"
    elif visible_answer_exact:
        signature = "ok_no_reasoning"
    else:
        signature = "ok_unexpected_answer"
    return {
        "signature": signature,
        "content": content,
        "reasoning_content_present": bool(reasoning_content),
        "visible_answer_exact": visible_answer_exact,
    }


def _request_body(
    *,
    api_config: Dict[str, Any],
    probe: Dict[str, Any],
    variant: Dict[str, Any],
    param_profile: Callable[[str], Dict[str, Any]],
) -> Dict[str, Any]:
    model = str(api_config["model"])
    profile = param_profile(model)
    messages = [{"role": "user", "content": str(probe["prompt"])}]
    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if not profile.get("omit_temperature"):
        body["temperature"] = float(probe.get("temperature", 0.0))
    if profile.get("max_tokens_field") == "max_completion_tokens":
        body["max_completion_tokens"] = int(probe.get("max_tokens") or 512)
    else:
        body["max_tokens"] = int(probe.get("max_tokens") or 512)
    if not profile.get("omit_top_p") and probe.get("top_p") is not None:
        body["top_p"] = float(probe.get("top_p"))
    body.update(profile.get("extra_body") or {})
    body.update(api_config.get("extra_body") or {})
    extra_body = variant.get("extra_body") if isinstance(variant.get("extra_body"), dict) else {}
    body.update(extra_body)
    if _is_claude_model(model):
        body.pop("top_p", None)
        thinking = body.get("thinking")
        if isinstance(thinking, dict) and str(thinking.get("type") or "").lower() == "enabled":
            thinking = dict(thinking)
            thinking.pop("keep", None)
            thinking.setdefault("budget_tokens", 1024)
            body["thinking"] = thinking
            if profile.get("max_tokens_field") == "max_completion_tokens":
                body["max_completion_tokens"] = max(int(body.get("max_completion_tokens") or 0), 2048)
            else:
                body["max_tokens"] = max(int(body.get("max_tokens") or 0), 2048)
    return body


def _rank_candidates(observed_signature: Dict[str, Any], database: Dict[str, Any]) -> List[Dict[str, Any]]:
    entries = database.get("entries") if isinstance(database.get("entries"), list) else []
    ranked: List[Dict[str, Any]] = []
    observed_variants = {
        key: str(value.get("stable_status") or "")
        for key, value in observed_signature.items()
        if isinstance(value, dict) and str(value.get("stable_status") or "") not in {"", "no_data", "unstable"}
    }
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model_group = str(entry.get("model_group") or "").strip()
        reference = entry.get("reference_signature") if isinstance(entry.get("reference_signature"), dict) else {}
        if not model_group or not observed_variants:
            continue
        compared = 0
        matched = 0
        mismatches: Dict[str, Dict[str, str]] = {}
        for key, observed in observed_variants.items():
            ref_payload = reference.get(key) if isinstance(reference.get(key), dict) else {}
            ref_status = str(ref_payload.get("stable_status") or "")
            if not ref_status or ref_status in {"no_data", "unstable"}:
                continue
            compared += 1
            if observed == ref_status:
                matched += 1
            else:
                mismatches[key] = {"observed": observed, "reference": ref_status}
        if compared <= 0:
            continue
        ranked.append(
            {
                "model": model_group,
                "matched_variant_count": matched,
                "compared_variant_count": compared,
                "distance": compared - matched,
                "exact_match": matched == compared,
                "mismatches": mismatches,
                "support_endpoint_count": entry.get("support_endpoint_count"),
            }
        )
    ranked.sort(key=lambda item: (int(item["distance"]), -int(item["matched_variant_count"]), str(item["model"])))
    return ranked


def run_api_behavior_probe(
    *,
    api_config: Dict[str, Any],
    output_dir: Path,
    database: Dict[str, Any],
    post_json: Callable[..., Dict[str, Any]],
    response_text: Callable[[Dict[str, Any]], str],
    param_profile: Callable[[str], Dict[str, Any]],
) -> Dict[str, Any]:
    probes = _probe_list(database)
    probe_dir = output_dir / "api_behavior_fingerprint"
    probe_dir.mkdir(parents=True, exist_ok=True)
    records_path = probe_dir / "records.jsonl"
    responses_path = probe_dir / "responses.jsonl"
    records: List[Dict[str, Any]] = []
    by_variant: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for probe in probes:
        variants = probe.get("variants") if isinstance(probe.get("variants"), list) else []
        repeat_count = max(1, int(probe.get("repeat_count") or 3))
        for variant in variants:
            if not isinstance(variant, dict):
                continue
            variant_id = str(variant.get("variant_id") or "").strip()
            if not variant_id:
                continue
            for repeat in range(1, repeat_count + 1):
                started = time.perf_counter()
                base = {
                    "probe_id": str(probe.get("probe_id") or "api_behavior_probe"),
                    "variant_id": variant_id,
                    "repeat": repeat,
                    "requested_model": api_config["model"],
                }
                try:
                    payload = post_json(
                        url=api_config["chat_completions_url"],
                        api_key=api_config["api_key"],
                        org_id=api_config["org_id"],
                        headers=api_config["headers"],
                        request_body=_request_body(
                            api_config=api_config,
                            probe=probe,
                            variant=variant,
                            param_profile=param_profile,
                        ),
                        timeout=float(api_config["timeout"]),
                    )
                    signature = _signature_for_ok(payload, str(probe.get("expected_answer") or "7"))
                    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
                    record = {
                        **base,
                        "status": "ok",
                        "http_status": payload.pop("_http_status", None),
                        "returned_model": payload.get("model"),
                        "finish_reason": (_first_choice(payload) or {}).get("finish_reason"),
                        "prompt_tokens": _usage_int(usage, "prompt_tokens"),
                        "completion_tokens": _usage_int(usage, "completion_tokens"),
                        "reasoning_tokens": _usage_int(usage, "reasoning_tokens"),
                        "total_tokens": _usage_int(usage, "total_tokens"),
                        "latency_seconds": round(time.perf_counter() - started, 6),
                        "error_class": "none",
                        **{key: value for key, value in signature.items() if key != "content"},
                    }
                    response_record = {**base, "status": "ok", "content": signature.get("content", "")}
                except urllib.error.HTTPError as exc:
                    detail = exc.read().decode("utf-8", "replace")
                    error_class = _error_class(detail, "http_error")
                    record = {
                        **base,
                        "status": "http_error",
                        "http_status": exc.code,
                        "returned_model": None,
                        "finish_reason": None,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "reasoning_tokens": None,
                        "total_tokens": None,
                        "latency_seconds": round(time.perf_counter() - started, 6),
                        "signature": error_class,
                        "error_class": error_class,
                        "error": detail[:1000],
                    }
                    response_record = {**base, "status": "http_error", "content": "", "error": record["error"]}
                except Exception as exc:  # noqa: BLE001
                    error = f"{type(exc).__name__}: {exc}"
                    record = {
                        **base,
                        "status": "runtime_error",
                        "http_status": None,
                        "returned_model": None,
                        "finish_reason": None,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "reasoning_tokens": None,
                        "total_tokens": None,
                        "latency_seconds": round(time.perf_counter() - started, 6),
                        "signature": "transient",
                        "error_class": _error_class(error, "runtime_error"),
                        "error": error,
                    }
                    response_record = {**base, "status": "runtime_error", "content": "", "error": error}
                records.append(record)
                by_variant[variant_id].append(record)
                with records_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                with responses_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(response_record, ensure_ascii=False) + "\n")

    observed_signature = {variant: _stable_status(items) for variant, items in sorted(by_variant.items())}
    ranked = _rank_candidates(observed_signature, database)
    exact_candidates = [str(item["model"]) for item in ranked if item.get("exact_match")]
    observed_error_classes = Counter(
        str(record.get("error_class") or "")
        for record in records
        if record.get("status") != "ok" and _is_observed_record(record)
    )
    result = {
        "enabled": bool(probes),
        "status": "matched" if exact_candidates else "no_match",
        "observed_signature": observed_signature,
        "exact_candidates": exact_candidates,
        "candidates": exact_candidates[:12],
        "top_candidates": ranked[:8],
        "request_count": len(records),
        "ok_count": sum(1 for record in records if record.get("status") == "ok"),
        "observed_count": sum(1 for record in records if _is_observed_record(record)),
        "observed_error_classes": dict(sorted(observed_error_classes.items())),
        "collection_failed_count": sum(1 for record in records if not _is_observed_record(record)),
        "records": records,
        "records_path": str(records_path),
        "responses_path": str(responses_path),
    }
    (probe_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result

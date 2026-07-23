from __future__ import annotations

import json
import re
import statistics
import time
import urllib.error
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    from runtime_utils import load_probe_json
except ImportError:  # pragma: no cover
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from runtime_utils import load_probe_json  # type: ignore


APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REASONING_DEPTH_DATABASE = APP_ROOT / "reasoning_depth_fingerprint" / "database" / "reasoning_depth_db.json"
DEFAULT_REASONING_DEPTH_PROBE_PATH = "reasoning_depth/reasoning_depth_probe.json"


def load_reasoning_depth_database(path: Path = DEFAULT_REASONING_DEPTH_DATABASE) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _probe_list(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    probes = payload.get("probes")
    if isinstance(probes, list):
        return [probe for probe in probes if isinstance(probe, dict) and str(probe.get("prompt") or "").strip()]
    probe = payload.get("probe")
    if isinstance(probe, dict) and str(probe.get("prompt") or "").strip():
        return [probe]
    if str(payload.get("prompt") or "").strip():
        return [payload]
    return []


def load_reasoning_depth_probes(database: Dict[str, Any]) -> List[Dict[str, Any]]:
    probes = _probe_list(database)
    if probes:
        return probes
    fallback = load_probe_json(DEFAULT_REASONING_DEPTH_PROBE_PATH)
    return _probe_list(fallback)


def _usage_int(usage_value: Callable[[Dict[str, Any], str], Optional[int]], usage: Dict[str, Any], key: str) -> Optional[int]:
    value = usage_value(usage, key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _first_choice_field(payload: Dict[str, Any], field: str) -> Any:
    choices = payload.get("choices") if isinstance(payload.get("choices"), list) else []
    if not choices:
        return None
    first = choices[0] if isinstance(choices[0], dict) else {}
    return first.get(field)


def _request_body(
    *,
    api_config: Dict[str, Any],
    probe: Dict[str, Any],
    param_profile: Callable[[str], Dict[str, Any]],
) -> Dict[str, Any]:
    model = str(api_config["model"])
    profile = param_profile(model)
    messages: List[Dict[str, str]] = []
    system_prompt = str(probe.get("system_prompt") or "").strip()
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": str(probe["prompt"])})
    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if not profile.get("omit_temperature"):
        body["temperature"] = float(probe.get("temperature", 0.0))
    max_tokens = int(probe.get("max_tokens", 4096))
    if profile.get("max_tokens_field") == "max_completion_tokens":
        body["max_completion_tokens"] = max(16, max_tokens)
    else:
        body["max_tokens"] = max_tokens
    if not profile.get("omit_top_p") and probe.get("top_p") is not None:
        body["top_p"] = float(probe["top_p"])
    body.update(profile.get("extra_body") or {})
    body.update(api_config.get("extra_body") or {})
    return body


def _code_review_signature(content: str) -> Optional[Dict[str, Any]]:
    text = content.strip()
    if not text:
        return None
    labels = re.findall(r"\b(?:NO_BUG|BUG|AMBIGUOUS)\b", text)
    if len(labels) < 3:
        return None
    selected = labels[:3]
    signature = ",".join(selected)
    compact = re.sub(r"\s+", "", text)
    format_valid = bool(re.fullmatch(r"(BUG|NO_BUG|AMBIGUOUS),(BUG|NO_BUG|AMBIGUOUS),(BUG|NO_BUG|AMBIGUOUS)", compact))
    return {
        "signature": signature,
        "format_valid": format_valid,
        "extra_explanation": not format_valid,
    }


def _code_risk_priority_signature(content: str) -> Optional[Dict[str, Any]]:
    text = content.strip()
    if not text:
        return None
    compact = re.sub(r"\s+", "", text)
    match = re.search(r"(?<!\d)(123|132|213|231|312|321)(?!\d)", compact)
    if not match:
        return None
    signature = match.group(1)
    format_valid = bool(re.fullmatch(r"(123|132|213|231|312|321)", compact))
    return {
        "signature": signature,
        "format_valid": format_valid,
        "extra_explanation": not format_valid,
    }


def _ab_choice_signature(content: str) -> Optional[Dict[str, Any]]:
    text = content.strip()
    compact = re.sub(r"\s+", "", text).upper()
    if not compact:
        return {
            "signature": "NO_ANSWER",
            "format_valid": False,
            "extra_explanation": False,
        }
    match = re.search(r"\b([AB])\b", text.upper())
    if not match:
        return {
            "signature": "NO_ANSWER",
            "format_valid": False,
            "extra_explanation": True,
        }
    signature = match.group(1)
    format_valid = bool(re.fullmatch(r"[AB]", compact))
    return {
        "signature": signature,
        "format_valid": format_valid,
        "extra_explanation": not format_valid,
    }


def _behavior_value(content: str, probe: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    behavior_type = str(probe.get("behavior_type") or "").strip()
    if behavior_type == "code_review_labels":
        return _code_review_signature(content)
    if behavior_type == "code_risk_priority":
        return _code_risk_priority_signature(content)
    if behavior_type == "ab_choice":
        return _ab_choice_signature(content)
    return None


def _behavior_signatures(values_by_key: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    for behavior_key, values in sorted(values_by_key.items()):
        signatures = [str(item["signature"]) for item in values if item.get("signature")]
        if not signatures:
            continue
        counts = Counter(signatures)
        majority, support_count = counts.most_common(1)[0]
        result[behavior_key] = {
            "majority": majority,
            "support_count": int(support_count),
            "repeat_count": len(values),
            "distribution": dict(sorted(counts.items())),
            "format_valid_count": sum(1 for item in values if item.get("format_valid") is True),
            "extra_explanation_count": sum(1 for item in values if item.get("extra_explanation") is True),
        }
    return result


def reasoning_depth_class(value: Optional[float], *, threshold: float) -> Optional[str]:
    if value is None:
        return None
    return "reasoning_like" if float(value) >= float(threshold) else "chat_like"


def rank_reasoning_depth_candidates(
    *,
    completion_tokens_median: Optional[float],
    completion_tokens_sum: Optional[int] = None,
    completion_tokens_mean_per_ok: Optional[float] = None,
    reasoning_tokens_median: Optional[float] = None,
    reasoning_tokens_sum: Optional[int] = None,
    reasoning_tokens_mean_per_ok: Optional[float] = None,
    database: Dict[str, Any],
    behavior_signatures: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    has_behavior_signature = bool(behavior_signatures)
    if (
        completion_tokens_median is None
        and completion_tokens_sum is None
        and completion_tokens_mean_per_ok is None
        and reasoning_tokens_median is None
        and reasoning_tokens_sum is None
        and reasoning_tokens_mean_per_ok is None
        and not has_behavior_signature
    ):
        return []
    policy = database.get("policy") if isinstance(database.get("policy"), dict) else {}
    threshold = float(policy.get("reasoning_like_threshold") or 700.0)
    observed_class = reasoning_depth_class(completion_tokens_median, threshold=threshold)
    entries = database.get("entries") if isinstance(database.get("entries"), list) else []
    ranked: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model_group = str(entry.get("model_group") or entry.get("canonical_model_name") or "").strip()
        if not model_group:
            continue
        reference_median = entry.get("reference_completion_tokens_median")
        reference_sum = entry.get("reference_completion_tokens_sum_median")
        reference_mean = entry.get("reference_completion_tokens_mean_per_ok")
        reference_reasoning_median = entry.get("reference_reasoning_tokens_median")
        reference_reasoning_sum = entry.get("reference_reasoning_tokens_sum_median")
        reference_reasoning_mean = entry.get("reference_reasoning_tokens_mean_per_ok")
        distance = None
        if completion_tokens_median is not None:
            try:
                distance = abs(float(completion_tokens_median) - float(reference_median))
            except (TypeError, ValueError):
                distance = None
        mean_distance = None
        if completion_tokens_mean_per_ok is not None:
            try:
                mean_distance = abs(float(completion_tokens_mean_per_ok) - float(reference_mean))
            except (TypeError, ValueError):
                mean_distance = None
        sum_distance = None
        if completion_tokens_sum is not None:
            try:
                sum_distance = abs(float(completion_tokens_sum) - float(reference_sum))
            except (TypeError, ValueError):
                sum_distance = None
        reasoning_distance = None
        if reasoning_tokens_median is not None:
            try:
                reasoning_distance = abs(float(reasoning_tokens_median) - float(reference_reasoning_median))
            except (TypeError, ValueError):
                reasoning_distance = None
        reasoning_mean_distance = None
        if reasoning_tokens_mean_per_ok is not None:
            try:
                reasoning_mean_distance = abs(float(reasoning_tokens_mean_per_ok) - float(reference_reasoning_mean))
            except (TypeError, ValueError):
                reasoning_mean_distance = None
        reasoning_sum_distance = None
        if reasoning_tokens_sum is not None:
            try:
                reasoning_sum_distance = abs(float(reasoning_tokens_sum) - float(reference_reasoning_sum))
            except (TypeError, ValueError):
                reasoning_sum_distance = None
        reference_class = str(entry.get("reasoning_depth_class") or "").strip()
        class_match = bool(observed_class and reference_class == observed_class)
        reference_behaviors = entry.get("behavior_signatures") if isinstance(entry.get("behavior_signatures"), dict) else {}
        behavior_matches: Dict[str, bool] = {}
        behavior_match_count = 0
        behavior_mismatch_count = 0
        if isinstance(behavior_signatures, dict):
            for key, observed in behavior_signatures.items():
                if not isinstance(observed, dict):
                    continue
                observed_majority = str(observed.get("majority") or "").strip()
                reference = reference_behaviors.get(key) if isinstance(reference_behaviors.get(key), dict) else {}
                reference_majority = str(reference.get("majority") or "").strip()
                if not observed_majority or not reference_majority:
                    continue
                matched = observed_majority == reference_majority
                behavior_matches[str(key)] = matched
                if matched:
                    behavior_match_count += 1
                else:
                    behavior_mismatch_count += 1
        ranked.append(
            {
                "model": model_group,
                "reference_completion_tokens_median": reference_median,
                "reference_completion_tokens_sum_median": reference_sum,
                "reference_completion_tokens_mean_per_ok": reference_mean,
                "reference_reasoning_tokens_median": reference_reasoning_median,
                "reference_reasoning_tokens_sum_median": reference_reasoning_sum,
                "reference_reasoning_tokens_mean_per_ok": reference_reasoning_mean,
                "reasoning_depth_class": reference_class,
                "class_match": class_match,
                "behavior_match_count": behavior_match_count,
                "behavior_mismatch_count": behavior_mismatch_count,
                "behavior_matches": behavior_matches,
                "behavior_signatures": reference_behaviors,
                "distance": round(float(distance), 4) if distance is not None else None,
                "mean_distance": round(float(mean_distance), 4) if mean_distance is not None else None,
                "sum_distance": round(float(sum_distance), 4) if sum_distance is not None else None,
                "reasoning_distance": round(float(reasoning_distance), 4) if reasoning_distance is not None else None,
                "reasoning_mean_distance": round(float(reasoning_mean_distance), 4)
                if reasoning_mean_distance is not None
                else None,
                "reasoning_sum_distance": round(float(reasoning_sum_distance), 4)
                if reasoning_sum_distance is not None
                else None,
                "support_endpoint_count": entry.get("support_endpoint_count"),
            }
        )
    ranked.sort(
        key=lambda item: (
            not bool(item.get("class_match")),
            -int(item.get("behavior_match_count") or 0),
            int(item.get("behavior_mismatch_count") or 0),
            float(item.get("reasoning_distance") if item.get("reasoning_distance") is not None else 1e9),
            float(item.get("reasoning_mean_distance") if item.get("reasoning_mean_distance") is not None else 1e9),
            float(item.get("reasoning_sum_distance") if item.get("reasoning_sum_distance") is not None else 1e9),
            float(item.get("distance") if item.get("distance") is not None else 1e9),
            float(item.get("mean_distance") if item.get("mean_distance") is not None else 1e9),
            float(item.get("sum_distance") if item.get("sum_distance") is not None else 1e9),
            str(item.get("model") or ""),
        )
    )
    return ranked


def reasoning_depth_candidates(
    *,
    completion_tokens_median: Optional[float],
    completion_tokens_sum: Optional[int] = None,
    completion_tokens_mean_per_ok: Optional[float] = None,
    reasoning_tokens_median: Optional[float] = None,
    reasoning_tokens_sum: Optional[int] = None,
    reasoning_tokens_mean_per_ok: Optional[float] = None,
    database: Dict[str, Any],
    behavior_signatures: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[str]:
    ranked = rank_reasoning_depth_candidates(
        completion_tokens_median=completion_tokens_median,
        completion_tokens_sum=completion_tokens_sum,
        completion_tokens_mean_per_ok=completion_tokens_mean_per_ok,
        reasoning_tokens_median=reasoning_tokens_median,
        reasoning_tokens_sum=reasoning_tokens_sum,
        reasoning_tokens_mean_per_ok=reasoning_tokens_mean_per_ok,
        database=database,
        behavior_signatures=behavior_signatures,
    )
    return [
        str(item["model"])
        for item in ranked
        if item.get("class_match") or int(item.get("behavior_match_count") or 0) > 0
    ]


def run_reasoning_depth_probe(
    *,
    api_config: Dict[str, Any],
    output_dir: Path,
    database: Dict[str, Any],
    post_json: Callable[..., Dict[str, Any]],
    response_text: Callable[[Dict[str, Any]], str],
    usage_value: Callable[[Dict[str, Any], str], Optional[int]],
    param_profile: Callable[[str], Dict[str, Any]],
) -> Dict[str, Any]:
    probes = load_reasoning_depth_probes(database)
    probes_by_id = {str(probe.get("probe_id") or ""): probe for probe in probes}
    records: List[Dict[str, Any]] = []
    behavior_values: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    probe_dir = output_dir / "reasoning_depth_fingerprint"
    records_path = probe_dir / "records.jsonl"
    responses_path = probe_dir / "responses.jsonl"
    probe_dir.mkdir(parents=True, exist_ok=True)
    request_count = sum(max(1, int(probe.get("repeat_count") or 1)) for probe in probes)

    for probe in probes:
        repeat_count = max(1, int(probe.get("repeat_count") or 1))
        for repeat in range(1, repeat_count + 1):
            started = time.perf_counter()
            request_body = _request_body(
                api_config=api_config,
                probe=probe,
                param_profile=param_profile,
            )
            base = {
                "probe_id": str(probe.get("probe_id") or "reasoning_depth_probe"),
                "repeat": repeat,
                "requested_model": api_config["model"],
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
                latency = time.perf_counter() - started
                usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
                content = response_text(payload)
                behavior_key = str(probe.get("behavior_key") or "").strip()
                behavior = _behavior_value(content, probe) if behavior_key else None
                if behavior_key and behavior:
                    behavior_values[behavior_key].append(behavior)
                record = {
                    **base,
                    "status": "ok",
                    "http_status": payload.pop("_http_status", None),
                    "returned_model": payload.get("model"),
                    "prompt_tokens": _usage_int(usage_value, usage, "prompt_tokens"),
                    "completion_tokens": _usage_int(usage_value, usage, "completion_tokens"),
                    "reasoning_tokens": _usage_int(usage_value, usage, "reasoning_tokens"),
                    "total_tokens": _usage_int(usage_value, usage, "total_tokens"),
                    "finish_reason": _first_choice_field(payload, "finish_reason"),
                    "latency_seconds": round(latency, 6),
                    "output_chars": len(content),
                    "error": None,
                }
                if behavior_key:
                    record["behavior_key"] = behavior_key
                    if behavior:
                        record["behavior_value"] = behavior.get("signature")
                        record["behavior_format_valid"] = behavior.get("format_valid")
                response_record = {
                    **base,
                    "status": "ok",
                    "content": content,
                    "finish_reason": record["finish_reason"],
                    "completion_tokens": record["completion_tokens"],
                    "reasoning_tokens": record["reasoning_tokens"],
                }
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")
                record = {
                    **base,
                    "status": "http_error",
                    "http_status": exc.code,
                    "returned_model": None,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "reasoning_tokens": None,
                    "total_tokens": None,
                    "finish_reason": None,
                    "latency_seconds": round(time.perf_counter() - started, 6),
                    "output_chars": 0,
                    "error": detail[:1000],
                }
                response_record = {**base, "status": "http_error", "content": "", "error": record["error"]}
            except Exception as exc:  # noqa: BLE001
                record = {
                    **base,
                    "status": "runtime_error",
                    "http_status": None,
                    "returned_model": None,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "reasoning_tokens": None,
                    "total_tokens": None,
                    "finish_reason": None,
                    "latency_seconds": round(time.perf_counter() - started, 6),
                    "output_chars": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                response_record = {**base, "status": "runtime_error", "content": "", "error": record["error"]}
            records.append(record)
            with records_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            with responses_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(response_record, ensure_ascii=False) + "\n")

    metric_request_count = sum(
        max(1, int(probe.get("repeat_count") or 1))
        for probe in probes
        if probe.get("include_in_depth_metric") is not False
    )
    values = []
    reasoning_values = []
    for record in records:
        probe = probes_by_id.get(str(record.get("probe_id") or "")) or {}
        if probe.get("include_in_depth_metric") is False:
            continue
        if record.get("status") == "ok" and isinstance(record.get("completion_tokens"), int):
            values.append(int(record["completion_tokens"]))
        if record.get("status") == "ok" and isinstance(record.get("reasoning_tokens"), int):
            reasoning_values.append(int(record["reasoning_tokens"]))
    median = float(statistics.median(values)) if values else None
    completion_sum = int(sum(values)) if values else None
    completion_mean_per_ok = float(completion_sum / len(values)) if values else None
    reasoning_median = float(statistics.median(reasoning_values)) if reasoning_values else None
    reasoning_sum = int(sum(reasoning_values)) if reasoning_values else None
    reasoning_mean_per_ok = float(reasoning_sum / len(reasoning_values)) if reasoning_values else None
    policy = database.get("policy") if isinstance(database.get("policy"), dict) else {}
    threshold = float(policy.get("reasoning_like_threshold") or 700.0)
    result = {
        "enabled": True,
        "status": "ok" if values else "failed",
        "probe_ids": [str(probe.get("probe_id") or "reasoning_depth_probe") for probe in probes],
        "probe_count": len(probes),
        "request_count": request_count,
        "metric_request_count": metric_request_count,
        "repeat_count": request_count,
        "ok_count": len(values),
        "failed_count": metric_request_count - len(values),
        "completion_tokens": values,
        "completion_tokens_median": median,
        "completion_tokens_sum": completion_sum,
        "completion_tokens_mean_per_ok": completion_mean_per_ok,
        "reasoning_tokens": reasoning_values,
        "reasoning_tokens_median": reasoning_median,
        "reasoning_tokens_sum": reasoning_sum,
        "reasoning_tokens_mean_per_ok": reasoning_mean_per_ok,
        "reasoning_depth_class": reasoning_depth_class(median, threshold=threshold),
        "behavior_signatures": _behavior_signatures(behavior_values),
        "reasoning_like_threshold": threshold,
        "records_path": str(records_path),
        "responses_path": str(responses_path),
    }
    write_path = probe_dir / "result.json"
    write_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result

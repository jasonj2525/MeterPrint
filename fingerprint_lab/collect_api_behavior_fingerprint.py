#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import aiohttp


LAB_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = LAB_ROOT.parent
DEFAULT_API_CONFIG = WORKSPACE_ROOT / "MeterPrint" / "llm_config" / "api_config.json"
DEFAULT_MODELS_PATH = WORKSPACE_ROOT / "MeterPrint" / "llm_config" / "models.txt"
DEFAULT_PROBE = LAB_ROOT / "data" / "api_behavior_probe" / "api_behavior_probe.jsonl"
DEFAULT_OUTPUT_ROOT = LAB_ROOT / "results" / "api_behavior_fingerprint"
OBSERVED_ERROR_CLASSES = {
    "unknown_parameter",
    "keep_unsupported",
    "thinking_enabled_unsupported",
    "thinking_budget_required",
}


def read_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"JSON must be an object: {path}")
    return payload


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            rows.append(json.loads(text))
    return rows


def load_models(path: Path) -> List[str]:
    models: List[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            models.append(item)
    return models


def chat_url(config: Dict[str, Any]) -> str:
    raw = str(config.get("chat_completions_url") or config.get("base_url") or config.get("url") or "").strip()
    if raw:
        cleaned = raw.rstrip("/")
        return cleaned if cleaned.endswith("/chat/completions") else f"{cleaned}/chat/completions"
    raise SystemExit("api config must include base_url/chat_completions_url")


def headers(config: Dict[str, Any]) -> Dict[str, str]:
    api_key = str(config.get("api_key") or "").strip()
    api_key_env = str(config.get("api_key_env") or "").strip()
    if not api_key and api_key_env:
        api_key = str(os.environ.get(api_key_env) or "").strip()
    if not api_key:
        raise SystemExit("api config must include api_key")
    result = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    org_id = str(config.get("org_id") or "").strip()
    if org_id:
        result["OpenAI-Organization"] = org_id
    return result


def is_claude_model(model: str) -> bool:
    return "claude" in model.lower()


def usage_int(usage: Dict[str, Any], key: str) -> int | None:
    if key == "reasoning_tokens":
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict):
            return usage_int(details, key)
    value = usage.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def param_profile(model: str) -> Dict[str, Any]:
    lowered = model.lower()
    model_name = lowered.rsplit("/", 1)[-1]
    profile: Dict[str, Any] = {"max_tokens_field": "max_tokens", "omit_temperature": False, "omit_top_p": False}
    if model_name.startswith(("gpt-5", "o1", "o3", "o4")):
        profile["max_tokens_field"] = "max_completion_tokens"
        profile["omit_temperature"] = True
        profile["omit_top_p"] = True
    elif is_claude_model(model):
        profile["omit_top_p"] = True
    return profile


def request_body(config: Dict[str, Any], model: str, probe: Dict[str, Any], variant: Dict[str, Any]) -> Dict[str, Any]:
    profile = param_profile(model)
    body: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": str(probe["prompt"])}],
    }
    if not profile["omit_temperature"]:
        body["temperature"] = float(probe.get("temperature", 0.0))
    if profile["max_tokens_field"] == "max_completion_tokens":
        body["max_completion_tokens"] = int(probe.get("max_tokens") or 512)
    else:
        body["max_tokens"] = int(probe.get("max_tokens") or 512)
    if not profile["omit_top_p"] and probe.get("top_p") is not None:
        body["top_p"] = float(probe.get("top_p"))
    extra = config.get("extra_body") if isinstance(config.get("extra_body"), dict) else {}
    body.update(extra)
    variant_extra = variant.get("extra_body") if isinstance(variant.get("extra_body"), dict) else {}
    body.update(variant_extra)
    if is_claude_model(model):
        body.pop("top_p", None)
        thinking = body.get("thinking")
        if isinstance(thinking, dict) and str(thinking.get("type") or "").lower() == "enabled":
            thinking = dict(thinking)
            thinking.pop("keep", None)
            thinking.setdefault("budget_tokens", 1024)
            body["thinking"] = thinking
            if profile["max_tokens_field"] == "max_completion_tokens":
                body["max_completion_tokens"] = max(int(body.get("max_completion_tokens") or 0), 2048)
            else:
                body["max_tokens"] = max(int(body.get("max_tokens") or 0), 2048)
    return body


def first_choice(payload: Dict[str, Any]) -> Dict[str, Any]:
    choices = payload.get("choices") if isinstance(payload.get("choices"), list) else []
    if not choices:
        return {}
    first = choices[0]
    return first if isinstance(first, dict) else {}


def message_content(message: Dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
        return "\n".join(part for part in parts if part)
    return "" if content is None else str(content)


def error_class(error: str, status: str) -> str:
    lowered = error.lower()
    if status == "runtime_error" or "timeout" in lowered or "timed out" in lowered:
        return "transient"
    if "rate" in lowered and "limit" in lowered:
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


def is_observed_record(record: Dict[str, Any]) -> bool:
    if record.get("status") == "ok":
        return True
    return str(record.get("error_class") or "") in OBSERVED_ERROR_CLASSES


def ok_signature(payload: Dict[str, Any], expected_answer: str) -> Dict[str, Any]:
    choice = first_choice(payload)
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    content = message_content(message).strip()
    reasoning_content = message.get("reasoning_content")
    visible_answer_exact = content.rstrip(".") == expected_answer
    signature = "ok_reasoning_present" if reasoning_content else ("ok_no_reasoning" if visible_answer_exact else "ok_unexpected_answer")
    return {
        "signature": signature,
        "content": content,
        "reasoning_content_present": bool(reasoning_content),
        "visible_answer_exact": visible_answer_exact,
    }


async def call_one(
    *,
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    url: str,
    headers: Dict[str, str],
    config: Dict[str, Any],
    model: str,
    probe: Dict[str, Any],
    variant: Dict[str, Any],
    repeat: int,
) -> Dict[str, Any]:
    started = time.perf_counter()
    variant_id = str(variant.get("variant_id") or "")
    base = {
        "record_key": f"{model}:{probe.get('probe_id')}:{variant_id}:{repeat}",
        "model": model,
        "probe_id": probe.get("probe_id"),
        "variant_id": variant_id,
        "repeat": repeat,
    }
    try:
        async with semaphore:
            async with session.post(url, headers=headers, json=request_body(config, model, probe, variant)) as response:
                text = await response.text()
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    payload = {"raw": text}
                if response.status >= 400:
                    cls = error_class(text, "http_error")
                    return {
                        **base,
                        "status": "http_error",
                        "http_status": response.status,
                        "latency_seconds": round(time.perf_counter() - started, 6),
                        "signature": cls,
                        "error_class": cls,
                        "error": text[:1000],
                    }
                sig = ok_signature(payload, str(probe.get("expected_answer") or "7"))
                usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
                return {
                    **base,
                    "status": "ok",
                    "http_status": response.status,
                    "returned_model": payload.get("model"),
                    "finish_reason": first_choice(payload).get("finish_reason"),
                    "prompt_tokens": usage_int(usage, "prompt_tokens"),
                    "completion_tokens": usage_int(usage, "completion_tokens"),
                    "reasoning_tokens": usage_int(usage, "reasoning_tokens"),
                    "total_tokens": usage_int(usage, "total_tokens"),
                    "latency_seconds": round(time.perf_counter() - started, 6),
                    "error_class": "none",
                    **{key: value for key, value in sig.items() if key != "content"},
                    "content": sig.get("content", ""),
                }
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        return {
            **base,
            "status": "runtime_error",
            "http_status": None,
            "latency_seconds": round(time.perf_counter() - started, 6),
            "signature": "transient",
            "error_class": error_class(err, "runtime_error"),
            "error": err,
        }


async def collect(args: argparse.Namespace) -> Dict[str, Any]:
    config = read_json(Path(args.api_config).expanduser().resolve())
    probes = read_jsonl(Path(args.probe).expanduser().resolve())
    models = load_models(Path(args.models_path).expanduser().resolve())
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"

    specs: List[tuple[str, Dict[str, Any], Dict[str, Any], int]] = []
    for model in models:
        for probe in probes:
            variants = probe.get("variants") if isinstance(probe.get("variants"), list) else []
            repeat_count = max(1, int(probe.get("repeat_count") or args.repeat_count))
            for variant in variants:
                if isinstance(variant, dict):
                    for repeat in range(1, repeat_count + 1):
                        specs.append((model, probe, variant, repeat))

    print(
        f"collect api behavior: endpoints={len(models)} probes={len(probes)} requests={len(specs)} concurrency={args.concurrency}",
        flush=True,
    )
    semaphore = asyncio.Semaphore(int(args.concurrency))
    timeout = aiohttp.ClientTimeout(total=float(args.request_timeout))
    records: List[Dict[str, Any]] = []
    async with aiohttp.ClientSession(timeout=timeout) as session:
        pending = specs
        final_by_key: Dict[str, Dict[str, Any]] = {}
        max_attempts = max(1, int(args.retry_failed) + 1)
        for attempt in range(1, max_attempts + 1):
            if not pending:
                break
            if attempt > 1 and float(args.retry_sleep) > 0:
                await asyncio.sleep(float(args.retry_sleep))
            label = "start" if attempt == 1 else f"retry {attempt - 1}/{args.retry_failed}"
            print(f"{label}: requests={len(pending)} concurrency={args.concurrency}", flush=True)
            tasks = [
                call_one(
                    session=session,
                    semaphore=semaphore,
                    url=chat_url(config),
                    headers=headers(config),
                    config=config,
                    model=model,
                    probe=probe,
                    variant=variant,
                    repeat=repeat,
                )
                for model, probe, variant, repeat in pending
            ]
            next_pending: List[tuple[str, Dict[str, Any], Dict[str, Any], int]] = []
            by_key = {
                f"{model}:{probe.get('probe_id')}:{variant.get('variant_id')}:{repeat}": (model, probe, variant, repeat)
                for model, probe, variant, repeat in pending
            }
            ok = 0
            observed = 0
            collection_failed = 0
            for index, task in enumerate(asyncio.as_completed(tasks), start=1):
                record = await task
                records.append(record)
                final_by_key[str(record.get("record_key") or "")] = record
                with records_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                if record.get("status") == "ok":
                    ok += 1
                if is_observed_record(record):
                    observed += 1
                else:
                    collection_failed += 1
                    spec = by_key.get(str(record.get("record_key") or ""))
                    if spec is not None:
                        next_pending.append(spec)
                if index == len(tasks) or index % int(args.progress_every) == 0 or not is_observed_record(record):
                    print(
                        f"{label} progress {index}/{len(tasks)} observed={observed} ok={ok} collection_failed={collection_failed}",
                        flush=True,
                    )
            pending = next_pending

    final_records = sorted(
        final_by_key.values(),
        key=lambda item: (str(item.get("model")), str(item.get("probe_id")), str(item.get("variant_id")), int(item.get("repeat") or 0)),
    )
    records_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in final_records), encoding="utf-8")
    ok = sum(1 for record in final_records if record.get("status") == "ok")
    observed = sum(1 for record in final_records if is_observed_record(record))
    collection_failed = len(final_records) - observed
    summary = {
        "output_dir": str(output_dir),
        "records_path": str(records_path),
        "models_path": str(Path(args.models_path).expanduser().resolve()),
        "probe": str(Path(args.probe).expanduser().resolve()),
        "endpoint_count": len(models),
        "request_count": len(final_records),
        "ok_count": ok,
        "observed_count": observed,
        "observed_error_classes": sorted(OBSERVED_ERROR_CLASSES),
        "collection_failed_count": collection_failed,
        "retry_failed": int(args.retry_failed),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect API behavior probes.")
    parser.add_argument("--api-config", default=str(DEFAULT_API_CONFIG))
    parser.add_argument("--models-path", default=str(DEFAULT_MODELS_PATH))
    parser.add_argument("--probe", default=str(DEFAULT_PROBE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--repeat-count", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=30)
    parser.add_argument("--request-timeout", type=float, default=240.0)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--retry-failed", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    return parser.parse_args()


def main() -> int:
    asyncio.run(collect(parse_args()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

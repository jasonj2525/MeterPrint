#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


LOCAL_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS_PATH = LOCAL_DIR.parent / "MeterPrint" / "llm_config" / "models.txt"
DEFAULT_GATEWAY_SCRIPT = LOCAL_DIR / "gateway_api_request.py"
DEFAULT_SYSTEM_PROMPT = ""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("_") or "item"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = line.strip()
            if payload:
                rows.append(json.loads(payload))
    return rows


def _load_models(path: Path) -> List[str]:
    models: List[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        lowered = item.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        models.append(item)
    return models


def _gateway_param_profile(model: str) -> Dict[str, Any]:
    lowered = model.lower()
    model_name = lowered.rsplit("/", 1)[-1]
    profile: Dict[str, Any] = {
        "name": "default",
        "max_tokens_field": "max_tokens",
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


def _response_text(payload: Dict[str, Any]) -> str:
    content = payload.get("content")
    if content is not None:
        return str(content)
    response = payload.get("response") if isinstance(payload.get("response"), dict) else {}
    choices = response.get("choices") if isinstance(response.get("choices"), list) else []
    if not choices:
        return ""
    message = choices[0].get("message") if isinstance(choices[0], dict) else {}
    if not isinstance(message, dict):
        return ""
    value = message.get("content", "")
    if isinstance(value, list):
        parts: List[str] = []
        for item in value:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(value)


def _messages_path(output_dir: Path, probe_index: int, probe_id: str) -> Path:
    return output_dir / "messages" / f"{probe_index:03d}_{_sanitize(probe_id)}.json"


def _write_messages_file(output_dir: Path, probe: Dict[str, Any], probe_index: int) -> Path:
    probe_id = str(probe.get("probe_id") or f"probe_{probe_index:03d}")
    path = _messages_path(output_dir, probe_index, probe_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    messages: List[Dict[str, str]] = []
    system_prompt = str(probe.get("system_prompt", DEFAULT_SYSTEM_PROMPT) or "").strip()
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": str(probe["prompt"])})
    path.write_text(json.dumps(messages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _build_command(
    *,
    args: argparse.Namespace,
    model: str,
    messages_file: Path,
    max_tokens: int,
) -> List[str]:
    profile = _gateway_param_profile(model)
    command = [
        args.python,
        str(Path(args.gateway_script).resolve()),
        "--model",
        model,
        "--messages-file",
        str(messages_file),
        "--timeout",
        str(args.request_timeout),
    ]
    if profile["omit_temperature"]:
        command.append("--omit-temperature")
    else:
        command.extend(["--temperature", str(args.temperature)])
    if profile["max_tokens_field"] == "max_completion_tokens":
        command.extend(["--max-completion-tokens", str(max(16, max_tokens))])
    else:
        command.extend(["--max-tokens", str(max_tokens)])
    if profile["omit_top_p"]:
        command.append("--omit-top-p")
    elif args.top_p is not None:
        command.extend(["--top-p", str(args.top_p)])
    return command


async def _append_jsonl(path: Path, lock: asyncio.Lock, record: Dict[str, Any]) -> None:
    async with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


class ProgressTracker:
    def __init__(self, total: int, progress_every: int) -> None:
        self.total = max(0, int(total))
        self.progress_every = max(1, int(progress_every))
        self.done = 0
        self.ok = 0
        self.failed = 0
        self._lock = asyncio.Lock()

    async def update(self, status: str) -> None:
        async with self._lock:
            self.done += 1
            if status == "ok":
                self.ok += 1
            else:
                self.failed += 1
            should_print = (
                self.done == self.total
                or self.done % self.progress_every == 0
                or status != "ok"
            )
            if should_print:
                print(
                    f"[batch] progress {self.done}/{self.total} ok={self.ok} failed={self.failed}",
                    file=sys.stderr,
                    flush=True,
                )


def _load_latest(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.is_file():
        return {}
    latest: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = line.strip()
            if not payload:
                continue
            record = _normalize_record(json.loads(payload))
            key = str(record.get("record_key", ""))
            if key:
                latest[key] = record
    return latest


def _record_key(model: str, probe_id: str) -> str:
    return f"{model}:{probe_id}"


def _strip_provider_prefix(value: str) -> str:
    return value.removeprefix("gateway/")


def _normalize_record(record: Dict[str, Any]) -> Dict[str, Any]:
    raw_key = str(record.get("record_key", ""))
    probe_id = str(record.get("probe_id") or "")
    model = str(record.get("model") or record.get("requested_model") or "")

    if raw_key and ":" in raw_key:
        raw_model, raw_probe_id = raw_key.rsplit(":", 1)
        model = model or _strip_provider_prefix(raw_model)
        probe_id = probe_id or raw_probe_id
    if not model:
        model = _strip_provider_prefix(str(record.get("endpoint_label") or record.get("endpoint") or ""))

    normalized: Dict[str, Any] = {
        "record_key": _record_key(_strip_provider_prefix(model), probe_id),
        "probe_id": probe_id,
        "model": _strip_provider_prefix(model),
    }
    for key in [
        "attempt",
        "status",
        "http_status",
        "returned_model",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "total_tokens",
        "finish_reason",
        "latency_seconds",
        "error",
        "content",
        "stderr",
        "stdout_tail",
    ]:
        value = record.get(key)
        if value is not None and value != "":
            normalized[key] = value
    return normalized


async def _collect_one(
    *,
    args: argparse.Namespace,
    model: str,
    probe: Dict[str, Any],
    probe_index: int,
    output_dir: Path,
    records_path: Path,
    responses_path: Path,
    lock: asyncio.Lock,
    semaphore: asyncio.Semaphore,
    attempt: int,
    progress: Optional[ProgressTracker] = None,
) -> Dict[str, Any]:
    probe_id = str(probe.get("probe_id") or f"probe_{probe_index:03d}")
    record_key = _record_key(model, probe_id)
    messages_file = _write_messages_file(output_dir, probe, probe_index)
    max_tokens = int(probe.get("max_tokens") or args.max_tokens)
    command = _build_command(args=args, model=model, messages_file=messages_file, max_tokens=max_tokens)

    started = time.perf_counter()
    async with semaphore:
        proc = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(LOCAL_DIR.parent),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, stderr_bytes = await proc.communicate()
    collector_latency = time.perf_counter() - started

    stdout = stdout_bytes.decode("utf-8", "replace").strip()
    stderr = stderr_bytes.decode("utf-8", "replace").strip()
    base_record: Dict[str, Any] = {
        "record_key": record_key,
        "probe_id": probe_id,
        "model": model,
        "attempt": int(attempt),
    }

    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        record = {
            **base_record,
            "status": "collector_parse_error",
            "http_status": None,
            "returned_model": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "reasoning_tokens": None,
            "total_tokens": None,
            "finish_reason": None,
            "latency_seconds": collector_latency,
            "error": f"JSONDecodeError: {exc}",
        }
        record = _normalize_record(record)
        await _append_jsonl(records_path, lock, record)
        await _append_jsonl(
            responses_path,
            lock,
            _normalize_record({
                **base_record,
                "status": "collector_parse_error",
                "content": "",
                "error": f"JSONDecodeError: {exc}",
                "stderr": stderr[-1000:],
                "stdout_tail": stdout[-1000:],
            }),
        )
        if progress is not None:
            await progress.update(str(record.get("status", "")))
        return record

    response = payload.get("response") if isinstance(payload.get("response"), dict) else {}
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    content = _response_text(payload)
    record = {
        **base_record,
        "status": str(payload.get("status", "unknown")),
        "http_status": payload.get("http_status"),
        "returned_model": response.get("model"),
        "prompt_tokens": _usage_value(usage, "prompt_tokens"),
        "completion_tokens": _usage_value(usage, "completion_tokens"),
        "reasoning_tokens": _usage_value(usage, "reasoning_tokens"),
        "total_tokens": _usage_value(usage, "total_tokens"),
        "finish_reason": payload.get("finish_reason"),
        "latency_seconds": payload.get("latency_seconds"),
        "error": payload.get("error"),
    }
    record = _normalize_record(record)
    await _append_jsonl(records_path, lock, record)
    await _append_jsonl(
        responses_path,
        lock,
        _normalize_record({
            **base_record,
            "status": str(payload.get("status", "unknown")),
            "http_status": payload.get("http_status"),
            "returned_model": response.get("model"),
            "content": content,
            "finish_reason": payload.get("finish_reason"),
            "error": payload.get("error"),
            **({"stderr": stderr[-1000:]} if stderr else {}),
        }),
    )
    if progress is not None:
        await progress.update(str(record.get("status", "")))
    return record


def _compact(path: Path, keep_keys: Optional[set[str]] = None) -> None:
    latest = _load_latest(path)
    if keep_keys is not None:
        latest = {key: record for key, record in latest.items() if key in keep_keys}
    if not latest:
        return
    ordered = sorted(latest.values(), key=lambda r: (str(r.get("probe_id", "")), str(r.get("model", ""))))
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in ordered:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


async def _run_collect(
    args: argparse.Namespace,
    model: str,
    semaphore: asyncio.Semaphore,
    quiet: bool = False,
    progress: Optional[ProgressTracker] = None,
) -> Dict[str, Any]:
    probes = _load_jsonl(Path(args.input).resolve())
    if not probes:
        raise SystemExit(f"No probes loaded from {args.input}")

    output_dir = Path(args.output_dir).resolve() / _sanitize(f"gateway_{model}")
    records_path = output_dir / "reasoning_fingerprint.jsonl"
    responses_path = output_dir / "responses.jsonl"
    latest = _load_latest(records_path)
    lock = asyncio.Lock()

    pending = [
        (index, probe)
        for index, probe in enumerate(probes, start=1)
        if not (
            args.resume
            and latest.get(_record_key(model, str(probe.get("probe_id") or f"probe_{index:03d}")), {}).get("status")
            == "ok"
        )
    ]
    skipped = len(probes) - len(pending)

    async def run_batch(batch: List[tuple[int, Dict[str, Any]]], attempt: int, label: str) -> List[tuple[int, Dict[str, Any]]]:
        if not quiet:
            print(
                f"[{model}] {label}: requests={len(batch)}, skipped_ok={skipped if attempt == 1 else 0}, "
                f"concurrency={args.concurrency}",
                file=sys.stderr,
                flush=True,
            )
        if not batch:
            return []
        by_key = {
            _record_key(model, str(probe.get("probe_id") or f"probe_{index:03d}")): (index, probe)
            for index, probe in batch
        }
        tasks = [
            _collect_one(
                args=args,
                model=model,
                probe=probe,
                probe_index=index,
                output_dir=output_dir,
                records_path=records_path,
                responses_path=responses_path,
                lock=lock,
                semaphore=semaphore,
                attempt=attempt,
                progress=progress if attempt == 1 else None,
            )
            for index, probe in batch
        ]
        failed: List[Dict[str, Any]] = []
        ok = 0
        for idx, task in enumerate(asyncio.as_completed(tasks), start=1):
            record = await task
            if record.get("status") == "ok":
                ok += 1
            else:
                failed.append(record)
            if (
                not quiet
                and (idx == len(tasks) or idx % int(args.progress_every) == 0 or record.get("status") != "ok")
            ):
                print(
                    f"[{model}] {label} progress {idx}/{len(tasks)} ok={ok} failed={len(failed)}",
                    file=sys.stderr,
                    flush=True,
                )
        return [by_key[str(record.get("record_key", ""))] for record in failed if str(record.get("record_key", "")) in by_key]

    failed = await run_batch(pending, attempt=1, label="start")
    for retry_index in range(1, max(0, int(args.retry_failed)) + 1):
        if not failed:
            break
        if float(args.retry_sleep) > 0:
            await asyncio.sleep(float(args.retry_sleep))
        failed = await run_batch(failed, attempt=retry_index + 1, label=f"retry {retry_index}/{args.retry_failed}")

    expected_keys = {
        _record_key(model, str(probe.get("probe_id") or f"probe_{index:03d}"))
        for index, probe in enumerate(probes, start=1)
    }
    _compact(records_path, expected_keys)
    _compact(responses_path, expected_keys)
    summary = _build_summary(
        model=model,
        probes=probes,
        records_path=records_path,
        finished_at=_utc_now(),
        args=args,
    )
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not quiet:
        print(
            f"[{model}] done ok={summary['ok_count']} failed={summary['error_count']}",
            file=sys.stderr,
            flush=True,
        )
    return summary


def _build_summary(
    *,
    model: str,
    probes: List[Dict[str, Any]],
    records_path: Path,
    finished_at: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    latest = _load_latest(records_path)
    expected_keys = [
        _record_key(model, str(probe.get("probe_id") or f"probe_{index:03d}"))
        for index, probe in enumerate(probes, start=1)
    ]
    records = [latest[key] for key in expected_keys if key in latest]
    ok_records = [record for record in records if record.get("status") == "ok"]
    completion_vector = [
        latest.get(key, {}).get("completion_tokens") if latest.get(key, {}).get("status") == "ok" else None
        for key in expected_keys
    ]
    reasoning_vector = [
        latest.get(key, {}).get("reasoning_tokens") if latest.get(key, {}).get("status") == "ok" else None
        for key in expected_keys
    ]
    prompt_vector = [
        latest.get(key, {}).get("prompt_tokens") if latest.get(key, {}).get("status") == "ok" else None
        for key in expected_keys
    ]
    totals = [value for value in completion_vector if isinstance(value, int)]
    reasoning_totals = [value for value in reasoning_vector if isinstance(value, int)]
    returned_models = sorted({str(r.get("returned_model")) for r in ok_records if r.get("returned_model")})
    return {
        "finished_at": finished_at,
        "probe_set": Path(args.input).name,
        "model": model,
        "probe_count": len(probes),
        "ok_count": len(ok_records),
        "error_count": len(expected_keys) - len(ok_records),
        "returned_models": returned_models,
        "prompt_tokens": prompt_vector,
        "completion_tokens": completion_vector,
        "completion_total": sum(totals) if totals else None,
        "completion_mean": statistics.mean(totals) if totals else None,
        "completion_median": statistics.median(totals) if totals else None,
        "reasoning_tokens": reasoning_vector,
        "reasoning_total": sum(reasoning_totals) if reasoning_totals else None,
        "reasoning_mean": statistics.mean(reasoning_totals) if reasoning_totals else None,
        "reasoning_median": statistics.median(reasoning_totals) if reasoning_totals else None,
        "finish_reasons": [
            latest.get(key, {}).get("finish_reason") if latest.get(key, {}).get("status") == "ok" else None
            for key in expected_keys
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect probe responses and token-usage measurements for one or more gateway endpoints."
    )
    parser.add_argument("--model", help="Single gateway endpoint model name. If omitted, all models in --models-path are collected.")
    parser.add_argument("--models-path", default=str(DEFAULT_MODELS_PATH))
    parser.add_argument("--input", required=True, help="Probe-set JSONL file to collect.")
    parser.add_argument("--output-dir", required=True, help="Directory in which to store the collected results.")
    parser.add_argument("--gateway-script", default=str(DEFAULT_GATEWAY_SCRIPT))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--request-timeout", type=float, default=240.0)
    parser.add_argument("--progress-every", type=int, default=1)
    parser.add_argument("--retry-failed", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    return parser.parse_args()


async def async_main() -> int:
    args = parse_args()
    if args.model:
        models = [args.model]
    else:
        models = _load_models(Path(args.models_path).resolve())
    if not models:
        raise SystemExit(f"No models loaded from {args.models_path}")

    probe_count = len(_load_jsonl(Path(args.input).resolve()))
    total_requests = len(models) * probe_count
    print(
        f"[batch] start: endpoints={len(models)}, probes_per_endpoint={probe_count}, requests={total_requests}, global_concurrency={args.concurrency}",
        file=sys.stderr,
        flush=True,
    )
    semaphore = asyncio.Semaphore(max(1, int(args.concurrency)))
    if args.model:
        summaries = [await _run_collect(args, models[0], semaphore, quiet=False)]
    else:
        progress = ProgressTracker(total_requests, args.progress_every)
        tasks = [
            asyncio.create_task(_run_collect(args, model, semaphore, quiet=True, progress=progress))
            for model in models
        ]
        summaries = await asyncio.gather(*tasks)

    output_root = Path(args.output_dir).resolve()
    batch_summary = {
        "finished_at": _utc_now(),
        "endpoint_count": len(models),
        "completed_count": sum(1 for item in summaries if item["error_count"] == 0),
        "incomplete_count": sum(1 for item in summaries if item["error_count"] != 0),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "latest_batch_summary.json").write_text(
        json.dumps(batch_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main()))

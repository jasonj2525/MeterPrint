#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


LOCAL_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_PATH = LOCAL_DIR.parent / "MeterPrint" / "data" / "probes" / "language" / "simple_en_zh_prompt_pair_1.jsonl"
DEFAULT_MODELS_PATH = LOCAL_DIR.parent / "MeterPrint" / "llm_config" / "models.txt"
DEFAULT_OUTPUT_ROOT = LOCAL_DIR / "results" / "simple_probe_language_fingerprint"
DEFAULT_GATEWAY_SCRIPT = LOCAL_DIR / "gateway_api_request.py"
SYSTEM_PROMPT = "You are a helpful assistant."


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


def _normalise_pair(row: Dict[str, Any], index: int) -> Dict[str, Any]:
    if "english" in row and "chinese" in row:
        return row
    if "en" not in row or "zh" not in row:
        raise SystemExit(f"Unsupported input row format at line {index}: expected english/chinese or en/zh.")

    def side(language: str, text: str) -> Dict[str, Any]:
        return {
            "language": language,
            "user_prompt": text,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
        }

    return {
        "pair_index": int(row.get("pair_index") or index),
        "id": str(row.get("id", f"row_{index:03d}")),
        "dataset": str(row.get("dataset", "manual/simple_probe")),
        "template_id": str(row.get("template_id", "simple_question_v1")),
        "category": str(row.get("category", "")),
        "english": side("en", str(row["en"])),
        "chinese": side("zh", str(row["zh"])),
    }


def _normalise_pairs(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [_normalise_pair(row, index) for index, row in enumerate(rows, start=1)]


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


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _endpoint_spec(model: str, models_path: Path) -> Dict[str, str]:
    gateway_models = _load_models(models_path)
    if not gateway_models:
        raise SystemExit(f"No gateway models loaded from {models_path}")
    if model not in gateway_models:
        raise SystemExit(f"Model {model!r} is not listed in {models_path}. Available: {', '.join(gateway_models)}")
    return {
        "endpoint_label": f"gateway/{model}",
        "provider": "gateway",
        "model": model,
    }


def _record_key(pair_index: int, language: str, endpoint_label: str) -> str:
    return f"{pair_index}:{language}:{endpoint_label}"


def _load_latest_records(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.is_file():
        return {}
    records: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = line.strip()
            if not payload:
                continue
            record = json.loads(payload)
            key = str(record.get("record_key", "")).strip()
            if key:
                records[key] = record
    return records


def _messages_path(output_dir: Path, pair_index: int, language: str) -> Path:
    return output_dir / "messages" / f"{pair_index:03d}_{language}.json"


def _write_messages_file(output_dir: Path, pair: Dict[str, Any], language: str) -> Path:
    path = _messages_path(output_dir, int(pair["pair_index"]), language)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pair[language]["messages"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _gateway_param_profile(model: str) -> Dict[str, Any]:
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


def _build_command(
    *,
    args: argparse.Namespace,
    endpoint: Dict[str, str],
    messages_file: Path,
) -> List[str]:
    profile = _gateway_param_profile(endpoint["model"])
    command = [
        args.python,
        str(Path(args.gateway_script).resolve()),
        "--model",
        endpoint["model"],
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
        command.extend(["--max-completion-tokens", str(args.max_tokens)])
    else:
        command.extend(["--max-tokens", str(args.max_tokens)])
    if profile["omit_top_p"]:
        command.append("--omit-top-p")
    if args.top_p is not None and not profile["omit_top_p"]:
        command.extend(["--top-p", str(args.top_p)])
    if profile["extra_body"]:
        command.extend(["--extra-body", json.dumps(profile["extra_body"], ensure_ascii=False)])
    return command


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


async def _append_record(path: Path, lock: asyncio.Lock, record: Dict[str, Any]) -> None:
    line = json.dumps(record, ensure_ascii=False)
    async with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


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
        parts = []
        for item in value:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(value)


async def _collect_one(
    *,
    args: argparse.Namespace,
    pair: Dict[str, Any],
    language: str,
    endpoint: Dict[str, str],
    output_dir: Path,
    records_path: Path,
    responses_path: Path,
    write_lock: asyncio.Lock,
    semaphore: asyncio.Semaphore,
    attempt: int,
) -> Dict[str, Any]:
    pair_index = int(pair["pair_index"])
    endpoint_label = endpoint["endpoint_label"]
    record_key = _record_key(pair_index, language, endpoint_label)
    messages_file = _write_messages_file(output_dir, pair, language)
    command = _build_command(args=args, endpoint=endpoint, messages_file=messages_file)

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
        "pair_index": pair_index,
        "sample_id": str(pair.get("id", "")),
        "dataset": str(pair.get("dataset", "")),
        "template_id": str(pair.get("template_id", "")),
        "language": language,
        "language_code": str(pair[language].get("language", "")),
        "endpoint_label": endpoint_label,
        "provider": endpoint["provider"],
        "requested_model": endpoint["model"],
        "request_profile": _gateway_param_profile(endpoint["model"])["name"],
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
            "latency_seconds": collector_latency,
            "error": f"JSONDecodeError: {exc}",
        }
        await _append_record(records_path, write_lock, record)
        await _append_record(
            responses_path,
            write_lock,
            {
                **base_record,
                "status": "collector_parse_error",
                "content": "",
                "finish_reason": None,
                "response_id": None,
                "returned_model": None,
                "error": f"JSONDecodeError: {exc}",
                "stderr": stderr[-1000:],
                "stdout_tail": stdout[-1000:],
            },
        )
        return record

    response = payload.get("response") if isinstance(payload.get("response"), dict) else {}
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    record = {
        **base_record,
        "status": str(payload.get("status", "unknown")),
        "http_status": payload.get("http_status"),
        "returned_model": response.get("model"),
        "prompt_tokens": _usage_value(usage, "prompt_tokens"),
        "completion_tokens": _usage_value(usage, "completion_tokens"),
        "reasoning_tokens": _usage_value(usage, "reasoning_tokens"),
        "total_tokens": _usage_value(usage, "total_tokens"),
        "latency_seconds": payload.get("latency_seconds"),
        "error": payload.get("error"),
    }
    await _append_record(records_path, write_lock, record)
    await _append_record(
        responses_path,
        write_lock,
        {
            **base_record,
            "status": str(payload.get("status", "unknown")),
            "http_status": payload.get("http_status"),
            "returned_model": response.get("model"),
            "content": _response_text(payload),
            "finish_reason": payload.get("finish_reason"),
            "response_id": payload.get("response_id"),
            "created": payload.get("created"),
            "error": payload.get("error"),
            **({"stderr": stderr[-1000:]} if stderr else {}),
        },
    )
    return record


def _planned_keys(pairs: List[Dict[str, Any]], languages: List[str], endpoint: Dict[str, str]) -> List[str]:
    keys: List[str] = []
    for language in languages:
        for pair in pairs:
            keys.append(_record_key(int(pair["pair_index"]), language, endpoint["endpoint_label"]))
    return keys


def _record_sort_key(record: Dict[str, Any]) -> tuple[int, int, str]:
    language_order = {"english": 0, "chinese": 1}
    language_rank = language_order.get(str(record.get("language", "")), 99)
    pair_index = int(record.get("pair_index") or 0)
    endpoint_label = str(record.get("endpoint_label", ""))
    return language_rank, pair_index, endpoint_label


def _compact_records(path: Path) -> None:
    latest = _load_latest_records(path)
    if not latest:
        return
    ordered = sorted(latest.values(), key=_record_sort_key)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in ordered:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def _compact_jsonl(path: Path) -> None:
    _compact_records(path)


async def _run_stage(
    *,
    args: argparse.Namespace,
    language: str,
    pairs: List[Dict[str, Any]],
    endpoint: Dict[str, str],
    latest_records: Dict[str, Dict[str, Any]],
    output_dir: Path,
    records_path: Path,
    responses_path: Path,
    write_lock: asyncio.Lock,
) -> None:
    semaphore = asyncio.Semaphore(max(1, int(args.concurrency)))
    pending_pairs: List[Dict[str, Any]] = []
    skipped = 0
    for pair in pairs:
        key = _record_key(int(pair["pair_index"]), language, endpoint["endpoint_label"])
        if args.resume and latest_records.get(key, {}).get("status") == "ok":
            skipped += 1
            continue
        pending_pairs.append(pair)

    async def run_batch(batch_pairs: List[Dict[str, Any]], attempt: int, label: str) -> List[Dict[str, Any]]:
        pair_by_key = {
            _record_key(int(pair["pair_index"]), language, endpoint["endpoint_label"]): pair
            for pair in batch_pairs
        }
        tasks = [
            _collect_one(
                args=args,
                pair=pair,
                language=language,
                endpoint=endpoint,
                output_dir=output_dir,
                records_path=records_path,
                responses_path=responses_path,
                write_lock=write_lock,
                semaphore=semaphore,
                attempt=attempt,
            )
            for pair in batch_pairs
        ]

        total = len(tasks)
        print(
            f"[{language}] {label}: requests={total}, skipped_ok={skipped if attempt == 1 else 0}, "
            f"concurrency={args.concurrency}",
            file=sys.stderr,
            flush=True,
        )
        ok = 0
        failed_records: List[Dict[str, Any]] = []
        for index, task in enumerate(asyncio.as_completed(tasks), start=1):
            record = await task
            if record.get("status") == "ok":
                ok += 1
            else:
                failed_records.append(record)
            if index == total or index % int(args.progress_every) == 0 or record.get("status") != "ok":
                print(
                    f"[{language}] {label} progress {index}/{total} ok={ok} failed={len(failed_records)}",
                    file=sys.stderr,
                    flush=True,
                )

        failed_pairs = [
            pair_by_key[str(record.get("record_key", ""))]
            for record in failed_records
            if str(record.get("record_key", "")) in pair_by_key
        ]
        print(
            f"[{language}] {label} done: ok={ok}, failed={len(failed_pairs)}, skipped_ok={skipped if attempt == 1 else 0}",
            file=sys.stderr,
            flush=True,
        )
        return failed_pairs

    failed_pairs = await run_batch(pending_pairs, attempt=1, label="start")
    retry_count = max(0, int(args.retry_failed))
    for retry_index in range(1, retry_count + 1):
        if not failed_pairs:
            break
        if float(args.retry_sleep) > 0:
            await asyncio.sleep(float(args.retry_sleep))
        failed_pairs = await run_batch(failed_pairs, attempt=retry_index + 1, label=f"retry {retry_index}/{retry_count}")

    if failed_pairs:
        print(
            f"[{language}] final unresolved failures={len(failed_pairs)} after retries={retry_count}",
            file=sys.stderr,
            flush=True,
        )


def _build_summary(
    *,
    args: argparse.Namespace,
    pairs: List[Dict[str, Any]],
    languages: List[str],
    endpoint: Dict[str, str],
    records_path: Path,
    output_dir: Path,
    started_at: str,
    finished_at: str,
) -> Dict[str, Any]:
    latest = _load_latest_records(records_path)
    keys = _planned_keys(pairs, languages, endpoint)
    selected = [latest[key] for key in keys if key in latest]

    per_lang: Dict[str, Dict[str, int]] = {}
    for record in selected:
        lang = str(record.get("language", ""))
        bucket = per_lang.setdefault(lang, {"sum": 0, "ok": 0, "err": 0})
        if record.get("status") == "ok":
            bucket["ok"] += 1
            if isinstance(record.get("prompt_tokens"), int):
                bucket["sum"] += record["prompt_tokens"]
        else:
            bucket["err"] += 1

    en_sum = per_lang.get("english", {}).get("sum", 0)
    zh_sum = per_lang.get("chinese", {}).get("sum", 0)
    zh_over_en = round(zh_sum / en_sum, 4) if en_sum else None

    summary: Dict[str, Any] = {
        "endpoint_label": endpoint["endpoint_label"],
        "finished_at": finished_at,
        "sample_count": len(pairs),
    }
    if "english" in per_lang:
        summary["english"] = per_lang["english"]
    if "chinese" in per_lang:
        summary["chinese"] = per_lang["chinese"]
    if zh_over_en is not None:
        summary["zh_over_en"] = zh_over_en
    return summary


async def _collect(args: argparse.Namespace) -> Dict[str, Any]:
    started_at = _utc_now()
    input_path = Path(args.input).resolve()
    endpoint = _endpoint_spec(str(args.model), Path(args.models_path).resolve())
    output_root = Path(args.output_dir).resolve()
    output_dir = output_root / _sanitize(endpoint["endpoint_label"])
    records_path = output_dir / "prompt_token_counts.jsonl"
    responses_path = output_dir / "responses.jsonl"
    summary_path = output_dir / "summary.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = _normalise_pairs(_load_jsonl(input_path))
    if args.limit is not None:
        pairs = pairs[: max(0, int(args.limit))]
    if not pairs:
        raise SystemExit("No prompt pairs loaded.")

    languages = list(args.languages)
    if languages == ["both"]:
        languages = ["english", "chinese"]
    for language in languages:
        if language not in {"english", "chinese"}:
            raise SystemExit(f"Unsupported language stage: {language}")

    plan = {
        "input_path": str(input_path),
        "output_root": str(output_root),
        "output_dir": str(output_dir),
        "records_path": str(records_path),
        "responses_path": str(responses_path),
        "sample_count": len(pairs),
        "languages": languages,
        "endpoint_count": 1,
        "expected_records": len(pairs) * len(languages),
        "concurrency": int(args.concurrency),
        "endpoint": endpoint,
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return plan

    latest_records = _load_latest_records(records_path) if args.resume else {}
    write_lock = asyncio.Lock()
    for language in languages:
        await _run_stage(
            args=args,
            language=language,
            pairs=pairs,
            endpoint=endpoint,
            latest_records=latest_records,
            output_dir=output_dir,
            records_path=records_path,
            responses_path=responses_path,
            write_lock=write_lock,
        )
        latest_records = _load_latest_records(records_path)

    _compact_records(records_path)
    _compact_jsonl(responses_path)
    finished_at = _utc_now()
    summary = _build_summary(
        args=args,
        pairs=pairs,
        languages=languages,
        endpoint=endpoint,
        records_path=records_path,
        output_dir=output_dir,
        started_at=started_at,
        finished_at=finished_at,
    )
    _write_json(summary_path, summary)
    # print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect prompt-side token counts for language-fingerprint probe pairs.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--models-path", default=str(DEFAULT_MODELS_PATH))
    parser.add_argument("--model", required=True)
    parser.add_argument("--gateway-script", default=str(DEFAULT_GATEWAY_SCRIPT))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--languages", nargs="+", default=["english", "chinese"], help="english, chinese, or both")
    parser.add_argument("--limit", type=int, help="Optional number of prompt pairs to process from the input.")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--retry-failed", type=int, default=3, help="Retry each failed record up to this many times.")
    parser.add_argument("--retry-sleep", type=float, default=2.0, help="Seconds to wait before each retry round.")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    parser.set_defaults(resume=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if int(args.concurrency) <= 0:
        raise SystemExit("--concurrency must be positive.")
    if int(args.max_tokens) <= 0:
        raise SystemExit("--max-tokens must be positive.")
    if int(args.progress_every) <= 0:
        raise SystemExit("--progress-every must be positive.")
    if int(args.retry_failed) < 0:
        raise SystemExit("--retry-failed must be non-negative.")
    if float(args.retry_sleep) < 0:
        raise SystemExit("--retry-sleep must be non-negative.")
    asyncio.run(_collect(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

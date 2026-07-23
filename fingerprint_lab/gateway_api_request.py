#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


LOCAL_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = LOCAL_DIR.parent
DEFAULT_CONFIG_PATH = WORKSPACE_ROOT / "MeterPrint" / "llm_config" / "api_config.json"
DEFAULT_MODEL = "provider/model-version"
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


def _load_config(path: Path) -> Tuple[str, str, str]:
    if not path.is_file():
        return "", "", ""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"Config JSON must be an object: {path}")
    api_key = str(payload.get("api_key", "")).strip()
    api_key_env = str(payload.get("api_key_env", "")).strip()
    if not api_key and api_key_env:
        api_key = str(os.environ.get(api_key_env, "")).strip()
    org_id = str(payload.get("org_id", "")).strip()
    org_id_env = str(payload.get("org_id_env", "")).strip()
    if not org_id and org_id_env:
        org_id = str(os.environ.get(org_id_env, "")).strip()
    endpoint = str(payload.get("chat_completions_url") or payload.get("base_url") or "").strip()
    if endpoint and not endpoint.rstrip("/").endswith("/chat/completions"):
        endpoint = f"{endpoint.rstrip('/')}/chat/completions"
    return api_key, org_id, endpoint


def _load_api_credentials(
    path: Path,
    explicit_api_key: Optional[str],
    explicit_org_id: Optional[str],
) -> Tuple[str, str, str]:
    cfg_api_key, cfg_org_id, cfg_endpoint = _load_config(path)
    candidates = [
        explicit_api_key,
        os.environ.get("METERPRINT_API_KEY"),
        cfg_api_key,
    ]
    api_key = ""
    for candidate in candidates:
        value = str(candidate or "").strip()
        if value:
            api_key = value
            break
    if not api_key:
        raise SystemExit(f"Missing API key. Set METERPRINT_API_KEY, pass --api-key, or configure {path}.")

    org_id = str(
        explicit_org_id
        or os.environ.get("METERPRINT_ORG_ID")
        or cfg_org_id
        or ""
    ).strip()
    return api_key, org_id, cfg_endpoint


def _load_messages(args: argparse.Namespace) -> List[Dict[str, str]]:
    if args.messages_json and args.messages_file:
        raise SystemExit("Use only one of --messages-json or --messages-file.")

    if args.messages_json:
        payload = json.loads(args.messages_json)
    elif args.messages_file:
        payload = json.loads(Path(args.messages_file).read_text(encoding="utf-8"))
    else:
        payload = [
            {"role": "system", "content": args.system},
            {"role": "user", "content": args.prompt},
        ]

    if not isinstance(payload, list):
        raise SystemExit("Messages must be a JSON list.")

    messages: List[Dict[str, str]] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise SystemExit(f"Message {index} must be an object.")
        role = str(item.get("role", "")).strip()
        content = item.get("content", "")
        if role not in {"system", "user", "assistant", "tool"}:
            raise SystemExit(f"Message {index} has unsupported role: {role!r}.")
        messages.append({"role": role, "content": str(content)})
    return messages


def _json_object(value: Optional[str], label: str) -> Dict[str, Any]:
    if not value:
        return {}
    payload = json.loads(value)
    if not isinstance(payload, dict):
        raise SystemExit(f"{label} must be a JSON object.")
    return payload


def _extract_text(payload: Dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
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
    choices = payload.get("choices") or []
    if not choices:
        return None
    return choices[0].get(field)


def _post_json(
    endpoint: str,
    api_key: str,
    org_id: str,
    request_body: Dict[str, Any],
    timeout: float,
) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if org_id:
        headers["OpenAI-Organization"] = org_id

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(request_body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response_body = response.read().decode("utf-8", "replace")
        parsed = json.loads(response_body)
        if not isinstance(parsed, dict):
            raise RuntimeError("Response JSON is not an object.")
        parsed["_http_status"] = response.status
        return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send one OpenAI-compatible chat completion request.")
    parser.add_argument("--endpoint")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key")
    parser.add_argument("--org-id")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--messages-json", help="JSON list of OpenAI-compatible chat messages.")
    parser.add_argument("--messages-file", help="Path to a JSON file containing chat messages.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--max-completion-tokens", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--omit-temperature", action="store_true")
    parser.add_argument("--omit-top-p", action="store_true")
    parser.add_argument("--extra-body", help="JSON object merged into the request body.")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--output", help="Optional path to write the JSON result.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key, org_id, config_endpoint = _load_api_credentials(
        Path(args.config).resolve(), args.api_key, args.org_id
    )
    endpoint = str(args.endpoint or os.environ.get("METERPRINT_API_BASE_URL") or config_endpoint).strip()
    if not endpoint:
        raise SystemExit("Missing endpoint. Pass --endpoint, set METERPRINT_API_BASE_URL, or configure base_url.")
    messages = _load_messages(args)

    request_body: Dict[str, Any] = {
        "model": args.model,
        "messages": messages,
    }
    if not args.omit_temperature:
        request_body["temperature"] = float(args.temperature)
    if args.max_tokens is not None:
        request_body["max_tokens"] = int(args.max_tokens)
    if args.max_completion_tokens is not None:
        request_body["max_completion_tokens"] = int(args.max_completion_tokens)
    if args.top_p is not None and not args.omit_top_p:
        request_body["top_p"] = float(args.top_p)
    request_body.update(_json_object(args.extra_body, "--extra-body"))

    started = time.perf_counter()
    try:
        response_payload = _post_json(endpoint, api_key, org_id, request_body, float(args.timeout))
        latency_seconds = time.perf_counter() - started
        result: Dict[str, Any] = {
            "provider": "gateway",
            "status": "ok",
            "http_status": response_payload.pop("_http_status", None),
            "latency_seconds": latency_seconds,
            "endpoint": endpoint,
            "model": args.model,
            "org_id_present": bool(org_id),
            "request": request_body,
            "response": response_payload,
            "usage": response_payload.get("usage"),
            "content": _extract_text(response_payload),
            "finish_reason": _first_choice_field(response_payload, "finish_reason"),
            "response_id": response_payload.get("id"),
            "created": response_payload.get("created"),
        }
    except urllib.error.HTTPError as exc:
        latency_seconds = time.perf_counter() - started
        detail = exc.read().decode("utf-8", "replace")
        result = {
            "provider": "gateway",
            "status": "http_error",
            "http_status": exc.code,
            "latency_seconds": latency_seconds,
            "endpoint": endpoint,
            "model": args.model,
            "org_id_present": bool(org_id),
            "request": request_body,
            "error": detail,
        }
    except (socket.timeout, TimeoutError, urllib.error.URLError, json.JSONDecodeError, RuntimeError) as exc:
        latency_seconds = time.perf_counter() - started
        result = {
            "provider": "gateway",
            "status": "runtime_error",
            "http_status": None,
            "latency_seconds": latency_seconds,
            "endpoint": endpoint,
            "model": args.model,
            "org_id_present": bool(org_id),
            "request": request_body,
            "error": f"{type(exc).__name__}: {exc}",
        }

    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        output_path = Path(args.output).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parent
METERPRINT_ROOT = REPO_ROOT / "MeterPrint"
if str(METERPRINT_ROOT) not in sys.path:
    sys.path.insert(0, str(METERPRINT_ROOT))

from runtime_utils import (  # noqa: E402
    DEFAULT_PROBE_SET,
    DEFAULT_TOKEN_DATABASE,
    _canonical_model_group,
    parse_model_groups,
    sanitize,
)
from factual_knowledge_fingerprint.factual_knowledge_infer import DEFAULT_FACTUAL_KNOWLEDGE_DATABASE  # noqa: E402
from model_meta_fingerprint.model_meta_infer import DEFAULT_MODEL_META_DATABASE  # noqa: E402
from reasoning_depth_fingerprint.reasoning_depth_infer import DEFAULT_REASONING_DEPTH_DATABASE  # noqa: E402
from api_behavior_fingerprint.api_behavior_infer import DEFAULT_API_BEHAVIOR_DATABASE  # noqa: E402
from usage_behavior_fingerprint.usage_behavior_infer import (  # noqa: E402
    DEFAULT_USAGE_BEHAVIOR_DATABASE,
    load_usage_behavior_database,
    rank_usage_behavior_candidates,
    usage_behavior_candidates,
)
from adjudication import adjudicate_evidence  # noqa: E402
from token_fingerprint.token_infer import (  # noqa: E402
    _candidate_table,
    parse_disabled_evidence,
)


DEFAULT_MODELS_PATH = METERPRINT_ROOT / "llm_config" / "models.txt"
DEFAULT_TEST_MODELS_PATH = METERPRINT_ROOT / "llm_config" / "test_models.txt"
DEFAULT_API_CONFIG = METERPRINT_ROOT / "llm_config" / "api_config.json"
DEFAULT_COLLECT_OUTPUT_ROOT = REPO_ROOT / "results" / "model_detective_evidence"
DEFAULT_HELDOUT_COLLECT_OUTPUT_ROOT = REPO_ROOT / "results" / "model_detective_heldout_evidence"
DEFAULT_CLASSIFIER_OUTPUT_ROOT = REPO_ROOT / "results" / "model_detective_classifier"
DEFAULT_HELDOUT_CLASSIFIER_OUTPUT_ROOT = REPO_ROOT / "results" / "model_detective_heldout_classifier"
EVAL_API_KEY_ENV = "MODEL_DETECTIVE_EVAL_API_KEY"
EVAL_ORG_ID_ENV = "MODEL_DETECTIVE_EVAL_ORG_ID"
DEFAULT_EVIDENCE_SNAPSHOT_NAME = "evidence_snapshot.jsonl"
DISABLED_EVIDENCE_FIELDS = {
    "factual_knowledge": ("factual_knowledge",),
    "model_meta": ("model_meta",),
    "reasoning_depth": ("reasoning_depth",),
    "usage_behavior": ("usage_behavior",),
    "api_behavior": ("api_behavior",),
}
DISABLED_TOKEN_USAGE_CATEGORIES = {
    "factual_knowledge": ("factual_knowledge",),
    "model_meta": ("model_meta",),
    "reasoning_depth": ("reasoning_depth",),
    "usage_behavior": (),
    "api_behavior": ("api_behavior",),
}


def _default_output_root(stage: str, eval_set: str = "train") -> Path:
    if stage == "collect":
        if eval_set == "heldout":
            return DEFAULT_HELDOUT_COLLECT_OUTPUT_ROOT
        return DEFAULT_COLLECT_OUTPUT_ROOT
    if stage == "classifier":
        if eval_set == "heldout":
            return DEFAULT_HELDOUT_CLASSIFIER_OUTPUT_ROOT
        return DEFAULT_CLASSIFIER_OUTPUT_ROOT
    raise ValueError(f"unknown stage: {stage}")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"JSON must be an object: {path}")
    return payload


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _apply_disabled_evidence(
    evidence: Dict[str, Any],
    disabled: set[str],
    *,
    usage_behavior_database: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    filtered = dict(evidence)
    filtered.pop("candidate_table", None)
    usage_behavior = filtered.get("usage_behavior")
    if isinstance(usage_behavior, dict) and isinstance(usage_behavior.get("category_token_usage"), dict):
        usage_behavior = dict(usage_behavior)
        category_token_usage = dict(usage_behavior["category_token_usage"])
        for module in disabled:
            for category in DISABLED_TOKEN_USAGE_CATEGORIES[module]:
                category_token_usage.pop(category, None)
        usage_behavior["category_token_usage"] = category_token_usage
        usage_behavior["candidates"] = usage_behavior_candidates(
            category_token_usage=category_token_usage,
            database=usage_behavior_database or {},
        )
        usage_behavior["top_candidates"] = rank_usage_behavior_candidates(
            category_token_usage=category_token_usage,
            database=usage_behavior_database or {},
        )[:8]
        filtered["usage_behavior"] = usage_behavior
    for module in disabled:
        for field in DISABLED_EVIDENCE_FIELDS[module]:
            filtered.pop(field, None)
    filtered["candidate_table"] = _candidate_table(filtered)
    return filtered


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def _read_text(path_text: str) -> str:
    if not path_text:
        return ""
    path = Path(path_text).expanduser().resolve()
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()


def _secret(payload: Dict[str, Any], value_key: str, env_key: str, file_key: str) -> str:
    direct = str(payload.get(value_key) or "").strip()
    if direct:
        return direct
    env_name = str(payload.get(env_key) or "").strip()
    if env_name:
        value = str(os.environ.get(env_name) or "").strip()
        if value:
            return value
    return _read_text(str(payload.get(file_key) or ""))


def _load_eval_config(path: Path) -> Tuple[Dict[str, Any], str, str]:
    payload = read_json(path)
    api_key = _secret(payload, "api_key", "api_key_env", "api_key_file")
    if not api_key:
        raise SystemExit(f"Missing API key. Add api_key/api_key_env to {path} or set env.")
    org_id = _secret(payload, "org_id", "org_id_env", "org_id_file")

    clean = dict(payload)
    for key in ("api_key", "org_id", "api_key_file", "org_id_file"):
        clean.pop(key, None)
    clean["api_key_env"] = EVAL_API_KEY_ENV
    if org_id:
        clean["org_id_env"] = EVAL_ORG_ID_ENV
    else:
        clean.pop("org_id_env", None)
    clean.setdefault("provider", "gateway")
    return clean, api_key, org_id


def load_targets(models_path: Path, selected_models: Iterable[str], limit: Optional[int]) -> List[Dict[str, Any]]:
    group_map = parse_model_groups(models_path)
    selected = {item.strip() for item in selected_models if item.strip()}
    targets: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for raw_line in models_path.read_text(encoding="utf-8").splitlines():
        endpoint = raw_line.strip()
        if not endpoint or endpoint.startswith("#"):
            continue
        if endpoint in seen:
            continue
        seen.add(endpoint)
        if selected and endpoint not in selected:
            continue

        expected = [_canonical_model_group(group) for group in group_map.get(endpoint, [])]
        if not expected:
            expected = [_canonical_model_group(endpoint)]
        targets.append({"endpoint": endpoint, "expected_model_groups": sorted(set(expected))})
        if limit is not None and len(targets) >= max(0, limit):
            break
    return targets


def _candidate_groups(decision: Dict[str, Any]) -> List[str]:
    groups: List[str] = []
    model_identity = decision.get("model_identity")
    if isinstance(model_identity, str) and model_identity.strip():
        groups.append(_canonical_model_group(model_identity))
    for key in ("candidate_model_groups",):
        values = decision.get(key)
        if isinstance(values, list):
            groups.extend(_canonical_model_group(str(value)) for value in values if str(value).strip())

    deduped: List[str] = []
    for group in groups:
        if group not in deduped:
            deduped.append(group)
    return deduped


def _prediction(decision: Dict[str, Any]) -> Dict[str, Any]:
    verdict = str(decision.get("verdict") or "unknown")
    exact_prediction = None
    if verdict in {"exact_match", "unique_model_match"} and isinstance(decision.get("model_identity"), str):
        exact_prediction = _canonical_model_group(str(decision["model_identity"]))

    return {
        "verdict": verdict,
        "exact_prediction": exact_prediction,
        "candidate_model_groups": _candidate_groups(decision),
        "reason": decision.get("reason"),
    }


def _accuracy_flags(expected_model_groups: List[str], prediction: Dict[str, Any]) -> Dict[str, bool]:
    expected = set(expected_model_groups)
    exact_prediction = prediction.get("exact_prediction")
    exact_correct = isinstance(exact_prediction, str) and exact_prediction in expected
    return {
        "exact_correct": bool(exact_correct),
    }


def _make_endpoint_config(base_config: Dict[str, Any], endpoint: str) -> Dict[str, Any]:
    config = dict(base_config)
    config["model"] = endpoint
    config["endpoint_label"] = endpoint
    return config


def _latest_investigation(output_root: Path) -> Optional[Dict[str, Any]]:
    paths = list(output_root.glob("*/investigation.json"))
    if not paths:
        return None
    latest = max(paths, key=lambda path: path.stat().st_mtime)
    payload = json.loads(latest.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return None
    return payload


def _text_tail(text: str, limit: int = 1200) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[-limit:]


def _latest_child_dir(path: Path) -> Optional[Path]:
    dirs = [item for item in path.iterdir() if item.is_dir()] if path.is_dir() else []
    if not dirs:
        return None
    return max(dirs, key=lambda item: item.stat().st_mtime)


def _latest_endpoint_evidence(run_dir: Path, endpoint: str) -> Optional[Dict[str, Any]]:
    endpoint_dir = run_dir / "endpoint_logs" / sanitize(endpoint)
    detective_root = endpoint_dir / "detective_run"
    latest_run = _latest_child_dir(detective_root)
    if latest_run is None:
        return None
    evidence_path = latest_run / "evidence.json"
    return read_json(evidence_path) if evidence_path.is_file() else None


def export_evidence_snapshot(run_dir: Path, output_path: Optional[Path] = None) -> Path:
    results_path = run_dir / "accuracy_results.jsonl"
    if not results_path.is_file():
        raise SystemExit(f"accuracy_results.jsonl not found: {results_path}")

    output_path = output_path or (run_dir / DEFAULT_EVIDENCE_SNAPSHOT_NAME)
    rows = read_jsonl(results_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            endpoint = str(row.get("endpoint") or "").strip()
            if not endpoint:
                continue
            evidence = _latest_endpoint_evidence(run_dir, endpoint)
            if not evidence:
                continue
            payload = {
                "endpoint": endpoint,
                "expected_model_groups": row.get("expected_model_groups") or [],
                "evidence": evidence,
                "source_run_dir": str(run_dir),
                "source_log_path": row.get("log_path"),
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            written += 1
    print(f"wrote evidence snapshot: {output_path} rows={written}", flush=True)
    return output_path


def load_evidence_targets(evidence_file: Path, selected_models: Iterable[str], limit: Optional[int]) -> List[Dict[str, Any]]:
    selected = {item.strip() for item in selected_models if item.strip()}
    targets: List[Dict[str, Any]] = []
    for row in read_jsonl(evidence_file):
        endpoint = str(row.get("endpoint") or "").strip()
        evidence = row.get("evidence")
        if not endpoint or not isinstance(evidence, dict):
            continue
        if selected and endpoint not in selected:
            continue
        expected = [_canonical_model_group(str(item)) for item in row.get("expected_model_groups") or [] if str(item).strip()]
        if not expected:
            expected = [_canonical_model_group(endpoint)]
        targets.append(
            {
                "endpoint": endpoint,
                "expected_model_groups": sorted(set(expected)),
                "evidence": evidence,
                "source_run_dir": row.get("source_run_dir"),
                "source_log_path": row.get("source_log_path"),
            }
        )
        if limit is not None and len(targets) >= max(0, limit):
            break
    return targets


async def evaluate_one(
    *,
    target: Dict[str, Any],
    base_config: Dict[str, Any],
    api_key: str,
    org_id: str,
    args: argparse.Namespace,
    run_dir: Path,
) -> Dict[str, Any]:
    endpoint = str(target["endpoint"])
    endpoint_dir = run_dir / "endpoint_logs" / sanitize(endpoint)
    endpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path = endpoint_dir / "detective.log"

    with tempfile.TemporaryDirectory(prefix="model-detective-eval-") as temp_root:
        api_config_path = Path(temp_root) / "api_config.json"
        api_config_path.write_text(
            json.dumps(
                _make_endpoint_config(base_config, endpoint),
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        detective_output = endpoint_dir / "detective_run"
        command = [
            sys.executable or "python3",
            str(METERPRINT_ROOT / "model_identity_detective.py"),
            "--api-config",
            str(api_config_path),
            "--database",
            str(Path(args.database).resolve()),
            "--factual-knowledge-database",
            str(Path(args.factual_knowledge_database).resolve()),
            "--model-meta-database",
            str(Path(args.model_meta_database).resolve()),
            "--reasoning-depth-database",
            str(Path(args.reasoning_depth_database).resolve()),
            "--api-behavior-database",
            str(Path(args.api_behavior_database).resolve()),
            "--usage-behavior-database",
            str(Path(args.usage_behavior_database).resolve()),
            "--probe-set",
            str(Path(args.probe_set).resolve()),
            "--output-dir",
            str(detective_output),
            "--concurrency",
            str(int(args.concurrency)),
            "--retry-failed",
            str(int(args.retry_failed)),
            "--retry-sleep",
            str(float(args.retry_sleep)),
        ]
        if str(args.disable_evidence or "").strip():
            command.extend(["--disable-evidence", str(args.disable_evidence)])
        env = os.environ.copy()
        env[EVAL_API_KEY_ENV] = api_key
        if org_id:
            env[EVAL_ORG_ID_ENV] = org_id
        env["PYTHONUNBUFFERED"] = "1"

        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(METERPRINT_ROOT),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_bytes, stderr_bytes = await process.communicate()
            stdout = stdout_bytes.decode("utf-8", "replace")
            stderr = stderr_bytes.decode("utf-8", "replace")
            log_path.write_text(
                "## stdout\n"
                + stdout
                + "\n## stderr\n"
                + stderr,
                encoding="utf-8",
            )
            if process.returncode != 0:
                raise RuntimeError(_text_tail(stderr or stdout) or f"exit code {process.returncode}")
            investigation = _latest_investigation(detective_output)
            if investigation is None:
                raise RuntimeError("investigation.json not found")
        except Exception as exc:  # noqa: BLE001 - kept in result for offline inspection.
            return {
                "endpoint": endpoint,
                "expected_model_groups": target["expected_model_groups"],
                "status": "collection_failed",
                "verdict": "collection_failed",
                "error": f"{type(exc).__name__}: {exc}",
                "log_path": str(log_path),
                "exact_correct": False,
            }

    evidence = investigation.get("evidence") if isinstance(investigation, dict) else None
    if not isinstance(evidence, dict):
        return {
            "endpoint": endpoint,
            "expected_model_groups": target["expected_model_groups"],
            "status": "collection_failed",
            "verdict": "collection_failed",
            "error": "evidence not found",
            "log_path": str(log_path),
            "exact_correct": False,
        }
    result = {
        "endpoint": endpoint,
        "expected_model_groups": target["expected_model_groups"],
        "status": "evidence_collected",
        "verdict": "evidence_collected",
        "exact_correct": False,
        "language_ratio_fingerprint": (
            evidence.get("language_fingerprint", {}) or {}
        ).get("language_ratio_fingerprint"),
        "log_path": str(log_path),
    }
    write_json(endpoint_dir / "result.json", result)
    return result


async def evaluate_one_classifier_from_evidence(
    *,
    target: Dict[str, Any],
    args: argparse.Namespace,
    run_dir: Path,
) -> Dict[str, Any]:
    endpoint = str(target["endpoint"])
    endpoint_dir = run_dir / "endpoint_logs" / sanitize(endpoint)
    classifier_dir = endpoint_dir / "classifier"
    classifier_dir.mkdir(parents=True, exist_ok=True)

    evidence = target.get("evidence")
    if not isinstance(evidence, dict):
        return {
            "endpoint": endpoint,
            "expected_model_groups": target["expected_model_groups"],
            "status": "collection_failed",
            "verdict": "collection_failed",
            "error": "missing evidence",
            "exact_correct": False,
        }
    evidence = dict(evidence)
    evidence["candidate_table"] = _candidate_table(evidence)

    final_decision = adjudicate_evidence(evidence)
    prediction = _prediction(final_decision)
    flags = _accuracy_flags(target["expected_model_groups"], prediction)
    investigation = {
        "endpoint_label": endpoint,
        "evidence": evidence,
        "final_decision": final_decision,
        "source_run_dir": target.get("source_run_dir"),
        "source_log_path": target.get("source_log_path"),
    }
    write_json(classifier_dir / "evidence.json", evidence)
    write_json(classifier_dir / "candidate_table.json", {"candidate_table": evidence.get("candidate_table") or []})
    write_json(classifier_dir / "final_decision_result.json", final_decision)
    write_json(classifier_dir / "investigation.json", investigation)

    top = final_decision.get("classifier_top1") if isinstance(final_decision.get("classifier_top1"), dict) else {}
    shortcut = final_decision.get("shortcut") if isinstance(final_decision.get("shortcut"), dict) else {}
    decision_method = str(shortcut.get("rule") or "classifier_top1")
    result = {
        "endpoint": endpoint,
        "expected_model_groups": target["expected_model_groups"],
        "status": "ok",
        **prediction,
        **flags,
        "classifier_top1_probability": top.get("probability"),
        "classifier_top1_score": top.get("score"),
        "classifier_top1_margin": top.get("top1_top2_margin"),
        "decision_method": decision_method,
        "shortcut_supporting_sources": shortcut.get("supporting_sources") or [],
        "language_ratio_fingerprint": (
            evidence.get("language_fingerprint", {}) or {}
        ).get("language_ratio_fingerprint"),
        "final_verdict": final_decision.get("verdict"),
        "log_path": str(classifier_dir / "final_decision_result.json"),
    }
    write_json(endpoint_dir / "result.json", result)
    return result


def summarize(results: List[Dict[str, Any]], *, started_at: str, args: argparse.Namespace, run_dir: Path) -> Dict[str, Any]:
    completed = [row for row in results if row.get("status") == "ok"]
    evidence_collected = [row for row in results if row.get("status") == "evidence_collected"]
    failed = [
        row
        for row in results
        if row.get("status") not in {"ok", "evidence_collected"}
    ]
    exact_correct_count = sum(1 for row in completed if row.get("exact_correct"))
    completed_count = len(completed)
    verdict_counts = Counter(str(row.get("verdict") or row.get("status") or "unknown") for row in results)
    decision_method_counts = Counter(
        str(row["decision_method"])
        for row in completed
        if row.get("decision_method")
    )

    stage = str(getattr(args, "stage", "collect"))
    return {
        "started_at": started_at,
        "finished_at": utc_now(),
        "run_dir": str(run_dir),
        "stage": stage,
        "mode": stage,
        "eval_set": str(getattr(args, "eval_set", "train")),
        "evidence_file": str(Path(args.evidence_file).resolve()) if getattr(args, "evidence_file", None) else None,
        "models_path": str(Path(args.models_path).resolve()),
        "database": str(Path(args.database).resolve()),
        "factual_knowledge_database": str(Path(args.factual_knowledge_database).resolve()),
        "model_meta_database": str(Path(args.model_meta_database).resolve()),
        "reasoning_depth_database": str(Path(args.reasoning_depth_database).resolve()),
        "api_behavior_database": str(Path(args.api_behavior_database).resolve()),
        "usage_behavior_database": str(Path(args.usage_behavior_database).resolve()),
        "disabled_evidence": sorted(parse_disabled_evidence(getattr(args, "disable_evidence", ""))),
        "endpoint_concurrency": int(args.endpoint_concurrency),
        "request_concurrency": int(args.concurrency),
        "endpoint_count": len(results),
        "completed_count": completed_count,
        "evidence_collected_count": len(evidence_collected),
        "collection_failed_count": len(failed),
        "exact_correct_count": exact_correct_count,
        "exact_accuracy": round(exact_correct_count / completed_count, 6) if completed_count else None,
        "verdict_counts": dict(sorted(verdict_counts.items())),
        **(
            {"decision_method_counts": dict(sorted(decision_method_counts.items()))}
            if decision_method_counts
            else {}
        ),
    }


async def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    started_at = utc_now()
    stage = str(getattr(args, "stage", "collect"))
    if stage == "classifier" and not args.evidence_file:
        raise SystemExit(f"--stage {stage} requires --evidence-file")
    if stage == "classifier" and not Path(args.evidence_file).expanduser().is_file():
        raise SystemExit(f"evidence file not found: {args.evidence_file}")
    if stage == "collect" and args.evidence_file:
        raise SystemExit("--stage collect does not use --evidence-file")
    disabled_evidence = parse_disabled_evidence(getattr(args, "disable_evidence", ""))
    if args.export_evidence_from_run:
        source_run = Path(args.export_evidence_from_run).expanduser().resolve()
        output_path = Path(args.export_evidence_file).expanduser().resolve() if args.export_evidence_file else None
        path = export_evidence_snapshot(source_run, output_path)
        return {"evidence_file": str(path)}
    usage_behavior_database = load_usage_behavior_database(Path(args.usage_behavior_database).resolve())
    setattr(args, "_usage_behavior_database_payload", usage_behavior_database)

    output_root = (
        Path(args.output_root).expanduser().resolve()
        if args.output_root
        else _default_output_root(str(args.stage), str(getattr(args, "eval_set", "train")))
    )
    run_dir = (
        Path(args.run_dir).expanduser().resolve()
        if args.run_dir
        else output_root / datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    if stage == "classifier":
        targets = load_evidence_targets(Path(args.evidence_file).expanduser().resolve(), args.model or [], args.limit)
        for target in targets:
            evidence = target.get("evidence")
            if isinstance(evidence, dict):
                target["evidence"] = _apply_disabled_evidence(
                    dict(evidence),
                    disabled_evidence,
                    usage_behavior_database=usage_behavior_database,
                )
    else:
        targets = load_targets(Path(args.models_path).resolve(), args.model or [], args.limit)
    if args.dry_run:
        plan = {
            "stage": str(args.stage),
            "mode": str(args.stage),
            "eval_set": str(getattr(args, "eval_set", "train")),
            "evidence_file": str(Path(args.evidence_file).expanduser().resolve()) if args.evidence_file else None,
            "models_path": str(Path(args.models_path).resolve()),
            "database": str(Path(args.database).resolve()),
            "factual_knowledge_database": str(Path(args.factual_knowledge_database).resolve()),
            "model_meta_database": str(Path(args.model_meta_database).resolve()),
            "reasoning_depth_database": str(Path(args.reasoning_depth_database).resolve()),
            "api_behavior_database": str(Path(args.api_behavior_database).resolve()),
            "usage_behavior_database": str(Path(args.usage_behavior_database).resolve()),
            "disabled_evidence": sorted(disabled_evidence),
            "endpoint_count": len(targets),
            "endpoint_concurrency": int(args.endpoint_concurrency),
            "request_concurrency": int(args.concurrency),
            "output_root": str(output_root),
            "endpoints": targets,
            "run_dir": str(run_dir),
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return plan

    run_dir.mkdir(parents=True, exist_ok=True)
    if stage == "classifier":
        base_config, api_key, org_id = {}, "", ""
    else:
        base_config, api_key, org_id = _load_eval_config(Path(args.api_config).resolve())
    results_path = run_dir / "accuracy_results.jsonl"
    if results_path.exists():
        results_path.unlink()
    results: List[Dict[str, Any]] = []
    semaphore = asyncio.Semaphore(max(1, int(args.endpoint_concurrency)))
    total = len(targets)
    progress_every = 10
    print(
        f"start: endpoints={total} endpoint_concurrency={int(args.endpoint_concurrency)}",
        flush=True,
    )

    async def run_one(index: int, target: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        endpoint = str(target["endpoint"])
        async with semaphore:
            if stage == "classifier":
                result = await evaluate_one_classifier_from_evidence(
                    target=target,
                    args=args,
                    run_dir=run_dir,
                )
            else:
                result = await evaluate_one(
                    target=target,
                    base_config=base_config,
                    api_key=api_key,
                    org_id=org_id,
                    args=args,
                    run_dir=run_dir,
                )
            return index, result

    tasks: List[asyncio.Task[Tuple[int, Dict[str, Any]]]] = []
    for index, target in enumerate(targets, start=1):
        tasks.append(asyncio.create_task(run_one(index, target)))

    for task in asyncio.as_completed(tasks):
        _, result = await task
        results.append(result)
        append_jsonl(results_path, result)
        prediction = result.get("exact_prediction") or ";".join(result.get("candidate_model_groups") or []) or str(result.get("verdict") or "unrecognized")
        print(f"{result.get('endpoint')},{prediction}", flush=True)
        done = len(results)
        ok_status = {"ok"}
        if str(args.stage) == "collect":
            ok_status.add("evidence_collected")
        failed = sum(1 for row in results if row.get("status") not in ok_status)
        if done == total or done % progress_every == 0:
            print(f"progress {done}/{total} failed={failed}", flush=True)

    summary = summarize(results, started_at=started_at, args=args, run_dir=run_dir)
    summary_path = run_dir / "summary.json"
    write_json(summary_path, summary)
    if str(args.stage) == "collect":
        export_evidence_snapshot(run_dir)
    if str(args.stage) == "collect":
        print(
            "summary: "
            f"evidence_collected={summary['evidence_collected_count']} "
            f"failed={summary['collection_failed_count']}",
            flush=True,
        )
    else:
        print(
            "summary: "
            f"completed={summary['completed_count']} "
            f"failed={summary['collection_failed_count']} "
            f"exact_acc={summary['exact_accuracy']}",
            flush=True,
        )
    print(f"wrote {summary_path}", flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MeterPrint accuracy against models.txt.")
    parser.add_argument("--api-config", default=str(DEFAULT_API_CONFIG))
    parser.add_argument("--models-path", default="")
    parser.add_argument(
        "--eval-set",
        choices=["train", "heldout"],
        default="train",
        help="Endpoint set for evidence collection. train uses models.txt; heldout uses test_models.txt.",
    )
    parser.add_argument("--database", default=str(DEFAULT_TOKEN_DATABASE))
    parser.add_argument("--factual-knowledge-database", default=str(DEFAULT_FACTUAL_KNOWLEDGE_DATABASE))
    parser.add_argument("--model-meta-database", default=str(DEFAULT_MODEL_META_DATABASE))
    parser.add_argument("--reasoning-depth-database", default=str(DEFAULT_REASONING_DEPTH_DATABASE))
    parser.add_argument("--api-behavior-database", default=str(DEFAULT_API_BEHAVIOR_DATABASE))
    parser.add_argument("--usage-behavior-database", default=str(DEFAULT_USAGE_BEHAVIOR_DATABASE))
    parser.add_argument("--probe-set", default=str(DEFAULT_PROBE_SET))
    parser.add_argument("--output-root", default="", help="Override the stage-specific default output root.")
    parser.add_argument("--run-dir", help="Existing or explicit run directory.")
    parser.add_argument(
        "--stage",
        choices=["collect", "classifier"],
        default="collect",
        help=(
            "collect writes an evidence snapshot; classifier reads --evidence-file "
            "and applies the shared shortcut/classifier adjudication."
        ),
    )
    parser.add_argument("--evidence-file", help="Evidence snapshot JSONL for --stage classifier.")
    parser.add_argument("--export-evidence-from-run", help="Extract evidence_snapshot.jsonl from an existing eval run and exit.")
    parser.add_argument("--export-evidence-file", help="Output path for --export-evidence-from-run.")
    parser.add_argument("--model", action="append", help="Evaluate only this endpoint. Can be repeated.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=10, help="Per-endpoint request concurrency.")
    parser.add_argument("--endpoint-concurrency", type=int, default=30, help="Concurrent endpoints to evaluate.")
    parser.add_argument(
        "--disable-evidence",
        default="",
        help=(
            "Comma-separated optional evidence modules to skip: "
            "factual_knowledge,model_meta,reasoning_depth,usage_behavior,api_behavior."
        ),
    )
    parser.add_argument("--retry-failed", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.models_path:
        args.models_path = str(DEFAULT_TEST_MODELS_PATH if args.eval_set == "heldout" else DEFAULT_MODELS_PATH)
    return args


def main() -> int:
    asyncio.run(run_eval(parse_args()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

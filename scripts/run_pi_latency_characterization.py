#!/usr/bin/env python3
"""Operator-run latency feasibility panel. Default is plan-only; --run executes."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import UTC, datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml

from energy_benchmark.benchmark.cooldown import CooldownAborted, CooldownPolicy, wait_for_temperature
from energy_benchmark.benchmark.operation_latency import (
    OperationTimingConfig, control_timing, execution_order, summarize_cases, time_calls,
)

CONFIG = ROOT / "configs/pi_operation_latency.yaml"
CODE_PATHS = ["scripts/run_pi_latency_characterization.py",
              "src/energy_benchmark/benchmark/operation_latency.py",
              "src/energy_benchmark/models/operation.py",
              "src/energy_benchmark/benchmark/cooldown.py",
              "src/energy_benchmark/telemetry/raspberry_pi.py",
              "src/energy_benchmark/telemetry/linux.py",
              "src/energy_benchmark/telemetry/base.py",
              "src/energy_benchmark/telemetry/system_info.py",
              "src/energy_benchmark/results/inference.py"]
NOTE = ("Latency-only development feasibility panel; not a V4 fit or independent prediction test. "
        "One call per timed block, no overhead subtraction. Frequency snapshots are boundary observations, "
        "not interval means; CPU utilization is a proc/stat delta between boundary reads and is not "
        "synchronized to the timed blocks. Synthetic isolated operations cannot be summed as validated "
        "whole-network or EuroSAT pipeline costs.")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, document: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    expected = {"protocol_id", "environment_label", "panel_path", "panel_sha256", "output_directory",
                "repeats", "order_seed", "input_seed", "threads", "torch_version", "torchvision_version",
                "cooldown_seconds", "start_temp_max", "cooldown_poll_seconds", "cooldown_timeout_seconds",
                "worker_grace_seconds", "timing"}
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError("Configuration fields must match the registered protocol schema")
    OperationTimingConfig(**config["timing"])
    CooldownPolicy(config["start_temp_max"], config["cooldown_poll_seconds"], config["cooldown_timeout_seconds"])
    if config["start_temp_max"] is None:
        raise ValueError("This protocol requires a temperature gate")
    for name in ("threads", "repeats"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("input_seed", "order_seed"):
        if type(config[name]) is not int or not 0 <= config[name] < 2**63:
            raise ValueError(f"{name} must be a nonnegative 63-bit integer")
    for name in ("cooldown_seconds", "worker_grace_seconds"):
        value = config[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if config["cooldown_seconds"] > config["cooldown_timeout_seconds"]:
        raise ValueError("Minimum cooldown exceeds timeout")
    panel_path = ROOT / config["panel_path"]
    if digest(panel_path) != config["panel_sha256"]:
        raise ValueError("Panel hash mismatch")
    panel = json.loads(panel_path.read_text())
    if panel["case_count"] != 12 or len(panel["cases"]) != 12:
        raise ValueError("Expected exactly twelve registered cases")
    execution_order([case["case_id"] for case in panel["cases"]], config["repeats"], config["order_seed"])
    return config, panel


def run_case(case: dict[str, Any], config: dict[str, Any], result: dict[str, Any], *,
             provider: Any, prepared: Any, gate: Any = wait_for_temperature,
             clock_ns: Any = None) -> dict[str, Any]:
    """Hardware-independent lifecycle; tests inject telemetry, operations and clocks."""
    from energy_benchmark.models.operation import validate_output
    clock_arg = {} if clock_ns is None else {"clock_ns": clock_ns}
    timing = OperationTimingConfig(**config["timing"])
    result.update(status="aborted", reason=None, telemetry=[], cooldown=None)
    try:
        # Validate once and characterize the null-call floor before cooling.
        prepared.reset()
        output = prepared.invoke()
        result["observed_output"] = validate_output(output, case["static_descriptor"])
        del output
        result["timer_control"] = control_timing(timing.control_calls, **clock_arg)
        outcome = gate(provider, CooldownPolicy(config["start_temp_max"], config["cooldown_poll_seconds"],
                                               config["cooldown_timeout_seconds"]),
                       minimum_wait_s=config["cooldown_seconds"])
        result["cooldown"] = asdict(outcome.record)
        result["telemetry"] = [asdict(outcome.before), asdict(outcome.final)]
        for _ in range(timing.warmup_calls):
            prepared.reset()
            prepared.invoke()
        result["telemetry"].append(boundary(provider, "after_warmup"))
        result.update(time_calls(prepared.invoke, prepared.reset, timing, **clock_arg))
        result["telemetry"].append(boundary(provider, "after_measured"))
    except CooldownAborted as exc:
        result["reason"] = str(exc)
        result["cooldown"] = asdict(exc.outcome.record)
        result["telemetry"] = [asdict(exc.outcome.before), asdict(exc.outcome.final)]
    except Exception as exc:
        result.update(status="aborted", reason=f"{type(exc).__name__}: {exc}")
    finally:
        provider.close()
    return result


def boundary(provider: Any, phase: str) -> dict[str, Any]:
    snapshot = provider.sample()
    return {"phase": phase, "snapshot": asdict(snapshot),
            "capabilities": {key: asdict(value) for key, value in provider.capabilities.items()}}


def worker(manifest_path: Path, sequence: int) -> int:
    manifest = json.loads(manifest_path.read_text())
    config = manifest["config"]
    attempt = manifest["execution_order"][sequence - 1]
    result = {"schema_version": "1.0", "result_type": "operation_latency_run", **attempt,
              "status": "aborted", "reason": None, "note": NOTE,
              "started_at_utc": datetime.now(UTC).isoformat(), "config": config,
              "manifest_sha256": digest(manifest_path)}
    try:
        for relative, expected in manifest["source_hashes"].items():
            if digest(ROOT / relative) != expected:
                raise ValueError(f"Source changed since manifest creation: {relative}")
        import torch
        import torchvision
        from energy_benchmark.models.operation import prepare_operation
        from energy_benchmark.telemetry.raspberry_pi import RaspberryPiTelemetryProvider
        from energy_benchmark.telemetry.system_info import SystemInfoCollector
        if str(torch.__version__) != config["torch_version"] or str(torchvision.__version__) != config["torchvision_version"]:
            raise ValueError("Runtime torch/torchvision versions differ from protocol")
        torch.set_num_threads(config["threads"])
        case = next(c for c in manifest["panel"]["cases"] if c["case_id"] == attempt["case_id"])
        result["case"] = case
        result["runtime_metadata"] = {"system": asdict(SystemInfoCollector().collect()),
                                      "torch_version": str(torch.__version__),
                                      "torchvision_version": str(torchvision.__version__),
                                      "torch_num_threads": torch.get_num_threads(),
                                      "torch_interop_threads": torch.get_num_interop_threads(),
                                      "device": "cpu", "dtype": "float32", "weights": "synthetic_initialization",
                                      "torch_build_config": torch.__config__.show()}
        with torch.inference_mode():
            prepared = prepare_operation(case["static_descriptor"], seed=config["input_seed"])
            result["runtime_metadata"]["module_repr"] = repr(prepared.module)
            result["runtime_metadata"]["input_strides"] = [list(t.stride()) for t in prepared.inputs]
            run_case(case, config, result, provider=RaspberryPiTelemetryProvider(), prepared=prepared)
    except Exception as exc:
        result.update(status="aborted", reason=f"{type(exc).__name__}: {exc}")
    save(manifest_path.parent / f"{attempt['run_id']}.json", result)
    return 0 if result["status"] == "completed" else 1


def campaign(config_path: Path, config: dict[str, Any], panel: dict[str, Any]) -> Path:
    campaign_id = uuid4().hex
    directory = ROOT / config["output_directory"] / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "_" + campaign_id)
    directory.mkdir(parents=True, exist_ok=False)
    order = [{**item, "run_id": uuid4().hex} for item in execution_order(
        [case["case_id"] for case in panel["cases"]], config["repeats"], config["order_seed"])]
    source_hashes = {path: digest(ROOT / path) for path in CODE_PATHS + [config["panel_path"]]}
    manifest = {"schema_version": "1.0", "result_type": "operation_latency_manifest",
                "campaign_id": campaign_id, "started_at_utc": datetime.now(UTC).isoformat(),
                "config": config, "config_path": str(config_path.resolve()), "config_sha256": digest(config_path),
                "panel": panel, "source_hashes": source_hashes, "execution_order": order, "note": NOTE}
    manifest_path = directory / "manifest.json"
    save(manifest_path, manifest)
    results: list[dict[str, Any]] = []
    summary = {"schema_version": "1.0", "result_type": "operation_latency_summary",
               "campaign_id": campaign_id, "manifest_sha256": digest(manifest_path), "note": NOTE,
               "case_definitions": {c["case_id"]: {"category": c["category"],
                                      "operation": c["static_descriptor"]["operation"],
                                      "source_model": c["source_model"]} for c in panel["cases"]}}

    def publish(status: str) -> None:
        summary.update(status=status, completed_run_count=sum(r["status"] == "completed" for r in results),
                       aborted_run_count=sum(r["status"] == "aborted" for r in results),
                       not_run_count=len(order) - len(results), cases=summarize_cases(results),
                       execution_order=[{**item, "status": results[i]["status"] if i < len(results) else "not_run",
                                         "reason": results[i].get("reason") if i < len(results) else None,
                                         "result_file": f"{item['run_id']}.json" if i < len(results) else None}
                                        for i, item in enumerate(order)])
        save(directory / "summary.json", summary)

    publish("running")
    timeout = config["cooldown_timeout_seconds"] + config["timing"]["measured_wall_timeout_s"] + config["worker_grace_seconds"]
    for item in order:
        print(f"Operation {item['sequence_index']}/{len(order)}: {item['case_id']} round={item['round']}", file=sys.stderr, flush=True)
        target = directory / f"{item['run_id']}.json"
        failure = None
        try:
            with (directory / f"{item['run_id']}.log").open("w") as log:
                completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker-manifest",
                                            str(manifest_path), "--sequence", str(item["sequence_index"])],
                                           stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False)
            if completed.returncode:
                failure = f"Worker exited with status {completed.returncode}"
        except (subprocess.TimeoutExpired, KeyboardInterrupt, OSError) as exc:
            failure = f"{type(exc).__name__}: {exc}"
        if target.exists():
            result = json.loads(target.read_text())
            if failure and result["status"] == "completed":
                result.update(status="aborted", reason=failure)
                save(target, result)
        else:
            result = {"schema_version": "1.0", "result_type": "operation_latency_run", **item,
                      "status": "aborted", "reason": failure or "Worker did not publish a result"}
            save(target, result)
        results.append(result)
        publish("running" if result["status"] == "completed" else "aborted")
        if result["status"] != "completed":
            break
    publish("completed" if len(results) == len(order) and all(r["status"] == "completed" for r in results) else "aborted")
    import csv
    with (directory / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "category", "operation", "completed_repeat_count", "mean_of_repeat_means_us",
                                                   "run_to_run_cv_percent", "cv_above_10_percent"])
        writer.writeheader()
        for case_id, values in summary["cases"].items():
            row = {"case_id": case_id, **summary["case_definitions"][case_id], **values}
            writer.writerow({key: row[key] for key in writer.fieldnames})
    return directory / "summary.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--run", action="store_true", help="Execute the registered panel (default: print plan only)")
    parser.add_argument("--worker-manifest", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--sequence", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_manifest:
        if args.run or args.sequence is None or args.sequence < 1:
            parser.error("worker requires positive --sequence and cannot use --run")
        return worker(args.worker_manifest, args.sequence)
    if args.sequence is not None:
        parser.error("--sequence requires --worker-manifest")
    try:
        config, panel = load_config(args.config)
        if args.run:
            summary_path = campaign(args.config, config, panel)
            summary = json.loads(summary_path.read_text())
            print(json.dumps({"summary_file": str(summary_path), **{key: summary[key] for key in (
                "status", "completed_run_count", "aborted_run_count", "not_run_count")}}, indent=2))
            return 0 if summary["status"] == "completed" else 1
        print(json.dumps({"status": "plan_only", "config": config, "note": NOTE,
                          "execution_order": execution_order([c["case_id"] for c in panel["cases"]],
                                                              config["repeats"], config["order_seed"])}, indent=2))
        return 0
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

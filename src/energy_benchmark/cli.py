"""CPU inference benchmarks, legacy planning and read-only telemetry diagnostics."""
import argparse
import json
import logging
import math
from pathlib import Path
import time

from energy_benchmark.benchmark.runner import BenchmarkRunner
from energy_benchmark.config import load_config
from energy_benchmark.measurement.pi import PiTelemetryBackend
from energy_benchmark.results.schema import TelemetryReport
from energy_benchmark.telemetry.raspberry_pi import RaspberryPiTelemetryProvider
from energy_benchmark.telemetry.system_info import SystemInfoCollector


def _interval(value: str) -> float:
    interval = float(value)
    if not math.isfinite(interval) or not 0 < interval <= 60:
        raise argparse.ArgumentTypeError("interval must be finite and in (0, 60] seconds")
    return interval


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark planning and read-only telemetry diagnostics")
    # Keep the original --config invocation compatible.
    parser.add_argument("--config", type=Path, help="YAML configuration for benchmark planning")
    subparsers = parser.add_subparsers(dest="command")
    from energy_benchmark.benchmark.real_cli import add_parser, run_command
    add_parser(subparsers)
    add_parser(subparsers, accuracy=True)
    add_parser(subparsers, pilot=True)
    add_parser(subparsers, batch=True)
    add_parser(subparsers, multi_batch=True)
    checkpoints = subparsers.add_parser("checkpoints", help="Validate local fixed models and index split; no inference")
    checkpoints.add_argument("--root", type=Path, required=True)
    checkpoints.add_argument("--output-directory", type=Path, required=True)
    dataset = subparsers.add_parser("dataset", help="Audit local RGB files; optional image-level split, no download")
    dataset.add_argument("--root", type=Path, required=True, help="Directory containing class directories")
    dataset.add_argument("--config", dest="dataset_config", type=Path, default=Path("configs/eurosat.yaml"))
    dataset.add_argument("--output-directory", type=Path, required=True)
    dataset.add_argument("--split", action="store_true")
    dataset.add_argument("--acknowledge-image-level", action="store_true")
    telemetry = subparsers.add_parser("telemetry", help="Read Linux /sys and /proc; no energy measurement")
    telemetry.add_argument("--once", action="store_true", required=True, help="Print one JSON snapshot and exit")
    telemetry.add_argument("--interval", type=_interval, default=0.1,
                           help="CPU utilization sampling interval in seconds (default: 0.1)")
    from energy_benchmark.models.registry import MODEL_NAMES

    for command in ("benchmark", "pilot", "pilot-v2"):
        benchmark = subparsers.add_parser(command, help="CPU inference performance; no energy measurement")
        benchmark.add_argument("--config", dest="inference_config", type=Path, default=Path("configs/pytorch.yaml"))
        if command == "benchmark":
            benchmark.add_argument("--model")
        else:
            benchmark.add_argument("--models", default=",".join(MODEL_NAMES), help="Ordered comma-separated model names")
            benchmark.add_argument("--repeats", type=int, default=1)
            benchmark.add_argument("--cooldown-seconds", type=float, default=0)
        if command == "pilot-v2":
            benchmark.add_argument("--start-temp-max", "--cooldown-until-temp", dest="start_temp_max", type=float)
            benchmark.add_argument("--cooldown-poll-seconds", "--cooldown-check-interval", dest="cooldown_poll_seconds", type=float, default=5)
            benchmark.add_argument("--cooldown-timeout-seconds", "--max-cooldown-seconds", dest="cooldown_timeout_seconds", type=float, default=600)
            benchmark.add_argument("--order-seed", type=int, help="Required for random ordering")
            benchmark.add_argument("--model-order", "--order-strategy", dest="order_strategy",
                                   choices=("fixed", "rotate", "random"), default="rotate")
        for flag in ("batch-size", "channels", "height", "width", "warmup", "seed", "threads"):
            benchmark.add_argument(f"--{flag}", type=int)
        mode = benchmark.add_mutually_exclusive_group()
        mode.add_argument("--iterations", type=int)
        mode.add_argument("--target-duration", dest="target_duration_s", type=float)
        benchmark.add_argument("--environment-label")
        benchmark.add_argument("--dtype")
        benchmark.add_argument("--output-directory", type=Path)
    args = parser.parse_args(argv)
    if args.command in ("infer-images", "evaluate-images", "pilot-images", "pilot-batches", "pilot-model-batches"):
        return run_command(args, parser)
    if args.command == "checkpoints":
        from energy_benchmark.models.checkpoint import inspect_bundle
        from energy_benchmark.results.writer import write_document
        import pickle

        try:
            document = inspect_bundle(args.root)
            path = write_document(document, args.output_directory, document["created_at_utc"], "checkpoint_audit")
        except (OSError, ValueError, RuntimeError, ImportError, pickle.UnpicklingError) as exc:
            parser.error(str(exc))
        print(json.dumps({"audit_file": str(path), "status": document["status"],
                          "checkpoint_count": len(document["checkpoints"]), "split": document["split"]}, indent=2))
        return 0
    if args.command == "dataset":
        from energy_benchmark.data.cli import prepare_dataset

        if args.config is not None:
            parser.error("Put dataset --config after the subcommand")
        if args.split != args.acknowledge_image_level:
            parser.error("--split and --acknowledge-image-level must be supplied together")
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        try:
            return prepare_dataset(args.root, args.dataset_config, args.output_directory, split=args.split)
        except (OSError, ValueError, ImportError) as exc:
            parser.error(str(exc))
    if args.command in ("benchmark", "pilot", "pilot-v2"):
        if args.config is not None:
            parser.error("Put benchmark configuration after the benchmark subcommand")
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        from energy_benchmark.benchmark.config import load_inference_config
        from energy_benchmark.results.writer import write_json

        try:
            settings, directory = load_inference_config(args.inference_config, {
                key: getattr(args, key, None) for key in (
                    "model", "batch_size", "channels", "height", "width", "warmup", "iterations", "seed", "threads", "dtype", "target_duration_s", "environment_label",
                )
            })
            directory = args.output_directory.resolve() if args.output_directory else directory
            if args.command == "pilot":
                from energy_benchmark.benchmark.pilot import PilotOptions, run_pilot

                options = PilotOptions(tuple(name.strip() for name in args.models.split(",")),
                                       args.repeats, args.cooldown_seconds)
            if args.command == "pilot-v2":
                from energy_benchmark.benchmark.pilot_v2 import PilotV2Options, run_pilot_v2

                if args.order_strategy == "random" and args.order_seed is None:
                    raise ValueError("random model order requires explicit --order-seed")
                options_v2 = PilotV2Options(
                    models=tuple(name.strip() for name in args.models.split(",")), repeats=args.repeats,
                    cooldown_seconds=args.cooldown_seconds,
                    order_seed=args.order_seed if args.order_seed is not None else 42,
                    order_strategy=args.order_strategy,
                    start_temp_max=args.start_temp_max, cooldown_poll_seconds=args.cooldown_poll_seconds,
                    cooldown_timeout_seconds=args.cooldown_timeout_seconds,
                )
            from energy_benchmark.benchmark.pytorch import PyTorchInferenceRunner

            if args.command == "pilot-v2":
                summary, path = run_pilot_v2(
                    settings, options_v2, directory, run_once=PyTorchInferenceRunner().run,
                    provider_factory=RaspberryPiTelemetryProvider, system_metadata=SystemInfoCollector().collect(),
                )
                print(json.dumps({"summary_file": str(path), "pilot_id": summary["pilot_id"],
                                  "status": summary["status"], "completed_run_count": summary["completed_run_count"],
                                  "aborted_run_count": summary["aborted_run_count"]}, indent=2))
                return 0 if summary["status"] == "completed" else 2

            if args.command == "pilot":
                summary, path = run_pilot(
                    settings, options, directory, run_once=PyTorchInferenceRunner().run,
                    provider_factory=RaspberryPiTelemetryProvider, system_metadata=SystemInfoCollector().collect(),
                )
                print(json.dumps({"summary_file": str(path), "pilot_id": summary["pilot_id"],
                                  "completed_run_count": summary["completed_run_count"]}, indent=2))
                return 0

            provider = RaspberryPiTelemetryProvider()
            try:
                result = PyTorchInferenceRunner().run(settings, provider, SystemInfoCollector().collect())
            finally:
                provider.close()
            path = write_json(result, directory)
        except ImportError as exc:
            parser.error(f"Inference dependencies unavailable in this Python environment: {exc}; install the inference extra")
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        print(json.dumps({"result_file": str(path), "statistics": result.to_dict()["statistics"]}, indent=2))
        return 0
    if args.command == "telemetry":
        if args.config is not None:
            parser.error("--config is for benchmark planning; telemetry uses --interval")
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        provider = RaspberryPiTelemetryProvider()
        try:
            metadata = SystemInfoCollector().collect()
            provider.sample()  # Prime counters; emit only the second snapshot.
            time.sleep(args.interval)
            report = TelemetryReport(provider.sample(), provider.capabilities, metadata)
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        finally:
            provider.close()
        return 0
    if args.config is None:
        parser.error("provide --config for a benchmark plan or use telemetry --once")
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=config.log_level, format="%(levelname)s %(name)s: %(message)s")
    BenchmarkRunner(config.benchmark).plan()
    logging.getLogger(__name__).info("Backend status: %s", PiTelemetryBackend().probe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Short deterministic tests: fake clocks, tiny model, injected passive sleep."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from energy_benchmark.benchmark.config import load_inference_config
from energy_benchmark.benchmark.pilot import PilotOptions, run_pilot
from energy_benchmark.benchmark.pytorch import PyTorchInferenceRunner
from energy_benchmark.benchmark.statistics import summarize
from energy_benchmark.cli import main
from energy_benchmark.results.pilot import mean_latency_cv_percent, summarize_models
from test_inference import CONFIG_PATH, FakeTelemetry, TinyModel, fixture_result, settings, system_info


class DurationTests(unittest.TestCase):
    def run_duration(self, seconds, ticks):
        events = []
        clock = iter(ticks)
        config = replace(settings(), iterations=None, target_duration_s=seconds,
                         environment_label="development-pilot")
        with patch("energy_benchmark.benchmark.pytorch.create_model", return_value=TinyModel(events)):
            result = PyTorchInferenceRunner(clock_ns=lambda: next(clock)).run(config, FakeTelemetry(events), system_info())
        return result, events

    def test_stops_exactly_at_target_after_completed_forward(self) -> None:
        result, events = self.run_duration(30e-9, (0, 10, 20, 30, 31))
        self.assertEqual(result.latencies_ns, (10,))
        self.assertEqual(result.runtime_metadata.measured_iterations, 1)
        self.assertEqual(result.runtime_metadata.measurement_mode, "duration")
        self.assertIsNone(result.runtime_metadata.requested_iterations)
        self.assertEqual(result.runtime_metadata.target_duration_s, 30e-9)
        self.assertEqual(result.runtime_metadata.environment_label, "development-pilot")
        self.assertEqual(events, ["telemetry", "forward", "telemetry", "forward", "telemetry"])

    def test_continues_until_target_and_records_actual_count(self) -> None:
        result, _ = self.run_duration(5e-9, (0, 1, 2, 3, 4, 5, 6, 7))
        self.assertEqual(result.latencies_ns, (1, 1))
        self.assertEqual(result.runtime_metadata.measured_iterations, 2)
        self.assertEqual(result.statistics.wall_clock_measured_duration_s, 7e-9)

    def test_overshoot_and_tiny_target_still_execute_once(self) -> None:
        result, _ = self.run_duration(1e-12, (0, 10, 20, 30, 31))
        self.assertEqual(len(result.latencies_ns), 1)
        self.assertGreater(result.statistics.wall_clock_measured_duration_s, 1e-12)

    def test_invalid_mode_combinations_and_duration(self) -> None:
        for fields in ({"target_duration_s": 1}, {"iterations": None},
                       *({"iterations": None, "target_duration_s": value}
                         for value in (0, -1, float("nan"), float("inf"), True)),
                       {"environment_label": " "}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(settings(), **fields)

    def test_cli_override_selects_mode_over_yaml_default(self) -> None:
        duration, _ = load_inference_config(CONFIG_PATH, {"target_duration_s": .1})
        self.assertIsNone(duration.iterations)
        self.assertEqual(duration.target_duration_s, .1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(CONFIG_PATH.read_text().replace("iterations: 10", "iterations: null")
                            .replace("target_duration_s: null", "target_duration_s: 30"))
            fixed, _ = load_inference_config(path, {"iterations": 2})
            self.assertEqual(fixed.iterations, 2)
            self.assertIsNone(fixed.target_duration_s)
            self.assertEqual(load_inference_config(path)[0].target_duration_s, 30)
        with self.assertRaises(ValueError):
            load_inference_config(CONFIG_PATH, {"iterations": 2, "target_duration_s": .1})


class SummaryTests(unittest.TestCase):
    def test_cv_uses_sample_stddev_of_repeat_means(self) -> None:
        self.assertAlmostEqual(mean_latency_cv_percent([1, 3]), 70.71067811865476)
        self.assertEqual(mean_latency_cv_percent([2, 2, 2]), 0)
        self.assertIsNone(mean_latency_cv_percent([2]))
        self.assertIsNone(mean_latency_cv_percent([]))

    def test_pooled_statistics_and_per_repeat_boundaries(self) -> None:
        base = fixture_result()
        results = []
        for index, latencies in enumerate(((1_000_000, 1_000_000), (3_000_000,) * 3), 1):
            telemetry = tuple(replace(item, snapshot=replace(
                item.snapshot, cpu_temperature_c=40 if item.phase == "after_warmup" else 45,
                cpu_frequency_hz=1.5e9 if item.phase == "after_warmup" else 2.4e9,
                cpu_governor="ondemand", cpu_utilization_percent=50,
                ram_used_bytes=1024, ram_usage_percent=25,
            )) for item in base.telemetry)
            result = replace(base, run_id=f"run-{index}", latencies_ns=latencies,
                             statistics=summarize(latencies, sum(latencies) * 2, 1), telemetry=telemetry,
                             runtime_metadata=replace(base.runtime_metadata, repeat_index=index,
                                                      measured_iterations=len(latencies)))
            results.append((result, Path(f"run-{index}.json")))
        model = summarize_models(results)["resnet18"]
        self.assertEqual(model["repeat_count"], 2)
        self.assertEqual(model["actual_measured_iterations"], [2, 3])
        self.assertEqual(model["total_measured_iterations"], 5)
        self.assertEqual(model["statistics"]["mean_latency_ms"], 2.2)
        self.assertEqual(model["statistics"]["median_latency_ms"], 3)
        self.assertEqual(model["statistics"]["p95_latency_ms"], 3)
        self.assertAlmostEqual(model["statistics"]["throughput_inferences_per_s"], 5 / .022)
        self.assertAlmostEqual(model["run_mean_latency_cv_percent"], 70.71067811865476)
        repeat = model["repeats"][0]
        self.assertEqual(repeat["start"]["cpu_temperature_c"], 40)
        self.assertEqual(repeat["end"]["cpu_temperature_c"], 45)
        self.assertEqual(repeat["temperature_delta_c"], 5)
        self.assertEqual(repeat["start"]["cpu_frequency_hz"], 1.5e9)
        self.assertEqual(repeat["end"]["cpu_frequency_hz"], 2.4e9)
        self.assertEqual(repeat["end"]["cpu_governor"], "ondemand")
        self.assertEqual(repeat["end"]["cpu_utilization_percent"], 50)
        self.assertEqual(repeat["end"]["ram_usage_percent"], 25)

    def test_missing_telemetry_stays_null(self) -> None:
        model = summarize_models([(fixture_result(), Path("test.json"))])["resnet18"]
        self.assertIsNone(model["repeats"][0]["temperature_delta_c"])
        self.assertIsNone(model["repeats"][0]["end"]["cpu_frequency_hz"])
        self.assertIsNone(model["run_mean_latency_cv_percent"])


class PilotTests(unittest.TestCase):
    def test_model_order_repeats_cooldown_and_unique_files(self) -> None:
        events = []
        providers = []
        calls = []

        def provider_factory():
            provider = FakeTelemetry(events)
            provider.close = Mock()
            providers.append(provider)
            return provider

        def run_once(config, provider, metadata):
            calls.append(config)
            events.append(config.model)
            result = fixture_result()
            return replace(result, runtime_metadata=replace(result.runtime_metadata, model_name=config.model))

        with tempfile.TemporaryDirectory() as directory:
            summary, path = run_pilot(
                replace(settings(), environment_label="development-pilot"),
                PilotOptions(("resnet18", "resnet50"), 2, 30), Path(directory),
                run_once=run_once, provider_factory=provider_factory, system_metadata=system_info(),
                sleep=lambda seconds: events.append(f"sleep:{seconds}"),
            )
            self.assertEqual(events, ["resnet18", "sleep:30", "resnet18", "sleep:30", "resnet50", "sleep:30", "resnet50"])
            files = [item for item in Path(directory).glob("*.json") if item != path]
            self.assertEqual(len(files), 4)
            runs = [json.loads(item.read_text()) for item in files]
            self.assertEqual(len({run["run_id"] for run in runs}), 4)
            self.assertEqual({run["runtime_metadata"]["pilot_id"] for run in runs}, {summary["pilot_id"]})
            self.assertEqual({run["runtime_metadata"]["repeat_index"] for run in runs}, {1, 2})
            self.assertTrue(all(run["runtime_metadata"]["environment_label"] == "development-pilot" for run in runs))
            self.assertEqual(json.loads(path.read_text())["completed_run_count"], 4)
            self.assertEqual(summary["environment_label"], "development-pilot")
            self.assertEqual(summary["status"], "completed")
        self.assertEqual([config.warmup for config in calls], [1] * 4)
        self.assertEqual(len({id(provider) for provider in providers}), 4)
        for provider in providers:
            provider.close.assert_called_once()

    def test_every_repeat_runs_fresh_warmup_and_measured_window(self) -> None:
        models = []
        events = []

        def factory(*args, **kwargs):
            model = TinyModel(events)
            models.append(model)
            return model

        def run_once(config, provider, metadata):
            ticks = iter((0, 1_000_000, 2_000_000, 3_000_000, 5_000_000, 6_000_000))
            return PyTorchInferenceRunner(clock_ns=lambda: next(ticks)).run(config, provider, metadata)

        with tempfile.TemporaryDirectory() as directory, patch("energy_benchmark.benchmark.pytorch.create_model", side_effect=factory):
            run_pilot(settings(), PilotOptions(("resnet18",), 2), Path(directory), run_once=run_once,
                      provider_factory=lambda: FakeTelemetry(events), system_metadata=system_info(), sleep=Mock())
        self.assertEqual(len(models), 2)
        self.assertEqual(events, ["telemetry", "forward", "telemetry", "forward", "forward", "telemetry"] * 2)

    def test_partial_failure_preserves_results_and_reports_failure(self) -> None:
        result = fixture_result()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                run_pilot(settings(), PilotOptions(("resnet18",), 3), Path(directory),
                          run_once=Mock(side_effect=[result, RuntimeError("fixture failure")]),
                          provider_factory=lambda: FakeTelemetry([]), system_metadata=system_info(), sleep=Mock())
            summaries = list(Path(directory).glob("*pilot_summary*.json"))
            summary = json.loads(summaries[0].read_text())
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["completed_run_count"], 1)
            self.assertIn("fixture failure", summary["error"])
            self.assertEqual(len(list(Path(directory).glob("*.json"))), 2)

    def test_invalid_pilot_options(self) -> None:
        for models, repeats, cooldown in (((), 1, 0), (("bad",), 1, 0), (("resnet18",) * 2, 1, 0),
                                           (("resnet18",), 0, 0), (("resnet18",), True, 0),
                                           (("resnet18",), 1, -1), (("resnet18",), 1, float("nan"))):
            with self.subTest(models=models, repeats=repeats, cooldown=cooldown), self.assertRaises(ValueError):
                PilotOptions(models, repeats, cooldown)


class PilotCliTests(unittest.TestCase):
    def test_validation_prevents_execution(self) -> None:
        cases = [
            ["pilot", "--iterations", "2", "--target-duration", "30"],
            ["benchmark", "--iterations", "2", "--target-duration", "30"],
            ["pilot", "--target-duration", "0"], ["pilot", "--target-duration", "nan"],
            ["pilot", "--target-duration", "inf"], ["pilot", "--repeats", "0"],
            ["pilot", "--cooldown-seconds", "-1"], ["pilot", "--cooldown-seconds", "inf"],
            ["pilot", "--models", "unknown"], ["pilot", "--models", "resnet18,resnet18"],
            ["pilot", "--models", ""], ["pilot", "--environment-label", " "],
        ]
        with patch("energy_benchmark.benchmark.pilot.run_pilot") as run:
            for args in cases:
                with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                    main(args)
                self.assertEqual(exc.exception.code, 2)
            run.assert_not_called()

    def test_cli_passes_duration_repeat_and_annotation(self) -> None:
        stdout = StringIO()
        with (patch("energy_benchmark.benchmark.pilot.run_pilot", return_value=({"pilot_id": "fixture", "completed_run_count": 6}, Path("summary.json"))) as run,
              patch("energy_benchmark.cli.SystemInfoCollector") as collector, redirect_stdout(stdout)):
            collector.return_value.collect.return_value = system_info()
            self.assertEqual(main(["pilot", "--models", "resnet50,resnet18", "--warmup", "7",
                                   "--target-duration", "30", "--repeats", "3", "--threads", "2",
                                   "--cooldown-seconds", "30", "--environment-label", "development-pilot"]), 0)
        config, options, _ = run.call_args.args
        self.assertIsNone(config.iterations)
        self.assertEqual(config.target_duration_s, 30)
        self.assertEqual(config.warmup, 7)
        self.assertEqual(config.threads, 2)
        self.assertEqual(config.environment_label, "development-pilot")
        self.assertEqual(options, PilotOptions(("resnet50", "resnet18"), 3, 30))
        self.assertEqual(json.loads(stdout.getvalue())["completed_run_count"], 6)

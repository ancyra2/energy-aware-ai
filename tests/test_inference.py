"""Small CPU tensors and stub models only; no CNN benchmark in unit tests."""
from dataclasses import replace
from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torchvision
from torch import nn
from torchvision import models
import yaml

from energy_benchmark.benchmark.config import InferenceConfig, load_inference_config
from energy_benchmark.benchmark.pytorch import PyTorchInferenceRunner
from energy_benchmark.benchmark.statistics import summarize
from energy_benchmark.models.input import create_input
from energy_benchmark.models.registry import MODEL_NAMES, create_model
from energy_benchmark.results.writer import write_json
from energy_benchmark.telemetry.base import TelemetryCapability, TelemetryProvider, TelemetrySample
from energy_benchmark.telemetry.system_info import SystemInfo

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/pytorch.yaml"


def settings() -> InferenceConfig:
    return InferenceConfig("resnet18", 1, 3, 4, 4, "float32", 1, 2, 42, 1)


def system_info() -> SystemInfo:
    return SystemInfo("Test", "1", "fixture", "test-arch", "fixture-cpu", 1, 1, "3.14.4")


class FakeTelemetry(TelemetryProvider):
    def __init__(self, events: list[str]) -> None:
        self.events = events

    @property
    def capabilities(self) -> dict[str, TelemetryCapability]:
        return {"throttling": TelemetryCapability(False, reason="fixture unavailable")}

    def sample(self) -> TelemetrySample:
        self.events.append("telemetry")
        return TelemetrySample(timestamp_monotonic_s=float(len(self.events)))

    def close(self) -> None:
        pass


class TinyModel(nn.Module):
    def __init__(self, events: list[str], fail: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.events = events
        self.fail = fail

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.training or not torch.is_inference_mode_enabled():
            raise AssertionError("eval and inference_mode are required")
        if inputs.device.type != "cpu" or inputs.dtype != torch.float32:
            raise AssertionError("CPU float32 inputs required")
        self.events.append("forward")
        if self.fail:
            raise RuntimeError("fixture model failed")
        return inputs + self.weight


def fixture_result():
    events: list[str] = []
    clock = iter((0, 1_000_000, 2_000_000, 3_000_000, 5_000_000, 6_000_000))
    with patch("energy_benchmark.benchmark.pytorch.create_model", return_value=TinyModel(events)):
        return PyTorchInferenceRunner(clock_ns=lambda: next(clock)).run(settings(), FakeTelemetry(events), system_info())


class ModelAndInputTests(unittest.TestCase):
    def test_registry_names_and_no_weights(self) -> None:
        self.assertEqual(set(MODEL_NAMES), {"resnet18", "resnet50", "mobilenet_v3_small", "efficientnet_b0"})
        self.assertTrue(set(MODEL_NAMES).issubset(models.list_models()))
        for name in MODEL_NAMES:
            with self.subTest(name=name), patch.object(models, "get_model", return_value=nn.Identity()) as factory:
                self.assertIsInstance(create_model(name), nn.Module)
                factory.assert_called_once_with(name, weights=None)

    def test_registry_rejects_unknown_and_pretrained_before_build(self) -> None:
        with patch.object(models, "get_model") as factory:
            for name, weights in (("unknown", None), ("resnet18", "DEFAULT")):
                with self.assertRaises(ValueError):
                    create_model(name, weights=weights)
            factory.assert_not_called()

    def test_input_is_deterministic_and_does_not_change_global_rng(self) -> None:
        before = torch.random.get_rng_state().clone()
        first = create_input((1, 3, 4, 4), seed=7)
        second = create_input((1, 3, 4, 4), seed=7)
        other = create_input((1, 3, 4, 4), seed=8)
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, other))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(first.dtype, torch.float32)
        self.assertEqual(first.device.type, "cpu")

    def test_input_rejects_invalid_parameters(self) -> None:
        for shape, seed, dtype in (((0, 3, 4, 4), 1, "float32"), ((1, 3, 4), 1, "float32"),
                                   ((1, 3, 4, 4), -1, "float32"), ((1, 3, 4, 4), 1, "float16")):
            with self.subTest(shape=shape, seed=seed, dtype=dtype), self.assertRaises(ValueError):
                create_input(shape, seed=seed, dtype=dtype)


class InferenceConfigTests(unittest.TestCase):
    def test_yaml_defaults_and_overrides(self) -> None:
        config, output = load_inference_config(CONFIG_PATH, {"iterations": 2, "warmup": 3, "threads": 1, "model": None})
        self.assertEqual(config.input_shape, (1, 3, 224, 224))
        self.assertEqual(config.iterations, 2)
        self.assertEqual(config.warmup, 3)
        self.assertEqual(config.threads, 1)
        self.assertEqual(output, CONFIG_PATH.parent.parent / "artifacts/results")

    def test_invalid_settings(self) -> None:
        for key, value in (("model", "unknown"), ("batch_size", 0), ("channels", 1), ("height", -1),
                           ("width", True), ("dtype", "float16"), ("warmup", -1), ("iterations", 0),
                           ("seed", 2**63), ("seed", True), ("threads", 0), ("warmup", 1.5)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                replace(settings(), **{key: value})

    def test_invalid_yaml(self) -> None:
        for content in ("", "[]", "inference: [", "inference: {}\noutput_directory: out"):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "config.yaml"
                path.write_text(content)
                with self.assertRaises(ValueError):
                    load_inference_config(path)

    def test_unknown_fields_and_output_path(self) -> None:
        with self.assertRaises(ValueError):
            load_inference_config(CONFIG_PATH, {"typo": 1})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            raw = yaml.safe_load(CONFIG_PATH.read_text())
            raw["output_directory"] = ""
            path.write_text(yaml.safe_dump(raw))
            with self.assertRaises(ValueError):
                load_inference_config(path)


class StatisticsTests(unittest.TestCase):
    def test_known_distribution_and_throughput(self) -> None:
        stats = summarize((1_000_000, 2_000_000, 3_000_000, 4_000_000), 20_000_000, 2)
        self.assertEqual(stats.wall_clock_measured_duration_s, .02)
        self.assertEqual(stats.summed_inference_duration_s, .01)
        self.assertEqual(stats.mean_latency_ms, 2.5)
        self.assertEqual(stats.median_latency_ms, 2.5)
        self.assertEqual(stats.min_latency_ms, 1)
        self.assertEqual(stats.max_latency_ms, 4)
        self.assertAlmostEqual(stats.stddev_latency_ms, 1.118033988749895)
        self.assertAlmostEqual(stats.p95_latency_ms, 3.85)
        self.assertEqual(stats.throughput_inferences_per_s, 200)
        self.assertEqual(stats.throughput_samples_per_s, 400)

    def test_overhead_uses_wall_as_denominator(self) -> None:
        stats = summarize((1_000_000, 2_000_000), 4_000_000, 1)
        self.assertEqual(stats.wall_clock_measured_duration_s, .004)
        self.assertEqual(stats.summed_inference_duration_s, .003)
        self.assertEqual(stats.overhead_duration_s, .001)
        self.assertEqual(stats.overhead_percentage, 25.0)

    def test_zero_overhead(self) -> None:
        stats = summarize((1_000_000,), 1_000_000, 1)
        self.assertEqual(stats.overhead_duration_s, 0)
        self.assertEqual(stats.overhead_percentage, 0)

    def test_overhead_subtracts_nanoseconds_before_float_conversion(self) -> None:
        stats = summarize((10**16,), 10**16 + 1, 1)
        self.assertEqual(stats.overhead_duration_s, 1e-9)
        self.assertGreater(stats.overhead_percentage, 0)

    def test_single_iteration(self) -> None:
        stats = summarize((1_000_000,), 2_000_000, 1)
        self.assertEqual(stats.stddev_latency_ms, 0)
        self.assertEqual(stats.p95_latency_ms, 1)

    def test_invalid_statistics_inputs(self) -> None:
        for latencies, total, batch in (((), 1, 1), ((0,), 1, 1), ((-1,), 1, 1),
                                        ((2,), 1, 1), ((1,), 1, 0), ((True,), 1, 1)):
            with self.subTest(latencies=latencies, total=total, batch=batch), self.assertRaises(ValueError):
                summarize(latencies, total, batch)


class RunnerTests(unittest.TestCase):
    def test_timing_boundaries_telemetry_and_state_restoration(self) -> None:
        events: list[str] = []
        ticks = iter((0, 1_000_000, 2_000_000, 3_000_000, 5_000_000, 6_000_000))
        prior_threads = torch.get_num_threads()
        prior_rng = torch.random.get_rng_state().clone()

        def factory(*args, **kwargs):
            torch.rand(1)  # model initialization uses the temporarily seeded RNG
            return TinyModel(events)

        with patch("energy_benchmark.benchmark.pytorch.create_model", side_effect=factory):
            result = PyTorchInferenceRunner(clock_ns=lambda: next(ticks)).run(settings(), FakeTelemetry(events), system_info())
        self.assertEqual(events, ["telemetry", "forward", "telemetry", "forward", "forward", "telemetry"])
        self.assertEqual(result.latencies_ns, (1_000_000, 2_000_000))
        self.assertEqual(result.statistics.wall_clock_measured_duration_s, .006)
        self.assertEqual(result.runtime_metadata.torch_num_threads, 1)
        self.assertEqual(result.runtime_metadata.parameter_count, 1)
        self.assertEqual([item.phase for item in result.telemetry], ["before_benchmark", "after_warmup", "after_measured"])
        self.assertFalse(result.telemetry[0].capabilities["throttling"].available)
        self.assertEqual(torch.get_num_threads(), prior_threads)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), prior_rng))

    def test_failure_propagates_and_restores_threads(self) -> None:
        prior_threads = torch.get_num_threads()
        events: list[str] = []
        with patch("energy_benchmark.benchmark.pytorch.create_model", return_value=TinyModel(events, fail=True)):
            with self.assertRaisesRegex(RuntimeError, "fixture model failed"):
                PyTorchInferenceRunner().run(settings(), FakeTelemetry(events), system_info())
        self.assertEqual(torch.get_num_threads(), prior_threads)

    def test_zero_warmup(self) -> None:
        events: list[str] = []
        with patch("energy_benchmark.benchmark.pytorch.create_model", return_value=TinyModel(events)):
            result = PyTorchInferenceRunner().run(replace(settings(), warmup=0), FakeTelemetry(events), system_info())
        self.assertEqual(events[:2], ["telemetry", "telemetry"])
        self.assertEqual(len(result.latencies_ns), 2)


class WriterTests(unittest.TestCase):
    def test_serialization_and_unique_filenames(self) -> None:
        result = fixture_result()
        with tempfile.TemporaryDirectory() as directory:
            first = write_json(result, Path(directory))
            second = write_json(result, Path(directory))
            self.assertNotEqual(first, second)
            self.assertIn("_resnet18_", first.name)
            content = json.loads(first.read_text())
            self.assertEqual(content["result_type"], "pytorch_cpu_inference")
            self.assertEqual(content["runtime_metadata"]["input_shape"], [1, 3, 4, 4])
            self.assertEqual(content["runtime_metadata"]["weights"], None)
            self.assertEqual(len(content["telemetry"]), 3)
            self.assertEqual(content["latencies_ns"], [1_000_000, 2_000_000])
            self.assertFalse(list(Path(directory).glob("*.tmp")))
            self.assertNotIn("energy_j", first.read_text())
            self.assertNotIn("average_power_w", first.read_text())

    def test_complete_metadata_is_serialized_once(self) -> None:
        result = fixture_result()
        with tempfile.TemporaryDirectory() as directory:
            content = json.loads(write_json(result, Path(directory)).read_text())
        self.assertEqual(content["schema_version"], "2.3")
        for old_key in ("runtime", "config", "system_metadata", "input_shape"):
            self.assertNotIn(old_key, content)
        metadata = content["runtime_metadata"]
        expected = {
            "python_version": "3.14.4", "torch_version": str(torch.__version__),
            "torchvision_version": str(torchvision.__version__),
            "architecture": "test-arch", "cpu_model": "fixture-cpu",
            "logical_cpu_count": 1, "physical_core_count": 1,
            "os": "Test", "os_version": "1", "kernel": "fixture",
            "model_name": "resnet18", "input_shape": [1, 3, 4, 4],
            "dtype": "float32", "batch_size": 1, "warmup_iterations": 1,
            "measured_iterations": 2, "seed": 42, "torch_num_threads": 1,
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "parameter_count": 1, "device": "cpu", "weights": None,
            "measurement_mode": "iterations", "requested_iterations": 2,
            "target_duration_s": None, "environment_label": None, "pilot_id": None, "repeat_index": None,
            "execution_round": None, "sequence_index": None,
            "hostname": None, "system_unavailable_reasons": {},
            "input_distribution": "standard_normal", "timing_clock": "perf_counter_ns",
        }
        self.assertEqual(metadata, expected)
        self.assertEqual(len(content["latencies_ns"]), metadata["measured_iterations"])
        stats = content["statistics"]
        self.assertEqual(stats["wall_clock_measured_duration_s"], .006)
        self.assertEqual(stats["summed_inference_duration_s"], .003)
        self.assertEqual(stats["overhead_duration_s"], .003)
        self.assertEqual(stats["overhead_percentage"], 50)

    def test_unknown_system_metadata_preserves_reason(self) -> None:
        result = fixture_result()
        metadata = replace(result.runtime_metadata, physical_core_count=None,
                           system_unavailable_reasons={"physical_core_count": "fixture missing"})
        content = json.loads(json.dumps(replace(result, runtime_metadata=metadata).to_dict()))
        self.assertIsNone(content["runtime_metadata"]["physical_core_count"])
        self.assertEqual(content["runtime_metadata"]["system_unavailable_reasons"],
                         {"physical_core_count": "fixture missing"})

    def test_existing_file_is_never_overwritten(self) -> None:
        result = fixture_result()
        with tempfile.TemporaryDirectory() as directory:
            with patch("energy_benchmark.results.writer.uuid4", return_value=SimpleNamespace(hex="same")):
                first = write_json(result, Path(directory))
            original = first.read_bytes()
            with patch("energy_benchmark.results.writer.uuid4", side_effect=[SimpleNamespace(hex="same"), SimpleNamespace(hex="next")]):
                second = write_json(result, Path(directory))
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), original)

    def test_failed_publish_cleans_temporary_file(self) -> None:
        result = fixture_result()
        with tempfile.TemporaryDirectory() as directory:
            with patch("energy_benchmark.results.writer.os.link", side_effect=PermissionError("fixture")):
                with self.assertRaises(PermissionError):
                    write_json(result, Path(directory))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_nonfinite_values_rejected_before_creating_directory(self) -> None:
        result = fixture_result()
        invalid = replace(result, statistics=replace(result.statistics, mean_latency_ms=float("nan")))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            with self.assertRaises(ValueError):
                write_json(invalid, output)
            self.assertFalse(output.exists())

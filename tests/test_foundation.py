"""Contract tests with synthetic fixtures only; no hardware or inference."""
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from energy_benchmark.benchmark.runner import BenchmarkRunner
from energy_benchmark.config import BenchmarkConfig, load_config
from energy_benchmark.measurement.base import BackendUnavailableError, MeasurementBackend
from energy_benchmark.measurement.pi import PiTelemetryBackend
from energy_benchmark.results.schema import BenchmarkResult
from energy_benchmark.telemetry.base import TelemetrySample

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


class ConfigurationTests(unittest.TestCase):
    def test_config_and_relative_output(self) -> None:
        config = load_config(CONFIG)
        self.assertEqual(config.output_directory, CONFIG.parent.parent / "artifacts" / "results")
        self.assertEqual(config.output_formats, ("json", "csv"))

    def test_invalid_iteration_counts(self) -> None:
        for values in ((-1, 1, 1), (0, 0, 1), (0, 1, 0), (True, 1, 1), (0, 1.5, 1)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                BenchmarkConfig(*values)

    def test_reject_invalid_config(self) -> None:
        for section, key, value in (
            ("benchmark", "typo", 1),
            ("measurement", "backend", "rapl"),
            ("telemetry", "metrics", ["unknown"]),
            ("telemetry", "metrics", ["ram", "ram"]),
            ("results", "formats", []),
            ("results", "directory", ""),
            ("logging", "level", "INVALID"),
        ):
            with self.subTest(section=section, key=key):
                raw = yaml.safe_load(CONFIG.read_text())
                raw[section][key] = value
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "config.yaml"
                    path.write_text(yaml.safe_dump(raw))
                    with self.assertRaises(ValueError):
                        load_config(path)

    def test_empty_and_malformed_yaml(self) -> None:
        for contents in ("", "benchmark: [", "[]"):
            with self.subTest(contents=contents), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "config.yaml"
                path.write_text(contents)
                with self.assertRaises(ValueError):
                    load_config(path)


class ContractTests(unittest.TestCase):
    def test_backend_is_abstract(self) -> None:
        with self.assertRaises(TypeError):
            MeasurementBackend()  # type: ignore[abstract]

    def test_pi_never_fabricates_measurements(self) -> None:
        backend = PiTelemetryBackend()
        capabilities = backend.probe()
        self.assertFalse(capabilities.available)
        self.assertFalse(capabilities.energy)
        self.assertFalse(capabilities.telemetry)
        for action in (backend.start, backend.stop):
            with self.assertRaises(BackendUnavailableError):
                action()
        backend.close()
        backend.close()

    def test_plan_preserves_repetition_and_warmup_semantics(self) -> None:
        plan = BenchmarkRunner(BenchmarkConfig(2, 5, 3)).plan()
        self.assertEqual(plan.warmup_iterations_per_repetition, 2)
        self.assertEqual(plan.total_measured_iterations, 15)
        self.assertEqual(plan.repetitions, 3)

    def test_unknown_telemetry_is_not_zero(self) -> None:
        sample = TelemetrySample(timestamp_monotonic_s=1.0)
        self.assertIsNone(sample.cpu_temperature_c)
        self.assertIsNone(sample.throttled)

    def test_result_schema_json_round_trip(self) -> None:
        # An explicit synthetic failure fixture, not an experiment result.
        result = BenchmarkResult(
            run_id="unit-test-only", started_at_utc="2026-01-01T00:00:00Z",
            status="failed", config={}, host={}, workload={}, error="test fixture",
        )
        restored = json.loads(json.dumps(result.to_dict(), allow_nan=False))
        self.assertEqual(restored["schema_version"], "1.1")
        self.assertEqual(restored["repetitions"], [])
        self.assertEqual(restored["error"], "test fixture")

    def test_failed_result_requires_error(self) -> None:
        with self.assertRaises(ValueError):
            BenchmarkResult("test", "2026-01-01T00:00:00Z", "failed", {}, {}, {})


if __name__ == "__main__":
    unittest.main()

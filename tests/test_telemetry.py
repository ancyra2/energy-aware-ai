"""All Linux sources are temporary fixtures; tests never access host sensors."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from io import StringIO
import json
from pathlib import Path
import platform
import tempfile
import unittest
from unittest.mock import patch

from energy_benchmark.cli import main
from energy_benchmark.telemetry import linux
from energy_benchmark.telemetry.raspberry_pi import RaspberryPiTelemetryProvider
from energy_benchmark.telemetry.system_info import SystemInfoCollector


class LinuxParserTests(unittest.TestCase):
    def test_temperature_abi_is_millidegrees(self) -> None:
        for raw, expected in (("45123\n", 45.123), ("0", 0), ("-1000", -1), ("45", 0.045)):
            with self.subTest(raw=raw):
                self.assertEqual(linux.temperature_c(raw), expected)

    def test_invalid_temperature(self) -> None:
        for raw in ("", "nan", "inf", "45.2 C", "-999999", "9999999"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                linux.temperature_c(raw)

    def test_frequency_khz_to_hz(self) -> None:
        self.assertEqual(linux.frequency_hz("2400000\n"), 2_400_000_000)

    def test_invalid_frequency(self) -> None:
        for raw in ("", "0", "-1", "1500 MHz", "nan", "1.5", "1_000"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                linux.frequency_hz(raw)

    def test_memory_available_semantics(self) -> None:
        memory = linux.memory("MemTotal: 1000 kB\nMemAvailable: 250 kB\nMemFree: 10 kB\n")
        self.assertEqual(memory.total_bytes, 1_024_000)
        self.assertEqual(memory.available_bytes, 256_000)
        self.assertEqual(memory.used_bytes, 768_000)
        self.assertEqual(memory.usage_percent, 75.0)

    def test_memory_missing_malformed_and_inconsistent(self) -> None:
        for text in (
            "", "MemTotal: 100 kB\nMemFree: 10 kB", "MemTotal: 100 MB\nMemAvailable: 10 kB",
            "MemTotal: 0 kB\nMemAvailable: 0 kB", "MemTotal: 100 kB\nMemAvailable: 101 kB",
            "MemTotal: 100 kB\nMemAvailable: -1 kB", "MemTotal: x kB\nMemAvailable: 10 kB",
            "MemTotal: 100 kB\nMemTotal: 100 kB\nMemAvailable: 10 kB",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                linux.memory(text)

    def test_cpu_guest_is_not_double_counted_and_iowait_is_idle(self) -> None:
        before = linux.cpu_times("cpu 100 0 50 800 50 0 0 0 40 0\n")
        after = linux.cpu_times("cpu 130 0 60 830 80 0 0 0 60 0\n")
        self.assertEqual(linux.cpu_utilization(before, after), 40.0)

    def test_invalid_cpu_counters(self) -> None:
        for text in ("cpu0 1 2 3 4", "cpu 1 2", "cpu 1 nope 3 4", "cpu -1 2 3 4"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                linux.cpu_times(text)

    def test_cpu_stalled_or_regressed(self) -> None:
        before = linux.cpu_times("cpu 100 0 50 800 50 0 0 0")
        for text in ("cpu 100 0 50 800 50 0 0 0", "cpu 130 0 60 830 40 0 0 0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                linux.cpu_utilization(before, linux.cpu_times(text))


class FixtureTestCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.now = 1.0
        self.provider = RaspberryPiTelemetryProvider(
            self.root, wall_clock=lambda: datetime(2026, 9, 12, tzinfo=UTC),
            monotonic_clock=lambda: self.now,
        )
        self.addCleanup(self.provider.close)
        self.collector = SystemInfoCollector(
            self.root,
            uname=lambda: platform.uname_result("Linux", "fixture-host", "test-kernel", "test", "aarch64"),
            python_version=lambda: "3.14.4",
        )

    def write(self, relative: str, text: str) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def populate(self) -> None:
        self.write("sys/class/thermal/thermal_zone0/temp", "45123\n")
        for cpu_id, frequency in ((0, 1500000), (1, 2400000)):
            base = f"sys/devices/system/cpu/cpu{cpu_id}"
            self.write(f"{base}/cpufreq/scaling_cur_freq", str(frequency))
            self.write(f"{base}/cpufreq/scaling_min_freq", "600000")
            self.write(f"{base}/cpufreq/scaling_max_freq", "2400000")
            self.write(f"{base}/topology/physical_package_id", "0")
            self.write(f"{base}/topology/core_id", str(cpu_id))
        self.write("sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "ondemand\n")
        self.write("proc/stat", "cpu 100 0 50 800 50 0 0 0 40 0\n")
        self.write("proc/meminfo", "MemTotal: 1000 kB\nMemAvailable: 250 kB\n")
        self.write("etc/os-release", 'NAME="Ubuntu"\nVERSION_ID="26.04"\nVERSION="26.04.1 LTS"\n')
        self.write("proc/cpuinfo", "\n\n".join(
            f"processor : {cpu}\nCPU implementer : 0x41\nCPU part : 0xd0b" for cpu in (0, 1)
        ))

    def advance(self, seconds: float = 0.25) -> None:
        self.now += seconds
        self.write("proc/stat", "cpu 130 0 60 830 80 0 0 0 60 0\n")


class ProviderTests(FixtureTestCase):
    def test_full_snapshot_and_capabilities(self) -> None:
        self.populate()
        self.assertFalse(self.provider.capabilities["ram"].available)
        initial = self.provider.sample()
        self.assertIsNone(initial.cpu_utilization_percent)
        self.assertIn("baseline", self.provider.capabilities["cpu_utilization"].reason)
        self.advance()
        sample = self.provider.sample()
        self.assertEqual(sample.timestamp_utc, "2026-09-12T00:00:00+00:00")
        self.assertEqual(sample.timestamp_monotonic_s, 1.25)
        self.assertEqual(sample.cpu_utilization_interval_s, 0.25)
        self.assertEqual(sample.cpu_utilization_percent, 40)
        self.assertEqual(sample.cpu_temperature_c, 45.123)
        self.assertEqual([row.current_hz for row in sample.cpu_frequencies], [1_500_000_000, 2_400_000_000])
        self.assertEqual(sample.cpu_frequency_hz, 1_950_000_000)
        self.assertEqual(sample.cpu_frequency_min_hz, 600_000_000)
        self.assertEqual(sample.cpu_frequency_max_hz, 2_400_000_000)
        self.assertEqual(sample.cpu_governor, "ondemand")
        self.assertEqual(sample.ram_available_bytes, 256_000)
        self.assertEqual(sample.ram_total_bytes, 1_024_000)
        self.assertEqual(sample.ram_used_bytes, 768_000)
        self.assertEqual(sample.ram_usage_percent, 75)
        for key in ("cpu_temperature", "cpu_frequency", "cpu_governor", "cpu_utilization", "ram"):
            self.assertTrue(self.provider.capabilities[key].available, key)
        self.assertIsNone(sample.throttled)
        self.assertFalse(self.provider.capabilities["throttling"].available)
        self.assertIn("/dev/vcio", self.provider.capabilities["throttling"].reason)
        self.assertTrue(self.provider.capabilities["cpu_temperature"].source.replace("\\", "/").endswith("thermal_zone0/temp"))

    def test_missing_sources_do_not_crash(self) -> None:
        sample = self.provider.sample()
        self.assertIsNone(sample.cpu_temperature_c)
        self.assertIsNone(sample.cpu_frequency_hz)
        self.assertIsNone(sample.cpu_governor)
        self.assertIsNone(sample.ram_total_bytes)
        self.assertTrue(all(not capability.available for capability in self.provider.capabilities.values()))
        self.assertTrue(all(capability.reason for capability in self.provider.capabilities.values()))

    def test_malformed_sources_are_isolated(self) -> None:
        self.populate()
        self.write("sys/class/thermal/thermal_zone0/temp", "nan")
        self.write("sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "bad")
        self.write("sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "two words")
        self.write("proc/meminfo", "MemTotal: wrong")
        self.write("proc/stat", "cpu broken")
        sample = self.provider.sample()
        self.assertIsNone(sample.cpu_temperature_c)
        self.assertIsNone(sample.ram_total_bytes)
        self.assertIsNone(sample.cpu_governor)
        self.assertIsNone(sample.cpu_utilization_percent)
        self.assertIsNone(sample.cpu_frequencies[0].current_hz)
        self.assertEqual(sample.cpu_frequency_hz, 2_400_000_000)
        self.assertTrue(self.provider.capabilities["cpu_frequency"].available)
        self.assertIn("1/2", self.provider.capabilities["cpu_frequency"].reason)
        self.assertFalse(self.provider.capabilities["cpu_frequency.cpu0.current"].available)

    def test_permission_error_is_isolated(self) -> None:
        self.populate()
        original = Path.read_text

        def guarded_read(path: Path, *args: object, **kwargs: object) -> str:
            if path.name == "temp":
                raise PermissionError("fixture permission denied")
            return original(path, *args, **kwargs)

        with patch.object(Path, "read_text", guarded_read):
            sample = self.provider.sample()
        self.assertIsNone(sample.cpu_temperature_c)
        self.assertIsNotNone(sample.ram_total_bytes)
        self.assertIn("PermissionError", self.provider.capabilities["cpu_temperature"].reason)

    def test_non_utf8_is_unavailable(self) -> None:
        self.populate()
        (self.root / "sys/class/thermal/thermal_zone0/temp").write_bytes(b"\xff")
        self.assertIsNone(self.provider.sample().cpu_temperature_c)
        self.assertFalse(self.provider.capabilities["cpu_temperature"].available)

    def test_capabilities_recover_and_are_copies(self) -> None:
        self.provider.sample()
        previous = self.provider.capabilities
        previous.clear()
        self.assertIn("ram", self.provider.capabilities)
        self.populate()
        self.provider.sample()
        self.assertTrue(self.provider.capabilities["ram"].available)
        self.assertIsNone(self.provider.capabilities["ram"].reason)

    def test_missing_limits_and_cpu_discovery_numeric_order(self) -> None:
        self.populate()
        self.write("sys/devices/system/cpu/cpu10/cpufreq/scaling_cur_freq", "1000000")
        sample = self.provider.sample()
        self.assertEqual([row.cpu_id for row in sample.cpu_frequencies], [0, 1, 10])
        self.assertIsNone(sample.cpu_frequencies[-1].min_hz)
        self.assertFalse(self.provider.capabilities["cpu_frequency.cpu10.min"].available)

    def test_counter_failure_resets_baseline_and_recovers(self) -> None:
        self.populate()
        self.provider.sample()
        self.write("proc/stat", "bad")
        self.now += 1
        self.assertIsNone(self.provider.sample().cpu_utilization_percent)
        self.advance()
        self.assertIsNone(self.provider.sample().cpu_utilization_percent)
        self.now += 1
        self.write("proc/stat", "cpu 140 0 60 830 80 0 0 0")
        self.assertEqual(self.provider.sample().cpu_utilization_percent, 100)

    def test_counter_regression_then_new_interval(self) -> None:
        self.populate()
        self.provider.sample()
        self.now += 1
        self.write("proc/stat", "cpu 1 0 1 1 1 0 0 0")
        self.assertIsNone(self.provider.sample().cpu_utilization_percent)
        self.assertIn("decreased", self.provider.capabilities["cpu_utilization"].reason)
        self.now += 1
        self.write("proc/stat", "cpu 2 0 1 2 1 0 0 0")
        self.assertEqual(self.provider.sample().cpu_utilization_percent, 50)

    def test_close_is_idempotent_and_resets_baseline(self) -> None:
        self.populate()
        self.provider.sample()
        self.provider.close()
        self.provider.close()
        self.advance()
        self.assertIsNone(self.provider.sample().cpu_utilization_percent)

    def test_only_read_modes_used(self) -> None:
        self.populate()
        original = Path.open
        modes = []

        def guarded_open(path: Path, mode: str = "r", *args: object, **kwargs: object):
            self.assertTrue(path.is_relative_to(self.root))
            modes.append(mode)
            self.assertEqual(mode, "r")
            return original(path, mode, *args, **kwargs)

        with patch.object(Path, "open", guarded_open):
            self.provider.sample()
            self.collector.collect()
        self.assertGreater(len(modes), 10)


class SystemInfoTests(FixtureTestCase):
    def test_arm_metadata(self) -> None:
        self.populate()
        info = self.collector.collect()
        self.assertEqual(info.os, "Ubuntu")
        self.assertEqual(info.os_version, "26.04.1 LTS")
        self.assertEqual(info.kernel, "test-kernel")
        self.assertEqual(info.architecture, "aarch64")
        self.assertEqual(info.cpu_model, "Cortex-A76")
        self.assertEqual(info.logical_cpu_count, 2)
        self.assertEqual(info.physical_core_count, 2)
        self.assertEqual(info.python_version, "3.14.4")
        self.assertIsNone(info.hostname)
        self.assertEqual(info.unavailable_reasons, {})
        self.assertEqual(self.collector.collect(include_hostname=True).hostname, "fixture-host")

    def test_missing_metadata(self) -> None:
        info = self.collector.collect()
        self.assertIsNone(info.os)
        self.assertIsNone(info.cpu_model)
        self.assertIsNone(info.logical_cpu_count)
        self.assertIsNone(info.physical_core_count)
        self.assertIn("physical_core_count", info.unavailable_reasons)

    def test_smt_cores_are_not_logical_count(self) -> None:
        self.populate()
        self.write("sys/devices/system/cpu/cpu1/topology/core_id", "0")
        self.write("proc/cpuinfo", "processor: 0\nmodel name: Test Intel\n\nprocessor: 1\nmodel name: Test Intel")
        info = self.collector.collect()
        self.assertEqual(info.cpu_model, "Test Intel")
        self.assertEqual(info.logical_cpu_count, 2)
        self.assertEqual(info.physical_core_count, 1)

    def test_bad_topology_and_cpu_id_do_not_guess(self) -> None:
        self.populate()
        self.write("sys/devices/system/cpu/cpu1/topology/core_id", "-1")
        self.write("proc/cpuinfo", "processor: 0\nCPU implementer: BAD\nCPU part: BAD\n\nprocessor: 1")
        info = self.collector.collect()
        self.assertIsNone(info.physical_core_count)
        self.assertIsNone(info.cpu_model)

    def test_unknown_arm_id_preserved(self) -> None:
        self.write("proc/cpuinfo", "processor: 0\nCPU implementer: 0x41\nCPU part: 0x123")
        self.assertEqual(self.collector.collect().cpu_model, "ARM implementer 0x41, part 0x123")

    def test_os_release_fallback_and_malformed_values(self) -> None:
        self.write("usr/lib/os-release", 'NAME="Fallback Linux"\nVERSION_ID="1"\n')
        self.assertEqual(self.collector.collect().os, "Fallback Linux")
        self.write("etc/os-release", 'NAME="unterminated\nVERSION_ID="2"\n')
        info = self.collector.collect()
        self.assertIsNone(info.os)
        self.assertEqual(info.os_version, "2")


class CliTests(FixtureTestCase):
    def test_once_prints_one_separated_json_report(self) -> None:
        self.populate()
        stdout = StringIO()
        with (patch("energy_benchmark.cli.RaspberryPiTelemetryProvider", return_value=self.provider),
              patch("energy_benchmark.cli.SystemInfoCollector", return_value=self.collector),
              patch("energy_benchmark.cli.time.sleep", side_effect=self.advance) as sleep,
              redirect_stdout(stdout)):
            self.assertEqual(main(["telemetry", "--once", "--interval", "0.25"]), 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(set(report), {"snapshot", "capabilities", "system_metadata", "schema_version"})
        self.assertEqual(report["snapshot"]["cpu_utilization_percent"], 40)
        self.assertEqual(report["system_metadata"]["cpu_model"], "Cortex-A76")
        self.assertFalse(report["capabilities"]["throttling"]["available"])
        sleep.assert_called_once_with(0.25)

    def test_once_with_all_sensors_missing_still_outputs_json(self) -> None:
        stdout = StringIO()
        with (patch("energy_benchmark.cli.RaspberryPiTelemetryProvider", return_value=self.provider),
              patch("energy_benchmark.cli.SystemInfoCollector", return_value=self.collector),
              patch("energy_benchmark.cli.time.sleep"), redirect_stdout(stdout)):
            self.assertEqual(main(["telemetry", "--once"]), 0)
        self.assertIsNone(json.loads(stdout.getvalue())["snapshot"]["cpu_temperature_c"])

    def test_cli_rejects_invalid_interval_and_ambiguous_modes(self) -> None:
        for args in (
            ["telemetry"], ["telemetry", "--once", "--interval", "0"],
            ["telemetry", "--once", "--interval", "nan"],
            ["telemetry", "--once", "--interval", "inf"],
            ["telemetry", "--once", "--interval", "-1"],
            ["telemetry", "--once", "--interval", "61"],
            ["--config", "unused.yaml", "telemetry", "--once"],
        ):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                main(args)
            self.assertEqual(exc.exception.code, 2)

    def test_original_plan_cli_still_works(self) -> None:
        config = Path(__file__).resolve().parents[1] / "configs/default.yaml"
        self.assertEqual(main(["--config", str(config)]), 0)

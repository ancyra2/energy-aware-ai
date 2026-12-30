"""No real cooling or long inference: scripted sensors, clocks and tiny models."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import Mock, patch

from energy_benchmark.benchmark.cooldown import CooldownAborted, CooldownPolicy, wait_for_temperature
from energy_benchmark.benchmark.pilot_v2 import PilotV2Options, execution_plan, run_pilot_v2
from energy_benchmark.benchmark.pytorch import PyTorchInferenceRunner
from energy_benchmark.cli import main
from energy_benchmark.results.pilot_v2 import range_summary, summarize_v2_campaign
from energy_benchmark.results.inference import CooldownRecord, PhasedTelemetry, thermal_quality
from energy_benchmark.telemetry.base import TelemetryCapability, TelemetryProvider, TelemetrySample
from test_inference import TinyModel, settings, system_info

MODELS = ("resnet18", "mobilenet_v3_small", "efficientnet_b0", "resnet50")


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class Temperatures(TelemetryProvider):
    def __init__(self, values, clock, events=None):
        self.values = iter(values)
        self.clock = clock
        self.events = events if events is not None else []
        self.closed = False

    @property
    def capabilities(self):
        return {"cpu_temperature": TelemetryCapability(True, "fixture")}

    def sample(self):
        self.events.append("sample")
        return TelemetrySample(self.clock(), cpu_temperature_c=next(self.values),
                               cpu_frequency_hz=2.4e9, cpu_governor="ondemand")

    def close(self):
        self.closed = True


class CooldownTests(unittest.TestCase):
    def test_already_below_or_equal_threshold(self):
        for temperature in (55, 60):
            clock = FakeClock()
            result = wait_for_temperature(Temperatures([temperature], clock), CooldownPolicy(60),
                                          clock=clock, sleep=clock.sleep)
            self.assertTrue(result.record.cooldown_threshold_met)
            self.assertEqual(result.record.cooldown_duration_actual_s, 0)
            self.assertEqual(clock.sleeps, [])
            self.assertEqual(result.final.phase, "before_warmup")

    def test_multiple_polls_eventually_reach_threshold(self):
        clock = FakeClock()
        result = wait_for_temperature(Temperatures([72, 66, 61, 59], clock), CooldownPolicy(60, 5, 20),
                                      clock=clock, sleep=clock.sleep)
        self.assertEqual(clock.sleeps, [5, 5, 5])
        self.assertEqual(result.record.poll_count, 4)
        self.assertEqual(result.record.cooldown_duration_actual_s, 15)
        self.assertEqual(result.record.cooldown_start_temperature_c, 72)
        self.assertEqual(result.record.cooldown_end_temperature_c, 59)

    def test_timeout_caps_final_sleep_and_aborts(self):
        clock = FakeClock()
        with self.assertRaises(CooldownAborted) as caught:
            wait_for_temperature(Temperatures([70, 69, 68], clock), CooldownPolicy(60, 5, 7),
                                 clock=clock, sleep=clock.sleep)
        result = caught.exception.outcome
        self.assertEqual(clock.sleeps, [5, 2])
        self.assertTrue(result.record.timed_out)
        self.assertFalse(result.record.cooldown_threshold_met)
        self.assertEqual(result.record.cooldown_duration_actual_s, 7)
        self.assertEqual(result.final.phase, "cooldown_last_check")

    def test_threshold_reached_on_deadline_can_start(self):
        clock = FakeClock()
        result = wait_for_temperature(Temperatures([70, 65, 60], clock), CooldownPolicy(60, 5, 7),
                                      clock=clock, sleep=clock.sleep)
        self.assertTrue(result.record.cooldown_threshold_met)
        self.assertFalse(result.record.timed_out)

    def test_missing_or_nonfinite_temperature_fails_closed(self):
        for temperature in (None, float("nan"), float("inf")):
            clock = FakeClock()
            with self.assertRaises(CooldownAborted) as caught:
                wait_for_temperature(Temperatures([temperature], clock), CooldownPolicy(60),
                                     clock=clock, sleep=clock.sleep)
            self.assertIn("unavailable", str(caught.exception))
            self.assertIsNone(caught.exception.outcome.record.cooldown_threshold_met)
            self.assertIsNone(caught.exception.outcome.record.cooldown_end_temperature_c)
            self.assertEqual(clock.sleeps, [])

    def test_fixed_minimum_and_threshold_are_both_required(self):
        clock = FakeClock()
        result = wait_for_temperature(Temperatures([55, 60], clock), CooldownPolicy(60, 5, 20),
                                      minimum_wait_s=10, clock=clock, sleep=clock.sleep)
        self.assertEqual(result.record.cooldown_duration_actual_s, 10)
        self.assertTrue(result.record.cooldown_threshold_met)
        self.assertEqual(clock.sleeps, [10])

    def test_minimum_wait_finishes_before_repeated_polling(self):
        clock = FakeClock()
        result = wait_for_temperature(Temperatures([72, 65, 58], clock), CooldownPolicy(58, 5, 20),
                                      minimum_wait_s=10, clock=clock, sleep=clock.sleep)
        self.assertEqual(clock.sleeps, [10, 5])
        self.assertEqual(result.record.cooldown_duration_actual_s, 15)
        self.assertEqual(result.record.poll_count, 3)

    def test_fixed_only_does_not_require_temperature(self):
        clock = FakeClock()
        result = wait_for_temperature(Temperatures([None, None], clock), CooldownPolicy(),
                                      minimum_wait_s=10, clock=clock, sleep=clock.sleep)
        self.assertEqual(clock.sleeps, [10])
        self.assertIsNone(result.record.cooldown_threshold_met)

    def test_invalid_policy(self):
        for args in ((float("nan"), 5, 10), (60, 0, 10), (60, 5, 0), (60, float("inf"), 10)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                CooldownPolicy(*args)


class OrderingTests(unittest.TestCase):
    def test_fixed_keeps_each_round_in_supplied_order(self):
        plan = execution_plan(PilotV2Options(MODELS, repeats=3, order_strategy="fixed"))
        self.assertEqual([row["model"] for row in plan], list(MODELS) * 3)
        self.assertEqual([row["round"] for row in plan], [1] * 4 + [2] * 4 + [3] * 4)

    def test_rotate_matches_requested_rounds(self):
        plan = execution_plan(PilotV2Options(MODELS, repeats=3, order_strategy="rotate"))
        self.assertEqual([[row["model"] for row in plan if row["round"] == index]
                          for index in (1, 2, 3)],
                         [list(MODELS), list(MODELS[1:] + MODELS[:1]), list(MODELS[2:] + MODELS[:2])])

    def test_rotate_is_seed_independent_and_wraps(self):
        options = PilotV2Options(MODELS, repeats=5, order_strategy="rotate", order_seed=42)
        plan = execution_plan(options)
        self.assertEqual(plan, execution_plan(replace(options, order_seed=7)))
        self.assertEqual([row["model"] for row in plan[:4]], [row["model"] for row in plan[-4:]])

    def test_unknown_strategy_is_rejected(self):
        with self.assertRaises(ValueError):
            PilotV2Options(MODELS, order_strategy="unknown")

    def test_same_seed_same_order_without_global_rng_changes(self):
        state = random.getstate()
        options = PilotV2Options(MODELS, repeats=3, order_seed=42)
        self.assertEqual(execution_plan(options), execution_plan(options))
        self.assertEqual(random.getstate(), state)
        self.assertNotEqual(execution_plan(options), execution_plan(replace(options, order_seed=43)))

    def test_every_model_once_per_round_with_different_adjacent_orders(self):
        plan = execution_plan(PilotV2Options(MODELS, repeats=10, order_seed=42))
        orders = []
        for round_index in range(1, 11):
            entries = [row for row in plan if row["round"] == round_index]
            self.assertEqual({row["model"] for row in entries}, set(MODELS))
            self.assertEqual(len(entries), len(MODELS))
            self.assertTrue(all(row["repeat_index"] == round_index for row in entries))
            orders.append([row["model"] for row in entries])
        self.assertTrue(all(a != b for a, b in zip(orders, orders[1:])))
        self.assertEqual([row["sequence_index"] for row in plan], list(range(1, 41)))

    def test_all_orders_used_before_repeating_when_possible(self):
        plan = execution_plan(PilotV2Options(MODELS, repeats=24, order_seed=42))
        orders = {tuple(row["model"] for row in plan[offset:offset + 4]) for offset in range(0, len(plan), 4)}
        self.assertEqual(len(orders), 24)

    def test_single_model_and_more_rounds_than_permutations_terminate(self):
        self.assertEqual(len(execution_plan(PilotV2Options(("resnet18",), repeats=10))), 10)
        plan = execution_plan(PilotV2Options(MODELS[:2], repeats=10))
        firsts = [row["model"] for row in plan[::2]]
        self.assertTrue(all(a != b for a, b in zip(firsts, firsts[1:])))


class PilotV2Tests(unittest.TestCase):
    def run_fixture(self, directory, values, repeats=1, cooldown=0):
        self.events = []
        self.clock = FakeClock()
        self.providers = []

        def factory():
            provider = Temperatures(values, self.clock, self.events)
            self.providers.append(provider)
            return provider

        def model_factory(*args, **kwargs):
            self.events.append("prepare")
            return TinyModel(self.events)

        def run_once(*args, **kwargs):
            ticks = iter((0, 1_000_000, 2_000_000, 3_000_000, 5_000_000, 6_000_000))
            return PyTorchInferenceRunner(clock_ns=lambda: next(ticks)).run(*args, **kwargs)

        with patch("energy_benchmark.benchmark.pytorch.create_model", side_effect=model_factory):
            return run_pilot_v2(
                replace(settings(), environment_label="fixture-v2"),
                PilotV2Options(("resnet18",), repeats=repeats, cooldown_seconds=cooldown,
                               start_temp_max=60, cooldown_poll_seconds=5, cooldown_timeout_seconds=10),
                Path(directory), run_once=run_once, provider_factory=factory, system_metadata=system_info(),
                sleep=self.clock.sleep, clock=self.clock,
            )

    def test_gate_after_preparation_four_boundaries_and_no_measured_polling(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, path = self.run_fixture(directory, [70, 60, 66, 73])
            run = json.loads(Path(summary["execution_order"][0]["result_file"]).read_text())
            self.assertEqual([item["phase"] for item in run["telemetry"]],
                             ["before_cooldown", "before_warmup", "after_warmup", "after_measured"])
            self.assertEqual(self.events, ["prepare", "sample", "sample", "forward", "sample", "forward", "forward", "sample"])
            self.assertEqual(run["statistics"]["wall_clock_measured_duration_s"], .006)
            self.assertTrue(run["thermal_quality"]["thermal_start_condition_met"])
            self.assertEqual(run["thermal_quality"]["warmup_temperature_delta_c"], 6)
            self.assertEqual(run["thermal_quality"]["measured_temperature_delta_c"], 7)
            self.assertEqual(run["thermal_quality"]["total_temperature_delta_c"], 13)
            self.assertEqual(run["cooldown"]["cooldown_duration_actual_s"], 5)
            self.assertEqual(run["runtime_metadata"]["execution_round"], 1)
            self.assertEqual(run["runtime_metadata"]["sequence_index"], 1)
            self.assertEqual(json.loads(path.read_text())["status"], "completed")
        self.assertTrue(all(provider.closed for provider in self.providers))

    def test_summary_aggregates_temperatures_and_cooldown(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, _ = self.run_fixture(directory, [70, 60, 66, 73], repeats=2)
            model = summary["models"]["resnet18"]
            self.assertEqual(model["repeat_mean_latency_ms"], [1.5, 1.5])
            self.assertEqual(model["run_mean_latency_cv_percent"], 0)
            for key, expected in (("start_temperature_c", 60), ("after_warmup_temperature_c", 66),
                                  ("end_temperature_c", 73), ("cooldown_duration_actual_s", 5)):
                self.assertEqual(model[key], {"count": 2, "mean": expected, "min": expected, "max": expected})
            repeat = model["repeats"][0]
            self.assertEqual([repeat[f"temperature_{phase}_c"] for phase in
                              ("before_cooldown", "before_warmup", "after_warmup", "after_measured")], [70, 60, 66, 73])
            self.assertEqual(summary["total_cooldown_time_s"], 10)
            self.assertEqual(summary["total_elapsed_time_s"], 10)
            campaign = summary["campaign"]
            self.assertEqual(campaign["total_elapsed_time_s"], 10)
            self.assertEqual(campaign["execution_order"], summary["execution_order"])
            self.assertEqual(campaign["starting_temperature_c"], model["start_temperature_c"])
            self.assertEqual(campaign["ending_temperature_c"], model["end_temperature_c"])
            self.assertEqual(campaign["starting_temperature_spread_c"], 0)
            self.assertEqual(campaign["threshold_success_count"], 2)
            self.assertEqual(campaign["threshold_failure_count"], 0)
            self.assertEqual([row["duration_s"] for row in campaign["cooldown_times"]], [5, 5])
            self.assertEqual(model["warmup_temperature_delta_c"]["mean"], 6)
            self.assertEqual(model["measured_temperature_delta_c"]["mean"], 7)
            self.assertEqual(model["total_temperature_delta_c"]["mean"], 13)
            self.assertTrue(repeat["thermal_start_condition_met"])
            self.assertEqual(summary["temperature_threshold_violations"], 0)
            self.assertEqual(summary["aborted_run_count"], 0)
            self.assertEqual(len({item["run_id"] for item in summary["execution_order"]}), 2)
            self.assertEqual([item["round"] for item in summary["execution_order"]], [1, 2])

    def test_aborted_run_written_without_warmup_or_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, path = self.run_fixture(directory, [70, 69, 68], repeats=3)
            self.assertEqual(summary["status"], "aborted")
            self.assertEqual(summary["aborted_run_count"], 1)
            self.assertEqual(summary["completed_run_count"], 0)
            self.assertEqual(summary["not_started_run_count"], 2)
            self.assertEqual(summary["temperature_threshold_violations"], 1)
            self.assertEqual(summary["total_cooldown_time_s"], 10)
            self.assertEqual(summary["campaign"]["threshold_failure_count"], 1)
            self.assertEqual(summary["campaign"]["threshold_unknown_count"], 0)
            self.assertIsNone(summary["campaign"]["starting_temperature_spread_c"])
            self.assertIsNone(summary["campaign"]["ending_temperature_c"]["max"])
            run = json.loads(Path(summary["execution_order"][0]["result_file"]).read_text())
            self.assertEqual(run["status"], "aborted")
            self.assertIn("timeout", run["error"])
            self.assertFalse(run["thermal_quality"]["thermal_start_condition_met"])
            self.assertIsNone(run["thermal_quality"]["warmup_temperature_delta_c"])
            self.assertEqual(run["runtime_metadata"]["measured_iterations"], 0)
            self.assertIsNone(run["statistics"])
            self.assertEqual(run["latencies_ns"], [])
            self.assertEqual(run["telemetry"][-1]["phase"], "cooldown_last_check")
            self.assertNotIn("forward", self.events)
            self.assertTrue(path.exists())
        self.assertTrue(self.providers[0].closed)

    def test_missing_sensor_abort_is_not_a_known_temperature_violation(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, _ = self.run_fixture(directory, [None])
            self.assertEqual(summary["status"], "aborted")
            self.assertEqual(summary["temperature_threshold_violations"], 0)
            self.assertEqual(summary["aborted_run_count"], 1)

            self.assertEqual(summary["campaign"]["threshold_failure_count"], 1)
            self.assertEqual(summary["campaign"]["threshold_unknown_count"], 1)

    def test_fixed_cooldown_is_preserved_between_v2_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            summary, _ = self.run_fixture(directory, [55, 55, 66, 73], repeats=2, cooldown=5)
            repeats = summary["models"]["resnet18"]["repeats"]
            self.assertEqual([row["cooldown_duration_actual_s"] for row in repeats], [0, 5])
            self.assertEqual(self.clock.sleeps, [5])

    def test_completed_result_survives_later_abort(self):
        clock = FakeClock()
        providers = iter((Temperatures([55, 65, 70], clock), Temperatures([70, 69, 68], clock)))
        events = []

        def run_once(*args, **kwargs):
            ticks = iter((0, 1_000_000, 2_000_000, 3_000_000, 5_000_000, 6_000_000))
            return PyTorchInferenceRunner(clock_ns=lambda: next(ticks)).run(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, patch(
            "energy_benchmark.benchmark.pytorch.create_model", side_effect=lambda *a, **k: TinyModel(events)
        ):
            summary, _ = run_pilot_v2(
                settings(), PilotV2Options(("resnet18",), repeats=3, start_temp_max=60,
                                           cooldown_poll_seconds=5, cooldown_timeout_seconds=10),
                Path(directory), run_once=run_once, provider_factory=lambda: next(providers),
                system_metadata=system_info(), sleep=clock.sleep, clock=clock,
            )
            self.assertEqual(summary["completed_run_count"], 1)
            self.assertEqual(summary["aborted_run_count"], 1)
            self.assertEqual(summary["not_started_run_count"], 1)
            self.assertEqual(summary["total_cooldown_time_s"], 10)
            self.assertEqual(summary["models"]["resnet18"]["repeat_count"], 1)
            self.assertIsNone(summary["models"]["resnet18"]["run_mean_latency_cv_percent"])
            self.assertEqual([row["status"] for row in summary["execution_order"]], ["completed", "aborted"])
            self.assertTrue(all(Path(row["result_file"]).exists() for row in summary["execution_order"]))

    def test_elapsed_includes_preparation_and_work_outside_cooldown(self):
        clock = FakeClock()
        events = []

        def model_factory(*args, **kwargs):
            clock.now += 3  # preparation
            return TinyModel(events)

        def run_once(*args, **kwargs):
            ticks = iter((0, 1_000_000, 2_000_000, 3_000_000, 5_000_000, 6_000_000))
            result = PyTorchInferenceRunner(clock_ns=lambda: next(ticks)).run(*args, **kwargs)
            clock.now += 2  # work/processing outside cooldown
            return result

        with tempfile.TemporaryDirectory() as directory, patch(
            "energy_benchmark.benchmark.pytorch.create_model", side_effect=model_factory
        ):
            summary, path = run_pilot_v2(
                settings(), PilotV2Options(("resnet18",), start_temp_max=60), Path(directory),
                run_once=run_once, provider_factory=lambda: Temperatures([55, 65, 70], clock),
                system_metadata=system_info(), clock=clock, sleep=clock.sleep,
            )
            saved = json.loads(path.read_text())
            self.assertEqual(saved["total_elapsed_time_s"], 5)
            self.assertEqual(saved["total_cooldown_time_s"], 0)
            self.assertEqual(saved["schema_version"], "1.2")

    def test_campaign_disabled_gate_and_missing_record_are_not_failures(self):
        attempts = [{"run_id": "one", "sequence_index": 1}, {"run_id": "two", "sequence_index": 2}]
        campaign = summarize_v2_campaign([], attempts, [CooldownRecord(10, None, None, None, None, 2), None])
        self.assertEqual(campaign["threshold_not_evaluated_count"], 2)
        self.assertEqual(campaign["threshold_failure_count"], 0)
        self.assertEqual(campaign["threshold_success_count"], 0)
        self.assertEqual(campaign["total_cooldown_time_s"], 10)
        self.assertIsNone(campaign["cooldown_times"][1]["duration_s"])
        self.assertIsNone(campaign["starting_temperature_c"]["min"])

    def test_campaign_spread_uses_before_warmup_not_measured_start(self):
        runs = []
        for before, after, end in ((55, 65, 70), (58, 67, 75), (None, 68, None)):
            phases = tuple(PhasedTelemetry(phase, TelemetrySample(0, cpu_temperature_c=value), {})
                           for phase, value in (("before_warmup", before), ("after_warmup", after),
                                                ("after_measured", end)))
            runs.append((Mock(telemetry=phases), Path("fixture.json")))
        campaign = summarize_v2_campaign(runs, [], [])
        self.assertEqual(campaign["starting_temperature_c"], {"count": 2, "mean": 56.5, "min": 55, "max": 58})
        self.assertEqual(campaign["starting_temperature_spread_c"], 3)
        self.assertEqual(campaign["ending_temperature_c"], {"count": 2, "mean": 72.5, "min": 70, "max": 75})

    def test_range_summary_missing_and_variable_values(self):
        self.assertEqual(range_summary([None, 58, 60]), {"count": 2, "mean": 59, "min": 58, "max": 60})
        self.assertEqual(range_summary([None]), {"count": 0, "mean": None, "min": None, "max": None})


class ThermalQualityTests(unittest.TestCase):
    def test_threshold_quality_and_negative_deltas(self):
        phases = tuple(PhasedTelemetry(phase, TelemetrySample(0, cpu_temperature_c=temp), {})
                       for phase, temp in (("before_warmup", 62), ("after_warmup", 60), ("after_measured", 58)))
        quality = thermal_quality(phases, 58)
        self.assertFalse(quality["thermal_start_condition_met"])
        self.assertEqual(quality["warmup_temperature_delta_c"], -2)
        self.assertEqual(quality["measured_temperature_delta_c"], -2)
        self.assertEqual(quality["total_temperature_delta_c"], -4)
        self.assertTrue(thermal_quality(phases, 62)["thermal_start_condition_met"])
        self.assertIsNone(thermal_quality(phases, None)["thermal_start_condition_met"])

    def test_missing_boundaries_do_not_invent_deltas_or_quality(self):
        quality = thermal_quality((), 58)
        self.assertTrue(all(value is None for value in quality.values()))


class PilotV2CliTests(unittest.TestCase):
    def test_model_order_alias_fixed_rotate_and_default(self):
        for flags, expected in (([], "rotate"), (["--model-order", "fixed"], "fixed"),
                                (["--model-order", "rotate"], "rotate"),
                                (["--model-order", "random", "--order-seed", "7"], "random")):
            with (patch("energy_benchmark.benchmark.pilot_v2.run_pilot_v2",
                        return_value=({"pilot_id": "test", "status": "completed", "completed_run_count": 0,
                                       "aborted_run_count": 0}, Path("summary.json"))) as run,
                  patch("energy_benchmark.cli.SystemInfoCollector"), redirect_stdout(StringIO())):
                self.assertEqual(main(["pilot-v2", *flags]), 0)
                self.assertEqual(run.call_args.args[1].order_strategy, expected)

    def test_random_cli_requires_explicit_seed(self):
        with patch("energy_benchmark.benchmark.pilot_v2.run_pilot_v2") as run:
            with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as caught:
                main(["pilot-v2", "--model-order", "random"])
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("requires explicit --order-seed", error.getvalue())
            run.assert_not_called()

    def test_new_aliases_and_rotate_reach_options(self):
        with (patch("energy_benchmark.benchmark.pilot_v2.run_pilot_v2",
                    return_value=({"pilot_id": "test", "status": "completed", "completed_run_count": 0,
                                   "aborted_run_count": 0}, Path("summary.json"))) as run,
              patch("energy_benchmark.cli.SystemInfoCollector"), redirect_stdout(StringIO())):
            self.assertEqual(main(["pilot-v2", "--order-strategy", "rotate", "--order-seed", "42",
                                   "--cooldown-until-temp", "58", "--cooldown-check-interval", "5",
                                   "--max-cooldown-seconds", "300"]), 0)
            options = run.call_args.args[1]
            self.assertEqual((options.order_strategy, options.order_seed, options.start_temp_max,
                              options.cooldown_poll_seconds, options.cooldown_timeout_seconds),
                             ("rotate", 42, 58, 5, 300))

    def test_invalid_strategy_cli_exits_before_execution(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
            main(["pilot-v2", "--order-strategy", "unknown"])
        self.assertEqual(caught.exception.code, 2)

    def test_invalid_options_prevent_execution(self):
        for flags in (["--start-temp-max", "nan"], ["--cooldown-poll-seconds", "0"],
                      ["--cooldown-timeout-seconds", "-1"], ["--order-seed", "-1"],
                      ["--start-temp-max", "60", "--cooldown-seconds", "20", "--cooldown-timeout-seconds", "10"]):
            with patch("energy_benchmark.benchmark.pilot_v2.run_pilot_v2") as run:
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
                    main(["pilot-v2", *flags])
                self.assertEqual(caught.exception.code, 2)
                run.assert_not_called()

    def test_cli_success_and_abort_exit_codes(self):
        for status, expected in (("completed", 0), ("aborted", 2)):
            with (patch("energy_benchmark.benchmark.pilot_v2.run_pilot_v2",
                        return_value=({"pilot_id": "fixture", "status": status, "completed_run_count": 0,
                                       "aborted_run_count": int(status == "aborted")}, Path("summary.json"))) as run,
                  patch("energy_benchmark.cli.SystemInfoCollector") as collector,
                  redirect_stdout(StringIO()) as output):
                collector.return_value.collect.return_value = system_info()
                code = main(["pilot-v2", "--models", ",".join(MODELS), "--repeats", "3",
                             "--start-temp-max", "60", "--cooldown-poll-seconds", "5",
                             "--cooldown-timeout-seconds", "600", "--order-seed", "42",
                             "--target-duration", "30", "--environment-label", "development-pilot-v2"])
                self.assertEqual(code, expected)
                self.assertEqual(run.call_args.args[1].start_temp_max, 60)
                self.assertEqual(run.call_args.args[1].order_seed, 42)
                self.assertEqual(json.loads(output.getvalue())["status"], status)

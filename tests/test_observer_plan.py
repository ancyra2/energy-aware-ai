"""Pure planning tests: no models, sensors or observer process."""
import importlib.util
from pathlib import Path
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("observer_plan", ROOT / "scripts/preview_observer_pilot.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ObserverPlanTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((ROOT / "configs/observer_pilot.yaml").read_text())

    def test_eight_attempts_and_no_execution(self):
        plan = module.build_plan(self.config)
        self.assertEqual(plan["attempt_count"], 8)
        self.assertFalse(plan["execution_enabled"])
        self.assertEqual(plan["status"], "design_only")

    def test_paired_counterbalance(self):
        schedule = module.build_plan(self.config)["schedule"]
        for model in self.config["models"]:
            pairs = [[x["condition"] for x in schedule if x["model"] == model and x["round"] == r] for r in (1, 2)]
            self.assertEqual(pairs, [["observer_off", "observer_on"], ["observer_on", "observer_off"]])
        self.assertEqual([x["sequence_index"] for x in schedule], list(range(1, 9)))

    def test_deterministic_without_mutation(self):
        import copy
        original = copy.deepcopy(self.config)
        self.assertEqual(module.build_plan(self.config), module.build_plan(self.config))
        self.assertEqual(original, self.config)

    def test_invalid_counts(self):
        for key in ("panel_images", "warmup_images", "threads", "paired_rounds", "batch_size"):
            for value in (0, -1, True, 1.5):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    module.build_plan({**self.config, key: value})

    def test_invalid_models(self):
        for models in ([], ["resnet18", "resnet18"], ["unknown"], "resnet18"):
            with self.subTest(models=models), self.assertRaises(ValueError):
                module.build_plan({**self.config, "models": models})

    def test_invalid_thermal_parameters(self):
        for key in ("start_temp_max", "cooldown_seconds", "cooldown_poll_seconds", "cooldown_timeout_seconds"):
            for value in (float("nan"), float("inf"), -1, True):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    module.build_plan({**self.config, key: value})

    def test_incompatible_workload(self):
        for change in ({"batch_size": 3}, {"warmup_images": 101}, {"device": "cuda"}, {"cooldown_poll_seconds": 0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                module.build_plan({**self.config, **change})

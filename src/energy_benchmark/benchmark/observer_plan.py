"""Pure observer pilot scheduling; no hardware imports."""
import math
from typing import Any

def build_plan(config: dict[str, Any]) -> dict[str, Any]:
    """Produce AB/BA pairs without changing existing benchmark defaults."""
    models = config.get("models")
    if (not isinstance(models, list) or not models
            or any(m not in {"resnet18", "mobilenet_v3_small"} for m in models)
            or len(set(models)) != len(models)):
        raise ValueError("models must be distinct supported feasibility models")
    for name in ("batch_size", "warmup_images", "panel_images", "panel_cycles", "threads"):
        value = config.get(name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(config.get("paired_rounds")) is not int or config["paired_rounds"] != 2:
        raise ValueError("this bounded protocol requires two paired rounds (AB/BA)")
    if config.get("device") != "cpu":
        raise ValueError("this feasibility protocol is CPU-only")
    if config["warmup_images"] > config["panel_images"]:
        raise ValueError("warmup_images must fit within the panel")
    if any(config[key] % config["batch_size"] for key in ("warmup_images", "panel_images")):
        raise ValueError("warmup and panel image counts must divide by batch_size")
    for name in ("start_temp_max", "cooldown_seconds", "cooldown_poll_seconds", "cooldown_timeout_seconds"):
        value = config.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if config["cooldown_poll_seconds"] <= 0 or config["cooldown_timeout_seconds"] <= 0:
        raise ValueError("cooldown polling and timeout must be positive")
    for name in ("protocol_id", "environment_label", "source_config"):
        if not isinstance(config.get(name), str) or not config[name].strip():
            raise ValueError(f"{name} must be a nonempty string")
    for name in ("settling_seconds", "observer_startup_seconds", "observer_stop_seconds", "worker_timeout_seconds"):
        value = config.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if config["settling_seconds"] < config["observer_startup_seconds"]:
        raise ValueError("settling allowance must cover observer startup timeout")
    if config["cooldown_seconds"] > config["cooldown_timeout_seconds"]:
        raise ValueError("minimum cooldown exceeds gate timeout")
    if config.get('post_settling_policy', 'abort') not in ('abort', 'bounded_wait'):
        raise ValueError('Unknown post-settling policy')
    attempts = []
    for round_index in range(1, 3):
        order = models if round_index == 1 else list(reversed(models))
        conditions = ["observer_off", "observer_on"] if round_index == 1 else ["observer_on", "observer_off"]
        for model in order:
            for condition in conditions:
                attempts.append({"sequence_index": len(attempts) + 1,
                                 "round": round_index, "pair_id": f"{model}-r{round_index}",
                                 "model": model, "condition": condition})
    return {"schema_version": "1.0", "result_type": "observer_pilot_plan",
            "status": "design_only", "execution_enabled": False,
            "blockers": [],
            "execution_command_available": True,
            "limitations": ["calibration scope unknown; no physical energy claim",
                            "observer overhead has not yet been evaluated"],
            "config": dict(config), "attempt_count": len(attempts), "schedule": attempts}

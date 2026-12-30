"""V2 summary additions; performance aggregates include completed runs only."""
from dataclasses import asdict
from pathlib import Path
import statistics
from typing import Any

from energy_benchmark.results.inference import CooldownRecord, InferenceResult, thermal_quality
from energy_benchmark.results.pilot import summarize_models


def range_summary(values: list[float | None]) -> dict[str, float | int | None]:
    present = [value for value in values if value is not None]
    return {"count": len(present), "mean": statistics.mean(present) if present else None,
            "min": min(present) if present else None, "max": max(present) if present else None}


def summarize_v2_campaign(
    runs: list[tuple[InferenceResult, Path]], attempts: list[dict[str, Any]],
    records: list[CooldownRecord | None],
) -> dict[str, Any]:
    """Completed-run thermal ranges and all-attempt cooldown/admission outcomes.

    Unknown temperature fails an enabled gate, but is not a known hot violation.
    Disabled gates and failures before gate execution are not evaluated.
    """
    temperatures = [thermal_quality(result.telemetry, None) for result, _ in runs]
    start = range_summary([item["temperature_before_warmup_c"] for item in temperatures])
    end = range_summary([item["temperature_after_measured_c"] for item in temperatures])
    gated = [record for record in records if record is not None and record.cooldown_threshold_c is not None]
    cooldowns = [{"run_id": attempt["run_id"], "sequence_index": attempt["sequence_index"],
                  "duration_s": record.cooldown_duration_actual_s if record else None}
                 for attempt, record in zip(attempts, records, strict=True)]
    return {
        "execution_order": attempts,
        "cooldown_times": cooldowns,
        "total_cooldown_time_s": sum(record.cooldown_duration_actual_s for record in records if record),
        "starting_temperature_c": start,
        "starting_temperature_spread_c": start["max"] - start["min"] if start["count"] else None,
        "ending_temperature_c": end,
        "threshold_success_count": sum(record.cooldown_threshold_met is True for record in gated),
        "threshold_failure_count": sum(record.cooldown_threshold_met is not True for record in gated),
        "threshold_unknown_count": sum(record.cooldown_threshold_met is None for record in gated),
        "threshold_not_evaluated_count": len(records) - len(gated),
    }


def summarize_v2_models(runs: list[tuple[InferenceResult, Path]]) -> dict[str, Any]:
    summary = summarize_models(runs)
    by_id = {result.run_id: result for result, _ in runs}
    for model in summary.values():
        for repeat in model["repeats"]:
            result = by_id[repeat["run_id"]]
            repeat.update(thermal_quality(result.telemetry, result.cooldown.cooldown_threshold_c))
            repeat.update(asdict(result.cooldown))
            repeat["round"] = result.runtime_metadata.execution_round
            repeat["sequence_index"] = result.runtime_metadata.sequence_index
        repeats = model["repeats"]
        model["repeat_mean_latency_ms"] = [item["statistics"]["mean_latency_ms"] for item in repeats]
        for name, field in (
            ("start_temperature_c", "temperature_before_warmup_c"),
            ("after_warmup_temperature_c", "temperature_after_warmup_c"),
            ("end_temperature_c", "temperature_after_measured_c"),
            ("cooldown_duration_actual_s", "cooldown_duration_actual_s"),
            ("warmup_temperature_delta_c", "warmup_temperature_delta_c"),
            ("measured_temperature_delta_c", "measured_temperature_delta_c"),
            ("total_temperature_delta_c", "total_temperature_delta_c"),
        ):
            model[name] = range_summary([item[field] for item in repeats])
        model["execution_order"] = [{key: item[key] for key in ("round", "sequence_index", "repeat_index", "run_id")}
                                    for item in repeats]
    return summary

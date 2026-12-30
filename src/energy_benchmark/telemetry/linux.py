"""Small Linux text parsers; no file access, dependencies or host assumptions."""
import re
from dataclasses import dataclass


def integer(text: str) -> int:
    value = text.strip()
    if not re.fullmatch(r"-?[0-9]+", value):
        raise ValueError("expected an integer")
    return int(value)


def temperature_c(text: str) -> float:
    # Linux thermal-zone temp ABI is always millidegrees, not magnitude-based.
    value = integer(text) / 1000
    if not -273.15 <= value <= 1000:
        raise ValueError("temperature outside physical sensor range")
    return value


def frequency_hz(text: str) -> int:
    value = integer(text)
    if value <= 0:
        raise ValueError("frequency must be positive kHz")
    return value * 1000


def governor(text: str) -> str:
    value = text.strip()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
        raise ValueError("expected one governor name")
    return value


def cpu_times(text: str) -> tuple[int, ...]:
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0] == "cpu":
            if len(fields) < 5:
                raise ValueError("aggregate cpu row is incomplete")
            values = tuple(integer(item) for item in fields[1:9])
            if any(value < 0 for value in values):
                raise ValueError("negative CPU counter")
            # guest and guest_nice already appear in user/nice: exclude them.
            return values + (0,) * (8 - len(values))
    raise ValueError("aggregate cpu row missing")


def cpu_utilization(previous: tuple[int, ...], current: tuple[int, ...]) -> float:
    deltas = tuple(after - before for before, after in zip(previous, current, strict=True))
    if any(delta < 0 for delta in deltas):
        raise ValueError("CPU counters decreased; baseline reset (including possible iowait regression)")
    total = sum(deltas)
    if total <= 0:
        raise ValueError("CPU counters have not advanced")
    idle = deltas[3] + deltas[4]  # idle + iowait are not CPU execution.
    return 100.0 * (total - idle) / total


@dataclass(frozen=True)
class Memory:
    total_bytes: int
    available_bytes: int

    @property
    def used_bytes(self) -> int:
        return self.total_bytes - self.available_bytes

    @property
    def usage_percent(self) -> float:
        return 100.0 * self.used_bytes / self.total_bytes


def memory(text: str) -> Memory:
    values: dict[str, int] = {}
    for line in text.splitlines():
        key, separator, raw = line.partition(":")
        if separator and key in ("MemTotal", "MemAvailable"):
            fields = raw.split()
            if key in values or len(fields) != 2 or fields[1] != "kB":
                raise ValueError(f"invalid {key} entry")
            values[key] = integer(fields[0]) * 1024
    if set(values) != {"MemTotal", "MemAvailable"}:
        raise ValueError("MemTotal or MemAvailable missing; no MemFree substitution")
    total, available = values["MemTotal"], values["MemAvailable"]
    if total <= 0 or not 0 <= available <= total:
        raise ValueError("inconsistent memory counters")
    return Memory(total, available)

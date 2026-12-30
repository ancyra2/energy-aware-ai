"""Static Linux metadata collection, separate from dynamic telemetry sampling."""
from collections.abc import Callable
from dataclasses import dataclass, field
import logging
from pathlib import Path
import platform
import re
import shlex

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SystemInfo:
    os: str | None
    os_version: str | None
    kernel: str
    architecture: str
    cpu_model: str | None
    logical_cpu_count: int | None
    physical_core_count: int | None
    python_version: str
    hostname: str | None = None
    unavailable_reasons: dict[str, str] = field(default_factory=dict)


def _cpu_records(text: str) -> list[dict[str, str]]:
    return [
        {key.strip(): value.strip() for line in block.splitlines()
         for key, separator, value in [line.partition(":")] if separator}
        for block in re.split(r"\n\s*\n", text.strip()) if block.strip()
    ]


def _cpu_model(records: list[dict[str, str]]) -> str | None:
    models: set[str] = set()
    for record in records:
        if record.get("model name"):
            models.add(record["model name"])
        elif "CPU implementer" in record and "CPU part" in record:
            try:
                implementer = int(record["CPU implementer"], 0)
                part = int(record["CPU part"], 0)
            except ValueError:
                continue
            # ARM implementer + part IDs; never infer the CPU from board name.
            # Reference: util-linux sys-utils/lscpu-arm.c.
            models.add("Cortex-A76" if (implementer, part) == (0x41, 0xD0B)
                       else f"ARM implementer {implementer:#x}, part {part:#x}")
        elif record.get("Processor"):
            models.add(record["Processor"])
    return "; ".join(sorted(models)) or None


class SystemInfoCollector:
    """No shell commands; root/uname/version are injectable for fixture tests."""

    def __init__(
        self, root: Path = Path("/"), *,
        uname: Callable[[], platform.uname_result] = platform.uname,
        python_version: Callable[[], str] = platform.python_version,
    ) -> None:
        self._root = root
        self._uname = uname
        self._python_version = python_version

    def _text(self, relative: str) -> str | None:
        try:
            return (self._root / relative).read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            logger.debug("System metadata %s unavailable: %s", relative, exc)
            return None

    def _os_release(self) -> dict[str, str]:
        text = self._text("etc/os-release")
        if text is None:
            text = self._text("usr/lib/os-release")
        values: dict[str, str] = {}
        for line in (text or "").splitlines():
            key, separator, value = line.partition("=")
            if not separator or key not in ("NAME", "VERSION_ID", "VERSION"):
                continue
            try:
                parts = shlex.split(value, comments=True)
            except ValueError:
                continue
            if len(parts) == 1:
                values[key] = parts[0]
        return values

    def _physical_cores(self, cpu_ids: list[int]) -> int | None:
        pairs = set()
        for cpu_id in cpu_ids:
            base = f"sys/devices/system/cpu/cpu{cpu_id}/topology"
            package = self._text(f"{base}/physical_package_id")
            core = self._text(f"{base}/core_id")
            try:
                if package is None or core is None:
                    return None
                pair = (int(package.strip()), int(core.strip()))
                if min(pair) < 0:
                    return None
                pairs.add(pair)
            except ValueError:
                return None
        return len(pairs) or None

    def collect(self, *, include_hostname: bool = False) -> SystemInfo:
        uname = self._uname()
        release = self._os_release()
        records = _cpu_records(self._text("proc/cpuinfo") or "")
        # /proc/cpuinfo enumerates visible online logical CPUs. Do not infer
        # physical cores from the logical count (SMT exists on future hosts).
        cpu_ids = sorted({int(record["processor"]) for record in records
                          if record.get("processor", "").isdigit()})
        model = _cpu_model(records)
        physical = self._physical_cores(cpu_ids)
        values = {
            "os": release.get("NAME"),
            "os_version": release.get("VERSION") or release.get("VERSION_ID"),
            "cpu_model": model,
            "logical_cpu_count": len(cpu_ids) or None,
            "physical_core_count": physical,
        }
        reasons = {
            key: "Source missing, unreadable or malformed: " + source
            for key, source in (
                ("os", "/etc/os-release or /usr/lib/os-release"),
                ("os_version", "/etc/os-release or /usr/lib/os-release"),
                ("cpu_model", "/proc/cpuinfo model name or ARM identifiers"),
                ("logical_cpu_count", "/proc/cpuinfo processor entries"),
                ("physical_core_count", "complete sysfs package/core topology for visible logical CPUs"),
            ) if values[key] is None
        }
        return SystemInfo(
            os=release.get("NAME"), os_version=release.get("VERSION") or release.get("VERSION_ID"),
            kernel=uname.release, architecture=uname.machine,
            cpu_model=model, logical_cpu_count=len(cpu_ids) or None,
            physical_core_count=physical, python_version=self._python_version(),
            hostname=uname.node if include_hostname else None,
            unavailable_reasons=reasons,
        )

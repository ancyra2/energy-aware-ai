"""Read-only stable environment capture for registered Pi campaign stages.

No model/framework import, observer launch, process inventory, dynamic telemetry
or system-setting change. Manual case/cooling/application context is separate.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, is_dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

from energy_benchmark.telemetry.linux import governor
from energy_benchmark.telemetry.system_info import SystemInfoCollector

DEPENDENCIES = ('torch', 'torchvision', 'numpy', 'Pillow', 'PyYAML')
SYSTEM_FIELDS = ('os', 'os_version', 'kernel', 'architecture', 'cpu_model',
                 'logical_cpu_count', 'physical_core_count', 'python_version')
SIGNATURE_FIELDS = frozenset({'system', 'dependencies', 'python_executable', 'online_cpu_ids',
                              'cpu_governors', 'board_model', 'libc', 'observer'})


def _digest(value: Any) -> str:
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    except (TypeError, ValueError) as error:
        raise ValueError('Environment signature must contain finite JSON values') from error
    return hashlib.sha256(encoded).hexdigest()


def _sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _online_cpus(text: str) -> list[int]:
    value = text.strip()
    if not re.fullmatch(r'\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*', value):
        raise ValueError('Malformed sysfs online CPU list')
    ids: set[int] = set()
    for part in value.split(','):
        bounds = part.split('-')
        first = int(bounds[0])
        last = int(bounds[-1])
        if first > last or last > 4095:
            raise ValueError('Invalid sysfs online CPU range')
        current = set(range(first, last + 1))
        if ids & current:
            raise ValueError('Duplicate sysfs online CPU identifier')
        ids.update(current)
    return sorted(ids)


def capture_environment(
    *, observer_binary_sha256: str | None, observer_lock_sha256: str | None,
    root: Path = Path('/'), system_collector: Any | None = None,
    distribution_version: Callable[[str], str] = importlib.metadata.version,
    python_executable: str | Path = sys.executable,
    libc_version: str | Callable[[], str | None] | None = None,
) -> dict[str, Any]:
    """Collect a deterministic signature; unavailable observations stay null.

    Observer hashes are supplied from the separately verified plan/files; this
    function does not claim to have rehashed or launched that observer. Injectable
    roots/readers support fixtures without touching live hardware interfaces.
    """
    root = Path(root)
    reasons: dict[str, str] = {}
    info = (system_collector or SystemInfoCollector(root)).collect()
    observed = asdict(info) if is_dataclass(info) else info
    if not isinstance(observed, dict):
        raise ValueError('SystemInfo collector must return recorded metadata')
    system = {key: observed.get(key) for key in SYSTEM_FIELDS}
    for key, value in system.items():
        if value is None:
            reasons[f'system.{key}'] = observed.get('unavailable_reasons', {}).get(
                key, 'SystemInfo source missing, unreadable or malformed')
    dependencies = {}
    for package in DEPENDENCIES:
        try:
            value = distribution_version(package)
            if not isinstance(value, str) or not value.strip():
                raise ValueError('Empty or invalid distribution version')
            dependencies[package] = value
        except (importlib.metadata.PackageNotFoundError, OSError, ValueError) as error:
            dependencies[package] = None
            reasons[f'dependencies.{package}'] = f'Distribution metadata unavailable: {type(error).__name__}'
    executable = {'requested_path': str(Path(python_executable).absolute()),
                  'resolved_path': None, 'sha256': None}
    try:
        path = Path(python_executable).resolve(strict=True)
        executable['resolved_path'] = str(path)
        with path.open('rb') as stream:
            executable['sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    except (OSError, ValueError) as error:
        reasons['python_executable'] = f'Python executable identity unavailable: {type(error).__name__}'
    try:
        online = _online_cpus((root / 'sys/devices/system/cpu/online').read_text(encoding='utf-8'))
    except (OSError, UnicodeError, ValueError) as error:
        online = None
        reasons['online_cpu_ids'] = f'Online CPU list unavailable: {type(error).__name__}'
    governors = {}
    for cpu in online or []:
        key = f'cpu{cpu}'
        try:
            governors[key] = governor((root / f'sys/devices/system/cpu/{key}/cpufreq/scaling_governor')
                                      .read_text(encoding='utf-8'))
        except (OSError, UnicodeError, ValueError) as error:
            governors[key] = None
            reasons[f'cpu_governors.{key}'] = f'Governor observation unavailable: {type(error).__name__}'
    board = None
    for source in ('proc/device-tree/model', 'sys/firmware/devicetree/base/model'):
        try:
            value = (root / source).read_text(encoding='utf-8').strip('\x00\n ')
            if value and '\x00' not in value:
                board = value
                break
        except (OSError, UnicodeError):
            continue
    if board is None:
        reasons['board_model'] = 'Device-tree model missing, unreadable or malformed'
    try:
        libc = (libc_version() if callable(libc_version) else libc_version
                if libc_version is not None else os.confstr('CS_GNU_LIBC_VERSION'))
        if not isinstance(libc, str) or not re.fullmatch(r'glibc \d+(?:\.\d+)+', libc):
            raise ValueError('glibc runtime version unavailable or malformed')
    except (OSError, ValueError) as error:
        libc = None
        reasons['libc'] = f'glibc runtime version unavailable: {type(error).__name__}'
    observer = {'binary_sha256': observer_binary_sha256, 'lock_sha256': observer_lock_sha256}
    for key, value in observer.items():
        if value is None:
            reasons[f'observer.{key}'] = 'Hash not supplied from the separately verified campaign inputs'
        elif not _sha256(value):
            raise ValueError(f'Invalid observer {key}')
    signature = {'system': system, 'dependencies': dependencies, 'python_executable': executable,
                 'online_cpu_ids': online, 'cpu_governors': governors,
                 'board_model': board, 'libc': libc, 'observer': observer}
    return {'schema_version': '1.0', 'result_type': 'readonly_environment_snapshot',
            'signature': signature, 'signature_sha256': _digest(signature),
            'unavailable_reasons': reasons,
            'notice': 'Read-only stable observations; no current thermal/frequency/utilization '
                      'or application-state verification. Observer hashes are supplied references.'}


def _check_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    if (not isinstance(snapshot, dict) or snapshot.get('schema_version') != '1.0'
            or snapshot.get('result_type') != 'readonly_environment_snapshot'):
        raise ValueError('Unsupported environment snapshot contract')
    signature = snapshot.get('signature')
    if not isinstance(signature, dict) or set(signature) != SIGNATURE_FIELDS:
        raise ValueError('Environment signature must contain exactly the stable registered fields')
    if snapshot.get('signature_sha256') != _digest(signature):
        raise ValueError('Environment signature hash mismatch')
    if not isinstance(snapshot.get('unavailable_reasons'), dict):
        raise ValueError('Environment unavailable reasons are missing')
    return signature


def validate_environment(snapshot: dict[str, Any], *, require_pi: bool = True) -> None:
    """Fail closed for a requested registered Pi5 stage; never tune the host."""
    signature = _check_snapshot(snapshot)
    if type(require_pi) is not bool:
        raise ValueError('require_pi must be boolean')
    if not require_pi:
        return
    failures = []
    system = signature['system']
    if not isinstance(system, dict) or set(system) != set(SYSTEM_FIELDS):
        raise ValueError('Stable SystemInfo fields are incomplete')
    for key in ('os', 'os_version', 'kernel', 'architecture', 'cpu_model', 'python_version'):
        if not isinstance(system[key], str) or not system[key].strip():
            failures.append(f'system.{key} is unavailable')
    for key, expected in [('architecture', 'aarch64'), ('cpu_model', 'Cortex-A76'),
                          ('logical_cpu_count', 4), ('physical_core_count', 4)]:
        if system[key] != expected or (isinstance(expected, int) and type(system[key]) is not int):
            failures.append(f'system.{key} must be observed as {expected!r}')
    if signature['online_cpu_ids'] != [0, 1, 2, 3] or any(type(cpu) is not int for cpu in signature['online_cpu_ids'] or []):
        failures.append('online_cpu_ids must be the observed four Pi CPUs [0, 1, 2, 3]')
    governors = signature['cpu_governors']
    if not isinstance(governors, dict) or set(governors) != {'cpu0', 'cpu1', 'cpu2', 'cpu3'}:
        failures.append('cpu_governors must cover every online Pi CPU')
    else:
        for key, value in governors.items():
            try:
                if not isinstance(value, str) or governor(value) != value:
                    raise ValueError('Governor unavailable or malformed')
            except ValueError:
                failures.append(f'cpu_governors.{key} is unavailable or malformed')
    dependencies = signature['dependencies']
    if not isinstance(dependencies, dict) or set(dependencies) != set(DEPENDENCIES):
        failures.append('Required dependency distribution metadata is incomplete')
    else:
        failures.extend(f'dependencies.{key} is unavailable' for key, value in dependencies.items()
                        if not isinstance(value, str) or not value.strip())
    executable = signature['python_executable']
    if (not isinstance(executable, dict) or set(executable) != {'requested_path', 'resolved_path', 'sha256'}
            or any(not isinstance(executable[key], str) or not Path(executable[key]).is_absolute()
                   for key in ('requested_path', 'resolved_path')) or not _sha256(executable['sha256'])):
        failures.append('Python executable identity is unavailable or malformed')
    board = signature['board_model']
    if not isinstance(board, str) or not board.startswith('Raspberry Pi 5 Model B'):
        failures.append('board_model must identify an observed Raspberry Pi 5 Model B')
    libc = signature['libc']
    if not isinstance(libc, str) or not re.fullmatch(r'glibc \d+(?:\.\d+)+', libc):
        failures.append('libc must identify the observed glibc runtime version')
    observer = signature['observer']
    if (not isinstance(observer, dict) or set(observer) != {'binary_sha256', 'lock_sha256'}
            or not all(_sha256(value) for value in observer.values())):
        failures.append('Observer binary/lock hash references are unavailable or malformed')
    if failures:
        raise ValueError('Registered Pi environment unavailable/incompatible: ' + '; '.join(failures))


def compare_environments(expected: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Compare exact stable values only; diagnostic reasons/context are separate."""
    left, right = _check_snapshot(expected), _check_snapshot(current)
    differences = []

    def compare(before: Any, after: Any, path: str) -> None:
        if isinstance(before, dict) and isinstance(after, dict):
            for key in sorted(set(before) | set(after)):
                child = f'{path}.{key}' if path else key
                if key not in before or key not in after:
                    differences.append({'field': child, 'expected': before.get(key), 'current': after.get(key),
                                        'reason': 'Stable environment field was added or removed'})
                else:
                    compare(before[key], after[key], child)
        elif type(before) is not type(after) or before != after:
            differences.append({'field': path, 'expected': before, 'current': after,
                                'reason': 'Stable environment value changed from the registered signature'})

    compare(left, right, '')
    return {'matches': not differences, 'differences': differences,
            'expected_signature_sha256': expected['signature_sha256'],
            'current_signature_sha256': current['signature_sha256']}


def assert_environment_unchanged(expected: dict[str, Any], current: dict[str, Any]) -> None:
    """Use immediately before the next worker; a difference stops the stage."""
    validate_environment(expected)
    validate_environment(current)
    comparison = compare_environments(expected, current)
    if not comparison['matches']:
        raise ValueError('Registered environment changed before worker: '
                         + json.dumps(comparison['differences'], sort_keys=True, allow_nan=False))

"""Read-only Linux sysfs inventory, not a measurement backend or power estimator.

Print JSON to stdout; caller chooses an output file. No writes to sysfs, device
access, package imports, privilege changes or workload execution.
"""
import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import platform
import re


def inventory(sys_root: Path) -> dict:
    """Inventory selected standard interfaces; missing is distinct from unreadable."""
    roots = ('class/powercap', 'class/hwmon', 'class/power_supply', 'bus/iio/devices')
    result = {}
    for relative in roots:
        root = sys_root / relative
        section = {'path': str(root), 'status': 'available', 'reason': None, 'devices': []}
        result[relative] = section
        try:
            devices = sorted(root.iterdir())
        except OSError as exc:
            section.update(status='missing' if isinstance(exc, FileNotFoundError) else 'unreadable',
                           reason=f'{type(exc).__name__}: {exc}')
            continue
        # powercap class entries normally expose registered zones, including subzones.
        # Do not recursively follow device/subsystem links or vendor-specific trees.
        for device in devices:
            item = {'path': str(device), 'name': None, 'entries': [], 'candidates': [], 'errors': []}
            section['devices'].append(item)
            try:
                children = sorted(device.iterdir())
                item['entries'] = [p.name for p in children]
            except OSError as exc:
                item['errors'].append(f'{type(exc).__name__}: {exc}')
                continue
            for child in children:
                if child.name == 'name':
                    try:
                        item['name'] = child.read_text().strip()
                    except OSError as exc:
                        item['errors'].append(f'name: {type(exc).__name__}: {exc}')
                candidate = (child.name in ('energy_uj','energy_now','power_now','current_now','voltage_now')
                             or re.fullmatch(r'(energy|power|curr|in)\d+_(input|average)',child.name)
                             or re.fullmatch(r'in_(power|current|voltage).*_(raw|input)',child.name))
                if candidate:
                    observation = {'file': child.name, 'readable': False, 'raw_text': None, 'reason': None}
                    try:
                        observation.update(readable=True, raw_text=child.read_text().strip())
                    except OSError as exc:
                        observation['reason'] = f'{type(exc).__name__}: {exc}'
                    item['candidates'].append(observation)
    return {'schema_version': '1.0', 'result_type': 'linux_energy_source_inventory',
            'captured_at_utc': datetime.now(UTC).isoformat(), 'sys_root': str(sys_root),
            'interfaces': result,
            'notes': ['Inventory only; candidate values are unconverted native text, not validated energy.',
                      'Voltage alone cannot establish power or energy; no derived values are calculated.',
                      'A directory named power is not itself evidence of a power sensor.',
                      'No vendor commands, device nodes, recursive sysfs traversal or estimator packages queried.',
                      'Absence is limited to the listed interfaces and currently exposed kernel configuration.']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sys-root', type=Path, default=Path('/sys'), help='Alternative fixture sysfs root')
    args = parser.parse_args()
    result = inventory(args.sys_root)
    result['execution_host'] = {'architecture': platform.machine(), 'kernel': platform.release(),
                                'python_version': platform.python_version()}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

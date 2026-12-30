"""Injectable environment fixtures; no live sysfs changes or model imports."""
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from energy_benchmark.benchmark.environment import (
    DEPENDENCIES, assert_environment_unchanged, capture_environment,
    compare_environments, validate_environment,
)
from energy_benchmark.telemetry.system_info import SystemInfoCollector


def resign(snapshot):
    encoded = json.dumps(snapshot['signature'], sort_keys=True, separators=(',', ':'),
                         allow_nan=False).encode()
    snapshot['signature_sha256'] = hashlib.sha256(encoded).hexdigest()


class V4EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.write('etc/os-release', 'NAME="Ubuntu"\nVERSION="26.04.1 LTS"\n')
        self.write('proc/cpuinfo', '\n\n'.join(
            f'processor: {cpu}\nCPU implementer: 0x41\nCPU part: 0xd0b' for cpu in range(4)))
        self.write('sys/devices/system/cpu/online', '0-3\n')
        for cpu in range(4):
            self.write(f'sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id', '0\n')
            self.write(f'sys/devices/system/cpu/cpu{cpu}/topology/core_id', f'{cpu}\n')
            self.write(f'sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor', 'ondemand\n')
        self.write('proc/device-tree/model', 'Raspberry Pi 5 Model B Rev 1.0\x00')
        self.write('bin/python-real', 'fixture executable bytes')
        self.executable = self.root / 'venv/bin/python'
        self.executable.parent.mkdir(parents=True)
        self.executable.symlink_to(self.root / 'bin/python-real')
        self.kernel = 'fixture-kernel-raspi'
        self.collector = SystemInfoCollector(
            self.root,
            uname=lambda: platform.uname_result('Linux', 'fixture-host', self.kernel, 'fixture', 'aarch64'),
            python_version=lambda: '3.14.4',
        )
        self.versions = {'torch': '2.14.0+cpu', 'torchvision': '0.29.0+cpu',
                         'numpy': 'fixture-numpy-version', 'Pillow': '12.3.0', 'PyYAML': '6.0.3'}

    def write(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)

    def capture(self, **kwargs):
        return capture_environment(**{
            'root': self.root, 'system_collector': self.collector,
            'distribution_version': self.versions.__getitem__, 'python_executable': self.executable,
            'libc_version': 'glibc 2.43', 'observer_binary_sha256': 'a' * 64,
            'observer_lock_sha256': 'b' * 64, **kwargs,
        })

    def test_complete_deterministic_readonly_signature(self):
        before = {str(path): path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        first = self.capture()
        second = self.capture()
        validate_environment(first)
        assert_environment_unchanged(first, second)
        self.assertEqual(first, second)
        self.assertEqual(first['unavailable_reasons'], {})
        signature = first['signature']
        self.assertEqual(signature['system']['cpu_model'], 'Cortex-A76')
        self.assertEqual(signature['system']['logical_cpu_count'], 4)
        self.assertEqual(signature['system']['physical_core_count'], 4)
        self.assertEqual(signature['online_cpu_ids'], [0, 1, 2, 3])
        self.assertEqual(signature['cpu_governors'], {f'cpu{cpu}': 'ondemand' for cpu in range(4)})
        self.assertEqual(signature['dependencies'], self.versions)
        self.assertEqual(signature['python_executable']['requested_path'], str(self.executable))
        self.assertEqual(signature['python_executable']['resolved_path'], str(self.root / 'bin/python-real'))
        self.assertEqual(signature['python_executable']['sha256'],
                         hashlib.sha256(b'fixture executable bytes').hexdigest())
        self.assertEqual(before, {str(path): path.read_bytes() for path in self.root.rglob('*') if path.is_file()})

    def test_dynamic_observations_hostname_and_manual_context_do_not_change_signature(self):
        first = self.capture()
        self.write('sys/class/thermal/thermal_zone0/temp', '57000')
        self.write('sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq', '2400000')
        self.write('proc/stat', 'cpu 100 0 100 100\n')
        self.write('proc/meminfo', 'MemFree: 123 kB\n')
        self.write('proc/123/comm', 'fixture-application\n')
        current = self.capture()
        current['captured_at_utc'] = 'fixture timestamp'
        current['manual_context'] = {'ambient_temperature_c': None, 'apps_closed': True}
        self.assertEqual(first['signature_sha256'], current['signature_sha256'])
        self.assertEqual(first['signature'], current['signature'])
        self.assertNotIn('hostname', current['signature']['system'])
        self.assertTrue(compare_environments(first, current)['matches'])

    def test_exact_kernel_dependency_governor_executable_and_observer_changes_are_reported(self):
        first = self.capture()
        self.kernel = 'different-kernel'
        self.versions['torchvision'] = 'different-vision-version'
        self.write('sys/devices/system/cpu/cpu2/cpufreq/scaling_governor', 'performance\n')
        self.write('bin/python-real', 'changed fixture executable')
        current = self.capture(observer_lock_sha256='c' * 64)
        comparison = compare_environments(first, current)
        self.assertFalse(comparison['matches'])
        self.assertEqual({entry['field'] for entry in comparison['differences']},
                         {'system.kernel', 'dependencies.torchvision', 'cpu_governors.cpu2',
                          'python_executable.sha256', 'observer.lock_sha256'})
        self.assertTrue(all(entry['reason'] for entry in comparison['differences']))
        with self.assertRaisesRegex(ValueError, 'Registered environment changed before worker.*system.kernel'):
            assert_environment_unchanged(first, current)

    def test_missing_dependency_stays_null_and_blocks_requested_pi_stage(self):
        seen = []
        def version(package):
            seen.append(package)
            if package == 'torchvision':
                raise importlib.metadata.PackageNotFoundError(package)
            return self.versions[package]
        snapshot = self.capture(distribution_version=version)
        self.assertEqual(tuple(seen), DEPENDENCIES)
        self.assertIsNone(snapshot['signature']['dependencies']['torchvision'])
        self.assertIn('dependencies.torchvision', snapshot['unavailable_reasons'])
        with self.assertRaisesRegex(ValueError, 'dependencies.torchvision'):
            validate_environment(snapshot)

    def test_missing_cpu_model_and_core_counts_are_not_inferred_from_board(self):
        (self.root / 'proc/cpuinfo').unlink()
        snapshot = self.capture()
        for key in ('cpu_model', 'logical_cpu_count', 'physical_core_count'):
            self.assertIsNone(snapshot['signature']['system'][key])
            self.assertIn(f'system.{key}', snapshot['unavailable_reasons'])
        with self.assertRaisesRegex(ValueError, 'system.cpu_model'):
            validate_environment(snapshot)

    def test_each_online_cpu_requires_a_governor_observation(self):
        path = self.root / 'sys/devices/system/cpu/cpu3/cpufreq/scaling_governor'
        path.unlink()
        snapshot = self.capture()
        self.assertIsNone(snapshot['signature']['cpu_governors']['cpu3'])
        self.assertIn('cpu_governors.cpu3', snapshot['unavailable_reasons'])
        with self.assertRaisesRegex(ValueError, 'cpu_governors.cpu3'):
            validate_environment(snapshot)
        self.write(str(path.relative_to(self.root)), 'two governors\n')
        malformed = self.capture()
        self.assertIsNone(malformed['signature']['cpu_governors']['cpu3'])

    def test_online_cpu_parsing_never_fills_missing_or_malformed_information(self):
        for text in ('', '3-0', '0-2,2-3', '0-100000000', '0 1 2 3'):
            self.write('sys/devices/system/cpu/online', text)
            snapshot = self.capture()
            with self.subTest(text=text):
                self.assertIsNone(snapshot['signature']['online_cpu_ids'])
                self.assertEqual(snapshot['signature']['cpu_governors'], {})
                self.assertIn('online_cpu_ids', snapshot['unavailable_reasons'])
                with self.assertRaises(ValueError):
                    validate_environment(snapshot)
        self.write('sys/devices/system/cpu/online', '2-3,0,1\n')
        self.assertEqual(self.capture()['signature']['online_cpu_ids'], [0, 1, 2, 3])

    def test_board_fallback_and_unavailable_libc_keep_explicit_reasons(self):
        (self.root / 'proc/device-tree/model').unlink()
        self.write('sys/firmware/devicetree/base/model', 'Raspberry Pi 5 Model B Rev 1.0\x00')
        snapshot = self.capture(libc_version=lambda: None)
        self.assertEqual(snapshot['signature']['board_model'], 'Raspberry Pi 5 Model B Rev 1.0')
        self.assertIsNone(snapshot['signature']['libc'])
        self.assertIn('libc', snapshot['unavailable_reasons'])
        # The stable signature must have an observed libc; the release-specific
        # minimum version is also checked by the existing observer preflight.
        with self.assertRaisesRegex(ValueError, 'libc'):
            validate_environment(snapshot)
        (self.root / 'sys/firmware/devicetree/base/model').unlink()
        unavailable = self.capture()
        self.assertIsNone(unavailable['signature']['board_model'])
        self.assertIn('board_model', unavailable['unavailable_reasons'])
        validate_environment(unavailable, require_pi=False)
        with self.assertRaisesRegex(ValueError, 'board_model'):
            validate_environment(unavailable)

    def test_python_executable_identity_and_observer_hashes_are_required(self):
        snapshot = self.capture(python_executable=self.root / 'absent', observer_binary_sha256=None)
        self.assertIsNone(snapshot['signature']['python_executable']['sha256'])
        self.assertIsNone(snapshot['signature']['observer']['binary_sha256'])
        self.assertIn('python_executable', snapshot['unavailable_reasons'])
        self.assertIn('observer.binary_sha256', snapshot['unavailable_reasons'])
        with self.assertRaisesRegex(ValueError, 'Python executable identity'):
            validate_environment(snapshot)
        with self.assertRaisesRegex(ValueError, 'Invalid observer lock_sha256'):
            self.capture(observer_lock_sha256='invalid')

    def test_wrong_pi_identity_incomplete_topology_and_hash_tampering_fail_closed(self):
        valid = self.capture()
        for field, value in [('architecture', 'x86_64'), ('cpu_model', 'Cortex-A53'),
                             ('logical_cpu_count', 8), ('physical_core_count', 3),
                             ('logical_cpu_count', True)]:
            snapshot = deepcopy(valid)
            snapshot['signature']['system'][field] = value
            resign(snapshot)
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_environment(snapshot)
        snapshot = deepcopy(valid)
        snapshot['signature']['system']['kernel'] = 'changed without new hash'
        with self.assertRaisesRegex(ValueError, 'signature hash mismatch'):
            compare_environments(valid, snapshot)
        snapshot = deepcopy(valid)
        snapshot['signature']['cpu_temperature_c'] = 50
        resign(snapshot)
        with self.assertRaisesRegex(ValueError, 'exactly the stable registered fields'):
            validate_environment(snapshot)
        self.write('sys/devices/system/cpu/cpu3/topology/core_id', '0\n')
        with self.assertRaisesRegex(ValueError, 'physical_core_count'):
            validate_environment(self.capture())

    def test_new_stable_fields_and_type_changes_have_exact_comparison_reasons(self):
        valid = self.capture()
        changed = deepcopy(valid)
        changed['signature']['cpu_governors']['cpu4'] = 'ondemand'
        changed['signature']['system']['physical_core_count'] = 4.0
        resign(changed)
        result = compare_environments(valid, changed)
        reasons = {entry['field']: entry['reason'] for entry in result['differences']}
        self.assertIn('added or removed', reasons['cpu_governors.cpu4'])
        self.assertIn('value changed', reasons['system.physical_core_count'])

    def test_numpy_version_drift_and_malformed_libc_block_the_gate(self):
        valid = self.capture()
        self.versions['numpy'] = 'changed-numpy-version'
        with self.assertRaisesRegex(ValueError, 'dependencies.numpy'):
            assert_environment_unchanged(valid, self.capture())
        malformed = deepcopy(valid)
        malformed['signature']['libc'] = 'unknown runtime'
        resign(malformed)
        with self.assertRaisesRegex(ValueError, 'libc'):
            validate_environment(malformed)

    def test_import_and_distribution_metadata_do_not_import_frameworks(self):
        code = ('import sys; from energy_benchmark.benchmark import environment; '
                'environment.importlib.metadata.version("torch"); '
                'environment.importlib.metadata.version("torchvision"); '
                'assert "torch" not in sys.modules and "torchvision" not in sys.modules')
        subprocess.run([sys.executable, '-c', code], check=True, capture_output=True)


if __name__ == '__main__':
    unittest.main()

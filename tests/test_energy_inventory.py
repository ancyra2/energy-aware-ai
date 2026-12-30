"""Filesystem fixtures only; never reads host sysfs."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('energy_inventory', Path(__file__).resolve().parents[1]/'scripts/audit_energy_sources.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class EnergyInventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_missing_and_empty_interfaces(self):
        (self.root/'class/hwmon').mkdir(parents=True)
        result = module.inventory(self.root)['interfaces']
        self.assertEqual(result['class/powercap']['status'], 'missing')
        self.assertEqual(result['class/hwmon']['status'], 'available')
        self.assertEqual(result['class/hwmon']['devices'], [])

    def test_voltage_only_and_power_directory_not_energy(self):
        device = self.root/'class/hwmon/hwmon0'
        device.mkdir(parents=True)
        (device/'name').write_text('fixture_adc')
        (device/'in1_input').write_text('1234\n')
        (device/'power').mkdir()
        result = module.inventory(self.root)['interfaces']['class/hwmon']['devices'][0]
        self.assertEqual(result['name'], 'fixture_adc')
        self.assertEqual([c['file'] for c in result['candidates']], ['in1_input'])
        self.assertEqual(result['candidates'][0]['raw_text'], '1234')
        self.assertEqual((device/'in1_input').read_text(), '1234\n')

    def test_native_counter_not_interpreted(self):
        device = self.root/'class/powercap'/('intel-rapl-0' if Path('C:/').is_absolute() else 'intel-rapl:0')
        device.mkdir(parents=True)
        (device/'energy_uj').write_text('12345')
        result = module.inventory(self.root)['interfaces']['class/powercap']['devices'][0]
        self.assertEqual(result['candidates'][0]['raw_text'], '12345')
        self.assertTrue(result['candidates'][0]['readable'])

    def test_permission_error_not_missing(self):
        original = Path.iterdir
        def denied(path):
            if path == self.root/'class/powercap':
                raise PermissionError('fixture denied')
            return original(path)
        with patch.object(Path,'iterdir',denied):
            result = module.inventory(self.root)['interfaces']['class/powercap']
        self.assertEqual(result['status'], 'unreadable')
        self.assertIn('PermissionError',result['reason'])

    def test_candidate_read_denied(self):
        device = self.root/'class/hwmon/hwmon0'
        device.mkdir(parents=True)
        (device/'power1_input').write_text('1')
        with patch.object(Path,'read_text',side_effect=PermissionError('fixture denied')):
            result = module.inventory(self.root)['interfaces']['class/hwmon']['devices'][0]
        candidate = result['candidates'][0]
        self.assertFalse(candidate['readable'])
        self.assertIsNone(candidate['raw_text'])
        self.assertIn('PermissionError',candidate['reason'])

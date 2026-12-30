"""PowerJoular lifecycle tests use fake processes, fake clocks and fixture CSVs."""
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import tempfile
import unittest

from energy_benchmark.measurement.observer import HEADER, Observer, digest, inspect_csv, preflight


def csv_text(rows=2):
    # Synthetic parser fixtures, not empirical data.
    return ','.join(HEADER) + '\n' + ''.join(f'2026-09-29 12:00:{i:02d},0.5,1,1,0\n' for i in range(rows))


class Process:
    def __init__(self, *, hang=0, code=None):
        self.returncode = code
        self.hang = hang
        self.actions = []

    def poll(self):
        return self.returncode

    def send_signal(self, value):
        self.actions.append('sigint')

    def terminate(self):
        self.actions.append('terminate')

    def kill(self):
        self.actions.append('kill')

    def wait(self, timeout):
        if self.hang:
            self.hang -= 1
            raise subprocess.TimeoutExpired('fixture', timeout)
        self.returncode = 0
        return 0


class ObserverTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.now = 0

    def sleep(self, duration):
        self.now += int(duration * 1e9)

    def make(self, process=None, *, write=True):
        process = process or Process()
        def launch(argv, **kwargs):
            self.assertFalse(kwargs['shell'])
            self.assertEqual(kwargs['env']['TZ'], 'UTC')
            self.assertTrue(kwargs['start_new_session'])
            kwargs['stdout'].write(b'Platform: rbp5b1.0-64\n')
            if write:
                Path(argv[-1]).write_text(csv_text())
            return process
        return Observer(self.root / 'fake', self.root / 'session', popen=launch,
                        monotonic_ns=lambda: self.now,
                        utc_now=lambda: datetime(2026, 9, 29, tzinfo=timezone.utc),
                        sleep=self.sleep, startup_seconds=1), process

    def test_lifecycle_and_timing_sidecar(self):
        observer, process = self.make()
        observer.start()
        observer.begin_measured()
        self.sleep(0.5)
        observer.end_measured()
        observer.close()
        observer.close()
        data = observer.sidecar(run_id='fixture', purpose='unit_test')
        self.assertEqual(data['status'], 'completed')
        self.assertEqual(process.actions, ['sigint'])
        self.assertEqual(data['events']['measured_end']['monotonic_before_ns'], 500000000)
        self.assertNotIn('energy_j', data)
        self.assertEqual(data['calibration_scope'], 'unknown')

    def test_startup_timeout_cleans_up(self):
        observer, process = self.make(write=False)
        with self.assertRaises(TimeoutError):
            observer.start()
        self.assertEqual(observer.state, 'closed')
        self.assertEqual(process.actions, ['sigint'])
        self.assertEqual(observer.sidecar(run_id='x', purpose='test')['status'], 'failed')

    def test_early_exit(self):
        observer, _ = self.make(Process(code=0))
        with self.assertRaises(RuntimeError):
            observer.start()
        self.assertEqual(observer.state, 'closed')

    def test_escalated_cleanup(self):
        observer, process = self.make(Process(hang=2))
        observer.start()
        observer.close()
        self.assertEqual(process.actions, ['sigint', 'terminate', 'kill'])
        self.assertEqual(observer.sidecar(run_id='x', purpose='test')['status'], 'failed')

    def test_transitions_rejected(self):
        observer, _ = self.make()
        with self.assertRaises(RuntimeError):
            observer.begin_measured()
        observer.start()
        with self.assertRaises(RuntimeError):
            observer.start()
        with self.assertRaises(RuntimeError):
            observer.end_measured()
        observer.close()

    def test_launch_error_closes_handles(self):
        observer, _ = self.make()
        def fail(*args, **kwargs):
            raise OSError('fixture launch failure')
        observer.popen = fail
        with self.assertRaises(OSError):
            observer.start()
        self.assertTrue(all(s.closed for s in observer.streams))

    def test_preserve_existing_directory(self):
        observer, _ = self.make()
        observer.directory.mkdir()
        marker = observer.directory / 'keep'
        marker.write_text('unchanged')
        with self.assertRaises(FileExistsError):
            observer.start()
        self.assertEqual(marker.read_text(), 'unchanged')

    def test_csv_valid_and_partial(self):
        path = self.root / 'rows.csv'
        path.write_text(csv_text() + '2026-09')
        self.assertEqual(inspect_csv(path)['rows'], 2)
        with self.assertRaises(ValueError):
            inspect_csv(path, final=True)

    def test_csv_invalid_values_header_and_clock(self):
        path = self.root / 'rows.csv'
        for data in (csv_text().replace('CPU Utilization', 'CPU Usage'),
                     csv_text().replace('0.5', 'NaN'), csv_text().replace('0.5', '-1'),
                     csv_text().replace('0.5', '1.5'),
                     csv_text().replace('12:00:01', '11:59:59')):
            with self.subTest(data=data):
                path.write_text(data)
                with self.assertRaises(ValueError):
                    inspect_csv(path, final=True)

    def test_duplicate_timestamp_reported(self):
        path = self.root / 'rows.csv'
        path.write_text(csv_text().replace('12:00:01', '12:00:00'))
        self.assertEqual(inspect_csv(path)['duplicate_timestamps'], 1)

    def test_hash_platform_libc_and_existing_process(self):
        binary = self.root / 'binary'
        binary.write_text('fixture only')
        binary.chmod(0o700)
        proc = self.root / 'proc'
        (proc / 'device-tree').mkdir(parents=True)
        (proc / 'device-tree/model').write_text('Raspberry Pi 5 Model B Rev 1.0\x00')
        lock = {'binary_sha256': digest(binary), 'architecture': 'aarch64', 'minimum_glibc': '2.38'}
        def check(**kwargs):
            return preflight(binary, lock, proc=proc, **{'machine': 'aarch64', 'libc': 'glibc 2.41', **kwargs})
        self.assertFalse(check()['runtime_validated'])
        for kwargs in ({'machine': 'x86_64'}, {'libc': 'glibc 2.37'}):
            with self.assertRaises(ValueError):
                check(**kwargs)
        (proc / '123').mkdir()
        (proc / '123/comm').write_text('powerjoular\n')
        with self.assertRaises(ValueError):
            check()
        (proc / '123/comm').write_text('python\n')
        binary.write_text('changed')
        with self.assertRaises(ValueError):
            check()

    def test_end_detects_dead_observer(self):
        observer, process = self.make()
        observer.start()
        observer.begin_measured()
        process.returncode = 1
        with self.assertRaises(RuntimeError):
            observer.end_measured()
        observer.close()
        self.assertEqual(observer.sidecar(run_id='x', purpose='test')['status'], 'failed')

    def test_interrupted_measured_window_is_failed(self):
        observer, _ = self.make()
        observer.start()
        observer.begin_measured()
        observer.close()
        self.assertEqual(observer.sidecar(run_id='x', purpose='test')['status'], 'failed')

    def test_malformed_startup_cleans_up(self):
        observer, process = self.make(write=False)
        original = observer.popen
        def invalid(*args, **kwargs):
            result = original(*args, **kwargs)
            observer.csv.write_text('wrong,header\n')
            return result
        observer.popen = invalid
        with self.assertRaises(ValueError):
            observer.start()
        self.assertEqual(process.actions, ['sigint'])

    def test_unconfirmed_model_fails(self):
        observer, _ = self.make()
        observer.start()
        observer.close()
        (observer.directory / 'stdout.log').write_text('Platform: another\n')
        self.assertEqual(observer.sidecar(run_id='x', purpose='test')['status'], 'failed')

    def test_invalid_deadline(self):
        for timeout in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                Observer(self.root / 'fake', self.root / 'session', startup_seconds=timeout)

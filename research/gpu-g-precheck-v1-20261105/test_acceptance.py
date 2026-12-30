import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import isolation as m

class Tests(unittest.TestCase):
    def test_ten_G_jobs_and_no_extension(self):
        self.assertEqual([j['arm'] for j in m.schedule()],['G']*10)
        self.assertEqual(len({j['id'] for j in m.schedule()}),10)
        with self.assertRaises(ValueError):m.choose_stage({'schedule':m.schedule()},'extension')

    def test_single_use_and_failure_retention(self):
        with tempfile.TemporaryDirectory() as d:
            run=m.bind(m.run_stage,RESULTS=Path(d),sha=lambda _:'fixture',verify_protection=lambda:None)
            calls=[]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(run({'schedule':m.schedule()},'confirmation',launch=lambda j:calls.append(j) or 1))
                with self.assertRaises(FileExistsError):run({'schedule':m.schedule()},'confirmation',launch=lambda j:0)
            self.assertEqual(len(calls),1)
            self.assertEqual(m.read(Path(d)/'confirmation-summary.json')['status'],'stopped')

    def test_all_ten_jobs_dispatch_once(self):
        with tempfile.TemporaryDirectory() as d:
            run=m.bind(m.run_stage,RESULTS=Path(d),sha=lambda _:'fixture',verify_protection=lambda:None)
            seen=[]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(run({'schedule':m.schedule()},'confirmation',launch=lambda j:seen.append(j['id']) or 0))
            self.assertEqual(seen,[j['id'] for j in m.schedule()])
            result=m.read(Path(d)/'confirmation-summary.json')
            self.assertEqual(result['completed_count'],10)
            self.assertFalse(result['next_stage_started'])

    def test_missing_quiet_ack_rejected_before_work(self):
        with patch.object(m,'check',side_effect=AssertionError('No GPU work')):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):m.cli(['--run'])

    def test_production_structure_audit_retains_utilization(self):
        from energy_benchmark.measurement.nvidia_interval import scalar,QUERIES
        class Fake:
            def __init__(self):self.handle=1
            def _call(self,name,types,*args):
                args[-1]._obj.gpu=73;args[-1]._obj.memory=19
        counter=m.audited_counter_class(Fake)()
        spec=QUERIES[0]
        field=scalar(counter,spec)
        self.assertEqual(field['value'],{'gpu':73,'memory':19})
        self.assertEqual(counter.api_calls[0]['raw_value'],field['value'])

    def test_worker_uses_production_adapter_and_finish(self):
        import ast
        source=(m.HERE/'worker_impl.py').read_text();ast.parse(source)
        self.assertIn('telemetry=CollectorTelemetry(counter)',source)
        self.assertIn('telemetry.finish()',source)
        self.assertNotIn('attach_observer(',source)
        self.assertIn("telemetry.record()",source)

if __name__=='__main__':unittest.main()

"""Parent-only progress fixtures; no hardware or real worker process."""
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import prospective_v6_progress_v1 as progress


class ProgressTests(unittest.TestCase):
    def fixture(self,root):
        entry={'sequence_index':1,'model':'fixture','batch_size':4,'repeat_index':2}
        plan={'schedule':[entry],'result_directory':'results/gpu_short'}
        job=root/plan['result_directory']/'attempt_001/job.json'
        job.parent.mkdir(parents=True);progress.runner.base.save(job,{'entry':entry})
        seal=root/progress.REGISTRATION/'seal.json';seal.parent.mkdir(parents=True)
        progress.runner.base.save(seal,{'fixture':True})
        return plan,job

    def test_flush_start_before_worker_and_end_after_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan,job=self.fixture(root);output=io.StringIO();calls=[]
            def launch(path,timeout,*,module):
                self.assertIn('BAŞLADI',output.getvalue());self.assertNotIn('TAMAMLANDI',output.getvalue())
                calls.append((path,timeout,module))
                progress.runner.base.save(path.parent/'outcome.json',{'status':'completed'})
            wrapped=progress.progress_launcher(plan,root,launch=launch,stream=output,clock=iter([10.,12.5]).__next__)
            wrapped(job,123,module=progress.runner.MODULE)
            self.assertEqual(calls,[(job,123,progress.runner.MODULE)])
            for text in ('batch=4','tekrar=2/3','%100.0','iş süresi=2.5 s','TAMAMLANDI'):
                self.assertIn(text,output.getvalue())
            sidecar=progress.read(job.parent.parent/'terminal-progress.json')
            self.assertTrue(sidecar['outside_measured_interval'])

    def test_worker_failure_propagates_without_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan,job=self.fixture(root);output=io.StringIO()
            def launch(*a,**k):raise TimeoutError('fixture timeout')
            wrapped=progress.progress_launcher(plan,root,launch=launch,stream=output)
            with self.assertRaisesRegex(TimeoutError,'fixture timeout'):wrapped(job,1,module=progress.runner.MODULE)
            self.assertIn('DURDU',output.getvalue());self.assertNotIn('TAMAMLANDI',output.getvalue())

    def test_unavailable_outcome_is_not_reported_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan,job=self.fixture(root);output=io.StringIO()
            def launch(path,*a,**k):progress.runner.base.save(path.parent/'outcome.json',{'status':'energy_unavailable'})
            progress.progress_launcher(plan,root,launch=launch,stream=output)(job,1,module=progress.runner.MODULE)
            self.assertIn('durum=energy_unavailable',output.getvalue());self.assertNotIn('TAMAMLANDI',output.getvalue())

    def test_launch_gate_and_default_no_execution(self):
        for args in (['--run'],['--run','--dataset','gpu_short'],['--applications-closed']):
            with patch('sys.stderr'),patch.object(progress.runner,'runtime',side_effect=AssertionError('No run')),self.assertRaises(SystemExit):
                progress.cli(args)
        with patch.object(progress,'check',return_value={'fixture':True}) as check,patch('builtins.print'):
            progress.cli([])
        check.assert_called_once()


if __name__=='__main__':unittest.main()

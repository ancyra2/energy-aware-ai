"""Fake-only launch guards and old/new evidence-retention checks."""
from pathlib import Path
from copy import deepcopy
from contextlib import ExitStack,redirect_stdout
from unittest.mock import patch
import io,sys,tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import experiment as e
a=e.load('confirmation_test_analysis',e.HERE/'audit.py')

def records(cohort):
    return [dict(model=m,batch_size=b,repeat_index=r,record_id=f'{cohort}-{m}-{b}-{r}',measured_images=12000,j_per_image=1.,pipeline_s=10.) for m,b in e.CELLS for r in [1,2,3]]
def new_conditions():return [dict(model=m,batch_size=b,energy_cv_review_flag=False,reference_energy_review_flag=False,reference_timing_review_flag=False,reference_energy_ratio=1.) for m,b in e.CELLS]

class RetentionTests(unittest.TestCase):
    def test_all54_balanced_observations_stay(self):
        rows=records('old')+records('new');cs=a.combined_summary(rows,{cell:6 for cell in e.CELLS})
        self.assertEqual(len(cs),9);self.assertTrue(all(r['repeats']==6 and len(r['retained_energy_values'])==6 for r in cs))
    def test_stable_new_block_does_not_hide_variable_old_block(self):
        old=records('old');new=records('new')
        for r in old:
            if (r['model'],r['batch_size'])==('mobilenet_v3_small',1):r['j_per_image']=[.7,1.,1.3][r['repeat_index']-1]
        cs=a.combined_summary(old+new,{cell:6 for cell in e.CELLS});result=a.decision(new_conditions(),cs)
        self.assertEqual(result['status'],'review_required');self.assertFalse(result['main_accepted']);self.assertEqual(result['prior_qualification_status_preserved'],'review_required')
        self.assertTrue(any(x['scope']=='balanced_all_six_repeats' for x in result['review_flags']))
    def test_no_flags_still_cannot_clear_main_or_prior_receipt(self):
        cs=a.combined_summary(records('old')+records('new'),{cell:6 for cell in e.CELLS});r=a.decision(new_conditions(),cs)
        self.assertEqual(r['status'],'reviewed_confirmation_and_retained_repeats_only');self.assertFalse(r['main_accepted']);self.assertEqual(r['prior_qualification_status_preserved'],'review_required')
    def test_supplementary63_has_unequal_counts_explicit(self):
        extra=[r for r in records('duration') if (r['model'],r['batch_size']) in set(e.parent.source.CELLS)]
        counts={cell:6+sum((r['model'],r['batch_size'])==cell for r in extra) for cell in e.CELLS}
        cs=a.combined_summary(records('old')+records('new')+extra,counts)
        self.assertEqual(sum(r['repeats'] for r in cs),63);self.assertEqual({r['repeats'] for r in cs},{6,9})
    def test_all_nine_old_cells_are_same_length_references(self):
        prior=e.load('confirmation_test_parent_summary',e.PARENT_DIR/'audit.py')
        refs=[dict(model=m,batch_size=b,mean_j_per_image=1.,sample_sd_j_per_image=0.,mean_pipeline_s=10.) for m,b in e.CELLS]
        rows=[{**r,'counter_over_nominal_integral':1.2} for r in records('new')]
        with patch.object(e,'read',return_value={'same_length_reference_conditions':refs}):
            cs=e.bind(prior.summarize,exp=e)(rows)
        self.assertEqual(sum(r['has_exact_length_reference'] for r in cs),9)
        self.assertTrue(all(r['reference_energy_ratio']==1 for r in cs))
    def test_missing_duplicate_invalid_or_wrong_length_cannot_be_dropped(self):
        rows=records('old')+records('new');counts={cell:6 for cell in e.CELLS}
        with self.assertRaises(ValueError):a.combined_summary(rows[:-1],counts)
        for key,value in [('record_id',rows[1]['record_id']),('j_per_image',0),('j_per_image',float('nan')),('measured_images',300)]:
            rs=deepcopy(rows);rs[0][key]=value
            with self.assertRaises(ValueError):a.combined_summary(rs,counts)

class DesignTests(unittest.TestCase):
    def test_same_schedule_and_acquisition_plan(self):
        p=e.acquisition_plan();grid=e.schedule(p);e.validate_schedule(grid,p)
        self.assertEqual(len(grid),27);self.assertEqual(sum(x['measured_images'] for x in grid),324000)
        self.assertEqual(p,e.parent.acquisition_plan());self.assertEqual(grid,e.parent.schedule(p))
    def test_only_old_controls_and_exact_registered_work(self):
        p=e.acquisition_plan();grid=e.schedule(p)
        for k,v in [('model',e.DEV[0]),('model',e.HOLD[0]),('batch_size',8),('iterations',1),('measured_images',300)]:
            rows=deepcopy(grid);rows[0][k]=v
            with self.assertRaises(ValueError):e.validate_schedule(rows,p)
    def test_controller_code_object_and_original_globals(self):
        for name in ['run','worker','execute']:
            original=getattr(e.source,name);v=original.__globals__['VERSION'];clone=e.controller(original)
            self.assertIs(clone.__code__,original.__code__);self.assertEqual(original.__globals__['VERSION'],v);self.assertEqual(clone.__globals__['VERSION'],e.VERSION)
    def test_owner_ack_before_check_or_target(self):
        with patch.object(e,'check',side_effect=AssertionError('No file/target access')),self.assertRaises(ValueError):e.run()
        for args in [['--run'],['--applications-closed'],['--run','--applications-closed','--dataset','g_long']]:
            with patch('sys.stderr',new=io.StringIO()),self.assertRaises(SystemExit):e.cli(args)
    def test_first_failure_stop_and_exclusive_claim(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);reg=root/'reg';result=root/'results';paths={k:root/k for k in ['target_binding_sha256','source_bridge_receipt_sha256','runtime_readiness_receipt_sha256']}
            for p in [reg/'plan.json',reg/'seal.json',*paths.values()]:e.save(p,{})
            rows=[dict(sequence_index=i,model='fixture',batch_size=1,repeat_index=1) for i in [1,2,3]];p=dict(dataset='g_short_window12000_confirmation',stage='confirmation',schedule=rows,workload={'worker_timeout_seconds':1})
            for k,v in [('REG',reg),('RESULTS',result)]:stack.enter_context(patch.object(e,k,v))
            stack.enter_context(patch.object(e,'check',return_value=p));stack.enter_context(patch.object(e,'prerequisite_paths',return_value=paths));stack.enter_context(patch.object(e.expansion,'bound',return_value={}))
            calls=[]
            def launch(path,timeout,*,module):
                self.assertEqual(module,e.MODULE);entry=e.read(path)['entry'];calls.append(entry['sequence_index'])
                if len(calls)==2:raise TimeoutError('fake timeout')
                e.save(path.parent/'outcome.json',dict(entry=entry,status='completed'))
            with redirect_stdout(io.StringIO()):s=e.run(applications_closed=True,launch=launch)
            self.assertEqual((s['completed_count'],s['failed_count'],s['not_attempted_count']),(1,1,1));self.assertEqual(calls,[1,2])
            with self.assertRaises(ValueError):e.run(applications_closed=True,launch=launch)
    def test_worker_exclusive_and_acknowledged_before_target(self):
        for ack in [True,False]:
            with self.subTest(ack=ack),tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
                root=Path(tmp);reg=root/'reg';result=root/'results';paths={k:root/k for k in ['target_binding_sha256','source_bridge_receipt_sha256','runtime_readiness_receipt_sha256']}
                for path in [reg/'plan.json',reg/'seal.json',*paths.values()]:e.save(path,{})
                entry={'sequence_index':1};p=dict(dataset='g_short_window12000_confirmation',stage='confirmation',schedule=[entry],**{k:e.sha(v) for k,v in paths.items()})
                claim=reg/'claims/duration.json';e.save(claim,dict(version=e.VERSION,dataset=p['dataset'],stage=p['stage'],applications_closed=ack,plan_sha256=e.sha(reg/'plan.json'),registration_seal_sha256=e.sha(reg/'seal.json'),**{k:e.sha(v) for k,v in paths.items()}))
                path=result/'attempt_001/job.json';e.save(path,dict(dataset=p['dataset'],stage=p['stage'],entry=entry,claim_sha256=e.sha(claim)))
                for k,v in [('ROOT',root),('REG',reg),('RESULTS',result)]:stack.enter_context(patch.object(e,k,v))
                stack.enter_context(patch.object(sys,'prefix',str(root/'.venv-cuda')));stack.enter_context(patch.object(e,'check',return_value=p));stack.enter_context(patch.object(e,'prerequisite_paths',return_value=paths));bound=stack.enter_context(patch.object(e.expansion,'bound',return_value={'environment':{}}));calls=[]
                def acquire(*args):calls.append(1);return dict(entry=entry,status='completed')
                if ack:
                    e.worker(path,acquisition=acquire)
                    with self.assertRaises(FileExistsError):e.worker(path,acquisition=acquire)
                    self.assertEqual(calls,[1])
                else:
                    with self.assertRaises(ValueError):e.worker(path,acquisition=acquire)
                    self.assertEqual(calls,[]);bound.assert_not_called()
    def test_incomplete_raw_audit_cannot_publish_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);reg=root/'reg';result=root/'results';out=root/'analysis'
            e.save(reg/'claims/duration.json',{});e.save(result/'summary.json',dict(version=e.VERSION,dataset='g_short_window12000_confirmation',stage='confirmation',status='aborted'))
            stack.enter_context(patch.object(e,'REG',reg));stack.enter_context(patch.object(e,'RESULTS',result));stack.enter_context(patch.object(a,'OUT',out));stack.enter_context(patch.object(e,'check',return_value={'dataset':'g_short_window12000_confirmation','stage':'confirmation'}))
            with self.assertRaisesRegex(ValueError,'incomplete'):a.audit()
            self.assertFalse(out.exists())
if __name__=='__main__':unittest.main()

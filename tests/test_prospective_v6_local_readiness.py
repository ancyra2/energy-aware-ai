"""No hardware: local grid fixtures, fake workers and receipt guards."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import prospective_v6_local_readiness as local


class LocalScopeTests(unittest.TestCase):
    def test_local_registration_preserves_main_and_defers_pi(self):
        plans=local.prepare()
        self.assertEqual(set(plans),{'intel','gpu_small','gpu_large'})
        self.assertEqual([len(plans[k]['schedule']) for k in local.GROUPS],[18,18,24])
        self.assertEqual(plans['gpu_small']['datasets'],['gpu_short','gpu_long'])
        self.assertEqual(sum(len(p['schedule'])*p['measured_images'] for p in plans.values()),8616)
        for p in plans.values():
            self.assertFalse(p['pi_enabled'])
            self.assertFalse(p['energy_in_measured_interval'])
            for e in p['schedule']:
                self.assertEqual(e['iterations']*e['batch_size'],p['measured_images'])
                self.assertEqual(e['warmup']*e['batch_size'],256 if p['group']=='gpu_large' else 40)

    def test_explicit_launch_gate_before_any_io(self):
        for args in (['--run'],['--run','--group','intel'],['--group','pi']):
            with patch('sys.stderr'),patch.object(local,'check',side_effect=AssertionError('must not access')),self.assertRaises(SystemExit):local.cli(args)

    def test_default_is_check_only(self):
        with patch.object(local,'check',return_value={'fixture':True}) as check,patch('builtins.print'), \
             patch.object(local,'run',side_effect=AssertionError('no execution')):
            local.cli([])
        check.assert_called_once()

    def test_fake_dispatch_retains_oom_without_retry_stops_other_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);plan={'group':'gpu_large','base_dataset':'gpu_large','datasets':['gpu_large'],
                'result_directory':'results/gpu_large','target_binding_sha256':{'gpu_large':'binding'},
                'schedule':[{'sequence_index':i,'model':'fixture','batch_size':i} for i in range(1,5)]}
            path=root/local.REG/'plans/gpu_large.json';local.save(path,plan)
            calls=[]
            def launch(job,timeout,*,module):
                e=local.read(job)['entry'];calls.append(e['sequence_index'])
                if e['sequence_index']==3:raise TimeoutError('fixture stop')
                local.save(job.parent/'outcome.json',{'entry':e,'status':'out_of_memory' if e['sequence_index']==1 else 'completed'})
            with patch.object(local,'check',return_value=plan),patch.object(local,'environment_check',return_value={}), \
                 patch.object(local.main,'check',return_value={}),patch.object(local.main,'source_capability_check',return_value={}):
                r=local.run('gpu_large',root,applications_closed=True,launch=launch)
            self.assertEqual(calls,[1,2,3])
            self.assertEqual([r['status'] for r in local.read(r['summary_file'])['attempts']],['out_of_memory','completed','aborted','not_attempted'])
            self.assertEqual(r['out_of_memory_count'],1)

    def test_audit_rejects_incomplete_or_oom(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p={'group':'intel','result_directory':'results/intel','schedule':[{'sequence_index':1}]}
            path=root/local.REG/'plans/intel.json';local.save(path,p)
            local.save(root/'results/intel/summary.json',{'plan_sha256':local.digest(path),
                'forecast_seal_sha256':local.PREDICTION_SEAL,'attempts':[{'status':'out_of_memory'}]})
            with patch.object(local,'check',return_value=p),self.assertRaisesRegex(ValueError,'All diagnostic'):local.audit('intel',root)

    def test_file_only_audit_emits_receipt_accepted_by_unchanged_main_validator(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);entry={'sequence_index':1,'model':'fixture','batch_size':1,'warmup':40,'iterations':300,'checkpoint_sha256':'cp'}
            main_plan={'dataset':'intel','workload':{'warmup_images':40,'panel_images':100},'schedule':[entry],
                       'checkpoints':{'fixture':{'sha256':'cp'}}}
            main_file=root/local.main.REGISTRATION/'plans/intel.json';local.save(main_file,main_plan)
            binding=root/local.main.REGISTRATION/'target_bindings/intel.json';local.save(binding,{'environment':{'fixture':True}})
            plan={'group':'intel','datasets':['intel'],'base_dataset':'intel','result_directory':'results/intel',
                  'schedule':[entry],'main_plan_sha256':{'intel':local.digest(main_file)}}
            own=root/local.REG/'plans/intel.json';local.save(own,plan)
            folder=root/'results/intel';attempt=folder/'attempt_001'
            raw=attempt/'inference.json'
            local.save(raw,{'status':'completed','runtime_metadata':{'model_name':'fixture','checkpoint_sha256':'cp',
                'device':'cpu','dtype':'float32','autocast':False,'config':{'batch_size':1,'threads':4,'warmup':40,'iterations':300}},
                'statistics':{'measured_images':300},'dataset':{'panel_images':100},'batches':[{'batch_size_actual':1}]*300})
            outcome={'status':'completed','entry':entry,'inference_json':str(raw.relative_to(root)),
                     'raw_files':{str(raw.relative_to(root)):local.digest(raw)}}
            local.save(attempt/'outcome.json',outcome);local.save(attempt/'job.json',{'entry':entry})
            local.save(attempt/'worker_claim.json',{'fixture':True})
            local.save(attempt/'environment.json',{'outside_measured_interval':True,'environment':{'fixture':True}})
            local.save(folder/'capability-intel.json',{'status':'available','source':'linux_powercap_intel_rapl',
                       'target_binding_sha256':local.digest(binding)})
            local.save(folder/'summary.json',{'plan_sha256':local.digest(own),'forecast_seal_sha256':local.PREDICTION_SEAL,
                       'attempts':[{**entry,'status':'completed','outcome':outcome}]})
            with patch.object(local,'check',return_value=plan),patch.object(local.main,'check',return_value=main_plan):
                result=local.audit('intel',root)
            self.assertEqual(result['status'],'verified_readiness_only_not_main_results')
            receipt=local.read(result['receipts']['intel'])
            self.assertEqual(len(receipt['conditions']),1)
            self.assertEqual(len(receipt['conditions'][0]['raw_files']),5)


if __name__=='__main__':unittest.main()

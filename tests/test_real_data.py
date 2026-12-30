import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from energy_benchmark.benchmark.real_data import RealDataConfig, run_real_data
from energy_benchmark.data.manifest import canonical_hash
from energy_benchmark.models.checkpoint import LoadedCheckpoint
from energy_benchmark.results.real_data import write_real_result
from energy_benchmark.telemetry.base import TelemetrySample
from energy_benchmark.telemetry.system_info import SystemInfo


class Tiny(torch.nn.Module):
    def forward(self,x):
        assert not torch.is_grad_enabled()
        return x.mean((2,3))[:,:2]


class Telemetry:
    capabilities = {}
    def sample(self): return TelemetrySample(timestamp_monotonic_s=0)


class RealDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        samples=[]
        for i in range(5):
            name='a' if i<3 else 'b'
            path=self.root/name/f'{i}.png';path.parent.mkdir(exist_ok=True)
            Image.new('RGB',(4,4),(i*20,10,5)).save(path)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            samples.append(dict(sample_id=str(i),relative_path=f'{name}/{i}.png',class_name=name,
                                class_index=0 if name=='a' else 1,file_sha256=digest,decoded_pixel_sha256=digest,
                                split='test',split_position=i,size_bytes=path.stat().st_size,width=4,height=4))
        data=dict(schema_version='1.0',result_type='colab_bound_manifest',samples=samples,
                  assignment_sha256=canonical_hash(samples),split_sha256='split',counts={'test':5},class_to_index={'a':0,'b':1})
        self.manifest=self.root/'manifest.json';self.manifest.write_text(json.dumps(data))
        self.binding=self.root/'binding.json'
        self.binding.write_text(json.dumps(dict(manifest_sha256=hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
                                              assignment_sha256=data['assignment_sha256'],split_sha256='split')))
        self.audit=self.root/'audit.json'
        self.audit.write_text(json.dumps(dict(checkpoints=[dict(training_metadata={'model_name':'resnet18'},sha256='checkpoint')],split={'sha256':'split'})))
        self.metadata=dict(model_name='resnet18',class_names=['a','b'],num_classes=2,image_size=4,
                           imagenet_mean=[.1]*3,imagenet_std=[.2]*3,test_accuracy=.8,test_macro_f1=.7,parameter_count=0)
        self.loaded=LoadedCheckpoint(Tiny(),self.metadata,'checkpoint','cpu')
        self.system=SystemInfo(None,None,'fixture','fixture',None,None,None,'fixture')
        self.ticks=0

    def clock(self):
        self.ticks+=1000
        return self.ticks

    def run_model(self,config=None):
        with patch('energy_benchmark.benchmark.real_data.load_checkpoint',return_value=self.loaded):
            return run_real_data(config or RealDataConfig(batch_size=2,warmup=1,iterations=4,threads=1),
                                 self.root/'checkpoint',self.audit,self.manifest,self.binding,self.root,
                                 Telemetry(),self.system,clock_ns=self.clock)

    def test_partial_batch_cycles_and_denominators(self):
        before=torch.get_num_threads()
        result=self.run_model()
        self.assertEqual(torch.get_num_threads(),before)
        self.assertEqual([r['batch_size_actual'] for r in result['batches']],[2,2,1,2])
        self.assertEqual([r['test_start_position'] for r in result['batches']],[0,2,4,0])
        stats=result['statistics']
        self.assertEqual(stats['measured_images'],7)
        self.assertEqual(stats['forward_images_per_s'],7/(4000/1e9))
        self.assertEqual(stats['preparation_duration_s'],4000/1e9)
        self.assertEqual(result['dataset']['unique_measured_images'],5)
        self.assertEqual([s['phase'] for s in result['telemetry']],['before_warmup','after_warmup','after_measured'])
        self.assertGreater(stats['overhead_duration_s'],0)

    def test_invalid_config(self):
        for kwargs in ({'batch_size':0},{'warmup':-1},{'iterations':0},{'threads':True},{'device':'mps'}):
            with self.assertRaises(ValueError): RealDataConfig(**kwargs)

    def test_tampered_manifest(self):
        self.manifest.write_text(self.manifest.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'accepted binding'): self.run_model()

    def test_tampered_image_restores_threads(self):
        before=torch.get_num_threads()
        (self.root/'a/0.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Image changed'): self.run_model()
        self.assertEqual(torch.get_num_threads(),before)

    def test_checkpoint_and_split_mismatch(self):
        self.loaded.sha256='wrong'
        with self.assertRaisesRegex(ValueError,'fixed-model audit'): self.run_model()
        self.loaded.sha256='checkpoint'
        d=json.loads(self.audit.read_text());d['split']['sha256']='wrong';self.audit.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,'different splits'): self.run_model()

    def test_class_mapping_mismatch(self):
        self.metadata['class_names']=['b','a']
        with self.assertRaisesRegex(ValueError,'class order'): self.run_model()

    def test_batch_larger_than_dataset(self):
        with self.assertRaisesRegex(ValueError,'exceeds test'): self.run_model(RealDataConfig(batch_size=6))

    def test_json_csv_collision_safe_and_consistent(self):
        result=self.run_model()
        a,b=write_real_result(result,self.root/'results')
        c,d=write_real_result(result,self.root/'results')
        self.assertNotEqual(a,c)
        with b.open() as f: row=next(csv.DictReader(f))
        self.assertEqual(row['run_id'],result['run_id'])
        self.assertEqual(int(row['measured_images']),7)
        self.assertEqual(json.loads(a.read_text())['statistics'],result['statistics'])

    def test_cli_invalid_config_before_run(self):
        from energy_benchmark.cli import main
        with patch('sys.stderr',io.StringIO()), self.assertRaises(SystemExit) as error:
            main(['infer-images','--iterations','0'])
        self.assertEqual(error.exception.code,2)

    def test_cuda_synchronizes_transfer_and_forward(self):
        config=RealDataConfig(batch_size=2,warmup=1,iterations=2,threads=1,device='cuda')
        # Exercise call boundaries without CUDA hardware or a real GPU allocation.
        with patch.object(torch.Tensor,'to',lambda self,*a,**k:self), \
             patch('torch.cuda.synchronize') as synchronize, \
             patch('torch.cuda.get_device_name',return_value='fake GPU'):
            result=self.run_model(config)
        self.assertEqual(synchronize.call_count,6)
        self.assertEqual(result['runtime_metadata']['device'],'cuda')

    def test_wrong_classifier_output_rejected(self):
        class Wrong(torch.nn.Module):
            def forward(self,x): return x.mean((2,3))
        self.loaded.model=Wrong()
        with self.assertRaisesRegex(ValueError,'output shape'):
            self.run_model()

    def test_observer_callbacks_outside_measured_wall(self):
        calls=[]
        def before():
            calls.append('before')
            self.ticks += 1000000
        def after(start,end):
            calls.append((start,end))
            self.ticks += 1000000
        with patch('energy_benchmark.benchmark.real_data.load_checkpoint',return_value=self.loaded):
            result=run_real_data(RealDataConfig(batch_size=1,warmup=1,iterations=2,threads=1),
                self.root/'checkpoint',self.audit,self.manifest,self.binding,self.root,
                Telemetry(),self.system,clock_ns=self.clock,
                before_measured=before,after_measured=after)
        self.assertEqual(calls[0],'before')
        self.assertEqual(len(calls),2)
        self.assertEqual(result['statistics']['wall_clock_measured_duration_s'],(calls[1][1]-calls[1][0])/1e9)
        self.assertLess(calls[1][1]-calls[1][0],1000000)

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import torch
from PIL import Image
from torchvision import transforms

from energy_benchmark.data.colab import bind_colab_split, evaluation_transform
from energy_benchmark.data.manifest import canonical_hash


class ColabDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.archive=self.root/'reference.zip'
        samples=[]
        with ZipFile(self.archive,'w') as z:
            for name in ('a','b'):
                for suffix in ('2','10','1'):
                    path=f'{name}/{suffix}.jpg'
                    data=path.encode()
                    digest=hashlib.sha256(data).hexdigest()
                    z.writestr('2750/'+path,data)
                    samples.append(dict(relative_path=path,class_name=name,sample_id=path,
                                        file_sha256=digest,decoded_pixel_sha256=digest,split=None))
        self.audit=dict(status='audited',issues=[],samples=samples,inventory_sha256=canonical_hash(samples),
                        class_to_index={'a':0,'b':1},dataset_root=str(self.root))
        self.split=self.root/'split.json'
        self.split.write_text(json.dumps(dict(dataset_size=6,classes=['a','b'],train=[0,3],val=[1,4],test=[5,2])))
        self.md5=hashlib.md5(self.archive.read_bytes()).hexdigest()

    def bind(self):
        return bind_colab_split(self.audit,self.split,self.archive,self.md5)

    def test_lexical_and_subset_order(self):
        result=self.bind()
        self.assertEqual([s['relative_path'] for s in result['samples']][:3],['a/1.jpg','a/10.jpg','a/2.jpg'])
        test=sorted((s for s in result['samples'] if s['split']=='test'),key=lambda s:s['split_position'])
        self.assertEqual([s['dataset_index'] for s in test],[5,2])
        self.assertTrue(all(s['split'] is None for s in self.audit['samples']))
        self.assertFalse(result['colab_original_file_hashes_available'])

    def test_archive_hash_mismatch(self):
        self.md5='0'*32
        with self.assertRaisesRegex(ValueError,'MD5'): self.bind()

    def test_content_mismatch(self):
        self.audit['samples'][0]['file_sha256']='0'*64
        self.audit['inventory_sha256']=canonical_hash(self.audit['samples'])
        with self.assertRaisesRegex(ValueError,'content mismatch'): self.bind()

    def test_class_order_mismatch(self):
        self.audit['class_to_index']={'a':1,'b':0}
        with self.assertRaisesRegex(ValueError,'Class ordering'): self.bind()

    def test_tampered_inventory(self):
        self.audit['samples'][0]['file_sha256']='changed'
        with self.assertRaisesRegex(ValueError,'inventory hash'): self.bind()

    def test_transform_matches_notebook(self):
        meta=dict(model_name='resnet18',num_classes=2,class_names=['a','b'],image_size=8,
                  imagenet_mean=[.485,.456,.406],imagenet_std=[.229,.224,.225],test_accuracy=.9,test_macro_f1=.9)
        image=Image.frombytes('RGB',(4,4),bytes(range(48)))
        expected=transforms.Compose([transforms.Resize((8,8)),transforms.ToTensor(),
                                     transforms.Normalize(meta['imagenet_mean'],meta['imagenet_std'])])(image)
        result=evaluation_transform(meta)(image)
        self.assertEqual(result.shape,(3,8,8))
        self.assertTrue(torch.equal(expected,result))

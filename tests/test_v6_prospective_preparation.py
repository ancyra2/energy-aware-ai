"""Meta-only frontend fixtures: exact topology, old counting rules, fail closed."""
import sys
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'artifacts/preparation/v6-prospective-deps-v1-20261104')]
import torch
from audit_pi_operation_scope import inspect_graph
from v6_prospective_graph import inspect_timm_graph, MetaOnly
from energy_benchmark.models.static_v6 import architecture_features


class Fixtures(unittest.TestCase):
    def test_original_graph_features_equal(self):
        with torch.device('meta'):
            m=torch.nn.Sequential(torch.nn.Conv2d(3,4,3),torch.nn.BatchNorm2d(4),torch.nn.ReLU(),
                                  torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(4,10)).eval()
        original=inspect_graph(m);new,_=inspect_timm_graph(m)
        n=sum(p.numel() for p in m.parameters())
        self.assertEqual(architecture_features(original,n,4*n),architecture_features(new,n,4*n))

    def test_timm_linear_macs_preserved(self):
        from timm.layers import Linear
        with torch.device('meta'):
            m=torch.nn.Sequential(torch.nn.Conv2d(3,4,1),torch.nn.AdaptiveAvgPool2d(1),
                                  torch.nn.Flatten(),Linear(4,10)).eval()
        keys=list(m.state_dict());g,r=inspect_timm_graph(m)
        self.assertEqual(keys,list(m.state_dict()))
        self.assertEqual(sum(n['conv_linear_macs'] for n in g['nodes'] if n['category']=='linear'),40)
        self.assertTrue(any('subclass' in n['resolution'] for n in r))

    def test_dropout_only_eval_is_supported(self):
        class Drop(torch.nn.Module):
            def forward(self,x):return torch.nn.functional.dropout(x,0.5,training=self.training)
        m=Drop().eval();g,r=inspect_timm_graph(m)
        self.assertEqual(g['nodes'][0]['category'],'eval_identity')
        self.assertEqual(len(r),1)
        with self.assertRaises(ValueError):inspect_timm_graph(m.train())

    def test_split_matches_chunk_counting(self):
        class Split(torch.nn.Module):
            def __init__(self,split):
                super().__init__();self.conv=torch.nn.Conv2d(3,4,1);self.split=split
            def forward(self,x):
                y=self.conv(x)
                a,b=torch.split(y,2,dim=1) if self.split else torch.chunk(y,2,dim=1)
                return a+b
        with torch.device('meta'):a=Split(True).eval();b=Split(False).eval()
        ga,ra=inspect_timm_graph(a);gb,_=inspect_timm_graph(b)
        n=sum(p.numel() for p in a.parameters())
        fa=architecture_features(ga,n,n*4)['features'];fb=architecture_features(gb,n,n*4)['features']
        self.assertEqual(fa,fb)
        self.assertEqual(len(ra),1)

    def test_unknown_tensor_fails_closed(self):
        class Unknown(torch.nn.Module):
            def __init__(self):super().__init__();self.conv=torch.nn.Conv2d(3,4,1)
            def forward(self,x):return torch.sin(self.conv(x))
        with torch.device('meta'):m=Unknown().eval()
        g,_=inspect_timm_graph(m);n=sum(p.numel() for p in m.parameters())
        with self.assertRaisesRegex(ValueError,'unclassified'):architecture_features(g,n,4*n)

    def test_non_meta_rejected(self):
        with self.assertRaises(ValueError):inspect_timm_graph(torch.nn.Conv2d(3,4,1).eval())
        with self.assertRaises(ValueError):
            with MetaOnly():torch.empty(1,device='cpu')

    def test_reparameterized_state_rejected(self):
        from prepare_v6_prospective import build_model
        with self.assertRaises(ValueError):
            build_model({'timm_version':'1.0.30','model_builder_kwargs':{'pretrained':False,'num_classes':10,'in_chans':3},
                         'timm_model_id':'repvgg_a0.rvgg_in1k','state_dict':{}})


if __name__=='__main__':unittest.main()

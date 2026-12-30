"""Reuse tested, immutable V8 numerical definitions with this study's G guard."""
from common import ROOT, load_module

prior = load_module('v8_energy_math_reused_for_G', ROOT/'research/v8-energy-v1-20261106/models.py')
fit = prior.fit
predict = prior.predict
design = prior.design
residual_raw = prior.residual_raw
groups = prior.groups

def matrix():
    candidates = prior.matrix()
    for c in candidates:
        if c['kind'] == 'C':
            c['base_id'] = c['base_id'].removeprefix('v7_')
    return candidates

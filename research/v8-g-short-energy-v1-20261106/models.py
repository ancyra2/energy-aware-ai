"""Immutable V8 math reused with the new-short training guard."""
from common import ROOT, load_module
prior = load_module('v8_energy_math_for_new_G_short', ROOT/'research/v8-energy-v1-20261106/models.py')
fit, predict, design, residual_raw, groups = prior.fit, prior.predict, prior.design, prior.residual_raw, prior.groups

def matrix():
    cs = prior.matrix()
    for c in cs:
        if c['kind'] == 'C':
            c['base_id'] = c['base_id'].removeprefix('v7_')
    return cs

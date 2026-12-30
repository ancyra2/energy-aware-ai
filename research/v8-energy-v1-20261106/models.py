"""Small preregistered energy models; V7 base states are reused verbatim."""
import math
import numpy as np
from common import feature_math, timing, train_guard

def matrix():
    candidates = [dict(id=f'A_{g}_{alpha:g}', kind='A', group=g, alpha=alpha)
                  for g in ('F0', 'F1', 'F2', 'F3') for alpha in (1., 100.)]
    candidates += [dict(id=f'B_F4_{alpha:g}', kind='B', group='F4', alpha=alpha) for alpha in (0., 1.)]
    candidates += [dict(id=f'C_{shape}', kind='C', group='F2', alpha=100., base_id=cid)
                   for shape, cid in (('max', 'v7_physics_proxy_2'), ('sum', 'v7_physics_proxy_4'))]
    return candidates

def groups(candidates):
    return {
        'V8_joint': [c for c in candidates if c['group'] != 'F0'],
        'V8_A_ridge': [c for c in candidates if c['kind'] == 'A' and c['group'] != 'F0'],
        'V8_F0_control': [c for c in candidates if c['group'] == 'F0'],
        **{f'V8_{g}': [c for c in candidates if c['kind'] == 'A' and c['group'] == g] for g in ('F1', 'F2', 'F3')},
        'V8_B_nonnegative': [c for c in candidates if c['kind'] == 'B'],
        'V8_C_hybrid': [c for c in candidates if c['kind'] == 'C'],
    }

def residual_raw(rows):
    return np.array([math.log1p(r['new_features']['conv_kernel_area_mac_weighted']) for r in rows])[:, None]

def design(rows, candidate):
    return residual_raw(rows) if candidate['kind'] == 'C' else np.array([feature_math.vector(r, candidate['group']) for r in rows], float)

def fit(rows, y, candidate, base=None):
    train_guard(rows, y)
    y = np.asarray(y, float)
    x = design(rows, candidate)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite features')
    state = dict(candidate=candidate, training_condition_ids=[r['condition_id'] for r in rows],
                 training_models=sorted({r['model'] for r in rows}), raw_min=x.min(0).tolist(), raw_max=x.max(0).tolist())
    if candidate['kind'] == 'B':
        scale = np.median(x, axis=0)
        scale[scale == 0] = 1
        z = np.column_stack((np.ones(len(rows)), x/scale))
        penalty = np.diag([0.]+[math.sqrt(candidate['alpha'])]*(z.shape[1]-1))
        augmented = np.vstack((z, penalty))
        rhs = np.r_[y, np.zeros(z.shape[1])]
        objective, beta, face = timing.nnls_faces(augmented, rhs)
        gradient = augmented.T@(augmented@beta-rhs)
        violation = max(float(np.max(np.maximum(-gradient, 0))), float(np.max(np.abs(beta*gradient))))
        if violation > 1e-7*max(1., float(np.linalg.norm(augmented)*np.linalg.norm(rhs))):
            raise ArithmeticError('NNLS KKT failure')
        state.update(scale=scale.tolist(), beta=beta.tolist(), objective=objective, active_face=list(face), kkt_violation=violation)
    else:
        mu = x.mean(0)
        scale = x.std(0)
        scale[scale == 0] = 1
        z = (x-mu)/scale
        if candidate['kind'] == 'C':
            if base is None or set(base['training_condition_ids']) != set(state['training_condition_ids']):
                raise ValueError('Frozen V7 base training mismatch')
            if base['candidate']['id'] != candidate['base_id']:
                raise ValueError('Wrong frozen base')
            values = np.array(timing.predict(base, rows)['values'])
            logs = np.log(y/values)
            intercept = 0.
            state['base'] = base
        else:
            logs = np.log(y)
            intercept = float(logs.mean())
        beta = np.linalg.solve(z.T@z+candidate['alpha']*np.eye(z.shape[1]), z.T@(logs-intercept))
        state.update(mean=mu.tolist(), scale=scale.tolist(), beta=beta.tolist(), intercept=intercept)
        z = np.column_stack((np.ones(len(rows)), z))
    condition = float(np.linalg.cond(z))
    state.update(design_rank=int(np.linalg.matrix_rank(z)), design_columns=z.shape[1],
                 design_condition=condition if math.isfinite(condition) else None)
    return state

def predict(state, rows):
    candidate = state['candidate']
    x = design(rows, candidate)
    if candidate['kind'] == 'B':
        values = np.column_stack((np.ones(len(rows)), x/state['scale']))@state['beta']
    else:
        with np.errstate(over='raise', under='raise', invalid='raise'):
            values = np.exp(state['intercept']+(x-state['mean'])/state['scale']@state['beta'])
        if candidate['kind'] == 'C':
            values *= timing.predict(state['base'], rows)['values']
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ArithmeticError('Nonpositive/nonfinite prediction; no correction or fallback')
    return values.tolist()

"""Read EXP125R2 macro logs without destroying frozen causal value context.

This reader is separate from the sealed R1 historical-replay implementation.
It does not contextualize, recalculate a historical mean, or infer missing
behavior probabilities. A stored context belongs to its original decision.
"""
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from edge_joint.causal_value import CONTEXT_KEY,context_values


def tensor_state(raw, *, require_context=True):
    if raw is None:return None
    state={}
    for key,value in raw.items():
        if key==CONTEXT_KEY:
            if not isinstance(value,dict):raise TypeError('Causal context must remain a dictionary')
            state[key]=deepcopy(value)
        else:
            if isinstance(value,dict):raise TypeError(f'Unexpected dictionary in graph field {key}')
            state[key]=torch.as_tensor(value,dtype=torch.long if key.endswith('_index') else torch.float32).clone()
    if require_context or CONTEXT_KEY in state:context_values(state)
    return state


def rows_from(path):
    path=Path(path)
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf8') as stream:
        for line in stream:
            if line.strip():yield json.loads(line)


def transition(row):
    """Convert the actual R2 driver schema; no future-return keys are copied.

    R2 macro logs contain candidate Gaussian latent/logp and a three-entry
    versions list. They do not currently contain T_probability. Its absence
    is explicit, and must not be replaced by an assumed behavior likelihood.
    """
    versions=row.get('versions')
    if versions is None:versions=[row[f'{name}_version'] for name in ('D','S','T')]
    if len(versions)!=3:raise ValueError('Expected D/S/T behavior versions')
    versions=[int(v) for v in versions]
    terminal=bool(row['terminal'])
    state=tensor_state(row['before']);after=tensor_state(row['after'])
    if terminal!=(after is None):raise ValueError('Real terminal and successor disagree')
    if after is not None:
        if after[CONTEXT_KEY]['history_count']!=state[CONTEXT_KEY]['history_count']+1:
            raise ValueError('Successor context must follow exactly one released rho')
        if after[CONTEXT_KEY]['remaining']!=state[CONTEXT_KEY]['remaining']-1:
            raise ValueError('Successor has inconsistent remaining decision periods')
    out=dict(state=state,after=after,candidate=np.asarray(row['candidate'],dtype=bool),
        action=int(row['T_action']),rho=float(row['rho']),world=row['world'],period=int(row['period']),
        global_gs=int(row['global_gs']),terminal=terminal,versions=versions,
        D_version=versions[0],S_version=versions[1],T_version=versions[2],
        behavior_probability=None if 'T_probability' not in row else float(row['T_probability']),
        behavior_probability_available='T_probability' in row)
    if 'latent' in row:out['latent']=torch.as_tensor(row['latent'],dtype=torch.float32).clone()
    if 'logp' in row:out['logp']=float(row['logp'])
    return out

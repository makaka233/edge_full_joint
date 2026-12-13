"""Rebuild the V2 score update from the small public ledgers, without S or DLL."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from edge_d.graph_action import Proposal, gaussian_log_density
from .environment_b import dump, table
from .environment_b_pair import require
from .urban_graph_audit import fingerprint
from .urban_value import DRAWS, SEEDS, TRAIN, ROOT, city_profile, cold
from .urban_value_step import fresh, update


def components(shift):
    """Orthogonal decomposition under the uniform 28 x 32 inner product."""
    common = shift.mean()
    row = shift.mean(1, keepdims=True)-common
    col = shift.mean(0, keepdims=True)-common
    interaction = shift-common-row-col
    total = np.mean(shift**2)
    share = {name:float(np.mean(x**2)/total) if total else None
             for name,x in zip(('common','stage','host','interaction'), (common,row,col,interaction))}
    require(not total or abs(sum(share.values())-1)<1e-10, 'Score decomposition')
    return dict(mean_shift=float(common), rms_shift=float(np.sqrt(total)), shares=share,
                min_shift=float(shift.min()), max_shift=float(shift.max()))


def read(root, path):
    return json.loads((root/path).read_bytes())


def replay(root, seed, state, rows):
    learner = fresh(seed,state)
    model, _, scale = learner
    scores = model.scores(state).double()
    mean = scores-scale.offset
    before = mean.detach().numpy()
    actions, rewards = [], []
    for j,draw in enumerate(DRAWS):
        key = str(TRAIN[j//2][2])
        name = f's{seed}_d{j}'
        row = rows[name]
        raw = read(root, f'{key}/{name}.jsonl')
        verified = read(root, f'{key}/verified.json')
        x = np.unpackbits(np.frombuffer(bytes.fromhex(read(root, f'{key}/plans.json')[name][0]),
                                        dtype=np.uint8)).reshape(28,32).astype(bool)
        reward = raw['reward_raw']
        z = mean.detach().clone().add_(torch.randn(mean.shape, dtype=torch.float64,
                     generator=torch.Generator().manual_seed(draw)), alpha=.5)
        require(sha256(z.numpy()).hexdigest()==row['latent_sha256'] and row['draw']==str(draw)
                and row['model']==fingerprint(model) and sha256(before).hexdigest()==row['mean_sha256']
                and row['demand']==key and verified['request_sha256']==row['request_sha256']
                and sha256(x).hexdigest()==row['matrix_sha256']==verified['arms'][name]['layout_sha256']
                and reward==float(row['reward']) and abs(reward-verified['arms'][name]['reward'])<1e-7,
                'Unexpected historical sample or cohort')
        actions.append(Proposal(None,mean,z,gaussian_log_density(mean,z,.5)))
        rewards.append(reward)
    result = update(learner,scores,actions,rewards)
    archived = read(root,f'update{seed}.json')
    require(all(archived[k]==v for k,v in result.items()), 'Cannot reproduce recorded Adam step')
    after = model.scores(state).detach().double().numpy()-scale.offset
    shift = after-before
    report = components(shift)
    report.update(seed=seed, model_after=fingerprint(model), gradient_sha256=result['gradient_sha256'],
                  highest_changed=int((before.argmax(1)!=after.argmax(1)).sum()),
                  positive_entries=int((shift>0).sum()))
    return report, [dict(seed=seed,stage=i,host=j,before=before[i,j],after=after[i,j],delta=shift[i,j])
                    for i,j in np.ndindex(shift.shape)]


def run(root, out):
    require(root.parent==out.parent==ROOT.resolve() and root!=out, 'Expected two V2 paths')
    torch.set_num_threads(1)
    state = cold(city_profile()['hardware'])
    with (root/'train.csv').open(encoding='utf8',newline='') as f:
        rows = {r['arm']:r for r in csv.DictReader(f)}
    require(len(rows)==16, 'Missing samples')
    results, entries = zip(*(replay(root,s,state,rows) for s in SEEDS))
    out.mkdir(exist_ok=False)
    table(out/'score_changes.csv', [r for group in entries for r in group])
    dump(out/'decomposition.json', dict(source=read(root,'identity.json')['commit'], results=results))
    print(results)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.root.resolve(),args.out.resolve())

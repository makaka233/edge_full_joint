"""Precommit relative scores on unseen deployments, then run the matched physical panel."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from edge_d.bounded_density import BoundedDensityHead
from edge_d.paired_readout import probes
from edge_d.relative_critic import RelativeCritic, fit
from .city_value import encode
from .environment_b import dump, table
from .environment_b_design import legal, resources
from .environment_b_pair import S_FILE, S_SHA, require
from .urban_graph_audit import fingerprint
from .urban_graph_history import RECEIPT_SHA, STUDY, _sealed
from .urban_score_physics import _runtime
from .urban_v3_audit import verify_files
from .urban_v4 import GAP, latent
from .urban_v5 import fresh, identity as base_identity
from .urban_v6_data import ARCHIVE, STAMP, archive, features, layout, read
from .urban_v6_frequency import audit
from .urban_v6_metrics import MODELS, SEEDS, evaluate
from .urban_value import PROJECT, RESULTS, city_profile, cold, digest, run_group

ROOT = RESULTS/'URBAN_D_CRITIC_V6_20261213'
CASES = tuple((38+i, 3*(i % 4), 20272001+i) for i in range(8))
NOISE = tuple(range(860000, 860003))
PAIRED = tuple(range(860100, 860108))


def identity():
    base = base_identity(read(ARCHIVE/'identity.json')['physics'])
    info = {k:base[k] for k in ('commit','platform','python','numpy','torch','scipy',
                                 'torch_threads','source_sha256','physics')}
    here = Path(__file__).parent
    files = [*here.glob('urban_v6*.py'), here/'urban_position_paths.py', here/'urban_v5_training.py',
             here/'urban_v3_audit.py', here/'urban_v3_report.py', here/'environment_b_build.py',
             here/'environment_b.py', here/'urban_v4_report.py', PROJECT/'edge_d/relative_critic.py',
             PROJECT/'research'/ROOT.name/'PROTOCOL.md']
    info['source_sha256'].update({p.relative_to(PROJECT).as_posix():digest(p) for p in files})
    return dict(**info, registration='b6108dcf37e8e195b6ae6cec34aa41c1afe079f5',
                archive=STAMP, cases=[list(c) for c in CASES], seeds=list(SEEDS),
                gaussian=list(NOISE), paired=list(PAIRED), critic_init=861200, order=861201)


@torch.no_grad()
def designs(out, hw, excluded):
    state = cold(hw)
    bank = {}
    for s in SEEDS:
        a, _, scale = fresh(s, 'A', state)
        b, _, bscale = fresh(s, 'B', state)
        mean = a.scores(state)-scale.offset
        require(torch.equal(mean, b.scores(state)-bscale.offset), 'Initial policy mismatch')
        draws = [('mean', mean)] + [(f'a{i}', latent(mean,scale.sigma,k)[0])
                                    for i,k in enumerate(NOISE)]
        draws += [(f'b{i}', b.scores(state,u)-bscale.offset)
                  for i,u in enumerate(probes(PAIRED)[:2])]
        for kind,z in draws:
            name = f's{s}_{kind}'
            head = BoundedDensityHead(*resources(hw), GAP)
            head.time_limit_s = 30.
            try:
                sol = head.solve(z.numpy())
            finally:
                dump(out/(name+'_cert.json'), head.certificate)
            x = sol.matrix
            h = sha256(x).hexdigest()
            require(legal(x, hw) and h not in excluded, 'Repeated or invalid holdout action')
            excluded.add(h)
            bank[name] = dict(seed=s, draw=kind, hex=encode(x), matrix_sha256=h,
                              replicas=int(x.sum()), latent=sha256(z.numpy()).hexdigest(),
                              model=fingerprint(b if kind.startswith('b') else a),
                              objective=sol.objective, upper=sol.upper_bound, sigma=scale.sigma)
    require(len(bank) == 12, 'Incomplete fixed panel')
    return bank


def predictions(hw, bank, x, y, commit, out=None):
    matrices = np.stack([layout(entry['hex'],hw) for entry in bank.values()])
    slots = [slot for _,slot,_ in CASES for _ in bank]
    new, costs, isolated = features(hw, np.tile(matrices,(len(CASES),1,1)), slots)
    scores = {'isolated':isolated}
    history, fingerprints = [], {}
    for tag in MODELS:
        if tag == 'isolated':
            continue
        blind = tag == 'blind'
        steps = 128 if blind else int(tag[1:])
        model, opt, log = fit(x, y, steps, blind)
        history.extend(dict(model=tag, **r) for r in log)
        scores[tag] = model.score(new, costs).numpy()
        fingerprints[tag] = fingerprint(model)
        if out is not None:
            path = out/(tag+'.pt')
            with path.open('xb') as f:
                torch.save(dict(commit=commit, archive=STAMP, model=model.state_dict(),
                                optimizer=opt.state_dict(), steps=steps),f)
            restored = RelativeCritic(x, blind).double()
            restored.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['model'])
            require(np.array_equal(scores[tag],restored.score(new,costs).numpy()),'Restore mismatch')
    require(all(np.isfinite(v).all() for v in scores.values()),'Invalid forecasts')
    records = []
    for day,slot,key in CASES:
        for name,t in bank.items():
            i = len(records)
            records.append(dict(arm=name, seed=t['seed'], slot=slot, day=day, demand=key,
                                matrix_sha256=t['matrix_sha256'], replicas=t['replicas'],
                                **{m:float(scores[m][i]) for m in MODELS}))
    return dict(bank=bank, scores=records, models=fingerprints), history


def prepare(out, info, hw):
    x,y,records = archive(hw)
    table(out/'training_labels.csv', records)
    freq = audit(ARCHIVE, out)
    dump(out/'frequency.json', freq)
    bank = designs(out, hw, {r['matrix_sha256'] for r in records})
    locked,history = predictions(hw,bank,x,y,info['commit'],out)
    table(out/'updates.csv',history)
    table(out/'predictions.csv',locked['scores'])
    dump(out/'lock.json',locked)
    return dict(physical_gs=0, archived_gs=256, forecast_rows=len(locked['scores']),
                lock=digest(out/'lock.json'), critic_steps=len(history))


def load_lock(prep, info, hw):
    receipt = read(prep/'receipt.json')
    require(receipt['physical_gs']==0 and receipt['lock']==digest(prep/'lock.json')
            and info==read(prep/'identity.json'), 'Different source, inputs or forecast lock')
    verify_files(prep,receipt['hashes'],False)
    locked = read(prep/'lock.json')
    x,y,records = archive(hw)
    check,_ = predictions(hw,locked['bank'],x,y,info['commit'])
    require(check==locked, 'Scores do not reproduce')
    bank = locked['bank']
    actions = {k:layout(t['hex'],hw) for k,t in bank.items()}
    h = {sha256(v).hexdigest() for v in actions.values()}
    require(len(actions)==len(h)==12 and not h.intersection(r['matrix_sha256'] for r in records)
            and all(sha256(v).hexdigest()==bank[k]['matrix_sha256'] for k,v in actions.items()),
            'Duplicate or mismatched matrix')
    return locked, actions, {r['request_sha256'] for r in records}


def join(locked, blocks, past):
    rows, tapes = [], {}
    for case,block in zip(CASES,blocks,strict=True):
        require(len(block)==12 and len({r['arm'] for r in block})==12,'Incomplete panel')
        for r in block:
            pred = locked['scores'][len(rows)]
            require(case==(r['day'],r['slot'],r['demand']) and r['gs']==1
                    and all(r[k]==pred[k] for k in pred.keys() & r.keys())
                    and r['request_sha256'] not in past
                    and r['completed']+r['timeouts']==r['arrived']
                    and r['pending_target']==r['switch']==r['changes']==0
                    and abs(r['reward']+.01*r['penalized_ms']+r['holding'])<1e-7,
                    'Holdout identity or physical ledger mismatch')
            tapes[r['request_sha256']] = r['arrived']
            rows.append(dict(r | pred))
    require(len(tapes)==8 and len(rows)==len(locked['scores'])==96,'Exposure mismatch')
    return rows,tapes


def experiment(out, prep, info, city):
    locked, actions, past = load_lock(prep, info, city['hardware'])
    stamp = digest(prep/'lock.json')
    lib,w,source = _runtime(json.loads(_sealed(STUDY/'receipt.json',RECEIPT_SHA)),city)
    require(source==info['physics'],'Historical physics mismatch')
    print('SCORES_REPRODUCED',stamp,flush=True)

    def group(case):
        require(digest(prep/'lock.json')==stamp,'Changed prediction lock')
        block = run_group(out/str(case[2]),city,lib,w.copy(),*case,1,actions)
        print('TAPE',case[2],block[0]['arrived'],block[0]['request_sha256'],flush=True)
        return block

    with ThreadPoolExecutor(max_workers=2) as pool:
        blocks = list(pool.map(group, CASES))
    rows,tapes = join(locked,blocks,past)
    require(digest(S_FILE)==S_SHA and digest(PROJECT/source['dll'])==source['dll_sha256']
            and sha256(w).hexdigest()==source['scheduler']['s24'] and digest(prep/'lock.json')==stamp,
            'Physical dependencies or predictions changed')
    table(out/'observations.csv',rows)
    result = evaluate(rows,out)
    dump(out/'result.json',result)
    return dict(physical_gs=len(rows),distinct=sum(tapes.values()),scored=sum(r['arrived'] for r in rows),
                passed=result['passed'],lock=stamp,preflight_receipt=digest(prep/'receipt.json'),
                max_work_error=max(r['max_work_error'] for r in rows),
                max_capacity_error=max(r['max_capacity_error'] for r in rows))


def run(out, prep):
    require(out.parent==ROOT.resolve() and (prep is None or prep.parent==out.parent),
            'Expected fresh V6 results path')
    torch.set_num_threads(1)
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    try:
        info = identity()
        dump(out/'identity.json',info)
        city = city_profile()
        result = (prepare(out,info,city['hardware']) if prep is None else experiment(out,prep,info,city))
        require(identity()==info,'Source changed')
        result.update(commit=info['commit'],seconds=time.perf_counter()-start,updates=dict(D=0,S=0,T=0))
        dump(out/'receipt.json',dict(**result,hashes={p.relative_to(out).as_posix():digest(p)
             for p in sorted(out.rglob('*')) if p.is_file()}))
        print('VERIFIED',result,flush=True)
    except Exception:
        dump(out/'failure.json',dict(trace=traceback.format_exc()))
        raise

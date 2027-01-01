"""REBUILD204. Fresh runs only. No previous runs or planning code as input."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn

from training.physical203 import observation
from training.actor204 import Actor
from training.physics204 import Graph, Physics, labels, losses, difference
from training.meter204 import frozen, make, simulate, ROOT, BASE, LIB
from training.optim204 import Mix, Step, pair, _vector

FULL = 14400
SHORT = 30
REF = 1_000_000.


def put(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, allow_nan=False, ensure_ascii=False), encoding='utf8')
    os.replace(tmp, path)


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Features:
    def __init__(self, net, obs):
        self.net, self.z = net, Graph(obs)
        self.cache = {}
        with torch.no_grad():
            self.static = net.static(self.z)

    @torch.no_grad()
    def __call__(self, x):
        key = x.tobytes()
        if key not in self.cache:
            h, p = self.net(self.z, x, static=self.static)
            self.cache[key] = h.double(), p['total'].item() * FULL / REF
        return self.cache[key][0]

    def cost(self, x):
        self(x)
        return self.cache[x.tobytes()][1]


def flat(loss, module, keep=False):
    params = list(module.parameters())
    grad = torch.autograd.grad(loss, params, retain_graph=keep, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for p,g in zip(params,grad)])


def coeff(cost, b):
    return torch.tensor([sum(cost)/2-b, cost[0]-cost[1]], dtype=torch.double)


def stream(seed, batch, index):
    return np.random.default_rng(np.random.SeedSequence([seed,batch,index]))


class Draw:
    @torch.no_grad()
    def __init__(self, actor, net, folder, rng, audit):
        folder.mkdir()
        self.folder = folder
        self.seed, self.tape, *seeds = map(int, rng.integers(1, 2**31, 4))
        self.obs = observation(make(self.seed,1,'association'))
        self.features = f = Features(net,self.obs)
        m = (self.obs['work'].size + 3)//4
        self.k = k = int(rng.integers(1,m)) if rng.random() < .5 else 0
        self.base = f.cost(np.full(self.obs['work'].shape,-1,dtype=np.int8))
        self.audit = audit
        put(folder/'draw.json', dict(system=self.seed, tape=self.tape, seeds=seeds, k=k,
                                    baseline=self.base, audit=audit))
        a = actor.roll(self.obs, f, seeds[0])
        b = actor.roll(self.obs, f, seeds[1], prefix=(a['trace'],k) if k else None)
        self.data = (a,b)
        self.model = [f.cost(d['x']) for d in self.data]
        self.meta = dict(seed=self.seed, tape=self.tape, k=k, count=m, model=self.model,
                         different=int(np.count_nonzero(a['x']!=b['x'])), baseline=self.base)
        self.path = folder/'paths.pt'
        save(self.path, dict(seed=self.seed, tape=self.tape, k=k, baseline=self.base,
                            arms=[{key:d[key] for key in ('trace','logp','x','snapshots','qinput','q')}
                                  for d in self.data]))
        self.old = [torch.cat(d.pop('dist')) for d in self.data]
        self.jobs = {}

    def launch(self, pool):
        for t in ([FULL,SHORT] if self.audit else [SHORT]):
            self.jobs[t] = [pool.submit(simulate,self.seed,d['x'],self.tape,t,
                            str(self.folder/f'{t}_{i}')) for i,d in enumerate(self.data)]

    def score(self,i,d,actor,features):
        if not getattr(self,'plans',None):
            res = actor.roll(self.obs,features,0,replay=d['trace'])
            return res['x'],res['logp'],torch.cat(res['dist'])
        plan = self.plans[i]
        lp,dist = plan.replay(actor,plan.encode(features))
        return plan.x,lp,dist

    def basis(self, actor, vector=False):
        if vector:
            from training.replay204 import Plan
            self.plans = [Plan(self.obs,d['trace']) for d in self.data]
        # Linearity gives all three estimates from one prefix and two tail scores.
        self.error = 0.
        for i,d in enumerate(self.data):
            x,lp,dist = self.score(i,d,actor,self.features)
            np.testing.assert_array_equal(x,d['x'])
            self.error = max(self.error,float((lp.detach()-d['logp']).abs().max()),
                             abs(float(lp.detach().sum()-d['logp'].sum())),
                             float((dist.detach()-self.old[i]).abs().max()))
            if self.error>1.e-7:
                raise RuntimeError('probability replay mismatch')
            if i==0:
                head = flat(lp[:self.k].sum(),actor,True) if self.k else torch.zeros_like(_vector(actor).detach())
                tail = flat(lp[self.k:].sum(),actor)/2
            else:
                tail -= flat(lp[self.k:].sum(),actor)/2
            del lp,dist
        self.grad = torch.stack((head,tail))
        self.meta['replay'] = self.error

    def results(self,t):
        wall = sum(j.result() for j in self.jobs[t])
        stems = [self.folder/f'{t}_{i}' for i in range(2)]
        with np.load(stems[0].with_suffix('.npz')) as a, np.load(stems[1].with_suffix('.npz')) as b:
            np.testing.assert_array_equal(a['seen'],b['seen'])
            for raw,d in zip((a,b),self.data):
                np.testing.assert_array_equal(raw['target'].reshape(d['x'].shape),d['x'])
            np.testing.assert_array_equal(a['meta'][6:8],b['meta'][6:8])
        records = [json.loads(stem.with_suffix('.json').read_text()) for stem in stems]
        cost = [r['meta']['area']*(FULL/t)/REF for r in records]
        self.meta[str(t)] = [dict(area=r['meta']['area'], reward=-c,
            requests=r['all_requests'], ms=r['delay_ms'], stable=r['stable'], peak=r['meta']['peak'],
            boundary=r['meta']['boundary'], drain=r['meta']['drain_s'], wall=r['wall'],
            components=r['ms'], tail=r['percentiles_s']) for r,c in zip(records,cost)]
        return cost,wall

    def evaluate(self,actor,features,weights):
        ls = []
        kl = 0.
        for i,(d,ref) in enumerate(zip(self.data,self.old)):
            _,logp,lp = self.score(i,d,actor,features)
            kl += (ref.exp()*(ref-lp)).sum().item()
            ls.append(logp)
        head,tail = weights
        return kl, pair(*ls,self.k,head+tail/2,head-tail/2,0.).item()


class Trainer:
    def __init__(self,seed,root,vector=False):
        self.vector = vector
        self.root = root
        self.seed = seed
        self.batch = self.effective = self.corrected = 0
        self.actor = Actor()
        self.snap = nn.ModuleDict({'net':Physics(),'value':self.actor.value})
        self.snap.requires_grad_(False)
        self.actor.value.requires_grad_(True)  # detached in the policy head
        self.learner = copy.deepcopy(self.snap).requires_grad_(True)
        self.adam = torch.optim.AdamW(self.learner.parameters(),lr=.0003,weight_decay=.0001)
        self.mix = Mix()
        self.step = Step()
        self.memory = deque(maxlen=2048)
        self.recent = deque(maxlen=8)
        self.version = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()

    def checkpoint(self,milestone):
        store = dict(version=self.version,seed=self.seed, batch=self.batch, effective=self.effective,
            corrected=self.corrected,actor=self.actor.state_dict(),snap=self.snap.state_dict(),
            learner=self.learner.state_dict(),adam=self.adam.state_dict(),mix=self.mix,step=self.step,
            memory=self.memory,recent=self.recent,random=random.getstate(),torch=torch.get_rng_state())
        save(self.root/'latest.pt',store)
        if milestone:
            save(self.root/f'actor_{self.effective:04}.pt',store)

    def fit(self,rows):
        self.recent.append(rows)
        self.memory.extend(row for row in rows if row[1]==FULL)
        metrics = []
        for i in range(8):
            partial = bool(i%2)
            if i==0 and rows[-1][1]==FULL:
                path,t = rows[-1]
            elif partial:
                path,t = random.choice(rows if i==1 else random.choice(self.recent))
            else:
                path,t = random.choice(self.memory if self.memory and i in (2,6) else rows)
            rec = torch.load(path,weights_only=False,map_location='cpu')
            z = Graph(observation(make(rec['seed'],1,'association')))
            net = self.learner['net']
            self.adam.zero_grad(set_to_none=True)
            static = net.static(z)
            pred,truth,q,availability = [],[],[],[]
            slot = random.randrange(8)
            for j,d in enumerate(rec['arms']):
                x = d['snapshots'][slot] if partial else d['x']
                with np.load(path.parent/f'{t}_{j}.npz') as r:
                    y = labels(z,r,r['transitions'],t)
                truth.append(y)
                pred.append(net(z,x,t==SHORT,static)[1])
                if partial:
                    mask = x<0
                    availability.append(nn.functional.binary_cross_entropy_with_logits(
                        pred[-1]['presence'][mask],z.a(d['x'])[mask]))
                if t==FULL and (path,t) in [entry for rr in self.recent for entry in rr]:
                    value = self.learner['value'](d['qinput']).flatten()
                    target = y['total'].item()*FULL/REF-rec['baseline']
                    q.append(nn.functional.smooth_l1_loss(value,torch.full_like(value,target)))
            absolute = sum(losses(a,b) for a,b in zip(pred,truth))/2
            delta = difference(*pred,*truth)
            conditional = sum(q)/2 if q else 0.
            loss = absolute+delta+conditional+sum(availability)/2
            loss.backward()
            for p in self.learner.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise FloatingPointError('nonfinite physical gradient')
            self.adam.step()
            metrics.append([t,slot if partial else -1,float(absolute.detach()),float(delta.detach()),
                            float(conditional.detach()) if q else None])
        return metrics

    def advance(self,pool):
        self.batch += 1
        start = time.monotonic()
        folder = self.root/f'b{self.batch:06}'
        folder.mkdir()
        rng = stream(self.seed,self.batch,4)
        j = int(rng.integers(4))
        audit = bool(rng.random()<self.mix.p)
        row = dict(batch=self.batch, prior=self.effective, p=self.mix.p, beta=self.mix.beta.tolist(),
                   j=j, audit=audit)
        put(folder/'plan.json',row)
        draws = [None]*4
        for i in [j]+[a for a in range(4) if a!=j]:
            d = Draw(self.actor,self.snap['net'],folder/str(i),stream(self.seed,self.batch,i),audit and i==j)
            draws[i] = d
            d.launch(pool)
            print(folder,i,d.meta,flush=True)
        for d in draws:
            d.basis(self.actor,self.vector)
            put(d.folder/'checked.json',d.meta)
        coeff_s,coeff_m,rows = [],[],[]
        short_time = 0.
        for d in draws:
            cost,t = d.results(SHORT)
            short_time += t
            coeff_s.append(coeff(cost,d.base))
            coeff_m.append(coeff(d.model,d.base))
            rows.append((d.path,SHORT))
        row['samples'] = [d.meta for d in draws]
        put(folder/'short.json',row)
        print('short decisions checked',folder,flush=True)
        if audit:
            full,full_time = draws[j].results(FULL)
            rows.append((draws[j].path,FULL))
            ch = coeff(full,draws[j].base)
            high = ch@draws[j].grad
            row.update(high_norm=high.norm().item(),full_costs=full)
        else:
            high = None
        row['rollout_wall'] = time.monotonic()-start
        cs,cm = torch.stack(coeff_s),torch.stack(coeff_m)
        basis = torch.stack([d.grad for d in draws])
        gs,gm = [torch.einsum('bs,bsd->bd',c,basis) for c in (cs,cm)]
        g = self.mix.combine(gs,gm,high,j)
        low = self.mix.beta[0]*cs+self.mix.beta[1]*cm
        weights = low/4
        if audit:
            weights[j] += (ch-low[j])/self.mix.p
        torch.testing.assert_close(torch.einsum('bs,bsd->d',weights,basis),g,rtol=1e-8,atol=1e-8)
        row['gradient'] = g.norm().item()
        save(folder/'scores.pt',dict(basis=basis,weights=weights,raw=g,short=cs,model=cm,
             full=ch if audit else None,previous_v=self.step.v))
        old = _vector(self.snap['net']).detach().clone()
        last,features = old,[d.features for d in draws]

        @torch.no_grad()
        def evaluate():
            nonlocal last,features
            now = _vector(self.snap['net'])
            if not torch.equal(now,last):
                features = ([d.features for d in draws] if torch.equal(now,old) else
                            [Features(self.snap['net'],d.obs) for d in draws])
                last = now.clone()
            vals = [d.evaluate(self.actor,f,w) for d,f,w in zip(draws,features,weights)]
            return sum(t[0] for t in vals)/8,sum(t[1] for t in vals)

        def supervise():
            row['actor_wall'] = time.monotonic()-start-row['rollout_wall']
            mark = time.monotonic()
            row['physical'] = self.fit(rows)
            row['fit_wall'] = time.monotonic()-mark
        row['step'] = self.step.step(self.actor,self.snap,self.learner,g,evaluate,supervise)
        if audit:
            self.mix.observe(gs[j],gm[j],high,short_time,full_time)
        accepted = row['step']['accepted']
        self.effective += int(accepted)
        self.corrected += int(accepted and audit)
        row.update(effective=self.effective,corrected=self.corrected,wall=time.monotonic()-start)
        mark = accepted and (self.effective%128==0 or self.effective==1000)
        self.checkpoint(mark)
        put(folder/'update.json',row)
        with (self.root/'updates.jsonl').open('a') as log:
            print(json.dumps(row,allow_nan=False),file=log)
        print('update',self.batch,self.effective,row['wall'],row['step'],flush=True)
        if mark:
            self.panel(pool)

    @torch.no_grad()
    def panel(self,pool):
        dest = self.root/f'validation_{self.effective:04}'
        dest.mkdir()
        jobs = []
        for key in range(2048100,2048116):
            o = observation(make(key,1,'association'))
            d = self.actor.roll(o,Features(self.snap['net'],o),key+100)
            save(dest/f'{key}.pt',dict(x=d['x'],trace=d['trace'],logp=d['logp']))
            jobs.append(pool.submit(simulate,key,d['x'],key+200,FULL,str(dest/str(key))))
        times = [j.result() for j in jobs]
        stats = [json.loads(p.read_text()) for p in sorted(dest.glob('*.json'))]
        put(dest/'panel.json',dict(wall_sum=sum(times),stable=sum(s['stable'] for s in stats),
            delay_ms=1000*sum(s['meta']['area'] for s in stats)/sum(s['all_requests'] for s in stats)))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--label',required=True)
    parser.add_argument('--updates',type=int,default=2048)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--vector',action='store_true')
    parser.add_argument('--certified-meter',type=str)
    opt = parser.parse_args(argv)
    if not opt.label.isidentifier() or opt.updates<=0:
        raise ValueError('new run name and positive update budget required')
    frozen()
    torch.set_num_threads(1)
    random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    root = ROOT/opt.label
    root.mkdir(exist_ok=False)
    from training import meter204
    if opt.certified_meter:
        folder = ROOT/opt.certified_meter
        if not opt.certified_meter.isidentifier():
            raise ValueError('invalid independent meter label')
        for arm in (0,1):
            record = json.loads((folder/f'verified_{arm}.json').read_text())
            if not record['identical'] or record['digest']!=hashlib.sha256((folder/'fast.dll').read_bytes()).hexdigest():
                raise ValueError('missing exact full physical validation')
        meter204.LIB=folder/'fast.dll'
    trainer = Trainer(opt.seed,root,opt.vector)
    put(root/'run.json',dict(**vars(opt),version=trainer.version,base=BASE,ref=REF,
        dll=hashlib.sha256(meter204.LIB.read_bytes()).hexdigest(),torch=torch.__version__,numpy=np.__version__,
        pid=os.getpid(),start=time.time(),initialization='scratch'))
    trainer.checkpoint(True)
    with ThreadPoolExecutor(max_workers=opt.workers) as pool:
        while trainer.effective<opt.updates:
            trainer.advance(pool)

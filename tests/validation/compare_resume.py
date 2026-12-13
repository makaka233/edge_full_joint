#!/usr/bin/env python3
"""Compare continuous/resumed outputs without advancing physical time.

Checkpoint comparison is opt-in and loads only trusted, locally generated
Torch checkpoints. Pickle/ZIP byte identity is reported, not used as a proxy
for equality of restored model, optimizer, replay or RNG state.
"""
from pathlib import Path
from collections import Counter, deque
from dataclasses import fields, is_dataclass
import argparse,csv,hashlib,json,re,sys


def complete_run(folder, seed):
    summary = json.loads((folder / f'seed{seed}_summary.json').read_text())
    steps = summary['gs']
    if (summary['status'] != 'DONE' or summary['seed'] != seed
            or type(steps) is not int or steps < 1):
        raise AssertionError('Not a nonempty completed run of the expected seed')
    ledgers = {}
    for kind in ('raw', 'engineering'):
        with (folder / f'seed{seed}_{kind}.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        if [int(row['gs']) for row in rows] != list(range(steps)):
            raise AssertionError(f'{kind}: empty, missing, duplicate or unordered GS ledger')
        ledgers[kind] = rows
    raw = ledgers['raw']
    if any(row['reward_source'] != 'FULL_PHYSICAL_ARRIVAL_PERIOD'
           or int(row['arrived']) != int(row['completed']) + int(row['timed_out']) for row in raw):
        raise AssertionError('Unsettled or wrong-source reward ledger')
    if (sum(int(row['arrived']) for row in raw) != summary['requests']
            or sum(int(row['timed_out']) for row in raw) != summary['timeouts']
            or sum(int(row['arrivals']) for row in ledgers['engineering']) != summary['requests']
            or [float(row['reward_raw']) for row in raw] != summary['raw_rewards']
            or [float(row['e2e_penalized_ms']) for row in raw] != summary['e2e_ms']
            or summary['final_physical_seconds'] != steps * 7200 + 1.50001
            or summary['final_physics_verify']['code'] != 0):
        raise AssertionError('Summary disagrees with ledger or terminal physical clock')
    return summary



def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def run(a,b,seed):
    left,right=Path(a),Path(b)
    names=[f'seed{seed}_raw.csv',f'seed{seed}_engineering.csv']
    result={}
    for name in names:
        p=left/name;q=right/name
        if not p.exists() or not q.exists():raise FileNotFoundError(name)
        with p.open(newline='') as stream:x=list(csv.DictReader(stream))
        with q.open(newline='') as stream:y=list(csv.DictReader(stream))
        if len(x)!=len(y):raise AssertionError(f'{name}: GS length mismatch')
        keys=set(x[0]) if x else set()
        if keys!=(set(y[0]) if y else set()):raise AssertionError(f'{name}: schema mismatch')
        ignored={'rss_max_kib'} if 'engineering' in name else set()
        diffs=[]
        for i,(u,v) in enumerate(zip(x,y)):
            for k in sorted(keys-ignored):
                if u[k]!=v[k]:diffs.append((i,k,u[k],v[k]))
        if diffs:raise AssertionError(f'{name}: first mismatch {diffs[0]} (total {len(diffs)})')
        result[name]=dict(rows=len(x),deterministic_fields_equal=True,
                          exact_bytes=digest(p)==digest(q),left_sha256=digest(p),
                          right_sha256=digest(q),excluded_fields=sorted(ignored))
    return result


class StateComparison:
    """Exact recursive value comparison with explicit handlers, no repr fallback."""
    def __init__(self):
        import numpy as np
        import torch
        self.np=np;self.torch=torch
        self.counts=Counter();self.seen={};self.excluded=[]

    def require(self,condition,path,reason):
        if not condition:raise AssertionError(f'{path}: {reason}')

    def equal(self,a,b,path='state'):
        np,torch=self.np,self.torch
        self.require(type(a) is type(b),path,f'type differs: {type(a).__name__}/{type(b).__name__}')
        if isinstance(a,torch.Tensor):
            self.counts['tensors']+=1
            self.require(a.dtype==b.dtype and a.shape==b.shape,path,'tensor dtype/shape differs')
            self.require(a.requires_grad==b.requires_grad,path,'tensor requires_grad differs')
            self.require(torch.equal(a.detach().cpu(),b.detach().cpu()),path,'tensor values differ')
            return
        if isinstance(a,np.ndarray):
            self.counts['arrays']+=1
            self.require(a.dtype==b.dtype and a.shape==b.shape,path,'array dtype/shape differs')
            self.require(np.array_equal(a,b),path,'array values differ')
            return
        if isinstance(a,(str,bytes,bool,int,float,complex,type(None),np.generic)):
            self.counts['scalars']+=1
            self.require(a==b,path,'scalar value differs')
            return
        pair=(id(a),id(b))
        if pair in self.seen:return
        # Hold the objects too: temporary state_dict objects can otherwise be
        # freed and have their ids reused by a later unrelated comparison.
        self.seen[pair]=(a,b)
        if isinstance(a,torch.nn.Module):
            self.counts['networks']+=1
            self.equal(a.state_dict(),b.state_dict(),path+'.state_dict')
            ma=[(n,type(m).__module__,type(m).__qualname__,m.training) for n,m in a.named_modules()]
            mb=[(n,type(m).__module__,type(m).__qualname__,m.training) for n,m in b.named_modules()]
            self.equal(ma,mb,path+'.module_modes')
            self.equal([(n,p.requires_grad) for n,p in a.named_parameters()],
                       [(n,p.requires_grad) for n,p in b.named_parameters()],path+'.requires_grad')
        elif isinstance(a,torch.optim.Optimizer):
            self.counts['optimizers']+=1
            self.equal(a.state_dict(),b.state_dict(),path+'.state_dict')
        elif isinstance(a,torch.Generator):
            self.counts['rngs']+=1
            self.require(a.device==b.device,path,'generator device differs')
            self.equal(a.get_state(),b.get_state(),path+'.get_state')
        elif isinstance(a,np.random.Generator):
            self.counts['rngs']+=1
            self.require(type(a.bit_generator) is type(b.bit_generator),path,'bit generator differs')
            self.equal(a.bit_generator.state,b.bit_generator.state,path+'.bit_generator.state')
        elif isinstance(a,np.random.RandomState):
            self.counts['rngs']+=1
            self.equal(a.get_state(),b.get_state(),path+'.get_state')
        elif isinstance(a,dict):
            self.counts['mappings']+=1
            # Iteration order can affect RNG consumption and is part of this state.
            self.require(list(a)==list(b),path,'mapping keys/order differ')
            for key in a:
                if key=='rss_max_kib' and path.startswith('state.engine_history['):
                    self.excluded.append(path+'.rss_max_kib')
                    continue
                self.equal(a[key],b[key],f'{path}.{key}')
        elif isinstance(a,(list,tuple,deque)):
            self.counts['sequences']+=1
            self.require(len(a)==len(b),path,'sequence length differs')
            if isinstance(a,deque):self.require(a.maxlen==b.maxlen,path,'deque capacity differs')
            for i,(u,v) in enumerate(zip(a,b)):self.equal(u,v,f'{path}[{i}]')
        elif isinstance(a,(set,frozenset)):
            self.counts['sets']+=1
            self.require(a==b,path,'set contents differ')
        elif is_dataclass(a):
            self.counts['dataclasses']+=1
            for field in fields(a):self.equal(getattr(a,field.name),getattr(b,field.name),path+'.'+field.name)
        elif hasattr(a,'__dict__'):
            self.counts['objects']+=1
            # StrictS.__setstate__ already restores every packed replay field.
            # Inspect that complete data; __getstate__ would unnecessarily load
            # simulation.environment only to repack it. No native DLL is needed here.
            self.equal(vars(a),vars(b),path+'.__dict__')
        else:
            raise TypeError(f'{path}: unsupported state type {type(a).__module__}.{type(a).__qualname__}')


def optimizer_bindings(state):
    """Unpickling must retain optimizer references to the actual working models."""
    counts={}
    for name,optimizer,model in (
        ('S',state['s'].optimizer,state['s'].online),
        ('D',state['d'].dopt,state['d'].d),
        ('T',state['d'].topt,state['d'].t)):
        params=[p for group in optimizer.param_groups for p in group['params']]
        actual=list(model.parameters())
        if len(params)!=len(actual) or any(x is not y for x,y in zip(params,actual)):
            raise AssertionError(f'{name}: optimizer parameters are not bound to the working network')
        counts[name]=len(actual)
    return counts


def checked_manifest(folder):
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    if not {'physical.bin','learner.pt'}<=set(manifest['files']):
        raise AssertionError(f'{folder}: required checkpoint files missing from manifest')
    for name,sha in manifest['files'].items():
        item=Path(name)
        if item.is_absolute() or len(item.parts)!=1:
            raise AssertionError(f'{folder}: unsafe manifest file name')
        if digest(folder/item)!=sha:
            raise AssertionError(f'{folder/name}: checkpoint integrity mismatch')
    return manifest


def compare_checkpoints(a,b,seed):
    # The package is self-contained; importing its learner classes does not
    # construct a simulator or advance it. Only load trusted local checkpoints.
    import torch
    roots=[Path(x)/f'seed{seed}_checkpoints' for x in (a,b)]
    names=[sorted(p.name for p in root.iterdir()
                  if p.is_dir() and re.fullmatch(r'gs\d{5}',p.name)) for root in roots]
    if not names[0] or names[0]!=names[1]:
        raise AssertionError('Checkpoint GS sets are empty or unequal')
    result={}
    for name in names[0]:
        left,right=(root/name for root in roots)
        lm,rm=checked_manifest(left),checked_manifest(right)
        # The sole manifest exception is the independently verified learner ZIP
        # hash; all code/config/physical identities must still match exactly.
        lc=json.loads(json.dumps(lm));rc=json.loads(json.dumps(rm))
        lc['files'].pop('learner.pt');rc['files'].pop('learner.pt')
        if lc!=rc:raise AssertionError(f'{name}: checkpoint manifests differ beyond learner.pt hash')
        if lm['seed']!=seed or lm['next_period']!=int(name[2:]):
            raise AssertionError(f'{name}: checkpoint seed/period mismatch')
        if lm['physical_verify']['code']!=0:
            raise AssertionError(f'{name}: saved physical conservation did not pass')
        ls=torch.load(left/'learner.pt',map_location='cpu',weights_only=False)
        rs=torch.load(right/'learner.pt',map_location='cpu',weights_only=False)
        bindings=[optimizer_bindings(x) for x in (ls,rs)]
        cmp=StateComparison();cmp.equal(ls,rs)
        result[name]=dict(
            manifest_equal_except_learner_zip_hash=True,files_integrity_verified=True,
            physical_bin_exact=True,physical_sha256=lm['files']['physical.bin'],
            learner_zip_exact=lm['files']['learner.pt']==rm['files']['learner.pt'],
            learner_left_sha256=lm['files']['learner.pt'],
            learner_right_sha256=rm['files']['learner.pt'],
            restored_learning_state_exact=True,
            optimizer_bindings=bindings[0],top_level_keys=list(ls),
            compared_nodes=dict(cmp.counts),excluded_machine_statistics=cmp.excluded,
            boundary='Pre-final-deadline-tail GS checkpoint; compare final CSV separately')
        if bindings[0]!=bindings[1]:raise AssertionError(f'{name}: optimizer binding counts differ')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('continuous');parser.add_argument('resumed')
    parser.add_argument('--seed',type=int,default=13)
    parser.add_argument('--checkpoints',action='store_true',
                        help='Also inspect trusted local full-state checkpoints; never run physics')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    try:
        result=run(args.continuous,args.resumed,args.seed)
        if args.checkpoints:
            result['checkpoints']=compare_checkpoints(args.continuous,args.resumed,args.seed)
        result['status']='PASS'
        code=0
    except (AssertionError,TypeError,ValueError,OSError,KeyError) as error:
        result=dict(status='FAIL',error=f'{type(error).__name__}: {error}')
        code=1
    body=json.dumps(result,indent=2)+'\n'
    print(body)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(body,encoding='utf-8')
    return code


if __name__=='__main__':raise SystemExit(main())

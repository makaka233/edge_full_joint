"""D05 invariants and one tiny replay through the real engine and observer."""
import itertools
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import main
from agents.deployment.parallel import VotePlacement
from comparison.d03 import H, ARR, SCB, evaluate_root, initial, initial_state, generator
from comparison.d05 import (Experiment, Request, bind, build, policy, support_latent,
                            Runner, TRAIN, VALID)
from simulation.reward import legal
from training.deployment import DeploymentUpdate, physical_contrast, vote_pair


def test_d05_dispatch(tmp_path,monkeypatch,capsys):
    assert set(TRAIN).isdisjoint(VALID)
    monkeypatch.setattr(main,'RESULTS',tmp_path)
    for flag in ([],['--physical']):
        assert main.main(['d05','--dry-run','--output',str(tmp_path/'out'),*flag])==0
        log = capsys.readouterr().out
        assert 'comparison.d05' in log
        assert '"physical_execution_possible": '+str(bool(flag)).lower() in log


def test_d05_exhaustive_tiny_and_parallel_batches():
    d=VotePlacement([[2,2],[1,1],[1,1]],[[3,3],[2,2],[1,1]])
    masks=np.array(list(itertools.product([0,1],repeat=9)),bool).reshape(-1,3,3)
    targets=np.stack([x for x in masks if x.any(1).all() and
                      (x.T@d.stage.numpy()<=d.node.numpy()).all()])
    assert len(targets)==28
    np.testing.assert_array_equal(d(support_latent(targets).view(2,2,7,-1)).view(-1,3,3),targets)
    full=VotePlacement()
    for z in (torch.zeros(1852),torch.full((1852,),-20.),torch.ones(1852)):
        assert legal(full(z).numpy())
    rng=generator(5,42)
    for _ in range(32):
        z=torch.randn((4,8,1852),generator=rng)
        x=full(z)
        assert all(legal(m) for m in x.view(-1,28,32).numpy())
        assert torch.equal(x[0,0],full(z[0,0]))


def test_d05_preserve_only_host_for_heavy_stage():
    d=VotePlacement([[2,2],[1,1],[1,1]],[[2,2],[2,2],[1,1]])
    # Both small stages request restricted hosts. Locking both would
    # strand the heavy loser, so the lower priority lock is withheld.
    u=torch.tensor([[2.,1.,9.],[3.,0.,0.],[0.,4.,0.]])
    locks=d._locks(u)
    assert locks.sum()==1 and locks[2,1]
    out=d._coverage(u,torch.zeros(3),torch.zeros(3))
    assert out[0,0] and out[1,2] and out[2,1]
    assert torch.equal(out,d._coverage(u-100,torch.ones(3),torch.ones(3)))


def test_d05_credit_raw_and_stops():
    def record(k,reward=None):
        return dict(passed=k,complete=None if reward is None else dict(reward=reward))
    a,b,base=record(480,-7.),record(480,-19.),record(480,-10.)
    fail=record(300)
    assert physical_contrast(a,b,base)['reward_gap']==12
    assert physical_contrast(a,b,base)['weight']==-physical_contrast(b,a,base)['weight']
    assert physical_contrast(a,fail,base)['weight']==1.
    assert physical_contrast(fail,record(420),base)['weight']==-.5
    assert physical_contrast(fail,fail)['weight']==0.
    assert physical_contrast(record(480),fail)['reward_gap'] is None
    with pytest.raises(ValueError):
        physical_contrast(record(200,-3.),b)
    with pytest.raises(ValueError):
        physical_contrast(a,record(480,float('nan')))


def test_d05_coordinate_and_update_constraints():
    r=Runner()
    obs=initial_state(r)
    r.close()
    a=policy(13,'joint').eval()
    b=policy(13,'vote').eval()
    z0=a.anchor(obs)
    with torch.no_grad():
        torch.testing.assert_close(a(obs),b(obs))
        assert (a.scales(z0)>0).all()
    pair=vote_pair(a,obs,generator(1))
    update=DeploymentUpdate(a)
    assert not update.update([(pair,0.)])['applied']
    result=update.update([(pair,1.)])
    assert result['applied'] and result['max_step']<=2 and result['max_total']<=6
    assert a.level.item()!=0
    assert all(p.grad is None for p in a.reference.parameters())
    with torch.no_grad():
        torch.testing.assert_close(a.coordinates(obs,z0)[-896:].sum(),
                                   a.level*896**.5,rtol=1e-4,atol=1e-4)
        torch.testing.assert_close(b(obs),z0)
    with pytest.raises(ValueError):
        update.update([(pair,1.)])
    rollback=DeploymentUpdate(b,1e-12,1e-12)
    rejected=rollback.update([(vote_pair(b,obs,generator(2)),1.)])
    assert not rejected['applied'] and not rollback.optimizer.state
    with torch.no_grad():
        torch.testing.assert_close(b(obs),z0)


def test_d05_native_observer_and_reuse(tmp_path,monkeypatch):
    monkeypatch.setenv('ZIG_GLOBAL_CACHE_DIR',str(tmp_path/'global'))
    monkeypatch.setenv('ZIG_LOCAL_CACHE_DIR',str(tmp_path/'local'))
    lib,_=build(tmp_path)
    bind(lib)
    tapes={}
    for s in (1,2):
        rows=np.zeros(4,dtype=ARR)
        rows['t']=[.5*s,H-1e-5,H+1.,2*H-1e-5]
        rows['svc']=s
        rows['id']=rows['user']=np.arange(4)
        counts=np.zeros((32,10),dtype=int)
        counts[0,s]=2
        tapes[s]=SimpleNamespace(seed=s,cut=[0,2,4,4],rows=rows,times=rows['t'],identity=s,
              history=lambda c=counts: SimpleNamespace(macro_time=H,period=2,history=[c]))
    x=initial(41).astype(bool)
    with ThreadPoolExecutor(max_workers=2) as pool:
        ex=Experiment(tmp_path,pool,lib,tapes)
        reqs=[Request(f'case-{s}',s,x,policy(13,'joint').eval(),generator(s),True) for s in tapes]
        rows=ex.run(reqs+[Request('dup',1,x,None,None)],'tiny')
    assert rows['dup']['outcomes']['hold']['seconds']==0
    for s in tapes:
        row=rows[f'case-{s}']
        ref=evaluate_root(tmp_path,SCB(('load_aware',lib)),tapes[s],x,f'ref-{s}',{}, {},{'ok':1})
        assert row['outcomes']['hold']['complete']==ref['outcomes']['hold']['complete']
        assert row['outcomes']['positive']['complete']['counts']==[2,2]
        assert row['outcomes']['negative']['passed']==480

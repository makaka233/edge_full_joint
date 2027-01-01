"""Full-size integration test. No actor update or historical model input."""
import tempfile
from pathlib import Path
import torch
import numpy as np

from training.run204 import Trainer, Draw, ROOT, make, pair, coeff, labels, losses, difference, Graph
from training.meter204 import execute, frozen


def test_pair_on_frozen_simulator():
    frozen()
    torch.set_num_threads(1)
    torch.manual_seed(204)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        t = Trainer(204,Path(tmp))
        d = Draw(t.actor,t.snap['net'],Path(tmp)/'draw',np.random.default_rng(94343),True)
        d.basis(t.actor)
        kl,score = d.evaluate(t.actor,d.features,coeff([.8,1.1],d.base))
        assert abs(kl)<1.e-9 and d.error<=1.e-7
        a,b=d.data
        expected=pair(a['logp'],b['logp'],d.k,.8,1.1,d.base)
        assert abs(float(expected)-score)<1.e-8
        assert torch.isfinite(d.grad).all()
        w=make(d.seed,1,'association')
        samples=[]
        z=Graph(d.obs)
        model=t.learner['net']
        for ix,item in enumerate(d.data):
            x=item['x']
            r,c,stat,_=execute(w,x,d.tape,2)
            old=execute(w,x,d.tape,2,False)[0]
            for key in old:
                np.testing.assert_array_equal(r[key],old[key])
            np.testing.assert_array_equal(r['target'],x)
            y=labels(z,r,c,2)
            _,p=model(z,item['snapshots'][4],True)
            samples.append((p,y,r))
            assert len(item['snapshots'])==8 and stat['meta']['open']==0
            torch.testing.assert_close(p['visits'].sum(1),p['rates'][z.biz])
        (p,y,r),(q,v,s)=samples
        np.testing.assert_array_equal(r['seen'],s['seen'])
        np.testing.assert_array_equal(r['meta'][6:8],s['meta'][6:8])
        (losses(p,y)+losses(q,v)+difference(p,q,y,v)).backward()
        assert all(torch.isfinite(x.grad).all() for x in model.parameters() if x.grad is not None)
        assert not any(x.grad is not None for x in t.actor.parameters())
        print('verified',w['work'].shape,d.k,d.error,kl,stat['all_requests'])

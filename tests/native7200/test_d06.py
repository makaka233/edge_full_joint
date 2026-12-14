"""Deployment D06. Algebra and update tests, no policy training on demands."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from agents.deployment.d06 import Matrix,SIGMA
from comparison.d06 import keys,model,fingerprint
from comparison.d06_physical import local_value
from simulation.reward import legal
from simulation.topology import PlacementState
from training.d06 import Learner,Sample,Outcome,compare


def obs():
    return PlacementState(torch.ones(2,32,10)*7200,torch.zeros(28,32),torch.zeros(28,32),
                          torch.zeros(28,32),torch.zeros(104),torch.zeros(2))


def test_certificate_and_orthogonality():
    d = Matrix([[2,1],[1,2],[1,1]],[[2,2],[3,3],[1,2]])
    bits = ((torch.arange(512)[:,None]>>torch.arange(9))%2).bool().view(-1,3,3)
    valid = bits.any(-1).all(1) & (bits.transpose(1,2).double()@d.stage<=d.node).all(-1).all(-1)
    y = bits[valid]
    assert len(y)==19
    z = 2*y.double()-1
    z.scatter_(-1,y.long().argmax(-1,keepdim=True),2.)
    assert torch.equal(d(z),y)
    z = torch.randn(28,32,dtype=torch.double)
    d = Matrix()
    pieces = d.split(z)
    torch.testing.assert_close(pieces.sum(0),z*d.fit)
    gram = pieces.flatten(1)@pieces.flatten(1).T
    torch.testing.assert_close(gram,torch.diag(gram.diag()))


def test_independent_sampling_and_no_future():
    a = model(13,1)
    state = obs()
    moves,base,other = a.propose(state,keys(13,999,1))
    assert all(legal(x.numpy()) for x in moves)
    for k in range(3):
        changed = base.clone()
        changed[k] = other[k]
        assert torch.equal(a.decode(changed.sum(0)),moves[k+1])
    modified = replace(state,counts=torch.cat([state.counts*5,state.counts]),phase=torch.ones(2))
    torch.testing.assert_close(a(state),a(modified),atol=0,rtol=0)
    with pytest.raises(ValueError):
        a.propose(state,[1]*6)


def test_completion_preference_and_residual_time():
    a,b,c,d = Outcome(30,None),Outcome(80,None),Outcome(7201,-5.),Outcome(7201,-4.)
    assert compare(b,a)>0 and compare(c,b)==1 and compare(d,c)==.5
    assert compare(c,d)==-compare(d,c)
    prior = np.array([[100,2,40,6]])
    end = np.array([[100,0,48,0],[120,0,30,0]])
    assert local_value(prior,end)==(.25,.02)
    with pytest.raises(ValueError):
        local_value(prior,prior)


def test_learning_and_rejection():
    a = model(14,1)
    learner = Learner(a)
    state = obs()
    _,base,other = a.propose(state,keys(14,999,1))
    good,bad = Outcome(7201,-3.),Outcome(55,None)
    sample = Sample(state,base,other,(good,bad,good,bad))
    before = [fingerprint(b) for b in a.blocks]
    with pytest.raises(ValueError):
        learner.update([replace(sample,outcomes=(good,bad))],1)
    result = learner.update([sample],1)
    assert 0<result['blocks']['global']['kl']<=.02
    assert 0<result['blocks']['location']['kl']<=.02
    assert result['blocks']['allocation']['scale']==0
    assert [(fingerprint(net)!=old) for net,old in zip(a.blocks,before)]==[True,False,True]
    before = fingerprint(a)
    learner.update([replace(sample,outcomes=(good,)*4)],1)
    assert fingerprint(a)==before
    assert learner.update([],6)['states']==0

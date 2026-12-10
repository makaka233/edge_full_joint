"""Analytical continuously updated KKT, distinct from historical piecewise KKT."""
import heapq
import math
import numpy as np
import pytest
from edge_joint.multiscale.virtual_kkt import VirtualKKTResource, convert_empty_native_resources


class Clock:
    def __init__(self):
        self.now=0.
        self.heap=[]
        self.serial=0
        self.job_counter=0
        self.stale_events=0
        self.resource_credit=False
        self.profile={'kkt_seconds':0.}
    def push(self,when,kind,payload):
        self.serial+=1
        heapq.heappush(self.heap,(when,self.serial,kind,payload))
    def until(self,t):
        while self.heap and self.heap[0][0]<=t:
            self.now,_,kind,payload=heapq.heappop(self.heap)
            assert kind=='resource'
            payload[0].complete(payload[1])
        self.now=float(t)


def test_single_job_instantaneous_sqrt_kkt_finishes_at_exact_work_capacity():
    s=Clock();r=VirtualKKTResource(s,2.,'cpu')
    completed=[]
    r.add(10.,lambda:completed.append(s.now))
    assert len(r.jobs)==1
    assert next(iter(r.jobs.values())).rate==pytest.approx(2.)
    s.until(4.)
    assert r.outstanding()==pytest.approx(2.)
    s.until(5.)
    assert completed==pytest.approx([5.])
    assert r.outstanding()==pytest.approx(0.,abs=1e-10)
    assert r.submitted==pytest.approx(r.served,abs=1e-8)


def test_sqrt_kkt_two_jobs_known_exact_completion_times():
    s=Clock();r=VirtualKKTResource(s,1.,'cpu')
    completed=[]
    r.add(1.,lambda:completed.append(('small',s.now)))
    r.add(4.,lambda:completed.append(('large',s.now)))
    # Instantaneous sqrt-KKT: virtual y values (1,2), dy/dt=-1/(2(3-2*x)).
    # Small job completes at 4s; remaining large job finishes at 5s.
    s.until(3.)
    assert not completed
    s.until(4.)
    assert completed[0][0]=='small'
    assert completed[0][1]==pytest.approx(4.)
    s.until(5.)
    assert completed[1][0]=='large'
    assert completed[1][1]==pytest.approx(5.)
    assert r.total_work==pytest.approx(0.,abs=1e-9)
    assert r.served==pytest.approx(5.,abs=1e-9)


def test_continuous_kkt_redistributes_after_arrivals():
    s=Clock();r=VirtualKKTResource(s,4.,'cpu')
    times=[]
    r.add(5.,lambda:times.append(s.now))
    s.until(.5)
    r.add(8.,lambda:times.append(s.now))
    s.until(5.)
    assert len(times)==2
    assert times==sorted(times)
    assert r.served==pytest.approx(13.,abs=1e-7)
    assert r.outstanding()==pytest.approx(0.,abs=1e-7)
    assert r.submitted-r.served==pytest.approx(0.,abs=1e-7)


def test_equal_share_wireless_matches_native_total_service_rate():
    s=Clock();r=VirtualKKTResource(s,2.,'wireless')
    times=[]
    r.add(3.,lambda:times.append(('a',s.now)))
    r.add(5.,lambda:times.append(('b',s.now)))
    s.until(3.)
    assert times==[('a',pytest.approx(3.))]
    assert r.outstanding()==pytest.approx(2.)
    s.until(4.)
    assert times[-1][0]=='b'
    assert times[-1][1]==pytest.approx(4.)
    assert r.submitted==pytest.approx(r.served)


def test_large_active_queue_does_not_require_per_job_rate_reallocation():
    s=Clock();r=VirtualKKTResource(s,100.,'wired')
    for _ in range(10000):r.add(1.,lambda:None)
    assert len(r.jobs)==10000
    assert r.outstanding()==pytest.approx(10000.)
    s.until(50.)
    assert r.outstanding()==pytest.approx(5000.,rel=1e-10)
    values=list(r.jobs.values())
    assert len(values)==10000
    assert sum(x.remaining for x in values)==pytest.approx(5000.,rel=1e-10)
    assert sum(x.rate for x in values)==pytest.approx(100.,rel=1e-10)
    s.until(100.)
    assert r.submitted==pytest.approx(r.served,abs=1e-6)
    assert not r.jobs


def test_cannot_convert_nonempty_original_queues():
    class Stub:
        active_requests=1
        heap=[]
        resources=[]
    with pytest.raises(ValueError):convert_empty_native_resources(Stub())


def test_job_proxy_stage_tag_writes_underlying_entry():
    s=Clock();r=VirtualKKTResource(s,1.,'cpu')
    k=r.add(1.,lambda:None)
    r.jobs[k].stage_id=12
    assert r.jobs[k].stage_id==12
    s.until(1.)
    assert not r.jobs


def test_virtual_coordinate_rebases_after_idle_then_restarts():
    s=Clock();r=VirtualKKTResource(s,2.,'cpu')
    completed=[]
    for _ in range(2000):r.add(1.,lambda:completed.append(s.now))
    s.until(1000.)
    assert len(completed)==2000 and not r.jobs
    assert r.x==0. and r.sum_y==0.
    s.now=1200.
    r.add(2.,lambda:completed.append(s.now))
    s.until(1201.)
    assert len(completed)==2001
    assert completed[-1]==pytest.approx(1201.)
    assert r.submitted==pytest.approx(r.served,abs=1e-8)

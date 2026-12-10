import time,psutil,os,faulthandler
faulthandler.dump_traceback_later(48,repeat=True)
from edge_d.world import make_world
from research.PHYSICAL_REBUILD_P0.smoke import pick,make_legal_layout
from research.PHYSICAL_REBUILD_P3.exact_benchmark import tape_for
from edge_joint.physical_rebuild.p4_streaming import StreamingFastPeriodSimulator
from edge_joint.physical_rebuild.p4_runner import BoundedMacroRunner
A=tape_for(7200,20,101023)
env=make_world(20261210,0,'holdout');sim=StreamingFastPeriodSimulator(env,make_legal_layout(env),pick,1,0,False,request_timeout_seconds=1.5)
r=BoundedMacroRunner(sim,archive_root='/mnt/data/p4_work/profile_archive2',scheduler_identity='frozen',environment_identity='test',chunk_seconds=24.)
base=r._collect_chunk
last=time.perf_counter();start=last
import types
def cb(self,sim):
 global last
 before=time.perf_counter()
 base(sim)
 after=time.perf_counter()
 if round(sim.now)%240==0 or sim.now > 3100:
  print('PROFILE',sim.now,'wall',round(after-start,2),'last240',round(after-last,2),'archive_ms',round(1000*(after-before),1),'retained',sim.requests.retained_count,'pend',len(self.scores.pending),'heap',len(sim.heap),'rssMB',round(psutil.Process().memory_info().rss/1e6,1),flush=True)
  last=after
r._collect_chunk=types.MethodType(cb,r)
r.step_macro(A,tape_complete=True)
print('FINISHED',time.perf_counter()-start)

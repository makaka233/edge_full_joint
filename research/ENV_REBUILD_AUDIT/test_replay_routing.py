"""Zero-GS control-flow regression: staged replay cannot feed OutcomeScheduler."""
from types import SimpleNamespace
from pathlib import Path
import os
from edge_joint.adaptive_training import PeriodUpdates
from research.D_LEARNED.evaluate import restored

def test_full_stage_replay_is_not_outcome_history():
    # Only a sentinel replay adapter is synthetic. No rewards/weights are invented,
    # no physical samples are claimed, and no optimizer step is executed.
    history=(Path(os.environ['ENV_REBUILD_HISTORY']) if 'ENV_REBUILD_HISTORY' in os.environ else
             next(p for p in Path(__file__).resolve().parents if (p/'runs/results/DST_cold_v2_4400/snapshots/20261113/704.pt').is_file()))
    checkpoint=history/'runs/results/DST_cold_v2_4400/snapshots/20261113/704.pt'
    learner,_=restored(checkpoint)
    assert len(learner.s.history)==0  # frozen snapshot intentionally omits history
    class FullStageReplay:
        def __init__(self):self.added=0
        def add(self,values):self.added+=len(values)
        def prune(self,gs):pass
        def __len__(self):return 25000
        def sample(self,*args,**kwargs):raise AssertionError('Stage replay unexpectedly sampled')
    replay=FullStageReplay();before=learner.hashes();count=learner.s.updates
    update=PeriodUpdates(learner.cfg,learner.s,replay,1)
    result=update.advance([SimpleNamespace(collection_step=1)],1)
    assert replay.added==1 and result['optimizer_steps']==0 and result['deferred_steps']==8
    assert learner.s.updates==count and learner.hashes()==before

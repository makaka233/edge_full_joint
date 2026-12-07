"""Original eight-period D/S learning with an optional physical branch comparison."""
from dataclasses import replace

from edge_joint import adaptive_training as training, matched_service as native
from scripts import exp090_run as metrics, exp093_learning as completion


def episode(learners, case, candidate, auxiliary=None, factual_stages=None, *, freeze_scheduler=False):
    index = learners.episodes + 1
    cfg = replace(learners.cfg, periods=8, freeze_ds=False)
    if freeze_scheduler:
        # A zero optimizer budget preserves exploration, transition admission and
        # replay eviction, all of which are disabled by the older freeze_s mode.
        cfg = replace(cfg, s_updates_per_gs=0)
    env = native.world(case, candidate)
    holder = {}
    def boundary(env, sim, period, phase):
        if phase == 'end':
            holder['sim'] = sim
    updates = training.PeriodUpdates(cfg, learners.s, learners.sreplay, index)
    # Each real timing-window cohort enters the same native replay at the
    # corresponding scheduling clock. This adds zero optimizer steps.
    if factual_stages is not None:
        original = updates.advance
        def advance(transitions, gs):
            learners.sreplay.add(factual_stages[gs - learners.steps - 1])
            return original(transitions, gs)
        updates.advance = advance
    rows, credit, transitions = training.episode(
        cfg, env, learners.d, learners.s, learners.gate, case['scene'], case['split'], index,
        control=training.RolloutControl(environment_seed=case['population'], decoder_seed=case['decoder']),
        period_updates=updates, boundary=boundary, simulator_factory=native.c.r.ForkableMeasuredSimulator)
    result = training.update(cfg, learners.d, learners.s, learners.dopt, learners.sreplay,
                             learners.gate, learners.gopt, rows, credit, transitions, index,
                             learners.d_updates, period_updates=updates, d_credit_offset=learners.offset,
                             deployment_auxiliary=auxiliary)
    learners.d_updates += 1
    learners.value_updates += 1
    learners.steps += 8
    learners.episodes += 1
    sim = holder['sim']
    assert sim.now == 200 and result['s_updates_this_episode'] == cfg.s_updates_per_gs * cfg.periods
    ledger = completion.attach_real_completions(rows, sim)
    return dict(case=case, rows=rows, metrics=metrics.statistics(rows, ledger, sim.active_requests),
                true_terminal=True, changes=result)

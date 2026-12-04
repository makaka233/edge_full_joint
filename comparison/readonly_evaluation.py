"""Isolated frozen EXP115 evaluation; no training entry or copied event loop.

Run from the repository root with ``python -B -m comparison.evaluate``.
Each physical job is a new process. All writable runtime roots belong to that
job. Production source/config/checkpoints are only read.
"""
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import json
import os
import sys
import time
import numpy as np
import torch

from edge_joint import matched_service as engine, runtime as core, physical_checkpoint as physical, timing_physics
from edge_d._engine.edge_rl.agents import SchedulingAgent as OriginalS
from .deterministic_scheduling.method import CurrentWork, estimates

REPO = Path(__file__).resolve().parents[1]


class SchedulingAudit:
    def __init__(self, method):
        self.method = method
        self.current = None
        self.records = []
        self.next_stage = {}
        self.network_calls = 0

    def network_hook(self, *_):
        self.network_calls += 1
        if self.method != 'proposed':
            raise AssertionError('Learned S was invoked for deterministic scheduling')

    def select(self, obs, mask, original):
        sim, request = self.current
        chain = sim.c.services[request.arrival.service]
        stage = int(chain[request.index])
        assert request.index == self.next_stage.get(request.id, 0), 'Changed service stage order'
        assert np.array_equal(mask, sim.deployment[stage])
        assert np.asarray(obs).shape == (32, 24)
        # Resource.outstanding only interpolates remaining PRESENT work at now.
        # The policy gets numbers; neither event heap nor future arrivals escape.
        state = CurrentWork(
            tuple(float(r.capacity) for r in sim.cpu),
            tuple(float(r.outstanding()) for r in sim.cpu),
            tuple(float(x) for x in sim.inflight_cpu),
            tuple(float(r.capacity) for r in sim.wired),
            tuple(float(r.outstanding()) for r in sim.wired),
            tuple(tuple(int(k) for k in route) for route in sim.w.routes[request.source]),
            float(sim.w.stages[stage, 0]), float(sim.w.stages[stage, 1]))
        # A minimal mutation sentinel around the pure choice, not a rollout.
        sentinel = (sim.now, sim.events, sim.serial, sim.job_counter, sim.decisions)
        scores = estimates(state, mask) if self.method == 'deterministic' else None
        node = min(scores, key=lambda row: (row[-1], row[0]))[0] if scores else int(original(obs, mask))
        assert sentinel == (sim.now, sim.events, sim.serial, sim.job_counter, sim.decisions)
        assert mask[node], 'Illegal schedule'
        self.records.append(dict(request=request.id, user=int(request.arrival.user),
            service=int(request.arrival.service), stage=stage, stage_index=int(request.index),
            time=sim.now, source=int(request.source), node=node,
            legal=np.flatnonzero(mask).tolist(), estimates=scores,
            current_work=asdict(state) if scores else None))
        self.next_stage[request.id] = request.index + 1
        return node


class ReadOnlyScheduler:
    """Delegate all stored S state; bypass ONLY evaluation action accounting."""
    def __init__(self, original, audit):
        self.original, self.audit = original, audit

    def __getattr__(self, name):
        original = self.__dict__.get('original')
        if original is None:
            raise AttributeError(name)  # unpickling probes before restoring __dict__
        return getattr(original, name)

    @property
    def actions(self):
        return self.original.actions

    @actions.setter
    def actions(self, value):
        if value != self.original.actions:
            raise AssertionError('Attempt to mutate training S action count')

    def scheduler(self, rng, epsilon=0.):
        assert epsilon == 0., 'Evaluation must not advance training exploration'
        # Exact production inference, including resource Q prior and RNG draw.
        # The wrapper in edge_s adds only a counter/shape check; no new policy.
        original = OriginalS.scheduler(self.original, rng, 0.) if self.audit.method == 'proposed' else None
        return lambda obs, mask: self.audit.select(obs, mask, original)


class ReadOnlyLearners:
    def __init__(self, original, audit):
        self.original = original
        self.s = ReadOnlyScheduler(original.s, audit)

    def __getattr__(self, name):
        original = self.__dict__.get('original')
        if original is None:
            raise AttributeError(name)
        return getattr(original, name)


@contextmanager
def evaluation_adapters(audit, learners):
    """Process-local thin hooks; restore even on failure. No source mutations."""
    base = timing_physics.ForkableMeasuredSimulator
    class ObservedSimulator(base):
        def ready(self, request, previous=None):
            assert audit.current is None
            audit.current = (self, request)
            try:
                return super().ready(request, previous)
            finally:
                audit.current = None
    def forbidden(*_, **__):
        raise AssertionError('Gradient/update called in read-only evaluation')
    hook = learners.s.online.register_forward_pre_hook(audit.network_hook)
    original_backward = torch.Tensor.backward
    original_step = torch.optim.Adam.step
    timing_physics.ForkableMeasuredSimulator = ObservedSimulator
    torch.Tensor.backward = forbidden
    torch.optim.Adam.step = forbidden
    try:
        with torch.no_grad():
            yield
    finally:
        timing_physics.ForkableMeasuredSimulator = base
        torch.Tensor.backward = original_backward
        torch.optim.Adam.step = original_step
        hook.remove()


def forbid_external_writes(root):
    """An additional evaluation-process guard; allow writes only in its job root."""
    root = root.resolve()
    def check(path):
        if isinstance(path, int):
            return
        p = Path(os.fsdecode(path)).resolve()
        if not p.is_relative_to(root):
            raise PermissionError(f'Evaluation attempted write outside isolated directory: {p}')
    def guard(event, args):
        if event == 'open':
            path, mode, flags = args
            if (mode and any(x in mode for x in 'wax+')) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                check(path)
        elif event in ('os.remove', 'os.rmdir', 'os.mkdir'):
            check(args[0])
        elif event in ('os.rename', 'os.replace'):
            check(args[0]); check(args[1])
    sys.addaudithook(guard)


def module_flags(L):
    return {name: dict(modes=[(k, module.training) for k, module in net.named_modules()],
                       parameters=[(k, p.requires_grad, None if p.grad is None else core.digest_state(p.grad))
                                   for k,p in net.named_parameters()])
            for name, net in [('D', L.d), ('S', L.s.online), ('S_target', L.s.target),
                              ('V', L.gate), ('T', L.t.online), ('T_target', L.t.target)]}


def load_frozen(protocol, seed, root):
    engine.ROOT = root
    engine.install('multi')
    physical.ROOT = root
    item = protocol['models'][str(seed)]
    source = REPO / item['path']
    assert core.sha(source) == item['sha256']
    payload = torch.load(source, map_location='cpu', weights_only=False)
    assert payload['seed'] == seed and payload['arm'] == 'multi'
    L = engine.Learners(seed, payload['state']['t']['meta']['scales'])
    L.restore(payload['state'])
    assert core.digest_state(L.state()) == core.digest_state(payload['state'])
    return L, source


def execute_worker(root, seed, method, recover_publication=False):
    protocol = core.read(root / 'protocol.json')
    assert seed in protocol['seeds'] and method in protocol['methods']
    name = f'{method}.{seed}'
    job = root / 'jobs' / name
    if not recover_publication:
        assert not (job / 'attempts.jsonl').exists(), 'Existing physical attempt: audit it; do not silently repeat'
    else:
        assert not (job / 'receipt.json').exists()
        failure=core.read(job/'failure.json')
        assert failure['error']=="KeyError('requests')" and failure['attempted']==failure['finished']==8
        assert failure['state_before']==failure['state_after']
        assert protocol['periods']==8 and seed==20261113 and method=='proposed'
        old_protocol=core.read(root/'protocol.before_publication_fix.json')
        attempts_before=core.sha(job/'attempts.jsonl')
    job.mkdir(parents=True, exist_ok=True)
    (job / 'tmp').mkdir(exist_ok=True)
    os.environ['TMP'] = os.environ['TEMP'] = str(job / 'tmp')
    torch.set_num_threads(1)
    L, source = load_frozen(protocol, seed, job)
    before = core.digest_state(L.state())
    counts = L.counts()
    flags = module_flags(L)
    audit = SchedulingAudit(method)
    readonly = ReadOnlyLearners(L, audit)
    case = protocol['cases'][str(seed)]
    attempted = finished = 0
    started = time.perf_counter()
    def charge(run, period, start, tail, **data):
        nonlocal attempted, finished
        if start:
            if attempted >= protocol['periods']:
                raise RuntimeError('Job physical budget exhausted')
            attempted += 1
        else:
            finished += 1
        core.append(job / 'attempts.jsonl', dict(period=period, start=start, tail=tail,
                     time=core.now().isoformat(), **data))
    physical.charge = charge
    def no_gradient(*_, **__):
        raise AssertionError('Evaluation gradient ledger called')
    physical.record_gradient = no_gradient
    forbid_external_writes(job)
    try:
        if recover_publication:
            state=physical.load_state(job/f'states/{name}.resume.pkl',old_protocol)
            assert state['next_period']==9 and state['sim'].now==192.
            L=state['L'].original; audit=state['L'].s.audit
            assert core.digest_state(L.state())==before==failure['state_before']
            result=core.read(job/f'episodes/{name}.json')
            assert result['protocol']==core.fp(old_protocol) and result['physical_next_period']==9
            attempted=finished=8
        else:
            with evaluation_adapters(audit, L):
                state = physical.initial(protocol, readonly, case)
                result = physical.execute(protocol, state, name, protocol['periods'], train=False)
        after = core.digest_state(L.state())
        assert before == after and counts == L.counts() and flags == module_flags(L)
        assert core.sha(source) == protocol['models'][str(seed)]['sha256']
        sim = state['sim']
        assert len(audit.records) == sim.decisions
        assert audit.network_calls == (sim.decisions if method == 'proposed' else 0)
        trace = [[r.id, int(r.arrival.user), r.arrival.time, int(r.arrival.service), int(r.arrival.access)]
                 for r in sim.requests]
        core.write(job / 'request_identity.json', trace)
        with (job / 'scheduling.jsonl').open('w', encoding='utf8') as f:
            for row in audit.records:
                f.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
        all_rows = state['rows']
        # Preserve complete physical prefix and unsettled cohort, no artificial tail.
        settled_end = result['rows'][-1]['end']
        pending = [r.id for r in sim.requests if r.arrival.time >= settled_end]
        summary = dict(name=name, method=method, seed=seed, case=case,
            model_file=source.relative_to(REPO).as_posix(), source_sha256=core.sha(source),
            state_before=before, state_after=after, counts_before=counts, counts_after=L.counts(),
            module_flags_unchanged=flags == module_flags(L), new_gradients=0,
            attempted=attempted, finished=finished, seconds=result['seconds'] if recover_publication else time.perf_counter()-started,
            physical_seconds=sim.now, tail_seconds=8 if protocol['periods']==168 else 0,
            arrived=len(trace), scored_requests=result['metrics']['requests'],
            pending_score_count=0 if protocol['periods']==168 else len(pending),
            physical_unfinished=sim.active_requests, completed_at_prefix=sum(r.finish is not None for r in sim.requests),
            trace_hash=core.fp(trace), plan=state['e'].w.user_plan.identity,
            legal_actions=len(audit.records), learned_S_forward_calls=audit.network_calls,
            stage_order_verified=True, resource_max_error=core.verify_work(all_rows),
            max_capacity_error=max(r.max_capacity_error for r in sim.resources),
            complete_episode=result['complete_episode'], metrics=result['metrics'],
            rows=[{k: row[k] for k in ('period','requests','reward_raw','e2e_completed','e2e_penalized',
                    'completed','censored','holding_cost','switch_cost','action','active_matrix',
                    'candidate_matrix','t_action','q_centered')} for row in result['rows']],
            prefix_behavior=[dict(requests=len(row['arriving_users']),
                              **{k: row[k] for k in ('period','action','active_matrix',
                              'candidate_matrix','t_action','q_centered','dispatch_stage_node')}) for row in all_rows])
        if recover_publication:
            assert attempts_before==core.sha(job/'attempts.jsonl')
            core.write(job/'publication_recovery.json',dict(new_physical_gs=0,new_gradients=0,
                reason=failure['error'],original_protocol=core.fp(old_protocol),revised_protocol=core.fp(protocol),
                attempts_sha256=attempts_before,state_file_sha256=core.sha(job/f'states/{name}.resume.pkl'),
                original_result_sha256=core.sha(job/f'episodes/{name}.json')))
        core.write(job / 'summary.json', summary)
        core.write(job / 'receipt.json', dict(status='complete', protocol=core.fp(protocol),
                   summary_sha256=core.sha(job / 'summary.json'), attempted=attempted, finished=finished))
        return summary
    except BaseException as exc:
        import traceback
        core.write(job / 'failure.json', dict(error=repr(exc), traceback=traceback.format_exc(),
                   attempted=attempted, finished=finished, source_sha256=core.sha(source),
                   state_before=before, state_after=core.digest_state(L.state())))
        raise

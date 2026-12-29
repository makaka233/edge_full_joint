"""Three matched interventions along a real, three-period on-policy trajectory.

Each list is a complete path. The first t records of path t+1 are references
to the main path, not additional observations or independent gradient samples.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np

from training.assess178 import _check_action
from training.run179 import prev_phys, verify_accounting


def _keys(experiment, seed, step, t, branch):
    return tuple(int(np.random.SeedSequence([experiment, seed, role, step, t, branch])
                     .generate_state(1)[0]) for role in (3, 4))


def _same_inputs(ref, result, fingerprint):
    if (int(fingerprint[0]) != int(ref['fp'][0]) or
            int(fingerprint[1]) != int(ref['fp'][1]) or
            result['arrived'] != ref['y']['arrived']):
        raise RuntimeError('different external arrival stream')
    for key in ('windows', 'contract', 'supply', 'throttled_s', 'rate_changes'):
        np.testing.assert_array_equal(result[key], ref['y'][key], err_msg=key)


def _check_deployment(state, action):
    _check_action(action)
    x = np.asarray(action['x'])
    if (x.shape != (22, 32) or not np.isin(x, [0, 1]).all() or
            not x.any(axis=1).all() or
            np.any(x.T @ state['stages'][:, 6:8] > state['nodes'][:, 1:3])):
        raise RuntimeError('illegal branch action')


def rollout(net, live, prev, *, experiment, seed, step, block):
    """Return main, alternatives at t=0,1,2, and optionally the live main fork.

    The caller owns live and, on success, child. All scoring copies are local.
    The branch identity used for continuation is fixed before seeing outcomes.
    Directions of preference and all conditional masks are recomputed by draw.
    """
    start = live.metrics()
    t0, limit = block['start'], block['limit']
    end = t0 + 3
    persist = block['carrier'] is not None
    if (block['h'] != 3 or start['t'] != t0 or start['periods'] != limit or
            end > limit or (persist and end == limit) or (prev is None) != (t0 == 0)):
        raise ValueError('invalid three-period rollout origin or horizon')
    paths = [[]]
    child = carry = None
    with ExitStack() as handoff:
        # The pool must join before any worker's world is destroyed, including
        # the forks created after the pool was entered.
        with ExitStack() as local, ThreadPoolExecutor(max_workers=5) as pool:
            envs = [local.enter_context(live.fork(periods=limit if persist else end))]
            for t in range(3):
                alt = local.enter_context(envs[0].fork(periods=end))
                envs.append(alt)
                paths.append(paths[0].copy())
                if persist and t == 2:
                    child = handoff.enter_context(envs[0].fork())
                    envs[0] = local.enter_context(envs[0].fork(periods=end))

                base = envs[0].observe()
                matched = alt.observe()
                if base.keys() != matched.keys() or any(
                        not np.array_equal(base[k], matched[k]) for k in base):
                    raise RuntimeError('fork differs at matched decision')
                np.testing.assert_array_equal(alt.fingerprint(), envs[0].fingerprint())
                for key in ('t', 'arrived', 'completed', 'pending', 'area', 'delay', 'age'):
                    if alt.metrics()[key] != envs[0].metrics()[key]:
                        raise RuntimeError('unmatched starting ledger: '+key)

                common = _keys(experiment, seed, step, t, 0)
                redraw = _keys(experiment, seed, step, t, t+1)
                if common == redraw:
                    raise RuntimeError('matched perturbation reused the main RNG')
                calls = []
                for lane, (env, history) in enumerate(zip(envs, paths)):
                    state = (base if lane == 0 else matched if lane == t+1 else env.observe())
                    before = history[-1]['y'] if t else prev
                    draw, category = redraw if lane == t+1 else common
                    action = net.draw(state, draw, before, sign=1, categorical_seed=category,
                                      cache_physical=True)
                    _check_deployment(state, action)
                    history.append(dict(s=state, prev=before, seed=draw, category=category,
                                        sign=1, action=action))
                    if child is not None and lane == 0:
                        extra = pool.submit(child.step, action['x'])
                    calls.append(pool.submit(env.step, action['x']))

                for env, history, task in zip(envs, paths, calls):
                    rec = history[-1]
                    y = task.result()
                    if y['done'] != (t == 2):
                        raise RuntimeError('unexpected branch settlement')
                    rec.update(y=y, fp=env.fingerprint())
                    if history is not paths[0]:
                        _same_inputs(paths[0][-1], y, rec['fp'])
                if child is not None:
                    ordinary = extra.result()
                    main = paths[0][-1]
                    _same_inputs(main, ordinary, child.fingerprint())
                    if (ordinary['done'] or ordinary['tail'] != 0 or
                            ordinary['pending'] != main['y']['boundary_pending']):
                        raise RuntimeError('main continuation differs before settlement')
                    for key in ('od', 'boundary_dwell', 'served', 'interference',
                                'columns', 'bins', 'feedback', 'queue', 'completed_stage'):
                        np.testing.assert_allclose(ordinary[key], main['y'][key],
                                                   rtol=2.e-8, atol=1.e-5, err_msg=key)
                    carry = prev_phys(ordinary)

            checks = [verify_accounting(start, env.metrics(), h) for env, h in zip(envs, paths)]
            if len({n for n, _ in checks}) != 1:
                raise RuntimeError('branches have different cohort sizes')
        # arrivals follows run179's full-path cohort convention. It is not
        # the count of independently simulated requests or the main reward.
        audit = dict(start_metrics=start, arrivals=sum(n for n, _ in checks),
                     conservation_max=max(e for _, e in checks), extra=int(persist),
                     carrier=0 if persist else None, scored_steps=9)
        handoff.pop_all()
    return paths, child, carry, audit

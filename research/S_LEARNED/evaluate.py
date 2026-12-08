"""Evaluate a frozen scheduler under native autonomous or replayed D/T decisions."""
import argparse
from contextlib import contextmanager, ExitStack
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research.S_LATENCY.replay import run_case
from scripts.joint_compare_frozen import file_hash, save


def parameter_hash(model):
    digest = sha256()
    for key, param in sorted(model.state_dict().items()):
        array = param.detach().cpu().contiguous().numpy()
        digest.update(key.encode() + b'\0')
        digest.update(str((array.shape, array.dtype)).encode() + b'\0')
        digest.update(array.tobytes())
    return digest.hexdigest()


def evaluate(args):
    # The demand seed and the network seed can differ for a new test population.
    base_policy = args.policy
    ranker = None
    state_hash = None
    model_seed = args.model_seed if args.model_seed is not None else args.seed
    if base_policy == 'learned':
        from .ranker import build_policy, policy_context
        ranker = build_policy(model_seed, args.model)
        state_hash = parameter_hash(ranker)
        base_policy = 'external'
    elif args.model is not None:
        raise ValueError('Only a learned scheduler accepts trained network parameters')

    histogram = np.zeros(33, dtype=np.int64)
    actions = np.zeros((33, 32), dtype=np.int64)
    @contextmanager
    def instrument(learner):
        with ExitStack() as stack:
            if ranker is not None:
                stack.enter_context(policy_context(learner, ranker))
            scheduler = learner.s.scheduler
            def factory(rng, epsilon=0.):
                choose = scheduler(rng, epsilon)
                def measured(obs, mask):
                    action = choose(obs, mask)
                    k = np.count_nonzero(mask)
                    if not 1 <= k < len(histogram) or not mask[action]:
                        raise ValueError('Invalid dispatch mask or selected node')
                    histogram[k] += 1
                    actions[k,action] += 1
                    return action
                return measured
            stack.enter_context(patch.object(learner.s, 'scheduler', factory))
            yield

    weights = None
    if base_policy == 'candidate':
        from research.S_LATENCY.dispatch import DispatchWeights
        weights = DispatchWeights(1.25, 1.5, 1.5)
    out = args.output.resolve()
    metrics = run_case(out, seed=args.seed, index=args.index, periods=args.periods,
                       policy=base_policy, reference=args.reference, checkpoint=args.checkpoint,
                       weights=weights, dispatch_context=instrument)
    if ranker is not None and state_hash != parameter_hash(ranker):
        raise ValueError('Frozen scorer changed during evaluation')
    n = int(histogram.sum())
    if not n:
        raise ValueError('No scheduling decision was recorded')
    save(out/'dispatch.json', dict(policy=args.policy, seed=model_seed, initialized=args.model is None and ranker is not None,
         parameter_hash=state_hash, model_sha=file_hash(args.model) if args.model else None,
         decisions=n, histogram=histogram.tolist(), chosen_node_by_legal_count=actions.tolist(),
         mean_legal=float(np.dot(histogram, np.arange(33))/n),
         forced_decisions=int(histogram[1]), multi_choice_fraction=float(1-histogram[1]/n)))
    print(metrics['requests'], metrics['task_penalized']*1000, metrics['p99']*1000, metrics['reward'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--policy', choices=('learned','native','candidate','p3'), required=True)
    cli.add_argument('--seed', type=int, required=True, help='Demand seed')
    cli.add_argument('--model-seed', type=int, help='Random initialization seed used for this ranker')
    cli.add_argument('--index', type=int, default=0)
    cli.add_argument('--periods', type=int, default=168)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--reference', type=Path, help='Matching original policy evaluation for fixed D/T')
    cli.add_argument('--checkpoint', type=Path, help='Native D/T weights for autonomous operation')
    cli.add_argument('--model', type=Path, help='Fitted S parameters; omit for its random initialization')
    evaluate(cli.parse_args())

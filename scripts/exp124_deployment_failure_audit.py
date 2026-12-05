"""Read-only EXP124 deployment postmortem using completed evidence, zero GS."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path('runs/results/EXP124')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def matrix(encoded):
    return np.unpackbits(np.frombuffer(bytes.fromhex(encoded), dtype=np.uint8)).reshape(28, 32)


def summary_numbers(values):
    values = np.asarray(values, dtype=float)
    return dict(minimum=float(values.min()), maximum=float(values.max()), mean=float(values.mean()))


def source_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def score_summary(row):
    scores = np.asarray(row['D_mean'], dtype=float)
    interaction = scores - scores.mean(0)[None, :] - scores.mean(1)[:, None] + scores.mean()
    nodes, counts = np.unique(scores.argmax(1), return_counts=True)
    return dict(mean=float(scores.mean()), standard_deviation=float(scores.std()),
                minimum=float(scores.min()), maximum=float(scores.max()),
                positive_scores=int((scores > 0).sum()), negative_scores=int((scores < 0).sum()),
                mean_within_stage_node_standard_deviation=float(scores.std(1).mean()),
                interaction_variance_fraction=float(np.var(interaction) / np.var(scores)),
                stage_argmax_node_counts={str(n): int(c) for n, c in zip(nodes, counts)})


def run():
    resources = read('runs/results/EXP114/resource_tables.json')
    results = []
    sources = set()
    for seed in (20320111, 20320112):
        for arm in ('B', 'C'):
            final_path = ROOT / 'jobs' / f'eval.test.{arm}.{seed}.gs336' / 'summary.json'
            train_path = ROOT / 'raw_steps' / f'train.{arm}.{seed}.jsonl'
            sources.update((final_path, train_path))
            final = read(final_path)
            rows = final['rows']
            training = [json.loads(line)['row'] for line in train_path.read_text(encoding='utf8').splitlines()]
            layout = matrix(rows[0]['active_matrix'])
            first = rows[0]
            node = int(np.argmax([r['work_pending'] for r in first['cpu']]))
            cpu = resources['nodes'][node]['original_cpu']
            checkpoint = ROOT / 'models' / f'{arm}.{seed}.gs336.pt'
            sources.add(checkpoint)
            weights = torch.load(checkpoint, map_location='cpu', weights_only=False)['state']['d']
            validation = []
            for gs in (0, 168, 336):
                path = ROOT / 'jobs' / f'eval.val.{arm}.{seed}.gs{gs}' / 'summary.json'
                sources.add(path)
                evidence = read(path)
                validation.append(dict(gs=gs, initial_copies=sum(evidence['rows'][0]['active_replicas']),
                                       initial_score=score_summary(evidence['rows'][0]),
                                       reward=evidence['metrics']['reward'], censored=evidence['metrics']['censored']))
            decisions = ROOT / 'stage_decisions' / f'eval.test.{arm}.{seed}.gs336.jsonl.gz'
            sources.add(decisions)
            total = forced = 0
            with gzip.open(decisions, 'rt', encoding='utf8') as stream:
                for line in stream:
                    decision = json.loads(line)
                    total += 1
                    forced += int(len(decision['legal']) == 1)
            results.append(dict(seed=seed, arm=arm, final_metrics=final['metrics'],
                                initial_score=score_summary(first),
                                final_actor_output_bias=float(weights['score_head.2.bias'].item()),
                                initial_copies=int(layout.sum()),
                                initial_stage_coverage=layout.sum(1).tolist(),
                                initial_node_stage_sets={str(n): np.flatnonzero(layout[:, n]).tolist()
                                                         for n in range(32) if layout[:, n].any()},
                                first_censor_period=next((r['period'] for r in rows if r['censored']), None),
                                first_reward_below_minus20=next((r['period'] for r in rows if r['reward_raw'] < -20), None),
                                first_period_bottleneck=dict(node=node, original_cpu=cpu, capacity_24s=24 * cpu,
                                                             stages=np.flatnonzero(layout[:, node]).tolist(),
                                                             **first['cpu'][node]),
                                training_effective_copies=summary_numbers([sum(r['active_replicas']) for r in training]),
                                training_candidate_copies=summary_numbers([matrix(r['D_candidate_matrix']).sum() for r in training]),
                                training_last_eight_effective_copies=[sum(r['active_replicas']) for r in training[-8:]],
                                validation=validation, scheduling_decisions=total, single_legal_node_decisions=forced,
                                all_scheduling_decisions_forced=total == forced))

    inference = []
    for seed in (20320111, 20320112):
        pair = {}
        for mode in ('mean', 'sample'):
            path = ROOT / 'jobs' / f'diag.inference.{mode}.{seed}' / 'summary.json'
            sources.add(path)
            pair[mode] = read(path)
        same_requests = pair['mean']['request_trace'] == pair['sample']['request_trace']
        same_identity = pair['mean']['request_identity'] == pair['sample']['request_identity']
        assert same_requests and same_identity
        held = all(z['metrics']['changes'] == 0 and z['metrics']['redeploy'] == 0 for z in pair.values())
        inference.append(dict(seed=seed, exact_request_items_equal=same_requests,
                              request_identity=pair['mean']['request_identity'], both_hold_initial_layout=held,
                              arms={mode: dict(initial_copies=sum(z['rows'][0]['active_replicas']), metrics=z['metrics'])
                                    for mode, z in pair.items()},
                              attribution='For this registered 12-scored-GS comparison, both paths use the same frozen C networks and requests. All subsequent candidate layouts were rejected. The physically effective intervention is the initial mean-decoded versus sampled-decoded layout. This establishes a conditional deployment-mode effect for this one sampled layout, not the expectation over all Gaussian samples or a long-horizon guarantee.'))
    result = dict(experiment='EXP124', physical_GS=0, new_gradients=0, source_or_model_changes=False,
                  training_sigma=.5, results=results, registered_inference_diagnostics=inference,
                  mechanism='If every score is strictly negative, deleting any redundant copy preserves coverage and relaxes RAM/SSD, while strictly increasing the MILP objective. Therefore the global optimum has exactly one copy per stage. The observed seed12 mean policies satisfy this condition. Sampled scores with sigma .5 instead produce roughly 400 effective copies during training. Seed11 mean scores are all positive and produce 788 copies. The shared scalar output bias and weak stage-node score contrasts are measured, while the causal origin of that learned bias is not established by these records.',
                  limitations=['All singleton-mask scheduling decisions are forced. Seed12 B/C final E2E differences cannot be attributed directly to S choosing a different node under the same layout.',
                               'A also fails on seed12. The new deployment collapse does not explain every failure of the shared D/T framework.',
                               'Training sample counts, nonzero gradients and decoder expressiveness do not establish learned resource efficiency.',
                               'task_e2e includes late completed requests. scored_completed_e2e and task_penalized have distinct denominators and deadline semantics.'],
                  sources={path.as_posix(): source_hash(path) for path in sorted(sources)})
    destination = ROOT / 'postmortem' / 'deployment_failure.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(destination.as_posix())
    print('Read-only deployment postmortem complete; physical GS=0, new gradients=0.')
    return result


if __name__ == '__main__':
    run()

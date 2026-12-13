"""V6 locked holdout. Compare layouts only within an identical request tape."""
from collections import Counter, defaultdict
from itertools import combinations
import math

import numpy as np
from scipy.stats import rankdata

from .environment_b import table


MODELS = ('q32', 'q64', 'q128', 'q256', 'blind', 'isolated')
PRIMARY = 'q128'
SEEDS = (17, 18)
SLOTS = (0, 3, 6, 9)
TOL = 1e-10


def _panel(rows):
    tapes = defaultdict(list)
    for r in rows:
        if (not 0 <= r['timeouts'] <= r['arrived'] or r['arrived'] <= 0
                or not all(math.isfinite(r[k]) for k in ('reward', *MODELS))):
            raise ValueError('Invalid arrival, timeout, reward or prediction')
        tapes[r['demand']].append(r)
    if set(tapes) != set(range(20272001, 20272009)):
        raise ValueError('Expected only the eight registered V6 holdout tapes')
    panel = []
    identity = None
    for key in sorted(tapes):
        t = sorted(tapes[key], key=lambda r: (r['seed'], r['arm']))
        if (Counter(r['seed'] for r in t) != {s: 6 for s in SEEDS}
                or len({(r['seed'], r['arm']) for r in t}) != 12
                or len({(r['slot'], r['arrived'], r.get('request_sha256')) for r in t}) != 1):
            raise ValueError('Unpaired requests, missing arm or duplicate arm')
        current = [(r['seed'], r['arm'], r.get('matrix_sha256')) for r in t]
        if identity is not None and current != identity:
            raise ValueError('Layout panel changed between tapes')
        identity = current
        panel.append(t)
    if Counter(t[0]['slot'] for t in panel) != {s: 2 for s in SLOTS}:
        raise ValueError('Expected two tapes per slot')
    return panel


def _pair(a, b):
    dr = float(a['reward']) - float(b['reward'])
    severe_a = 100 * int(a['timeouts']) >= int(a['arrived'])
    severe_b = 100 * int(b['timeouts']) >= int(b['arrived'])
    return dict(demand=a['demand'], slot=a['slot'], seed_a=a['seed'], arm_a=a['arm'],
                seed_b=b['seed'], arm_b=b['arm'], delta_reward=dr, eligible=abs(dr) > TOL,
                clear=abs(dr) >= 0.1, severe=severe_a != severe_b,
                **{'delta_' + m: float(a[m]) - float(b[m]) for m in MODELS})


def _bound(pairs, by_slot):
    """Best majority vote per unordered pair; cycles need not admit a scalar score."""
    votes = defaultdict(Counter)
    for p in pairs:
        key = (p['seed_a'], p['arm_a'], p['seed_b'], p['arm_b'], p['slot'] if by_slot else None)
        votes[key][p['delta_reward'] > 0] += 1
    return sum(max(c.values()) for c in votes.values()) / len(pairs) if pairs else None


def _accuracy(pairs, model):
    if not pairs:
        return None
    wins = 0.
    for p in pairs:
        d = p['delta_' + model]
        wins += 0.5 if abs(d) <= TOL else float((d > 0) == (p['delta_reward'] > 0))
    return wins / len(pairs)


def _ranking(tape, model):
    scores = np.array([r[model] for r in tape], dtype=float)
    rewards = np.array([r['reward'] for r in tape], dtype=float)
    # Spearman uses average ranks of exact ties. A constant ranking has zero skill.
    centered = rankdata([scores, rewards], axis=1) - (len(tape) + 1) / 2
    scale = np.linalg.norm(centered, axis=1).prod()
    rho = float(np.clip(centered[0] @ centered[1] / scale, -1., 1.)) if scale else 0.
    top = scores.max() - scores <= TOL
    return rho, float((rewards.max() - rewards[top]).mean())


def _group(name, tapes, pairs, metrics):
    usable = [p for p in pairs if p['eligible']]
    clear = [p for p in usable if p['clear']]
    severe = [p for p in usable if p['severe']]
    for m in MODELS:
        rho, regret = zip(*(_ranking(t, m) for t in tapes))
        metrics[m][name] = dict(
            model=m, group=name, tapes=len(tapes), pairs=len(usable), accuracy=_accuracy(usable, m),
            clear_pairs=len(clear), clear_accuracy=_accuracy(clear, m),
            severe_pairs=len(severe), severe_accuracy=_accuracy(severe, m),
            rho=math.fsum(rho) / len(tapes), regret=math.fsum(regret) / len(tapes))
    return dict(pairs=len(usable), clear_pairs=len(clear),
                matrix_accuracy=_bound(usable, False), matrix_clear_accuracy=_bound(clear, False),
                slot_accuracy=_bound(usable, True), slot_clear_accuracy=_bound(clear, True))


def _passes(groups):
    for name in ('all', 'seed17', 'seed18'):
        g = groups[name]
        if (not g['pairs'] or not g['clear_pairs'] or g['accuracy'] < .75
                or g['clear_accuracy'] < .85 or g['rho'] < .60):
            return False
    return all((groups[f'slot{s}']['accuracy'] or 0.) >= .50 for s in SLOTS)


def evaluate(rows, out):
    """Micro-average pair decisions and equally weight per-tape rank and regret."""
    panel = _panel(rows)
    pairs = [_pair(a, b) for tape in panel for a, b in combinations(tape, 2)]
    metrics = {m: {} for m in MODELS}
    bounds = {'all': _group('all', panel, pairs, metrics)}
    for s in SEEDS:
        tapes = [[r for r in t if r['seed'] == s] for t in panel]
        same = [p for p in pairs if p['seed_a'] == p['seed_b'] == s]
        bounds[f'seed{s}'] = _group(f'seed{s}', tapes, same, metrics)
    for s in SLOTS:
        tapes = [t for t in panel if t[0]['slot'] == s]
        same = [p for p in pairs if p['slot'] == s]
        bounds[f'slot{s}'] = _group(f'slot{s}', tapes, same, metrics)
    table(out / 'pairs.csv', pairs)
    table(out / 'metrics.csv', [row | bounds[name] for groups in metrics.values()
                                for name, row in groups.items()])
    return dict(primary=PRIMARY, passed=_passes(metrics[PRIMARY]), metrics=metrics, bounds=bounds)

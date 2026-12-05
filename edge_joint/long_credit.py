"""Causal, same-world revision of already observed macro returns (EXP125R1).

This module has no simulator access. Its only rewards are factual ``rho``
releases supplied after a physical step. Old candidate scores are metadata,
never replayed policy gradients. The critic estimates behavior continuation,
not an importance-corrected value of the latest frozen joint policy.
"""
from copy import deepcopy
import math


class WorldReturnLedger:
    """Interim forward lambda targets with persistent, real-world boundaries.

    At an update boundary h, all rewards before h are known. For lambda=1,
    G[i,h] = sum(gamma**(j-i) * rho[j], j=i..h-1)
             + gamma**(h-i) * V_target(s[h]).
    A subsequent block revises OLD entries using the new factual rewards.
    ``world_length`` is configurable only for zero-GS mathematical tests; the
    physical driver uses the frozen 168-step world.
    """
    schema = 'EXP125R1-world-return-ledger-v1'

    def __init__(self, gamma=.99, trace_lambda=1., world_length=168):
        if not 0 < gamma <= 1 or not 0 <= trace_lambda <= 1:
            raise ValueError('Invalid discount/trace coefficient')
        if int(world_length) != world_length or world_length < 1:
            raise ValueError('Positive integer world length required')
        self.gamma = float(gamma)
        self.trace_lambda = float(trace_lambda)
        self.world_length = int(world_length)
        self.entries = []
        self.previous_targets = []
        self.closed_worlds = []
        self.unique_samples = 0
        self.revision_count = 0

    def append(self, rows):
        """Atomically admit contiguous observed transitions, with no targets.

        ``after`` is the actual successor physical state. A pending/unsettled
        request is allowed: rho already contains only legally released credit.
        Full future returns and archived training labels are not accepted.
        """
        if not rows:
            raise ValueError('Cannot admit an empty block')
        future_keys = {'target', 'full_return', 'future_return', 'monte_carlo_return'}
        pending = []
        world = self.entries[0]['world'] if self.entries else rows[0]['world']
        if world in self.closed_worlds:
            raise ValueError('Cannot reopen a completed physical world')
        expected = len(self.entries) + 1
        terminal_seen = bool(self.entries and self.entries[-1]['terminal'])
        for source in rows:
            if future_keys.intersection(source):
                raise ValueError('Supply factual rho, not an archived/future return target')
            required = {'state', 'candidate', 'action', 'rho', 'after', 'world',
                        'period', 'terminal', 'versions'}
            if not required.issubset(source):
                raise ValueError('Missing observed transition fields: ' + str(sorted(required-set(source))))
            if terminal_seen or source['world'] != world:
                raise ValueError('A block cannot cross a real world boundary')
            if int(source['period']) != expected or expected > self.world_length:
                raise ValueError('Observed periods must be contiguous from 1 in each world')
            if int(source['action']) not in (0, 1) or not math.isfinite(float(source['rho'])):
                raise ValueError('Invalid factual action/reward')
            versions = tuple(source['versions'])
            if len(versions) != 3 or any(int(v) != v or v < 0 for v in versions):
                raise ValueError('D/S/T behavior versions must be three nonnegative integers')
            terminal = bool(source['terminal'])
            if terminal != (expected == self.world_length):
                raise ValueError('Only the real physical world endpoint is terminal')
            if (source['after'] is None) != terminal:
                raise ValueError('Only a real terminal transition may omit its successor')
            row = deepcopy(source)
            row['versions'] = versions
            row['rho'] = float(row['rho'])
            row['period'] = expected
            row['terminal'] = terminal
            pending.append(row)
            terminal_seen = terminal
            expected += 1
        start = len(self.entries)
        self.entries.extend(pending)
        self.unique_samples += len(pending)
        return start

    def targets(self, value_fn):
        """Return revised targets using the caller's current target critic.

        No values are obtained for terminal states. For lambda=1 there is only
        one bootstrap query, at the current observed frontier. For lambda<1,
        all queried intermediate successor states have already been observed.
        """
        if not self.entries:
            raise ValueError('No observed transitions')
        tail = self.entries[-1]
        bootstrap = 0. if tail['terminal'] else float(value_fn(tail['after']))
        if not math.isfinite(bootstrap):
            raise ValueError('Nonfinite observed-frontier bootstrap')
        result = [0.] * len(self.entries)
        continuation = bootstrap
        for i in range(len(self.entries)-1, -1, -1):
            row = self.entries[i]
            if row['terminal']:
                continuation = row['rho']
            else:
                next_v = continuation
                if self.trace_lambda != 1.:
                    next_v = float(value_fn(row['after']))
                    if not math.isfinite(next_v):
                        raise ValueError('Nonfinite successor value')
                continuation = row['rho'] + self.gamma * (
                    (1-self.trace_lambda)*next_v + self.trace_lambda*continuation)
            result[i] = continuation
        if not all(math.isfinite(x) for x in result):
            raise ValueError('Nonfinite revised return')
        return result, bootstrap

    def record_targets(self, targets):
        if len(targets) != len(self.entries):
            raise ValueError('Target count mismatch')
        revisions = []
        frontier = self.entries[-1]['period']
        for i, (row, target) in enumerate(zip(self.entries, targets)):
            old = self.previous_targets[i] if i < len(self.previous_targets) else None
            revisions.append(dict(world=row['world'], period=row['period'],
                observed_through=frontier, previous_target=old, target=float(target),
                global_gs=row.get('global_gs'), prefix_steps=frontier-row['period']+1,
                revision=None if old is None else float(target-old),
                age_in_GS=frontier-row['period'], versions=list(row['versions']),
                continuation_versions=[list(v) for v in dict.fromkeys(
                    tuple(t['versions']) for t in self.entries[i:])]))
        self.revision_count += len(self.previous_targets)
        self.previous_targets = list(map(float, targets))
        return revisions

    def close_terminal(self):
        if not self.entries or not self.entries[-1]['terminal']:
            raise ValueError('A learning boundary is not a physical terminal')
        if len(self.previous_targets) != len(self.entries):
            raise ValueError('Record final factual targets before closing world')
        self.closed_worlds.append(self.entries[0]['world'])
        self.entries = []
        self.previous_targets = []

    def state(self):
        return deepcopy(dict(schema=self.schema, gamma=self.gamma, trace_lambda=self.trace_lambda,
            world_length=self.world_length, entries=self.entries, previous_targets=self.previous_targets,
            closed_worlds=self.closed_worlds, unique_samples=self.unique_samples, revision_count=self.revision_count))

    def restore(self, state):
        if state['schema'] != self.schema:
            raise ValueError('Return ledger schema mismatch')
        for key in ('gamma', 'trace_lambda', 'world_length'):
            if state[key] != getattr(self, key):
                raise ValueError('Return ledger configuration mismatch: ' + key)
        for key in ('entries', 'previous_targets', 'closed_worlds', 'unique_samples', 'revision_count'):
            setattr(self, key, deepcopy(state[key]))

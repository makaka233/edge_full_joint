"""Extract factual per-stage routing frequencies from unmodified native traces.

Native Simulator records tuples (stage_position,'ready',time,target_node),
with request.arrival.access as the first source. The source for each later
stage is the preceding chosen target. No future request is consulted.

Measured frequencies are evidence only for visited stage/source pairs. Empty
rows MUST NOT be silently filled and labeled physical observations.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DispatchEvidence:
    counts: np.ndarray
    observed_rows: np.ndarray
    decisions: int
    source: str = 'native_ready_traces'

    def proportions(self, *, fallback=None):
        """A conditional routing profile, explicitly separating inferred rows."""
        den = self.counts.sum(axis=2)
        if fallback is None and not np.all(self.observed_rows):
            raise ValueError('Unobserved stage/source rows need a separately identified policy model')
        probs = np.zeros_like(self.counts, dtype=float)
        if fallback is not None:
            proposed = np.asarray(fallback, dtype=float)
            if (proposed.shape != probs.shape or not np.isfinite(proposed).all()
                    or np.any(proposed < 0) or not np.allclose(proposed.sum(2), 1., atol=1e-9)):
                raise ValueError('Invalid model-inferred fallback routing')
            probs[~self.observed_rows] = proposed[~self.observed_rows]
        np.divide(self.counts, den[:, :, None], out=probs, where=self.observed_rows[:, :, None])
        return dict(probability=probs, measured_rows=int(self.observed_rows.sum()),
                    total_rows=int(self.observed_rows.size),
                    inferred_rows=int((~self.observed_rows).sum()),
                    source='factual_plus_model_inferred' if fallback is not None else 'factual_only')


def native_dispatch_evidence(sim):
    """Require native trace capture and reconcile one ready event per S action."""
    if not getattr(sim, 'trace_enabled', False):
        raise ValueError('Native simulator must collect the original ready trace')
    c = sim.c
    n, k = int(c.n), int(c.k)
    counts = np.zeros((k,n,n), dtype=np.int64)
    decisions=0
    for req in sim.requests:
        access=int(req.arrival.access)
        service=int(req.arrival.service)
        if not 0<=service<len(c.services) or not 0<=access<n:
            raise ValueError('Corrupt native request identity')
        previous=access
        next_position=0
        for event in req.trace:
            if len(event) != 4 or event[1] != 'ready':
                continue
            position=int(event[0]); dest=int(event[3])
            if (position != next_position or not 0 <= position < len(c.services[service]) or
                    not 0 <= dest < n):
                raise ValueError('Native ready events out of order or invalid')
            stage = int(c.services[service][position])
            counts[stage, previous, dest]+=1
            previous=dest
            next_position+=1
            decisions+=1
    if decisions != sim.decisions:
        raise ValueError(f'Observed dispatches {decisions} differ from native S actions {sim.decisions}')
    rows = counts.sum(axis=2)>0
    return DispatchEvidence(counts=counts,observed_rows=rows,decisions=decisions)

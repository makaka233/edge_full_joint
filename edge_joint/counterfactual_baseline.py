"""Read-only diagnostics for action-independent score-function baselines."""
import torch


def compare(actor, credit, targets, baseline, offset, gamma, rows):
    """Compare unmodified and KEEP actor gradients on exactly the same samples."""
    values = torch.stack([item[2].detach() for item in credit])
    weights = gamma ** torch.arange(len(credit), dtype=targets.dtype)
    old, keep = targets-values-offset, targets-baseline-offset
    scores = torch.stack([item[1] for item in credit])
    params = tuple(actor.parameters())

    def gradient(advantage):
        parts = torch.autograd.grad(-(weights*advantage.detach()*scores).mean(),params,retain_graph=True)
        return torch.cat([p.detach().flatten() for p in parts])

    before, after = gradient(old),gradient(keep)
    x, y = float(before.norm()),float(after.norm())
    return dict(original_value=values.tolist(), keep_value=baseline.tolist(), actual_returns=targets.tolist(),
                original_advantage=old.tolist(), keep_advantage=keep.tolist(), offset_before=offset.tolist(),
                original_variance=float(old.var(unbiased=False)), keep_variance=float(keep.var(unbiased=False)),
                gradient_original=x, gradient_keep=y, clipped_original=min(5.,x), clipped_keep=min(5.,y),
                gradient_cosine=float(torch.nn.functional.cosine_similarity(before,after,dim=0)),
                offered_cpu_load=[r["offered_cpu_load"] for r in rows])

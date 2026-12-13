"""Per-proposal losses for testing joint deployment credit. No optimizer or replay."""
import math
import torch

from .graph_action import Proposal


def affine_loss(action: Proposal, realized_return, prior_baseline, slope: torch.Tensor):
    """An action-independent, precommitted local slope in latent score units.

    Conditional on history, E[<slope,Z-mu> grad log p(Z)] = J.T @ slope.
    Both terms are required. Caller must freeze the slope *before* sampling.
    It must not use this action, T decision or outcome to construct the slope.
    """
    if action.log_density is None or action.log_density.ndim != 0:
        raise ValueError('One live stochastic proposal required')
    if (slope.shape != action.mean.shape or not slope.is_floating_point()
            or slope.requires_grad or not torch.isfinite(slope).all()):
        raise ValueError('Expected a finite, detached and aligned control slope')
    advantage = float(realized_return)-float(prior_baseline)
    if not math.isfinite(advantage):
        raise ValueError('Nonfinite return or baseline')
    offset = (action.latent-action.mean).detach()
    residual = advantage-(slope*offset).sum()
    # h's value is evaluated on the detached draw. Only its linear derivative
    # reaches the live mean. Centering affects the value but not that derivative.
    path = (slope*(action.mean-action.mean.detach())).sum()
    return -residual*action.log_density-path

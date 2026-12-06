"""Optional-replica score in the frozen environment's additive holding units."""
import numpy as np

from edge_joint.adaptive_training import decode_placement
from edge_joint.graph_placement import preference


def holding_components(env):
    """Per stage, node, and resource component. This is the original footprint × weight."""
    return env.cost["holding_weight"] * env.cost["resource_normalizer"] / env.N * (
        env.spec[:,None,:] / env.capacity[None,:,:])


def reference_cost(env):
    legal=(env.spec[:,None,:]<=env.capacity[None,:,:]+1e-9).all(2)
    result=float(np.median(holding_components(env).sum(2)[legal]))
    if not np.isfinite(result) or result<=0.:
        raise ValueError("Invalid holding normalization reference")
    return result


def cost_lambda(latent):
    z=float(latent)
    if not np.isfinite(z):
        raise ValueError("Nonfinite cost action")
    return max(0.,z)


def decode(cfg,env,latent,key,h_ref):
    if latent.shape!=(213,) or not np.isfinite(h_ref) or h_ref<=0.:
        raise ValueError("Expected 213 actions and sealed positive reference")
    strength=cost_lambda(latent[-1])
    penalty=holding_components(env).sum(2)*(strength/h_ref) if strength else None
    return decode_placement(cfg,env,latent[:92],key,preference=preference(latent[:212]),
                            optional_cost_penalty=penalty)

"""Transfer a frozen-D/S timing specialist at the live 96-GS handover."""
from hashlib import file_digest

import torch

from edge_joint import matched_service as native
from edge_joint.timing_prior import attach_timing_prior

DS_NETWORKS = ("D", "baseline", "S_online", "S_target")


def checkpoint_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def protected_learner_digest(learner):
    """Hash the actual D/S networks, optimizers, replay, local and global RNG state."""
    protected = learner.state()
    del protected["t"]
    protected["hashes"] = {key: protected["hashes"][key] for key in DS_NETWORKS}
    return native.digest(protected)


def live_handover_context(env, sim, ctx, deferred_stages, successor, prepared_next):
    """Identify the continuous physical state and not-yet-admitted real S samples."""
    from scripts import exp088_run as timing
    return dict(physical=timing.fp(sim.snapshot()), world=native.digest(env.w.audit_state()),
                demand_rng=native.digest((env.w.center_rng.bit_generator.state,env.w.noise_rng.bit_generator.state)),
                decision_context=native.digest(ctx), deferred_stage_cohorts=len(deferred_stages),
                deferred_stages=native.digest([[vars(t) for t in group] for group in deferred_stages]),
                source_transition_successor=native.digest(successor), prepared_next_input=native.digest(prepared_next['x']),
                prepared_next_candidate=native.digest(prepared_next['candidate']))


def transplant_timing(learner, source, expected_sha256):
    """Validate the complete replacement before changing the live timing reference."""
    with source.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError("The timing checkpoint changed after the joint run was registered")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=False)

    if (checkpoint.get("kind") != "timing_specialist" or checkpoint.get("arm") != "timing_only"
            or checkpoint.get("stopped", False) or checkpoint["seed"] != learner.seed
            or checkpoint.get("source_training_gs") != 96 or checkpoint.get("extra_T_gs", 0) <= 0):
        raise ValueError("Expected a completed timing specialist from this seed and its 96-GS handover")
    state = checkpoint["state"]
    if learner.steps != 64 or state["steps"] != 64:
        raise ValueError("Joint handover and timing specialist both require the frozen 64 native D/S steps")
    before_hashes = learner.hashes()
    before_counts = learner.counts()
    weight_hash = native.c.r.old.weights_digest
    source_networks = {"D": state["d"], "baseline": state["gate"],
                       "S_online": state["s"]["online"], "S_target": state["s"]["target"]}
    if any(weight_hash(source_networks[k]) != state["hashes"][k] or state["hashes"][k] != before_hashes[k]
           for k in DS_NETWORKS):
        raise ValueError("Specialist D/S network fingerprints differ from the live handover")
    original = learner.t
    timing = state["t"]
    meta = timing["meta"]
    prior = getattr(original, "timing_prior_spec", None)
    if (prior is None or not getattr(original, "timing_prior_enabled", False) or not meta.get("timing_prior_enabled")
            or meta.get("timing_prior_spec") != prior or checkpoint["scales"] != original.scales
            or meta["scales"] != original.scales or meta["arm"] != original.arm
            or meta["lam"] != original.lam or timing["versioning"]["current"] != original.current_version):
        raise ValueError("Specialist timing prior, utility scales, or current D/S version differ")
    if any(weight_hash(timing[k]) != state["hashes"][h] for k,h in (("online","T"),("target","T_target"))):
        raise ValueError("Specialist timing network values differ from its saved fingerprints")

    protected_before = protected_learner_digest(learner)
    timing_before = native.digest(original.state())
    replacement = type(original)(native.key(learner.seed, "T"), native.key(learner.seed, "T_sampling"),
                                 native.key(learner.seed, "T_behavior"), original.arm, original.scales,
                                 sampling_mode=original.sampling_mode)
    replacement.restore(timing)
    attach_timing_prior(replacement, initialize=False)
    expected_timing = native.digest(timing)
    if native.digest(replacement.state()) != expected_timing:
        raise ValueError("Full timing state failed the round trip through the native restore method")
    if protected_learner_digest(learner) != protected_before:
        raise RuntimeError("Restoring the timing specialist altered protected D/S or RNG state")
    learner.t = replacement
    return dict(source_file=source.name, source_sha256=digest, source_training_gs=checkpoint["source_training_gs"],
                source_extra_t_gs=checkpoint["extra_T_gs"], source_checkpoint_gs=checkpoint["checkpoint_gs"],
                before_hashes=before_hashes, after_hashes=learner.hashes(), before_counts=before_counts,
                after_counts=learner.counts(), protected_ds_state_sha256=protected_before,
                before_timing_state_sha256=timing_before, after_timing_state_sha256=expected_timing,
                current_ds_version=replacement.current_version, timing_prior=prior)

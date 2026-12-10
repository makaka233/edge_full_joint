"""P7 opt-in online masked Double-DQN updates from physically completed stages.

This uses the native S optimizer, not a new heuristic. It does not relabel S
transitions with a different period's macro reward or pretend that partial
7200-second windows are true episode terminals.
"""
from __future__ import annotations
import math

import numpy as np

from edge_d._engine.edge_rl.replay import SReplay


class OnlineSUpdate:
    def __init__(self, agent, *, seed, capacity=32768, samples_per_update=64,
                 updates_per_macro=1, min_experience=64):
        if not hasattr(agent, "team_q") or not hasattr(agent, "update"):
            raise ValueError("P7 requires the native masked DDQN scheduler")
        if not isinstance(capacity, int) or capacity < samples_per_update or (
                min_experience < 1 or updates_per_macro < 0 or samples_per_update < 1):
            raise ValueError("Invalid bounded S replay/update budget")
        self.agent=agent
        self.replay=SReplay(capacity, 10**12)
        self.rng=np.random.default_rng(int(seed))
        self.updates_per_macro=int(updates_per_macro)
        self.samples_per_update=int(samples_per_update)
        self.min_experience=int(min_experience)
        self.observed=0
        self.trained=0
        self.last_macro=-1

    def advance(self, simulator, macro):
        if not hasattr(simulator, "drain_stage_samples"):
            raise TypeError("Expected P7 online physical simulator")
        if int(macro)!=self.last_macro+1:
            raise RuntimeError("Training macro sequence must be uninterrupted")
        if simulator.now < (macro+1)*7200-1e-6:
            raise RuntimeError("Cannot update S before the physical macro ends")
        simulator.assert_stage_openings()
        samples, stats=simulator.drain_stage_samples()
        if stats["selected"] != len(samples) or stats["observed"] < len(samples):
            raise RuntimeError("Corrupt P7 stage sampling receipt")
        if not all(np.isfinite(t.reward) and not t.truncated for t in samples):
            raise RuntimeError("Stage replay contains censored or nonfinite sample")
        self.replay.add(samples)
        self.observed+=stats["observed"]
        logs=[]
        if len(self.replay)>=self.min_experience:
            for _ in range(self.updates_per_macro):
                sample=self.replay.sample(self.samples_per_update, macro, self.rng)
                info=self.agent.update(sample)
                if not math.isfinite(float(info["s_loss"])):
                    raise FloatingPointError("Nonfinite S gradient loss")
                logs.append(info)
            if logs:
                self.agent.version+=1
        self.trained+=len(logs)
        self.last_macro=int(macro)
        return dict(physical_macro=macro, real_stage_events=stats["observed"],
                    sampled_stages=stats["selected"], pending_stages=stats["pending_decisions"],
                    cumulative_stage_events=self.observed, replay_size=len(self.replay),
                    S_optimizer_steps=len(logs), total_S_optimizer_steps=self.trained,
                    current_S_version=self.agent.version, sampling_sha256=stats["hash"],
                    losses=logs)

    def state(self):
        return dict(schema="P7-native-S-training-state-v1",
                    replay=list(self.replay.data),replay_position=self.replay.position,
                    rng_state=self.rng.bit_generator.state,observed=self.observed,
                    trained=self.trained,last_macro=self.last_macro,
                    updates_per_macro=self.updates_per_macro,
                    samples_per_update=self.samples_per_update,
                    min_experience=self.min_experience)

    def restore(self, saved):
        if saved["schema"]!="P7-native-S-training-state-v1":
            raise ValueError("Wrong S replay training-state identity")
        if (saved["updates_per_macro"]!=self.updates_per_macro or
                saved["samples_per_update"]!=self.samples_per_update or
                saved["min_experience"]!=self.min_experience):
            raise ValueError("S training schedule cannot change on restore")
        if len(saved["replay"])>self.replay.capacity:
            raise ValueError("Unbounded replay checkpoint")
        self.replay.data=list(saved["replay"])
        self.replay.position=int(saved["replay_position"])
        self.rng.bit_generator.state=saved["rng_state"]
        self.observed=int(saved["observed"])
        self.trained=int(saved["trained"])
        self.last_macro=int(saved["last_macro"])

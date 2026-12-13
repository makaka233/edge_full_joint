"""Bounded first live batch. No parameter search, value bootstrap into D or action repair."""
from copy import deepcopy
from hashlib import sha256
import pickle

import numpy as np
import torch

from edge_d.graph_action import FeasibleHead
from edge_d.urban_temporal import TemporalD
from edge_s.native7200 import StrictS
from ..configuration import digest
from .environment_b_design import fees, legal, resources
from .environment_b_pair import require
from .urban_dst_ledger import Ledger
from .urban_dst_native import unpack, weights
from .urban_dst_timing import TimingQ, choose
from .urban_dst_update import update_batch
from .urban_graph_audit import fingerprint


DAY, N, CUT = 23, 10, 8
KEYS = dict(d_init=20261113, demand=20272101, placebo=20272102, d_draw=20272103,
            t_init=20272104, t_draw=20272105, s_python=20272106, s_native=20272107)


def counts_of(rows):
    return np.bincount(rows["ap"].astype(int)*10 + rows["service"], minlength=320).reshape(32, 10)


def sha(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def params(net):
    return torch.cat([p.detach().view(-1) for p in net.parameters()])


def opt_digest(opt):
    h = sha256()
    for item in opt.state_dict()["state"].values():
        for key in sorted(item):
            h.update(item[key].detach().numpy().tobytes())
    return h.hexdigest()


class Policy:
    def __init__(self):
        torch.manual_seed(KEYS["d_init"])
        self.d = TemporalD()
        torch.manual_seed(KEYS["t_init"])
        self.timing = TimingQ()
        self.target = deepcopy(self.timing).requires_grad_(False)
        self.s = StrictS(KEYS["s_python"])
        self.dopt = torch.optim.Adam(self.d.parameters(), lr=3e-4)
        self.topt = torch.optim.Adam(self.timing.parameters(), lr=3e-4)
        self.d_rng = torch.Generator().manual_seed(KEYS["d_draw"])
        self.t_rng = np.random.default_rng(KEYS["t_draw"])
        self.book = Ledger()
        self.decisions, self.candidates, self.installed = [], [], []
        self.latents, self.means, self.payments = [], [], []
        self.counts = np.empty((0, 32, 10), dtype=np.int64)
        self.util = np.empty((0, 168))
        self.receipts, self.states = [], []
        self.batch = None

    def identity(self):
        return dict(d=fingerprint(self.d), timing=fingerprint(self.timing),
                    target=fingerprint(self.target), s=fingerprint(self.s.online),
                    s_target=fingerprint(self.s.target), s_version=self.s.version,
                    d_optimizer=opt_digest(self.dopt), t_optimizer=opt_digest(self.topt),
                    s_optimizer=opt_digest(self.s.optimizer), cursor=self.s.position,
                    s_replay_size=len(self.s.data), s_rng=self.s.rng.bit_generator.state,
                    d_rng=sha(self.d_rng.get_state().numpy()), t_rng=self.t_rng.bit_generator.state,
                    torch_rng=sha(torch.get_rng_state().numpy()))

    def act(self, hw, t):
        """No tape, future key, not-yet-paid rewards or scheduler features are arguments."""
        require(len(self.counts) == len(self.util) == t == len(self.decisions) < N
                and (self.batch is not None) == (t == N-1), "Decision clock")
        old = self.installed[-1] if t else None
        age = self.decisions[-1]["age"] if t else 0
        step = DAY*12 + t
        version = int(self.batch is not None)
        prefix = hw, self.counts, self.util, old
        # Use the same grad-enabled forward kernel during collection and loss recomputation.
        mean = self.d(*prefix, step)
        proposal = FeasibleHead(*resources(hw))(mean, generator=self.d_rng, sigma=.5)
        candidate = proposal.solution.matrix
        require(legal(candidate, hw), "Invalid proposal")
        q, p, command = None, None, "INITIAL"
        layout = candidate
        if t:
            values = self.timing(*prefix, candidate, age, step, remaining=N-t)
            action, p = choose(values, .2, self.t_rng)
            q = values.tolist()
            command = "REDEPLOY" if action else "KEEP"
            layout = candidate if action else old
        previous = old if t else layout
        changed = int(np.count_nonzero(layout != previous))
        hold, switch = fees(layout, previous, hw)
        mu, z = mean.detach().numpy(), proposal.latent.detach().numpy()
        row = dict(t=t, step=step, command=command, p_redeploy=p, q=q,
                   age=1 if changed else age+1, changed_bits=changed,
                   replicas=int(layout.sum()), proposed=int(candidate.sum()),
                   d_version=version, t_version=version, s_version=self.s.version,
                   d_sha256=fingerprint(self.d), t_sha256=fingerprint(self.timing),
                   s_sha256=sha(weights(self.s)), holding=hold, switch=switch,
                   mean_sha256=sha(mu), latent_sha256=sha(z),
                   log_density=proposal.log_density.item(), integer_score=proposal.solution.objective,
                   integer_bound=proposal.solution.upper_bound, candidate_sha256=sha(candidate),
                   installed_sha256=sha(layout), history_sha256=[sha(self.counts), sha(self.util)])
        self.means.append(mu)
        self.latents.append(z)
        self.candidates.append(candidate)
        self.installed.append(layout)
        self.decisions.append(row)
        return row

    def learn_s(self, e, t, folder):
        s = self.s
        before = params(s.online)
        # Mirror the (one) replay index draw without touching the learner's RNG.
        rng = deepcopy(s.rng)
        receipt = s.advance_macro(e, t)
        samples = e.drained
        require(receipt["S_updates"] == 1 and s.version == t+1 and len(samples) == receipt["selected"],
                "Missing S update")
        np.save(folder/f"samples_{t}.npy", samples, allow_pickle=False)
        draws = rng.integers(len(s.data), size=s.batch)
        require(rng.bit_generator.state == s.rng.bit_generator.state, "S replay RNG mismatch")
        periods, stages = samples["dispatch_period"], samples["stage"]
        require(np.all((periods >= 0) & (periods <= t)) and np.all((stages >= 0) & (stages < 28))
                and np.array_equal(periods, samples["policy_version"]), "Bad S dispatch versions")
        masks = np.array(self.installed)[periods, stages]
        np.testing.assert_array_equal(masks, samples["mask"])
        onward = samples["terminal"] == 0
        # Each nonterminal transition closes at the *next dispatch*, in this window.
        nxt = np.array([s["next_obs"].reshape(32, 24)[:, 7] for s in samples[onward]])
        if len(nxt):
            np.testing.assert_array_equal(nxt, samples["next_mask"][onward])
        delta = float((params(s.online)-before).double().norm())
        require(delta > 0 and np.isfinite(delta), "S update missing")
        receipt.update(sample_bytes=sha(samples), replay_indices=draws.tolist(),
                       drawn_sources=[[s.data[j][k] for k in ("owner", "stage", "policy_version")]
                                      for j in draws],
                       prior_dispatch=int((periods < t).sum()), delta_l2=delta,
                       after_sha256=sha(weights(s)), target_sha256=fingerprint(s.target),
                       grad_after_clip=float(torch.cat([p.grad.view(-1) for p in s.online.parameters()]).norm()))
        self.receipts.append(receipt)

    def update(self, hw):
        require(self.batch is None and len(self.payments) == 9, "Duplicate or early D/T update")
        self.batch = update_batch(hw, self.counts, self.util, self.decisions,
                                  self.candidates, self.installed, self.latents, self.payments,
                                  self.d, self.timing, self.target, self.dopt, self.topt)


def save_cut(folder, policy, e, stop, stamp):
    """GS8 only. Reservoir files 0..7 cover the actual ring, in insertion order."""
    folder.mkdir()
    e.checkpoint(folder/"native.bin")
    np.savez(folder/"active.npz", ends=e.ends[:stop], ticks=e.ticks[:stop], nodes=e.nodes[:stop])
    main = {k: v for k, v in vars(policy).items() if k != "s"}
    learner = {k: v for k, v in vars(policy.s).items() if k != "data"}
    with (folder/"training.pkl").open("xb") as file:
        pickle.dump((main, learner, torch.get_rng_state()), file, protocol=5)
    files = [*folder.iterdir(), *(folder.parent/f"samples_{t}.npy" for t in range(CUT))]
    return dict(cursor=int(stop), tape=stamp, identity=policy.identity(),
                hashes={p.relative_to(folder.parent).as_posix(): digest(p) for p in files})


def restore_cut(folder, e, stamp, seal):
    """Only called with an in-memory seal for the checkpoint written in this process."""
    require(stamp == seal["tape"] and all(digest(folder.parent/p) == h
            for p, h in seal["hashes"].items()), "Changed training snapshot")
    e.checkpoint(folder/"native.bin", restore=True)
    with np.load(folder/"active.npz", allow_pickle=False) as a:
        for k in a.files:
            getattr(e, k)[:seal["cursor"]] = a[k]
    with (folder/"training.pkl").open("rb") as file:
        main, learner, rng = pickle.load(file)
    torch.set_rng_state(rng)
    policy = Policy.__new__(Policy)
    vars(policy).update(main)
    policy.s = StrictS.__new__(StrictS)
    vars(policy.s).update(learner)
    policy.s.data = []
    for t in range(CUT):
        samples = np.load(folder.parent/f"samples_{t}.npy", allow_pickle=False)
        policy.s.data.extend(unpack(samples))
    require(policy.identity() == seal["identity"] and e.time == CUT*7200
            and len(policy.s.data) <= policy.s.capacity, "Snapshot model, replay or clock")
    np.testing.assert_array_equal(e.observe()[1], policy.installed[-1])
    return policy

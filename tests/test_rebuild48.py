"""REBUILD48 engineering tests. Native frames only, no scored simulator steps."""
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from agents.deployment.branch import BranchAgentD
from agents.deployment.inference import Deployer, live_check, sample
from agents.deployment.matching import MatchingActor, StateCritic, smooth
from agents.deployment.observation import encode, resources
from agents.deployment.prefix import log_distribution
from training.branch_update import frozen_error, replay, segment_returns, validate_path
from training.environment import Environment, load_library, read_catalog, read_routes, Report
from training.matching_update import (empty_traces, kl_parts, matching_error, pair_variation, restore_traces, trace_step,
                                      update_matching, weighted_targets)
from training import rebuild48
from training.paired import verify_training
from training.prefix_run import run_prefix, validate_seeds
from training.trajectory import Lane, advance_joint

ROOT = Path("runs/results/REBUILD48")


class Formulas(unittest.TestCase):
    def test_settled_group_accounting(self):
        # Synthetic two-week ledger with unequal lane volumes. Keep all 42 boundaries.
        lanes, history = [], []
        for i in range(8):
            n = i+1
            d = n*n
            steps = [dict(arrivals=n, cost=d/147873600, policy_version=t//4) for t in range(168)]
            steps[-1]["audit"] = dict(counts=[168*n], parts=[168*d], delay=[168*d])
            lanes.append(dict(steps=steps, report=dict(done=True, arrived=168*n, completed=168*n,
                                                       pending=0, delay=168*d)))
        mean = 204/36
        result = dict(trajectories=lanes, mean_ms=mean*1000, performance_reward_s=-mean)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp, patch("training.paired.checkpoint") as cp:
            folder = Path(temp)
            path = folder/"group-001.json"
            path.write_text(json.dumps(result))
            for i in range(42):
                blocks = [lane["steps"][4*i:4*i+4] for lane in lanes]
                area, counts, rho, r, _ = segment_returns(blocks, history)
                y, w = weighted_targets(r, .75)
                u = dict(index=i+1, n=32, terminal=i == 41, history_size=len(history),
                         arrived=int(counts.sum()), area_s=float(area.sum()), reference_s=rho.tolist(),
                         rewards=r.tolist(), returns=y.tolist(), target_weight=w.tolist(),
                         advantages=y.tolist(), values=np.zeros_like(y).tolist(), history_grad=0.)
                (folder/f"update-{i+1:03}.json").write_text(json.dumps(u))
                history = (history + [(u["area_s"], u["arrived"])])[-3:]
            cp.return_value = dict(critic={}, traces=torch.zeros(1), group=1, lanes=[], references=history)
            verify_training(folder, 1, matching=True)
            result["performance_reward_s"] = -4.5
            path.write_text(json.dumps(result))
            with self.assertRaises(AssertionError):
                verify_training(folder, 1, matching=True)

    def test_paired_report_and_compact_archive(self):
        def row(ms):
            return dict(mean_ms=ms, trajectories=[
                dict(seed=i, policy_seed=20+i, external_sha256=str(i), mean_ms=ms) for i in range(8)])
        rows = {"0": row(100.), "84": row(98.), "168": row(90.), "REBUILD47": row(85.)}
        comparisons = rebuild48.compare_versions(rows)["comparisons"]
        self.assertTrue(comparisons["168_vs_0"]["passed"])
        self.assertEqual(comparisons["168_vs_REBUILD47"]["faster"], 0)
        rows["84"]["trajectories"][1]["external_sha256"] = "different"
        with self.assertRaises(RuntimeError):
            rebuild48.compare_versions(rows)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp, patch.object(rebuild48, "ROOT", Path(temp)):
            folder = Path(temp)/rebuild48.TRAIN
            folder.mkdir()
            for file in ("checkpoint.pt", "actions-00001.pt", "update-001.json"):
                (folder/file).write_text("{}")
            rebuild48.bundle()
            with ZipFile(Path(temp)/"REBUILD48-analysis.zip") as archive:
                self.assertEqual(archive.namelist(), ["train-r1/update-001.json"])

    def test_pair_variation_by_physical_host(self):
        def path(order, extra):
            lp = np.full((32, 23), -np.inf)
            lp[:, 0] = np.array(order) + extra
            lp[:, 1] = 0
            return dict(order=order, log_probs=lp, mask=np.isfinite(lp), actions=[22]*32)
        pair = pair_variation([[path(list(range(32)), 0), path(list(reversed(range(32))), 2)]])
        self.assertEqual(pair["adjacent_pairs"], 32)
        self.assertAlmostEqual(pair["adjacent_logodds_rms"], 2.)
        self.assertAlmostEqual(pair["host_logodds_rms"], np.sqrt(32*33/6))

    def test_weighted_targets(self):
        r = np.array([[1., 2., -3., 4.], [-2., 1., 5., -2.]])
        for decay in (0., .75, 1.):
            y, w = weighted_targets(r, decay)
            for i in range(4):
                np.testing.assert_allclose(y[:, i], sum(decay**(j-i)*r[:, j] for j in range(i, 4)))
                self.assertAlmostEqual(w[i], sum(decay**k for k in range(4-i)))

    def test_block_trace_with_changing_reference(self):
        rng = np.random.default_rng(42)
        for decay in (0., .75, 1.):
            z = torch.from_numpy(rng.normal(size=(12, 7)))
            rho = np.repeat([10., 3., 7.], 4)
            b = rng.normal(size=12)
            n = rng.integers(1, 900000, 12)
            area = rng.uniform(1, 8000000, 12)
            direct = sum(z[i]*(sum(decay**(k-i)*(rho[i]*n[k]-area[k])/880200
                                   for k in range(i, 12))-b[i]) for i in range(12))
            prev = torch.zeros(2, 7, dtype=torch.double)
            actual = 0.
            for i in range(0, 12, 4):
                s = slice(i, i+4)
                r = (rho[s]*n[s]-area[s])/880200
                y, _ = weighted_targets(r[None], decay)
                score = sum(decay**(3-j)*z[i+j] for j in range(4))
                carry, prev = trace_step(prev, score, rho[i], n[s], area[s], decay)
                actual = actual + carry + torch.from_numpy(y[0]-b[s]) @ z[s]
                for j in range(2):
                    expected = sum(z[t]*decay**(i+3-t)*rho[t]**j for t in range(i+4))
                    torch.testing.assert_close(prev[j], expected)
            torch.testing.assert_close(actual, direct, rtol=1e-12, atol=1e-12)

    def test_ratio_units_and_isolation(self):
        steps = [[dict(cost=(t+i+1)/168, arrivals=880200) for t in range(4)] for i in range(8)]
        old = segment_returns(steps, [])[2]
        steps[1][1]["cost"] *= 2
        self.assertEqual(segment_returns(steps, [])[2][1], old[1])
        _, _, rho, r, _ = segment_returns(steps, [(10., 2), (29., 4), (3., 1)])
        np.testing.assert_allclose(rho, 6.)
        np.testing.assert_allclose(r[0], [5., 4., 3., 2.])
        self.assertEqual(old[0], 6.5)

    def test_score_gradient_and_forced_actions(self):
        mask = torch.zeros(4, 23, dtype=torch.bool)
        mask[:2, :2] = True
        mask[[0, 2], 22] = True
        mask[3, 2] = True
        gate = torch.zeros(4, dtype=torch.double, requires_grad=True)
        s = torch.randn(4, 22, dtype=torch.double, requires_grad=True)
        lp = log_distribution(gate, s, mask)
        self.assertTrue(torch.isneginf(lp[~mask]).all())
        torch.testing.assert_close(lp.exp().sum(1), torch.ones_like(gate))
        chosen = lp[0, 0]+lp[1, 0]+lp[2, 22]+lp[3, 2]
        g, h = torch.autograd.grad(chosen, (gate, s))
        torch.testing.assert_close(g, torch.tensor([.5, 0., 0., 0.], dtype=g.dtype))
        expected = torch.zeros_like(h)
        expected[:2, :2] = -s[:2, :2].softmax(1)
        expected[:2, 0] += 1
        torch.testing.assert_close(h, expected)
        with torch.no_grad():
            eps = 1e-5
            def f(delta):
                v = s.clone()
                v[0, 0] += delta
                return log_distribution(gate, v, mask)[0, 0]
            self.assertAlmostEqual(float((f(eps)-f(-eps))/(2*eps)), float(h[0, 0]), 8)
            other = log_distribution(gate + 1, -s, mask)
            q, m = kl_parts(lp.detach(), other, mask)
            self.assertGreater(min(q, m), 0)
            self.assertAlmostEqual(q+m, float((lp[mask].exp()*(lp[mask]-other[mask])).sum()))


class MatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = json.loads(Path("configs/rebuild48.json").read_text())
        cls.dll = load_library(ROOT/"engine.dll")
        cls.cat, cls.routes = read_catalog(cls.dll), read_routes(cls.dll)
        with Environment(cls.dll, 47, 168, occupancy=True) as env:
            cls.frame, cls.obs = env.resources(), env.observe()

    def setUp(self):
        torch.manual_seed(self.cfg["model_seed"])
        self.actor = MatchingActor(self.cat, self.routes)
        self.critic = StateCritic(self.cat, self.routes)

    def draw(self, actor, seed):
        return sample(self.obs, actor, np.random.default_rng(seed), live_check(self.cat, self.frame),
                      frame=self.frame)

    def test_initial_law_and_inference(self):
        self.assertEqual(validate_seeds(self.cfg, 4), 7120)
        old = BranchAgentD(self.cat, self.routes)
        for seed in (9, 11):
            x, y = [self.draw(a, seed)["decision"] for a in (self.actor, old)]
            for key in ("actions", "layout", "order", "mask"):
                np.testing.assert_array_equal(x[key], y[key])
            np.testing.assert_allclose(x["log_probs"], y["log_probs"], atol=1e-7)
        with torch.no_grad():
            self.actor.bilinear.normal_(std=.2)
        step = self.draw(self.actor, 11)
        path = step["decision"]
        validate_path(path, live_check(self.cat, self.frame))
        np.testing.assert_allclose(replay(self.actor, step)[0].detach(), path["log_probs"], atol=2e-6)
        buf = io.BytesIO()
        torch.save(self.actor.state_dict(), buf)
        buf.seek(0)
        policy = Deployer(self.cat, buf, 11, routes=self.routes)
        np.testing.assert_array_equal(policy.act(self.obs, self.frame), path["layout"])
        with self.assertRaises(RuntimeError):
            old.load_state_dict(self.actor.state_dict())
        path["mask"][0, 0] ^= True
        with self.assertRaises(ValueError):
            validate_path(path, live_check(self.cat, self.frame))

    def test_bilinear_preference_reversal(self):
        ctx = self.actor.prepare(encode(*self.obs), resources(self.frame), np.arange(32))
        j = torch.arange(2)
        c = torch.zeros(2, 134)
        c[:, :64] = ctx.hosts.mean(0).detach()
        c[:, 0] += torch.tensor([1., -1.])
        u = torch.zeros(2, 22, 32)
        mask = torch.zeros(2, 23, dtype=torch.bool)
        mask[:, [0, 1, 22]] = True
        lp = self.actor.distribution(ctx, j, mask, u, c)
        grad = torch.autograd.grad(lp[0, 0] - lp[0, 1], self.actor.bilinear)[0]
        self.assertGreater(float(grad[1, 0]), 0.)
        with torch.no_grad():
            self.actor.bilinear[1, 0] = 2.
            new = self.actor.distribution(ctx, j, mask, u, c)
        self.assertGreater(new[0, 0], new[0, 1])
        self.assertLess(new[1, 0], new[1, 1])
        torch.testing.assert_close(new[:, 22], lp[:, 22].detach())
        self.assertLess(float(smooth(c).norm(dim=1).max()), 1.)

    def test_single_row_replay_guard(self):
        step = self.draw(self.actor, 11)
        lp, _, actions, ctx = replay(self.actor, step)
        path = step["decision"]
        mask = torch.from_numpy(path["mask"])
        row = int(torch.where(mask[:, 22] & (actions != 22))[0][0])
        batch = lp.detach().clone()
        batch[row, 22] += 3e-6
        before = batch.clone()
        with self.assertRaisesRegex(ValueError, "branch probability"):
            frozen_error(batch, step)
        with patch.object(self.actor, "readout", wraps=self.actor.readout) as readout:
            matching_error(self.actor, ctx, lp, step)
            readout.assert_not_called()
            matching_error(self.actor, ctx, batch, step)
            readout.assert_called_once()
        torch.testing.assert_close(batch, before, rtol=0, atol=0)
        self.assertTrue(lp.requires_grad)
        for value in (float("nan"), -torch.inf):
            invalid = batch.clone()
            invalid[row, 22] = value
            with self.assertRaisesRegex(ValueError, "mask disagree"):
                matching_error(self.actor, ctx, invalid, step)
        sampled = lp.detach().clone()
        sampled[row, actions[row]] += 3e-6
        with self.assertRaisesRegex(ValueError, "branch probability"):
            matching_error(self.actor, ctx, sampled, step)
        with self.assertRaisesRegex(ValueError, "path probability"):
            matching_error(self.actor, ctx, batch, dict(step, log_prob=step["log_prob"]+3e-5))
        path["log_probs"][row, 22] += 1e-4
        with self.assertRaisesRegex(ValueError, "branch probability"):
            matching_error(self.actor, ctx, batch, step)

    def test_value_isolation_and_restore_guard(self):
        self.assertFalse(set(self.actor.parameters()) & set(self.critic.parameters()))
        self.critic(encode(*self.obs), resources(self.frame), 7., 3, .75).backward()
        self.assertTrue(all(p.grad is None for p in self.actor.parameters()))
        self.assertTrue(all(p.grad is not None for p in self.critic.parameters()))
        traces = empty_traces(self.actor)
        wrong = dict(trace_order=[], traces=traces, updates=1)
        with self.assertRaises(ValueError):
            restore_traces(traces, wrong, self.actor)

    def test_tail_is_charged_once(self):
        # Use the real boundary accounting without advancing a native environment.
        from unittest.mock import Mock
        env = Mock(occupancy=True)
        before = Report(167*7200, 120, 118, 2, 700., 9., False)
        end = Report(168*7200, 125, 124, 1, 726., 2., False)
        settled = Report(168*7200+1, 125, 125, 0, 729., 0., True)
        env.report.side_effect = [before, before, end, end, settled]
        env.step.side_effect = [False, True]
        env.audit.side_effect = [{}, {}]
        env.breakdown.return_value = {}
        layout = np.zeros((22, 32))
        raw = np.zeros(13160)
        raw[0], raw[7016] = 5/900, 19/900
        env.observe.return_value = raw, 24
        action = {"decision": {"layout": layout}}
        advance_joint(env, action, self.cfg["cost_scale"], 168)
        self.assertEqual(action["arrivals"], 5)
        self.assertEqual(action["tail_seconds"], 1)
        self.assertAlmostEqual(action["cost"]*147873600, 20.)
        self.assertFalse(action["tail"])
        self.assertEqual(env.step.call_count, 2)

    def test_resume_two_updates_and_clear_traces(self):
        # Exercise production collection boundaries, archive, update and restore.
        # Replace only the external history with synthetic incremental costs.
        cache = {}
        def synthetic(pool, lanes, envs, model, cat, cfg, fixed=None):
            t = len(lanes[0].steps)
            for i, lane in enumerate(lanes):
                key = (t//4, i%2)
                if key not in cache:
                    cache[key] = self.draw(model, 100+t*8+i)
                step = dict(cache[key], cost=(i+1+t/5)/168, arrivals=880200,
                            remaining=1-t/168, tail=False, simulation_s=0.)
                report = Report((t+1)*7200, (t+1)*880200, (t+1)*880200, 0,
                                lane.report.delay+step["cost"]*cfg["cost_scale"], 0., False)
                step["report"] = vars(report)
                lane.record(step, report, cfg["cost_scale"])

        def restore(path):
            return torch.load(path/"checkpoint.pt", map_location="cpu", weights_only=False)

        with tempfile.TemporaryDirectory(dir=ROOT) as temp, \
             patch("training.prefix_run.manifest", return_value=dict(config=self.cfg)), \
             patch.object(Lane, "open", return_value=None), patch.object(Lane, "save"), \
             patch("training.prefix_run.step_all", side_effect=synthetic):
            args = SimpleNamespace(root=Path(temp), name="original", command="train", groups=1,
                                   weights=None, resume=False, verify=False, until_update=2,
                                   until_boundary=float("inf"))
            def run(callback=None):
                run_prefix(args, self.cfg, self.dll, self.cat, on_commit=callback)

            with patch.object(rebuild48, "ROOT", Path(temp)), patch.object(rebuild48, "TRAIN", args.name):
                rebuild48.pilot(dict(config=self.cfg, source_commit="synthetic"), self.dll, self.cat)
                self.assertEqual(json.loads((Path(temp)/"status.json").read_bytes())["stage"],
                                 "pilot-verified")
            original = restore(args.root/args.name)
            args.name = "restart"
            def interrupt(tick, group, updates):
                if tick == 8 and updates == 1:
                    raise InterruptedError("pre-update crash")

            with self.assertRaises(InterruptedError):
                run(interrupt)
            folder = args.root/args.name
            saved = restore(folder)
            self.assertTrue(saved["traces"].count_nonzero())
            args.resume = True
            run()
            resumed = restore(folder)
            for key in ("traces", "model", "critic", "optimizers", "torch_rng", "references"):
                torch.testing.assert_close(original[key], resumed[key], rtol=0, atol=0)
            first, second = [json.loads((folder/f"update-{i:03}.json").read_bytes()) for i in (1,2)]
            self.assertEqual(first["graph_grad"], 0.)
            self.assertGreater(second["graph_grad"], 0.)
            self.assertGreater(second["history_grad"], 0.)
            self.assertGreater(min(first["match_grad"], first["critic_change"],
                                   first["actor_change"], first["quantity_grad"]), 0.)
            self.assertEqual(second["history_size"], 1)
            np.testing.assert_allclose(second["reference_s"], first["area_s"]/first["arrived"])
            self.assertEqual(resumed["updates"], 2)
            self.assertEqual(resumed["tick"], 8)
            # Repeat that same pre-update checkpoint as a synthetic terminal boundary.
            from training.prefix_run import restore_steps
            lanes = saved["lanes"]
            restore_steps(folder, lanes, 8)
            for lane in lanes:
                lane.report = Report(168*7200, 123, 123, 0, 789., 0., True)
            self.actor.load_state_dict(saved["model"])
            self.critic.load_state_dict(saved["critic"])
            opts = [torch.optim.Adam(x.parameters()) for x in (self.actor, self.critic)]
            hist = [(10., 1), (15., 2), (35., 3)]
            metrics = update_matching(self.actor, self.critic, opts, lanes, self.cfg, hist,
                                      saved["traces"], 2, self.cat)
            self.assertEqual(saved["traces"].count_nonzero(), 0)
            self.assertEqual(len(hist), 3)
            self.assertEqual(hist[0], (15., 2))
            np.testing.assert_allclose(metrics["reference_s"], 10.)
            self.assertGreater(metrics["history_grad"], 0.)

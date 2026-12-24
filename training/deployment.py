"""Entry point. Training always creates new models and a new run directory."""
import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

import numpy as np
import torch

from agents.deployment.actor import AgentD
from agents.deployment.distribution import sample
from training.environment import CURRENT_ENGINE, OBSERVER, Environment, load_library, read_catalog, read_routes
from training import flow_checks
from training.learning import Eligibility, update
from training.rollout import Streams, assess, observe, rollout, screen, pairing, progress_between

ROOT = Path("runs/results/REBUILD154")
CONFIG = Path("configs/deployment.json")
FLOW_CONFIG = Path("configs/flow.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(flow=False):
    paths = [CONFIG, *sorted(Path("training").glob("*.py")),
             *sorted(Path("agents/deployment").glob("*.py"))]
    if flow:
        paths.extend([FLOW_CONFIG, OBSERVER, flow_checks.REFERENCE, flow_checks.REGRESSION])
    return dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                source={p.resolve().relative_to(Path.cwd()).as_posix():sha(p) for p in paths}, engine=sha(CURRENT_ENGINE),
                torch=str(torch.__version__), numpy=np.__version__)


def fingerprint(model):
    return hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
    for i in range(10):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if i == 9:
                raise
            time.sleep(.1)


def setup(cfg):
    if not __debug__ or sha(CURRENT_ENGINE) != cfg["engine_sha256"]:
        raise RuntimeError("check assertions and simulation engine")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dll = load_library()
    return dll, read_catalog(dll), read_routes(dll)


def planned_calls(c):
    steps = c["updates"]*c["steps"]-c["updates"]//8
    train = c["lanes"]*(steps+3*(steps//168))
    dev = len(c["development_seeds"])*(1+len(c["checkpoints"]))*c["horizon"]
    tests = 2*len(c["test_seeds"])*171
    probes = len(c["probe_seeds"])*(2*c["horizon"]+3*8-1)
    return len(c["seeds"])*(train+dev+tests+probes+4)


def validate_protocol(c):
    ids = c["test_seeds"]+c["development_seeds"]+c["probe_seeds"]
    train = range(c["train_start"],c["train_start"]+c["max_calls"]+c["lanes"])
    if (any(len(c[k])!=8 for k in ("development_seeds","test_seeds","probe_seeds"))
            or len(set(ids))!=24 or any(i in train for i in ids)
            or c["seeds"]!=[148101,148102] or c["test_seeds"]!=list(range(148300001,148300009))
            or c["updates"]!=256 or c["steps"]!=4 or c["lanes"]!=8 or c["horizon"]!=4
            or c["gamma"]!=0.5 or c["gae_lambda"]!=0.95 or not c["flow"] or c["workers"]>16
            or planned_calls(c)>c["max_calls"] or c["max_calls"]>22800 or c["max_seconds"]>18000):
        raise ValueError("unexpected training protocol")


def optimizer_for(model, cfg):
    if not model.flow_enabled:
        return torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    controls = ("control.", "flow_count.", "flow_location.")
    base = [p for k, p in model.named_parameters() if not k.startswith((*controls, "traffic."))]
    flow_policy = [p for k, p in model.named_parameters() if k.startswith(controls)]
    return torch.optim.Adam([dict(params=base), dict(params=flow_policy, lr=cfg["control_rate"]),
                             dict(params=model.traffic.parameters(), lr=cfg["traffic_rate"])],
                            lr=cfg["learning_rate"])


@torch.no_grad()
def check_initial(cfg, devices):
    """Exercise the native cold-start boundary without calling step or training."""
    dll, catalog, routes = devices
    seeds = cfg["development_seeds"]
    diagnostics = {}
    with ExitStack() as stack:
        envs = [stack.enter_context(Environment(dll, s, 168, occupancy=True)) for s in seeds]
        states = [observe(env) for env in envs]
        if any(s.valid != 0 for s in states):
            raise ValueError("initial history should be empty")
        for seed in cfg["seeds"]:
            model = AgentD(catalog, routes, seed, flow=cfg.get("flow", False)).eval()
            actions, decision = sample(model, states, [[14802, s, 0] for s in seeds])
            if not (torch.isfinite(decision.value).all() and torch.isfinite(decision.logp).all()):
                raise ArithmeticError("invalid initial policy output")
            diagnostics[seed] = dict(copies=decision.matrix.sum((1,2)).tolist(),
                                     single=decision.matrix.sum(2).eq(1).sum(1).tolist(),
                                     available=decision.available.tolist())
            diagnostics[seed]["initial_sha256"] = flow_checks.check_cold(seed,decision.matrix.numpy())
            for env, action in zip(envs, actions, strict=True):
                env.validate_layout(action.action)
        if any(env.report().time != 0 for env in envs):
            raise RuntimeError("preflight advanced the simulation")
    return dict(scenes=len(seeds), layouts=len(seeds)*len(cfg["seeds"]), simulation_seconds=0, raw=diagnostics)


class Run:
    def __init__(self, folder, cfg, devices, pool):
        self.path, self.cfg, self.pool = folder, cfg, pool
        self.dll, self.cat, self.routes = devices
        self.flow = cfg.get("flow", False)
        self.train_dll = flow_checks.observer(cfg, devices, sha) if self.flow else self.dll
        folder.mkdir(parents=True, exist_ok=False)
        self.start = time.monotonic()
        self.meta = dict(version=identity(self.flow), config=cfg, pid=os.getpid(), started=time.time(),
                         state="running", calls=0, initial={}, final={}, assessment={})
        self.save()

    def save(self):
        self.meta["elapsed"] = round(time.monotonic()-self.start, 2)
        if self.flow:
            self.meta["remaining_s"] = max(0, self.cfg["max_seconds"]-self.meta["elapsed"])
        write(self.path/"status.json", self.meta)

    def reserve(self, n):
        if (self.meta["calls"]+n > self.cfg["max_calls"] or
                time.monotonic()-self.start >= self.cfg["max_seconds"]):
            raise TimeoutError("run budget reached")
        self.meta["calls"] += n
        self.save()

    def log(self, tag, metrics, **data):
        if self.flow and sum(f.stat().st_size for f in self.path.iterdir()) > 900_000_000:
            raise RuntimeError("output budget")
        write(self.path/(tag+".json"), dict(metrics=metrics, **data))
        with (self.path/"metrics.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(metrics, allow_nan=False), file=f)
        self.meta.update(last=metrics, current=None)
        if self.flow and metrics["kind"] == "train":
            self.meta["updates_by_seed"][metrics["seed"]] = metrics["update"]
        self.save()
        print(json.dumps(metrics), flush=True)

    def evaluate(self, model, seed, k, holdout=False):
        c = self.cfg
        kind = "holdout" if holdout else "dev"
        seeds = c["test_seeds"] if holdout else c["development_seeds"]
        tag = f"{seed}-{kind}-{k:04}"
        self.meta.update(current=tag)
        rows = rollout(self.dll, self.pool, model.eval(), seeds, 168 if holdout else c["horizon"],
                       14803 if holdout else 14802, self.reserve)
        if k:
            first = json.loads((self.path/f"{seed}-{kind}-0000.json").read_bytes())["rows"]
            pairing([(r["seed"], r["steps"]) for r in rows+first])
        metrics = dict(seed=seed, kind=kind, update=k, **screen(rows))
        from training.deployment_feedback import population_accounting
        metrics.update(accounting=population_accounting(rows),
                       weighted_s_population="window_or_settled_episodes_only")
        if not k and not holdout:
            from training.rollout import unpack
            flow_checks.check_cold(seed,np.stack([unpack(row["steps"][0]["packed"]) for row in rows]))
        if k and not holdout:
            prior = max([0]+[point for point in c["checkpoints"] if point < k])
            earlier = json.loads((self.path/f"{seed}-dev-{prior:04}.json").read_bytes())["rows"]
            metrics.update(previous=prior, change=progress_between(earlier, rows))
        self.log(tag, metrics, rows=rows)
        return rows

    def execute(self):
        c = self.cfg
        arms = {}
        validate_protocol(c)
        self.meta.update(observer_checks={}, comparison148={}, ablation={}, sampling={},
                         planned_max=planned_calls(c),updates_by_seed={s:0 for s in c["seeds"]})
        with ExitStack() as stack:
            for seed in c["seeds"]:
                model = AgentD(self.cat, self.routes, seed, flow=self.flow)
                self.meta["initial"][seed] = fingerprint(model)
                opt = optimizer_for(model, c)
                assert not opt.state
                streams = stack.enter_context(Streams(self.train_dll, self.pool, c, self.reserve))
                arms[seed] = model, opt, streams, Eligibility(model)
                rows = self.evaluate(model, seed, 0)
                if self.flow:
                    self.meta["observer_checks"][seed] = flow_checks.verify_observer(
                        self.train_dll, rows, self.reserve)
                    self.save()
            assert len(set(self.meta["initial"].values())) == len(arms)
            for k in range(1, c["updates"]+1):
                for seed, (model, opt, streams, eligibility) in arms.items():
                    tag = f"{seed}-train-{k:04}"
                    self.meta.update(current=tag)
                    model.train()
                    steps = c["steps"] - int(k%8==0)
                    records = [streams.collect(model) for _ in range(steps)]
                    metrics = update(model, opt, records, streams.states(), c, eligibility=eligibility,
                                     final=k==c["updates"],next_clock=streams.clocks,audit_index=k)
                    metrics.update(seed=seed, kind="train", update=k)
                    self.log(tag, metrics, transitions=[data for _, data in records])
                    del records
                    if k in c["checkpoints"]:
                        self.evaluate(model, seed, k)
                    if k == c["updates"]:
                        self.meta["final"][seed] = fingerprint(model)
                        torch.save(model.state_dict(), self.path/f"{seed}.pt")
                        self.save()
        for seed, (model, _, _, _) in arms.items():
            initial = AgentD(self.cat, self.routes, seed, flow=self.flow)
            assert fingerprint(initial) == self.meta["initial"][seed]
            a = self.evaluate(initial, seed, 0, True)
            b = self.evaluate(model, seed, c["updates"], True)
            assert fingerprint(model) == self.meta["final"][seed]
            self.meta["assessment"][seed] = assess(a, b, c["test_seeds"])
            if self.flow:
                self.meta["comparison148"][seed] = flow_checks.compare_reference(seed, b)
            self.save()
        if self.flow:
            for seed, (model, _, _, _) in arms.items():
                self.meta["ablation"][seed] = flow_checks.ablation(self, model, seed)
                initial = AgentD(self.cat,self.routes,seed,flow=True)
                assert fingerprint(initial)==self.meta["initial"][seed]
                self.meta["sampling"][seed] = flow_checks.probes(self,initial.eval(),model,seed)
                assert fingerprint(model) == self.meta["final"][seed]
                self.save()
        self.meta.update(state="auditing", current="audit")
        self.save()
        # Do not publish "done" while the final audit is still missing.
        result = flow_checks.audit(self.path, dict(self.meta, state="done"))
        write(self.path/"audit.json", result)
        self.meta.update(state="done", current=None, conclusion=result["conclusion"],
                         comparison150={key: entry["comparison150"] for key, entry in result["results"].items()})
        self.save()


def block_run(config_path, folder=None):
    """REBUILD156 fresh run. Static constraint feedback then real physical RL."""
    from agents.deployment.actor import BlockAgentD
    from agents.deployment.distribution import block_certificate
    from training.learning import block_constraint_terms, coverage_constraint_terms, actual_constraint_terms
    from training.rollout import block_rollout
    cfg = json.loads(config_path.read_bytes())
    if cfg["experiment"] not in ("REBUILD156", "REBUILD157", "REBUILD158") or cfg["horizon"] not in range(1, 169):
        raise ValueError("invalid block protocol")
    coverage_enabled = cfg["experiment"] != "REBUILD156"
    exact_credit = cfg["experiment"] == "REBUILD158"
    ids = cfg["development_seeds"]+cfg["test_seeds"]
    if len(set(ids)) != len(ids) or any(s in range(cfg["train_start"], cfg["train_start"]+cfg["updates"]*cfg["lanes"]) for s in ids):
        raise ValueError("overlapping scenario splits")
    dll, catalog, routes = setup(cfg)
    with Environment(dll, 156900001, 168, occupancy=True) as env:
        caps = env.resources()[32:96].reshape(2, 32).T.astype(int)
    base = Path("runs/results")/cfg["experiment"]
    folder = folder or base/(time.strftime("run-%Y%m%d-%H%M%S-")+secrets.token_hex(3))
    if folder.resolve().parent != base.resolve():
        raise ValueError("run must be a direct child of this experiment's results")
    folder.mkdir(parents=True, exist_ok=False)
    paths = [config_path, *Path("agents/deployment").glob("*.py"), *Path("training").glob("*.py")]
    meta = dict(experiment=cfg["experiment"], state="running", pid=os.getpid(), config=cfg,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                source={str(p):sha(p) for p in paths}, engine=sha(CURRENT_ENGINE),
                runtime=dict(python=sys.version, executable=sys.executable, torch=str(torch.__version__),
                             numpy=np.__version__, threads=torch.get_num_threads()),
                initial={}, final={}, calls=0, policy_updates=0, engine_feedback_updates=0, started=time.time())
    start = time.monotonic()
    def save():
        meta["elapsed"] = time.monotonic()-start
        write(folder/"status.json", meta)
    def budget(reserve=0):
        if meta["calls"]+reserve > cfg["max_calls"] or time.monotonic()-start > cfg["max_seconds"]:
            raise TimeoutError("registered block experiment budget reached")
    def log(record):
        with (folder/"metrics.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(record, allow_nan=False), file=f)
        print(json.dumps(record, allow_nan=False), flush=True)
        save()
    def certificate(model):
        bits = model.endpoint_logits.detach() >= 0
        if coverage_enabled:
            cover = torch.nn.functional.one_hot(model.coverage_logits.detach().argmax(-1), 32).bool()
            bits = bits | cover[None]
        return block_certificate(bits, model.need, model.caps)
    def constraint_loss(model, bits, coverage=None):
        with torch.no_grad():
            if coverage_enabled:
                costs, delta, cat_delta = coverage_constraint_terms(bits, coverage, model.need, model.caps)
            else:
                costs, delta = block_constraint_terms(bits, model.need, model.caps)
        loss = (model.endpoint_logits.sigmoid().double()*delta.mean(0)).sum()
        if coverage_enabled:
            loss = loss+(model.coverage_logits.softmax(-1).double()*cat_delta.mean(0)).sum()
        return costs, loss
    def registered_costs(rows):
        if coverage_enabled:
            # A bounded, prespecified utility of observed residence, not an
            # estimate of the unknown settled end-to-end delay.
            for row in rows:
                if row["status"] in ("window", "settled"):
                    row["cost"] = row["area"]/(row["area"]+max(row["arrivals"], 1)*cfg["residence_scale_s"])
    def summary(rows):
        n = sum(r["arrivals"] for r in rows)
        return dict(episodes=len(rows), illegal=sum(r["status"] == "illegal" for r in rows),
                    risk=sum(r["status"] == "risk" for r in rows),
                    windows=sum(r["status"] in ("window", "settled") for r in rows),
                    settled=sum(r["status"] == "settled" for r in rows),
                    pending=sum(r["pending"] for r in rows),
                    observed_residence_per_arrival_s=sum(r["area"] for r in rows)/n if n else None,
                    full_end_to_end_s=sum(r["area"] for r in rows)/n
                    if n and all(r["status"] == "settled" for r in rows) else None,
                    mean_cost=float(np.mean([r["cost"] for r in rows]))
                    if all(r["cost"] is not None for r in rows) else None)
    def evaluate(model, seed, update, final=False, stage="physical"):
        evaluation_seeds = cfg["test_seeds"] if final else cfg["development_seeds"]
        budget(len(evaluation_seeds)*(cfg["evaluation_horizon"]+(3 if cfg["evaluation_horizon"] == 168 else 0)))
        with torch.no_grad():
            _, rows = block_rollout(dll, model.eval(), cfg["test_seeds"] if final else cfg["development_seeds"],
                                    cfg["evaluation_horizon"], 15603 if final else 15602, frozen=True,
                                    workers=cfg.get("workers", 1))
        registered_costs(rows)
        meta["calls"] += sum(r["calls"] for r in rows)
        tag = "test" if final else "dev"
        metrics = dict(kind=tag, seed=seed, update=update, stage=stage, certificate=certificate(model)["legal"], **summary(rows))
        write(folder/f"{seed}-{tag}-{stage}-{update:04}.json", dict(metrics=metrics, rows=rows))
        log(metrics)
        return metrics
    save()
    try:
        for seed in cfg["seeds"]:
            model = BlockAgentD(catalog, routes, caps, seed, coverage=coverage_enabled)
            meta["initial"][str(seed)] = fingerprint(model)
            decoder = [model.endpoint_logits]+([model.coverage_logits] if coverage_enabled else [])
            others = [p for p in model.parameters() if not any(p is q for q in decoder)]
            opt = torch.optim.Adam([dict(params=decoder, lr=cfg["decoder_rate"]),
                                    dict(params=others, lr=cfg["learning_rate"])])
            assert not opt.state
            rng = torch.Generator().manual_seed(seed+700000)
            evaluate(model, seed, 0, stage="initial")
            for k in range(1, cfg["constraint_updates"]+1):
                budget()
                with torch.no_grad():
                    bits = torch.rand((cfg["constraint_batch"], 2, 22, 32), generator=rng) < model.endpoint_logits.sigmoid()
                    cover = None
                    if coverage_enabled:
                        indices = torch.multinomial(model.coverage_logits.softmax(-1), cfg["constraint_batch"],
                                                    replacement=True, generator=rng).T
                        cover = torch.nn.functional.one_hot(indices, 32)
                costs, loss = constraint_loss(model, bits, cover)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if k % 32 == 0 or k == cfg["constraint_updates"]:
                    cert = certificate(model)
                    log(dict(kind="constraint", seed=seed, update=k, mean_cost=float(costs.mean()),
                             certificate=cert["legal"], hard_copies=(model.endpoint_logits >= 0).sum((1,2)).tolist(),
                             hard_copies_population="optional_bits_only" if coverage_enabled else "full_endpoints",
                             missing=len(cert["missing_stages"]), excess=len(cert["resource_violations"])))
                    if cert["legal"] and k >= cfg.get("minimum_constraint_updates", 0):
                        break
            evaluate(model, seed, 0, stage="constraint")
            for k in range(1, cfg["updates"]+1):
                budget(cfg["lanes"]*(cfg["horizon"]+(3 if cfg["horizon"] == 168 else 0)))
                model.train()
                scenes = list(range(cfg["train_start"]+(k-1)*cfg["lanes"], cfg["train_start"]+k*cfg["lanes"]))
                decisions, rows = block_rollout(dll, model, scenes, cfg["horizon"], seed+15601,
                                               workers=cfg.get("workers", 1))
                registered_costs(rows)
                meta["calls"] += sum(r["calls"] for r in rows)
                if any(row["cost"] is None for row in rows):
                    write(folder/f"{seed}-interrupted-{k:04}.json", dict(rows=rows))
                    raise RuntimeError("unsettled suffix has unknown cost; evidence saved, no policy update")
                phy = model.endpoint_logits.sum()*0
                critic = phy
                constraint = phy
                copied = []
                actual_costs = []
                exact_local = phy
                if exact_credit:
                    for d in decisions:
                        cover = torch.nn.functional.one_hot(d.coverage, 32)
                        with torch.no_grad():
                            v, od, cd, gd = actual_constraint_terms(d.rawbit, cover, d.gates, model.need, model.caps)
                        actual_costs.append(v)
                        gate_logits = model(d.states)[0]
                        exact_local = exact_local + (
                            (model.endpoint_logits.sigmoid().double()*od.sum(0)).sum()
                            +(model.coverage_logits.softmax(-1).double()*cd.sum(0)).sum()
                            +(gate_logits.sigmoid().double()*gd).sum())/len(rows)
                for row in rows:
                    for idx, lane in row["decision_refs"]:
                        d = decisions[idx]
                        advantage = (row["cost"]-2-actual_costs[idx][lane]) if exact_credit else (
                            d.value.new_tensor(row["cost"])-d.value[lane].detach())
                        phy = phy + advantage*d.logp[lane]/len(rows)
                        critic = critic + (d.value[lane]-row["cost"]).square()/len(rows)
                        copied.append(int(d.matrices[lane].sum()))
                # In 158 the static auxiliary objective has a fixed weight:
                # sample it only at the first decision (one per episode).
                for d in (decisions[:1] if exact_credit else decisions):
                    cover = torch.nn.functional.one_hot(d.coverage, 32) if coverage_enabled else None
                    _, local = constraint_loss(model, d.rawbit if coverage_enabled else d.bits, cover)
                    constraint = constraint+local*len(d.bits)/len(rows)
                opt.zero_grad(set_to_none=True)
                policy_decoder_gradient = torch.autograd.grad(phy, model.endpoint_logits, retain_graph=True)[0]
                analytic_decoder_gradient = (torch.autograd.grad(exact_local, model.endpoint_logits, retain_graph=True)[0]
                                             if exact_credit else None)
                loss = phy + exact_local + .5*critic + cfg["constraint_weight"]*constraint
                loss.backward()
                torch.nn.utils.clip_grad_norm_(decoder, 10, error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(others, 1, error_if_nonfinite=True)
                opt.step()
                executed_calls = sum(r["calls"] for r in rows)
                meta["policy_updates"] += 1
                meta["engine_feedback_updates"] += int(executed_calls > 0)
                metrics = dict(kind="train", seed=seed, update=k, **summary(rows),
                               mean_copies=float(np.mean(copied)), reward=-float(np.mean([r["cost"] for r in rows])),
                               executed_calls=executed_calls,
                               decisions=sum(len(row["decision_refs"]) for row in rows),
                               history_decisions=sum(int(s.valid > 0) for d in decisions for s in d.states),
                               policy_decoder_gradient=float(policy_decoder_gradient.norm()),
                               analytic_decoder_gradient=float(analytic_decoder_gradient.norm()) if exact_credit else None,
                               credit_estimator="known_cost_control_variate" if exact_credit else "trajectory_score",
                               certificate=certificate(model)["legal"])
                write(folder/f"{seed}-train-{k:04}.json", dict(metrics=metrics, rows=rows))
                log(metrics)
                if k in cfg["checkpoints"]:
                    evaluate(model, seed, k)
            cert = certificate(model)
            test = evaluate(model, seed, cfg["updates"], final=True)
            weights = folder/f"{seed}-final.pt"
            torch.save(model.state_dict(), weights)
            meta["final"][str(seed)] = dict(certificate=cert, weights_sha256=sha(weights),
                                             fingerprint=fingerprint(model), test=test)
            save()
        if len(set(meta["initial"].values())) != len(cfg["seeds"]):
            raise ArithmeticError("initialization reuse")
        meta["state"] = "completed"
        meta["research_goal"] = "unmet_or_unverified"
    except BaseException as exc:
        meta.update(state="stopped", error=repr(exc), research_goal="unmet_or_unverified")
        raise
    finally:
        save()
    return folder


def block_evaluate(run, evaluation_config):
    """Evaluate only fixed final REBUILD158 weights under the registered plan."""
    from agents.deployment.actor import BlockAgentD
    from agents.deployment.distribution import block_certificate
    from training.deployment_feedback import population_accounting
    from training.rollout import block_rollout

    run, evaluation_config = Path(run), Path(evaluation_config)
    training = json.loads((run/"status.json").read_bytes())
    cfg = json.loads(evaluation_config.read_bytes())
    training_commit = "190b2ac35cc98bbf42a181fb539ea10a7e15183a"
    if (training["state"] != "completed" or training["experiment"] != "REBUILD158"
            or training["commit"] != training_commit):
        raise ValueError("acceptance requires completed REBUILD158 training at the registered commit")
    if (cfg["experiment"] != "REBUILD158" or cfg["model_seeds"] != [158101, 158102]
            or cfg["model_seeds"] != training["config"]["seeds"]
            or cfg["scenario_seeds"] != list(range(158400001, 158400009))
            or cfg["repeated_scenario"] != cfg["scenario_seeds"][0]
            or cfg["draws"] != list(range(8)) or cfg["horizon"] != 168 or cfg["workers"] != 4
            or cfg["max_calls"] != 5200 or cfg["max_seconds"] != 1200):
        raise ValueError("evaluation differs from the registered REBUILD158 protocol")
    train_cfg = training["config"]
    known = set(train_cfg["development_seeds"]+train_cfg["test_seeds"])
    train_scenes = range(train_cfg["train_start"], train_cfg["train_start"]+train_cfg["updates"]*train_cfg["lanes"])
    if any(s in known or s in train_scenes for s in cfg["scenario_seeds"]):
        raise ValueError("acceptance scenes overlap training or prior evaluation")
    if training["engine"] != train_cfg["engine_sha256"]:
        raise ValueError("training engine identity is inconsistent")

    folder = run/"acceptance-new"
    folder.mkdir(exist_ok=False)
    start = time.monotonic()
    plan = [dict(model_seed=seed, seed=scene, draw=draw, state="pending")
            for seed in cfg["model_seeds"]
            for scene, draw in ([(s, 0) for s in cfg["scenario_seeds"]]
                                + [(cfg["repeated_scenario"], d) for d in cfg["draws"][1:]])]
    rows = []
    meta = dict(experiment="REBUILD158", state="running", research_goal="unmet_or_unverified",
                pid=os.getpid(), started=time.time(), training_run=str(run.resolve()),
                training_commit=training["commit"],
                evaluation_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                training_status_sha256=sha(run/"status.json"), protocol_path=str(evaluation_config),
                protocol_sha256=sha(evaluation_config), protocol=cfg, engine_sha256=training["engine"],
                evaluation_source={str(p): sha(p) for p in
                                   [*sorted(Path("training").glob("*.py")),
                                    *sorted(Path("agents/deployment").glob("*.py"))]},
                models={}, calls=0, planned_episodes=len(plan), observed_episodes=0, batches=[], plan=plan)
    result = dict(training_commit=training["commit"], evaluation_commit=meta["evaluation_commit"],
                  protocol_sha256=meta["protocol_sha256"], rows=rows, models={}, overall=None,
                  interpretation="Draw 0 of the repeated scene belongs to both reported groups, but is executed once.")

    def save():
        meta["elapsed"] = time.monotonic()-start
        meta["observed_episodes"] = len(rows)
        write(folder/"results.json", result)
        write(folder/"status.json", meta)

    def population(group, expected):
        complete = len(group) == expected
        report = dict(planned_episodes=expected, observed_episodes=len(group),
                      unobserved_episodes=expected-len(group), plan_fully_observed=complete,
                      accounting=None)
        if any(r["status"] == "illegal" for r in group):
            report["accounting_error"] = "Certified policy produced an illegal proposal; all raw rows retained."
        elif group:
            report["accounting"] = population_accounting(group)
            if not complete:
                report["accounting"]["full_population_end_to_end_mean_s"] = None
                report["accounting"]["interpretation"] += " Registered episodes remain unobserved."
        report["all_planned_episodes_naturally_settled"] = bool(
            complete and report["accounting"] and report["accounting"]["all_episodes_naturally_settled"])
        return report

    def summarize():
        for seed in cfg["model_seeds"]:
            own = [r for r in rows if r["model_seed"] == seed]
            result["models"][str(seed)] = dict(
                new_scenarios=population([r for r in own if r["draw"] == 0], 8),
                repeated_initial_scene=population([r for r in own if r["seed"] == cfg["repeated_scenario"]], 8),
                all_unique_episodes=population(own, 15))
        result["overall"] = population(rows, 30)

    def batch(model, model_seed, scenes, draw):
        reserve = len(scenes)*(cfg["horizon"]+3)
        if meta["calls"]+reserve > cfg["max_calls"] or time.monotonic()-start >= cfg["max_seconds"]:
            meta.update(state="budget_exhausted", budget_next_reservation=reserve)
            return False
        entries = [p for p in plan if p["model_seed"] == model_seed and p["draw"] == draw and p["seed"] in scenes]
        for p in entries:
            p["state"] = "running"
        record = dict(model_seed=model_seed, seeds=list(scenes), draw=draw, stream=15840000+draw,
                      reserved_calls=reserve, calls_before=meta["calls"], state="running")
        meta["batches"].append(record)
        save()
        with torch.no_grad():
            _, sampled = block_rollout(dll, model, scenes, cfg["horizon"], record["stream"],
                                       frozen=True, workers=cfg["workers"])
        first = len(rows)
        rows.extend(dict(r, model_seed=model_seed, draw=draw, stream=record["stream"]) for r in sampled)
        calls = sum(r["calls"] for r in sampled)
        meta["calls"] += calls
        record.update(state="observed", calls=calls, result_indices=list(range(first, len(rows))))
        # Persist raw results before any accounting assertion or certificate-bug stop.
        save()
        if fingerprint(model) != meta["models"][str(model_seed)]["fingerprint"]:
            raise ArithmeticError("frozen inference parameters changed during acceptance")
        if [r["seed"] for r in sampled] != scenes or calls > reserve:
            raise ArithmeticError("acceptance rollout changed the registered population or call bound")
        for p, row in zip(entries, sampled, strict=True):
            p.update(state="observed", outcome=row["status"], result_index=first)
            first += 1
        summarize()
        if any(r["status"] == "illegal" for r in sampled):
            meta["state"] = "bugstop"
            raise ArithmeticError("certified frozen policy emitted an illegal matrix; raw evidence saved")
        save()
        return True

    save()
    try:
        dll, catalog, routes = setup(train_cfg)
        with Environment(dll, cfg["scenario_seeds"][0], 168, occupancy=True) as env:
            caps = env.resources()[32:96].reshape(2, 32).T.astype(int)
        for seed in cfg["model_seeds"]:
            final = training["final"][str(seed)]
            weights = run/f"{seed}-final.pt"
            audit = dict(state="verifying", weights_file=weights.name,
                         weights_sha256_expected=final["weights_sha256"], weights_sha256=sha(weights),
                         fingerprint_expected=final["fingerprint"], recorded_certificate=final["certificate"])
            meta["models"][str(seed)] = audit
            save()
            if audit["weights_sha256"] != final["weights_sha256"]:
                raise ValueError("final inference weight SHA does not match completed training")
            model = BlockAgentD(catalog, routes, caps, seed, coverage=True)
            expected_caps, expected_need = model.caps.clone(), model.need.clone()
            model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
            model.eval()
            audit["fingerprint"] = fingerprint(model)
            if (audit["fingerprint"] != final["fingerprint"] or sha(weights) != audit["weights_sha256"]
                    or not torch.equal(model.caps, expected_caps) or not torch.equal(model.need, expected_need)):
                raise ValueError("final inference parameters or physical resource buffers changed")
            bits = ((model.endpoint_logits.detach() >= 0)
                    | torch.nn.functional.one_hot(model.coverage_logits.detach().argmax(-1), 32).bool()[None])
            cert = block_certificate(bits, model.need, model.caps)
            audit.update(certificate=cert, certificate_matches=cert == final["certificate"])
            if not cert["legal"] or not final["certificate"]["legal"] or not audit["certificate_matches"]:
                audit["state"] = "not_certified"
                for p in plan:
                    if p["model_seed"] == seed:
                        p["state"] = "not_certified"
                summarize()
                save()
                continue
            audit["state"] = "certified"
            if not batch(model, seed, cfg["scenario_seeds"], 0):
                audit["state"] = "not_evaluated_budget"
                break
            for draw in cfg["draws"][1:]:
                if not batch(model, seed, [cfg["repeated_scenario"]], draw):
                    break
            if meta["state"] == "budget_exhausted":
                audit["state"] = "partially_evaluated_budget"
                break
            audit["state"] = "evaluated"
            save()
        if meta["state"] == "running":
            meta["state"] = "completed"
        summarize()
    except BaseException as exc:
        if meta["state"] != "bugstop":
            meta["state"] = "stopped"
        meta["error"] = repr(exc)
        for p in plan:
            if p["state"] == "running":
                p["state"] = "interrupted_without_result"
        raise
    finally:
        save()
    return folder


def solver_probe(config_path, folder=None):
    """Pre-registered, one-solve-per-decision physical baseline diagnostic."""
    from agents.deployment.actor import State
    from agents.deployment.distribution import Action, solve_layout159
    from training.rollout import advance, summarize
    from training.deployment_feedback import population_accounting
    cfg = json.loads(config_path.read_bytes())
    dll, cat, routes = setup(cfg)
    folder = folder or Path('runs/results/REBUILD159')/('probe-'+time.strftime('%Y%m%d-%H%M%S'))
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(version=identity(), config=cfg, state='running', calls=0, pid=os.getpid())
    write(folder/'status.json', meta)
    nominal = np.array([15.792857142857143,15.128571428571428,14.7,13.885714285714286,
                        15.492857142857144,17.,16.,14.25])
    rows = []
    try:
        for mode in cfg['modes']:
            for seed in cfg['scenario_seeds']:
                steps = []
                with Environment(dll, seed, 168, occupancy=True) as env:
                    previous = (0, 0.)
                    for period in range(cfg['horizon']):
                        state = observe(env)
                        demand = nominal.copy()
                        if state.valid:
                            demand = np.expm1(state.history[max(0,state.valid-8):state.valid,:,:,0]).mean(0).sum(0)
                        d = demand[cat.stages[:,0].astype(int)]*state.work[:,0]
                        rng = np.random.default_rng(np.random.SeedSequence([159,seed,period]))
                        score = rng.normal(0, cfg['score_std'], (22,32))
                        utility = d if mode == 'demand_log' else None
                        matrix, info = solve_layout159(score, cat.stages[:,6:8], state.caps,
                                                       stage_utility=utility, time_limit=cfg['solver_seconds'])
                        rec = advance(env, Action(matrix,0.), period, previous)
                        meta['calls'] += 1
                        rec.update(solver=info, demand_work=d.tolist(), copies=matrix.sum(1).tolist())
                        steps.append(rec)
                        previous = (rec['report']['arrived'],rec['risk']['area'])
                        write(folder/f'{mode}-{seed}-progress.json', dict(steps=steps))
                        write(folder/'status.json', meta)
                        if rec['risk']['reason'] or rec['report']['done']:
                            break
                    row = summarize(seed,0,steps,cfg['horizon'])
                    row['mode'] = mode
                    rows.append(row)
                    write(folder/f'{mode}-{seed}.json',row)
                    print(json.dumps(dict(mode=mode,seed=seed,status=row['status'], residence_s=row['sum_s'],
                                          pending=row['pending'],copies=steps[-1]['copies'])),flush=True)
        meta['summary'] = {m: population_accounting([r for r in rows if r['mode']==m]) for m in cfg['modes']}
        meta['state'] = 'completed'
    except BaseException as exc:
        meta.update(state='stopped',error=repr(exc))
        raise
    finally:
        write(folder/'results.json',dict(rows=rows))
        write(folder/'status.json',meta)
    return folder


def solver_run159(config_path, folder=None):
    """Fresh fixed-protocol solver-policy training, without resume or selection."""
    from agents.deployment.actor import SolverAgentD
    from training.rollout import solver_rollout159
    from training.learning import solver_update159
    from training.deployment_feedback import population_accounting
    cfg = json.loads(config_path.read_bytes())
    if cfg['experiment'] != 'REBUILD159' or cfg['checkpoints'][-1] != cfg['updates']:
        raise ValueError('invalid REBUILD159 protocol')
    held = cfg['development_seeds']+cfg['test_seeds']
    train_end = cfg['train_start']+len(cfg['seeds'])*cfg['updates']*cfg['lanes']
    if len(set(held)) != len(held) or any(cfg['train_start'] <= s < train_end for s in held):
        raise ValueError('overlapping scene populations')
    devices = setup(cfg)
    folder = folder or Path('runs/results/REBUILD159')/('run-'+time.strftime('%Y%m%d-%H%M%S-')+secrets.token_hex(3))
    folder.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    meta = dict(experiment='REBUILD159',version=identity(),config=cfg,config_sha256=sha(config_path),
                state='running',pid=os.getpid(),calls=0,initial={},final={})
    def save():
        meta['elapsed_seconds'] = time.monotonic()-started
        write(folder/'status.json',meta)
    def reserve(n):
        if meta['calls']+n > cfg['max_calls'] or time.monotonic()-started > cfg['max_seconds']:
            raise TimeoutError('registered local experiment budget exhausted')
        meta['calls'] += n
        save()
    def record(tag, rows, extra=None):
        accounting = population_accounting(rows)
        steps = [s for r in rows for s in r['steps'] if 'copies' in s]
        metrics = dict(tag=tag,**accounting,
                       mean_copies=float(np.mean([sum(s['copies']) for s in steps])),
                       mean_single_stages=float(np.mean([sum(k==1 for k in s['copies']) for s in steps])),
                       severe_fraction=float(np.mean([r['severe'] for r in rows])),
                       quality_fraction=float(np.mean([r['status'] in ('window','settled') and r['sum_s']<1 for r in rows])))
        write(folder/(tag+'.json'),dict(rows=rows,metrics=metrics,learning=extra))
        with (folder/'metrics.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(metrics,allow_nan=False)+'\n')
        meta['last'] = metrics
        save()
        print(json.dumps(dict(tag=tag,calls=meta['calls'],residence_s=accounting['observed_residence_per_arrival_s'],
                              risk=accounting['protected_stop_fraction'],copies=metrics['mean_copies'])),flush=True)
    def collect(pool,model,scenes,horizon,stream,tag):
        def snapshot(data):
            data.update(version=meta['version'],model_fingerprint=fingerprint(model))
            write(folder/(tag+'-partial.json'),data)
            if data['phase'] in ('solver_failure','engine_failure'):
                write(folder/(tag+'-failure.json'),data)
        return solver_rollout159(devices[0],pool,model,scenes,horizon,stream,reserve,
                                 time_limit=cfg['solver_seconds'],
                                 progress=snapshot)
    save()
    try:
        with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
            for index,seed in enumerate(cfg['seeds']):
                model = SolverAgentD(devices[1],devices[2],seed,dim=cfg['dim'],
                                     quantity_std=cfg['quantity_std'],location_std=cfg['location_std'])
                initial = fingerprint(model)
                meta['initial'][str(seed)] = dict(fingerprint=initial,source='fresh_random_initialization',loaded_weights=False)
                optimizer = torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
                for update_id in range(cfg['updates']+1):
                    frozen = folder/f'{seed}-update-{update_id:04d}.pt'
                    torch.save(model.state_dict(),frozen)
                    meta['current'] = dict(seed=seed,update=update_id)
                    meta.setdefault('checkpoints',{})[frozen.name] = sha(frozen)
                    save()
                    if update_id in cfg['checkpoints']:
                        model.eval()
                        rows,_ = collect(pool,model,cfg['development_seeds'],cfg['evaluation_horizon'],
                                         15902,f'{seed}-dev-{update_id:04d}')
                        record(f'{seed}-dev-{update_id:04d}',rows)
                    if update_id == cfg['updates']:
                        break
                    first = cfg['train_start']+(index*cfg['updates']+update_id)*cfg['lanes']
                    model.train()
                    rows,transitions = collect(pool,model,list(range(first,first+cfg['lanes'])),cfg['horizon'],
                                               15901,f'{seed}-train-{update_id+1:04d}')
                    learning = solver_update159(model,optimizer,transitions,cfg)
                    record(f'{seed}-train-{update_id+1:04d}',rows,learning)
                checkpoint = folder/f'{seed}-final.pt'
                torch.save(model.state_dict(),checkpoint)
                meta['final'][str(seed)] = dict(fingerprint=fingerprint(model),weights_sha256=sha(checkpoint),
                                               initial_fingerprint=initial,update=cfg['updates'])
                model.eval()
                rows,_ = collect(pool,model,cfg['test_seeds'],cfg['evaluation_horizon'],15903,f'{seed}-test')
                record(f'{seed}-test',rows)
        meta['state'] = 'completed'
    except BaseException as exc:
        meta.update(state='stopped',error=repr(exc))
        raise
    finally:
        save()
    return folder


def solver_evaluate159(folder, config_path):
    """Frozen final and fresh-initial comparisons; no candidate selection."""
    from agents.deployment.actor import SolverAgentD
    from training.rollout import solver_rollout159
    from training.deployment_feedback import population_accounting
    cfg = json.loads(config_path.read_bytes())
    status = json.loads((folder/'status.json').read_bytes())
    c = status['config']
    if status['state'] != 'completed':
        raise ValueError('evaluation requires a completed fresh training run')
    held = cfg['scenario_seeds']+[cfg['repeat_scene']]
    training = range(c['train_start'],c['train_start']+len(c['seeds'])*c['updates']*c['lanes'])
    if (len(set(held)) != len(held) or any(s in training or s in c['development_seeds']+c['test_seeds'] for s in held)
            or cfg['horizon'] != 168 or set(cfg['modes']) != {'initial','final'}):
        raise ValueError('invalid independent acceptance population')
    devices = setup(c)
    out = folder/cfg['output']
    out.mkdir(exist_ok=False)
    meta = dict(state='running',version=identity(),training_version=status['version'],config=cfg,
                config_sha256=sha(config_path),calls=0,pid=os.getpid(),completed=[])
    started = time.monotonic()
    def save():
        meta['elapsed_seconds'] = time.monotonic()-started
        write(out/'status.json',meta)
    def reserve(n):
        if meta['calls']+n > cfg['max_calls'] or time.monotonic()-started > cfg['max_seconds']:
            raise TimeoutError('acceptance budget exhausted; incomplete episodes remain unknown')
        meta['calls'] += n
        save()
    try:
        with ThreadPoolExecutor(max_workers=c['workers']) as pool:
            for seed in c['seeds']:
                for mode in cfg['modes']:
                    model = SolverAgentD(devices[1],devices[2],seed,dim=c['dim'],
                                         quantity_std=c['quantity_std'],location_std=c['location_std']).eval()
                    if mode == 'final':
                        weights = folder/f'{seed}-final.pt'
                        if sha(weights) != status['final'][str(seed)]['weights_sha256']:
                            raise ValueError('final weights changed')
                        model.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
                    elif fingerprint(model) != status['initial'][str(seed)]['fingerprint']:
                        raise ValueError('initial model reconstruction mismatch')
                    plans = [('long',cfg['scenario_seeds'],168,0)]
                    if mode == 'final':
                        plans += [(f'repeat-{draw}',[cfg['repeat_scene']],cfg['repeat_horizon'],draw) for draw in cfg['draws']]
                    for label,scenes,horizon,draw in plans:
                        tag = f'{seed}-{mode}-{label}'
                        meta['current'] = tag
                        save()
                        def snapshot(data):
                            write(out/(tag+'-partial.json'),data)
                            if data['phase'] in ('solver_failure','engine_failure'):
                                write(out/(tag+'-failure.json'),data)
                        rows,_ = solver_rollout159(devices[0],pool,model,scenes,horizon,15905,reserve,
                                                   time_limit=c['solver_seconds'],draw=draw,progress=snapshot)
                        result = population_accounting(rows)
                        write(out/(tag+'.json'),dict(rows=rows,metrics=result,model_seed=seed,mode=mode))
                        meta['completed'].append(dict(tag=tag,metrics=result))
                        save()
                        print(json.dumps(dict(tag=tag,calls=meta['calls'],metrics=result)),flush=True)
        meta['state'] = 'completed'
    except BaseException as exc:
        meta.update(state='stopped',error=repr(exc))
        raise
    finally:
        save()
    return out


def solver_predict159(folder, seed, input_path, draw):
    from agents.deployment.actor import SolverAgentD, State
    from agents.deployment.distribution import solver_sample159
    status = json.loads((folder/'status.json').read_bytes())
    cfg = status['config']
    weights = folder/f'{seed}-final.pt'
    if (status['state'] != 'completed' or str(seed) not in status['final']
            or sha(weights) != status['final'][str(seed)]['weights_sha256']):
        raise ValueError('model incomplete or weights changed')
    _,cat,routes = setup(cfg)
    model = SolverAgentD(cat,routes,seed,dim=cfg['dim'],quantity_std=cfg['quantity_std'],location_std=cfg['location_std'])
    model.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
    model.eval()
    with np.load(input_path,allow_pickle=False) as saved:
        state = State.read(saved['obs'],int(saved['valid']),saved['frame'])
    actions,decision = solver_sample159(model,[state],[[15906,seed,draw]],time_limit=cfg['solver_seconds'])
    return dict(matrix=actions[0].action.tolist(),raw_score_log_density=actions[0].logp,solver=decision['metadata'][0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "train", "status", "predict", "audit", "accounting", "train-block", "status-block", "predict-block", "evaluate-block", "probe-solver", "train-solver", "evaluate-solver", "predict-solver"])
    parser.add_argument("--config", type=Path, default=Path("configs/deployment156.json"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--evaluation-config", type=Path, default=Path("configs/evaluation158.json"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--draw", type=int, default=0)
    parser.add_argument("--flow", action="store_true", help="compatibility flag, flow is always enabled")
    args = parser.parse_args()
    if args.command == 'evaluate-solver':
        if args.run is None:
            parser.error('evaluate-solver requires --run --evaluation-config')
        print(solver_evaluate159(args.run,args.evaluation_config))
        return
    if args.command == 'predict-solver':
        if args.run is None or args.seed is None or args.input is None:
            parser.error('predict-solver requires --run --seed --input')
        print(json.dumps(solver_predict159(args.run,args.seed,args.input,args.draw)))
        return
    if args.command == 'train-solver':
        if args.input or args.seed is not None or args.draw:
            parser.error('solver training starts fresh; no weights or resume input')
        print(solver_run159(args.config,args.run))
        return
    if args.command == 'probe-solver':
        print(solver_probe(args.config,args.run))
        return
    if args.command == "evaluate-block":
        if args.run is None or args.input or args.seed is not None or args.draw:
            parser.error("evaluate-block requires --run and the complete registered evaluation population")
        print(block_evaluate(args.run, args.evaluation_config))
        return
    if args.command == "train-block":
        if args.input or args.seed is not None or args.draw:
            parser.error("block training always creates fresh models; no weights or resume arguments")
        print(block_run(args.config, args.run))
        return
    if args.command in ("status-block", "predict-block"):
        root156 = Path("runs/results")/json.loads(args.config.read_bytes())["experiment"]
        last = max(root156.glob("run-*/status.json"), key=lambda p:p.stat().st_mtime, default=None)
        folder = args.run or (last.parent if last else None)
        if folder is None:
            print(json.dumps(dict(state="not_started")))
            return
        status = json.loads((folder/"status.json").read_bytes())
        if args.command == "status-block":
            print(json.dumps(status, indent=2))
            return
        if args.seed is None or args.input is None:
            parser.error("predict-block requires --run --seed --input")
        from agents.deployment.actor import BlockAgentD, State
        from agents.deployment.distribution import block_certificate, block_sample
        final = status["final"][str(args.seed)]
        weights = folder/f"{args.seed}-final.pt"
        if status["state"] != "completed" or not final["certificate"]["legal"] or sha(weights) != final["weights_sha256"]:
            raise ValueError("model is incomplete, uncertified or has changed")
        dll, cat, routes = setup(status["config"])
        with np.load(args.input, allow_pickle=False) as data:
            state = State.read(data["obs"], int(data["valid"]), data["frame"])
        coverage_enabled = status["experiment"] != "REBUILD156"
        model = BlockAgentD(cat, routes, state.caps, args.seed, coverage=coverage_enabled)
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        bits = model.endpoint_logits.detach() >= 0
        if coverage_enabled:
            bits = bits | torch.nn.functional.one_hot(model.coverage_logits.detach().argmax(-1), 32).bool()[None]
        if not block_certificate(bits, model.need, model.caps)["legal"]:
            raise ValueError("final integer certificate failed")
        with torch.no_grad():
            action = block_sample(model.eval(), [state], [[args.draw]], frozen=True)[0][0]
        print(json.dumps(dict(matrix=action.action.tolist(), path_log_probability=action.logp)))
        return
    if args.command == "accounting":
        if args.input is None or args.run or args.seed is not None or args.draw:
            parser.error("accounting requires --input containing saved evaluation rows")
        from training.deployment_feedback import population_accounting
        saved = json.loads(args.input.read_bytes())
        result = population_accounting(saved["rows"])
        result.update(input=str(args.input), input_sha256=sha(args.input),
                      audit_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
        print(json.dumps(result, indent=2))
        return
    cfg = json.loads(CONFIG.read_bytes()) | json.loads(FLOW_CONFIG.read_bytes())
    root = ROOT
    if args.command in ("status","audit"):
        last = max(root.glob("run-*/status.json"), key=lambda p:p.stat().st_mtime, default=None)
        if args.run is None and last is None:
            print(json.dumps(dict(state="not_started")))
            return
        latest = args.run or last.parent
        status = json.loads((latest/"status.json").read_bytes())
        if args.command=="audit":
            if not __debug__ or latest.resolve().parent!=ROOT.resolve():
                parser.error("audit requires the original REBUILD154 results directory and assertions")
            status = flow_checks.audit(latest,status)
            write(latest/"audit.json",status)
        print(json.dumps(status,indent=2))
        return
    validate_protocol(cfg)
    devices = setup(cfg)
    if args.command=="check":
        result = dict(**identity(True),initial_check=check_initial(cfg,devices),planned_max=planned_calls(cfg))
        dll = flow_checks.observer(cfg, devices, sha)
        result["observer"] = flow_checks.check_observer(cfg,devices,dll,AgentD)
        print(json.dumps(result,indent=2))
        return
    if args.command == "predict":
        if not args.run or not args.input or args.seed is None:
            parser.error("predict requires --run --seed --input")
        model = AgentD(*devices[1:], args.seed, flow=True)
        model.load_state_dict(torch.load(args.run/f"{args.seed}.pt", weights_only=True, map_location="cpu"))
        status = json.loads((args.run/"status.json").read_bytes())
        if fingerprint(model)!=status["final"].get(str(args.seed)):
            raise ValueError("wrong inference weights")
        with np.load(args.input, allow_pickle=False) as data:
            a = model.eval().act(data["obs"], int(data["valid"]), data["frame"], [args.draw])
        print(json.dumps(dict(matrix=a.action.tolist(), path_log_probability=a.logp)))
        return
    if args.run or args.input or args.seed is not None or args.draw:
        parser.error("training always starts from scratch")
    if any(root.glob("run-*")):
        parser.error("Existing REBUILD154 run. No restart or resume.")
    folder = root/(time.strftime("run-%Y%m%d-%H%M%S-")+secrets.token_hex(3))
    print(folder, flush=True)
    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        trial = Run(folder, cfg, devices, pool)
        try:
            trial.execute()
        except BaseException as exc:
            trial.meta.update(state="stopped", error=repr(exc))
            trial.save()
            raise
        print(json.dumps(dict(state="done",assessment=trial.meta["assessment"],
                              audit=trial.meta["conclusion"],path=str(folder))))


if __name__ == "__main__":
    main()

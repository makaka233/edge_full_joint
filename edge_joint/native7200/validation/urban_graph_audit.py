"""Registered zero-GS deployment audit. No native runner or saved policy required."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import time
import traceback

import numpy as np
import scipy
import torch

from edge_d.urban_graph import UrbanGraphPolicy, observe
from ..paths import PROJECT, RESULTS
from .environment_b_design import legal, resources
from .urban_graph_history import load_prefix
from .urban_graph_math import gradient_check


ROUND = 'URBAN_D_GRAPH_20261213'


def save(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def identity():
    files = [PROJECT / 'edge_d' / name for name in ('graph_action.py', 'urban_graph.py')]
    files.extend(Path(__file__).parent.glob('urban_graph_*.py'))
    files.extend([PROJECT / 'scripts/native_7200s.py', PROJECT / 'research' / ROUND / 'PROTOCOL.md'])
    return dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, text=True).strip(),
                platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                torch=torch.__version__, scipy=scipy.__version__, torch_threads=torch.get_num_threads(),
                source_sha256={p.relative_to(PROJECT).as_posix(): sha256(p.read_bytes()).hexdigest()
                               for p in sorted(files)}, new_physical_gs=0, optimizer_steps=0)


def fingerprint(model):
    digest = sha256()
    for v in model.state_dict().values():
        digest.update(v.detach().numpy().tobytes())
    return digest.hexdigest()


def proposal(model, state, key):
    rng = None if key is None else torch.Generator().manual_seed(key)
    start = time.perf_counter()
    with torch.set_grad_enabled(key is not None):
        action = model(state, generator=rng)
    return action, time.perf_counter() - start


def compare(model, state, hw, old, key):
    info, matrices, means = {}, [], []
    sizes, caps = resources(hw)
    for label, draw in [('mean', None), ('sample', key)]:
        act, duration = proposal(model, state, draw)
        replica, _ = proposal(model, state, draw)
        result, x = act.solution, act.solution.matrix
        if (not legal(x, hw) or not np.array_equal(x, replica.solution.matrix)
                or not torch.equal(act.latent, replica.latent)
                or not torch.equal(act.mean, replica.mean)):
            raise AssertionError('Action changed on identical replay or failed independent legality')
        matrices.append(x)
        means.append(act.mean.detach())
        info[label] = dict(
            rng_key=draw, replicas=int(x.sum()), per_stage=x.sum(1).tolist(),
            matrix_hex=np.packbits(x).tobytes().hex(), matrix_sha256=sha256(x).hexdigest(),
            changed_from_installed=None if old is None else int(np.count_nonzero(x != old)),
            peak_ram_ssd_fraction=(x.T @ sizes / caps).max(0).tolist(),
            integer_objective=result.objective, dual_upper=result.upper_bound,
            latent_sha256=sha256(act.latent.numpy()).hexdigest(),
            solver_s=result.seconds, forward_including_solver_s=duration, identical_replay=True)
        if draw is not None:
            # Unit upstream derivative only. No substituted environment reward.
            model.zero_grad(set_to_none=True)
            act.log_density.backward()
            norms = {}
            for name, group in model.named_children():
                grads = [p.grad for p in group.parameters()]
                if any(g is None or not torch.isfinite(g).all() for g in grads):
                    raise AssertionError(f'Invalid score derivative in {name}')
                norms[name] = float(sum(g.double().square().sum() for g in grads).sqrt())
                if not norms[name] > 0:
                    raise AssertionError(f'Unreachable block {name}')
            info[label].update(latent_log_density=float(act.log_density.detach()),
                               score_gradient_norms=norms)
    if not torch.equal(*means):
        raise AssertionError('Stochastic and deterministic paths have different means')
    info.update(mean_range=[float(means[0].min()), float(means[0].max())],
                sample_vs_mean_bits=int(np.count_nonzero(matrices[0] != matrices[1])))
    return info


def run(out):
    torch.set_num_threads(1)
    save(out / 'identity.json', identity())
    save(out / 'analytic.json', gradient_check())
    models = {}
    for seed in (13, 14):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = UrbanGraphPolicy().eval()
        models[seed] = model, fingerprint(model)
    success, errors = [], []
    for day in (23, 26):
        for p in (0, 4, 8):
            hw, history, source = load_prefix(day, p)
            state = observe(hw, **history)
            save(out / f'history_{day}_{p}.json', source)
            for seed, (model, digest) in models.items():
                case = f'seed{seed}_day{day}_p{p}'
                print('CHECK', case, flush=True)
                try:
                    key = seed * 10000 + day * 100 + p
                    row = compare(model, state, hw, history['old'], key)
                    if fingerprint(model) != digest:
                        raise AssertionError('Policy mutated during evaluation')
                    row.update(seed=seed, day=day, period=p, model_sha256=digest,
                               parameters=sum(v.numel() for v in model.parameters()))
                    save(out / (case + '.json'), row)
                    success.append(row)
                    print('MATCH', case, row['sample_vs_mean_bits'], flush=True)
                except Exception:
                    # A failed case has no substitute. Preserve the trace, test the
                    # other independent cases, and return failure for the whole audit.
                    errors.append(case)
                    save(out / (case + '.failure.json'), dict(traceback=traceback.format_exc()))
                    traceback.print_exc()
    summary = dict(passed=len(success), failures=errors, planned=12)
    if not errors:
        for key in ('mean', 'sample'):
            times = [r[key]['solver_s'] for r in success]
            summary[key] = dict(replicas=[r[key]['replicas'] for r in success],
                                median_s=float(np.median(times)), max_s=max(times))
        summary['sample_vs_mean_bits'] = [r['sample_vs_mean_bits'] for r in success]
    save(out / 'summary.json', summary)
    print(json.dumps(summary), flush=True)
    if errors or len(success) != 12:
        raise RuntimeError('Incomplete graph audit')


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--output', required=True, type=Path)
    out = parser.parse_args().output.resolve()
    base = (RESULTS / ROUND).resolve()
    if not out.is_relative_to(base) or out == base:
        parser.error(f'Use a fresh subdirectory under runs/results/{ROUND}')
    out.mkdir(parents=True, exist_ok=False)
    run(out)


if __name__ == '__main__':
    main()

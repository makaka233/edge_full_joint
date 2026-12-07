"""Recheck the formally stopped 4400-GS checkpoints with no training or file replacement."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys

from scripts.prepare_joint_inputs import PROJECT
from research.DST_ARCHITECTURE_AUDIT.summarize_scheduler import summarize

# From the archived local handoff 3d1506c3, including round-to-0.001 ms A figures.
FORMAL = {
    20261113: ('65e2960bd6996a4d44757f7e0154261e44d253bf871a1d226c1295779fd52248',345.632),
    20261114: ('7c1ac73b2fc98af53f18bf4557ae668bee501920a98748a6670f3e93a5d70c6a',345.099),
    20261115: ('42515d3e00e3212430e828bd2d92a474fc730a3fadfe2abafa6ab2eee8650096',344.929),
    20261116: ('2ea57ecbbfbbc01092329d7900bbda91dffbb3dc461380ef093c4fe4bf387194',343.451),
    20261117: ('fecc1da429adb01009b986e30780c1fd7960a9646d598a241bf5794144225cc7',343.982),
}
FLOW_A = '8ca8b8cfdbaa3d5a4f61e6f33c77057e8d5e1e1a68ad547ddc7c430fcba9ff98'
AUDIT = 'research.DST_ARCHITECTURE_AUDIT.'


def run(args):
    models = {}
    for seed in args.seeds:
        model = (args.snapshots / str(seed) / '4400.pt').resolve(strict=True)
        with model.open('rb') as stream:
            sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        if sha != FORMAL[seed][0]:
            raise ValueError(f'{seed}: unexpected checkpoint digest')
        models[seed] = model
    if args.check_only:
        print(f'{len(models)} formal checkpoint hashes verified.')
        return
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    def invoke(module, options, log):
        with log.open('x', encoding='utf-8') as stream:
            subprocess.run([sys.executable, '-m', AUDIT+module, *map(str,options)], cwd=PROJECT, env=env,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    def trial(job):
        case, seed = job
        common = ['--case',case,'--checkpoint',models[seed]]
        label = f'{seed}_{case}'
        out = root/'scheduler'/label
        fixed_arms = ['learned','mectf','prior','quarter']
        closed_arms = ['quarter']
        if args.extended:
            fixed_arms += ['chain','chain_learned']
            closed_arms += ['chain_learned']
        invoke('scheduler_control', [*common,'--output',out,'--arms',*fixed_arms],
               root/f'scheduler_{label}.log')
        if case == 'A':
            flows = json.loads((out/'joint/flows.json').read_bytes())
            metric = json.loads((out/'joint/metrics.json').read_bytes())
            digest = hashlib.sha256('\n'.join(flows['external_step_hashes']).encode()).hexdigest()
            if metric['requests'] != 64344 or digest != FLOW_A:
                raise ValueError(f'{seed}: the official A arrival trace did not match')
            observed = metric['task_penalized']*1000
            (out/'formal_A_check.json').write_text(json.dumps(dict(reported_ms=FORMAL[seed][1],
                observed_ms=observed, delta_ms=observed-FORMAL[seed][1]),indent=2),encoding='utf-8')
            if abs(observed-FORMAL[seed][1]) > .01:
                raise ValueError(f'{seed}: A differs from its archived mean by >0.01 ms; see formal_A_check.json')
        invoke('scheduler_control', [*common,'--reference',out/'joint','--output',root/'closed'/label,
                                     '--arms',*closed_arms,'--closed-loop'], root/f'closed_{label}.log')
        if case in ('A','B','test2'):
            invoke('placement_control', [*common,'--expected-gs',4400,'--expected-seed',seed,
                   '--flow-reference',out/'joint/flows.json','--output',root/'deployment'/label],
                   root/f'placement_{label}.log')
            invoke('placement_closed_loop', ['--checkpoint',models[seed],'--baseline',out/'joint',
                   '--output',root/'deployment_closed'/label], root/f'placement_closed_{label}.log')
        return label
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for label in pool.map(trial, [(case,seed) for case in args.cases for seed in models]):
            print(label, 'done', flush=True)
    summarize([root/'scheduler',root/'closed'],root/'summary')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--snapshots', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True, help='Fresh audit directory')
    cli.add_argument('--seeds', nargs='+', type=int, choices=FORMAL, default=list(FORMAL))
    cli.add_argument('--cases', nargs='+', choices=('A','B','test2','new12','new13'), default=['A','B','new12'])
    cli.add_argument('--parallel', type=int, choices=range(1,6), default=2)
    cli.add_argument('--extended',action='store_true',help='Include both whole-chain dispatch diagnostics')
    cli.add_argument('--check-only', action='store_true')
    run(cli.parse_args())

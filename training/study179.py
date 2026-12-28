"""REBUILD179 independent diagnostic panels. All studies are outside training."""
import importlib
from time import monotonic
from training.run179 import read, write, clock, digest, destination, SOURCES

MODULES = dict(bounds='bounds179', credit='credit_study179', interventions='interventions179',
               horizons='study179', recent='history179')


def study(args, dll, folder, sha):
    if args.panel not in MODULES or args.source != 'P1':
        raise ValueError('Expected frozen P1 and a prespecified study panel')
    module = importlib.import_module('training.' + MODULES[args.panel])
    src = destination(args.source)
    if not read(src/'stop.json')['complete']:
        raise RuntimeError('Unfinished source')
    start = monotonic()
    key = dict(panel=args.panel, source=args.source, study=digest(module.__file__),
               actor=digest(src/'step_0096.pt'), dll=digest(dll), assess=digest('training/assess179.py'),
               run=digest(src/'run.json'), inputs={p:digest(p) for p in SOURCES})
    if key['inputs'] != read(src/'run.json')['key']['source']:
        raise RuntimeError('Changed training code')
    if args.resume:
        if read(folder/'study.json')['key'] != key:
            raise RuntimeError('Incompatible study')
        if (folder/'complete.json').exists():
            return
    else:
        folder.mkdir()
        write(folder/'study.json', dict(key=key, commit=sha, start=clock(), workers=args.workers))
    module.execute(args, dll, folder, sha)
    write(folder/'complete.json', dict(commit=sha, end=clock(), complete=True,
                                       last_invocation_seconds=monotonic()-start))


def execute(args, dll, folder, sha):
    """Direct 3/9/168 comparison. Anchor actions and exogenous requests must match."""
    from concurrent.futures import ThreadPoolExecutor
    from itertools import combinations
    import json
    import numpy as np
    from training.assess179 import execute as rollout, PANELS, aggregate, checkpoint
    from training.run179 import ORDER

    def read_rows(p):
        return [json.loads(line) for line in p.read_text('utf8').splitlines()]

    def evaluate_one(source, n, case):
        seed, scenario, _ = case
        parent = destination('main_'+source)
        if read(parent/'run.json')['key']['weights'] != [digest(checkpoint(source, 96))]:
            raise RuntimeError('weights changed')
        child = folder / (source+'_'+str(n))
        child.mkdir(exist_ok=True)
        result = rollout(dll, child, source, 96, 'main', (seed, scenario, n))
        short = read_rows(child/result['log'])
        full = read_rows(parent/result['log'])
        if len(full) != 168 or len(short) != n:
            raise RuntimeError('incomplete comparison')
        for r, q in zip(short, full):
            for key in ('draw', 'input_hash', 'arrived', 'boundary_pending', 'stages'):
                if r[key] != q[key]:
                    raise RuntimeError((source, n, seed, r['index'], key))
            with np.load(child/r['trace']) as a, np.load(parent/q['trace']) as b:
                for key in ('x', 'actions', 'z', 'boundary_dwell'):
                    np.testing.assert_array_equal(a[key], b[key])
        return result

    sources = ORDER + ('178003',)
    scores = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for source in sources:
            rows = {}
            for n in (3, 9):
                cases = [pool.submit(evaluate_one, source, n, c) for c in PANELS['main']]
                rows[str(n)] = aggregate([c.result() for c in cases])
            rows['168'] = read(destination('main_'+source)/'summary.json')['aggregate']['96']
            scores[source] = rows
            print(source, [round(a['mean_s'], 5) for a in rows.values()], flush=True)
    discordant = {}
    for n in ('3','9'):
        diffs = lambda a,b: [scores[a][k]['mean_s']-scores[b][k]['mean_s'] for k in (n,'168')]
        pairs = [(a,b,*diffs(a,b)) for a,b in combinations(sources,2)]
        discordant[n] = dict(total=len(pairs),
            reversed=[r for r in pairs if r[2]*r[3]<0],
            both_material=[r for r in pairs if r[2]*r[3]<0 and min(abs(r[2]),abs(r[3]))>=.002])
    write(folder/'summary.json', dict(scores=scores, discordant=discordant, commit=sha))

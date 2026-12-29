"""Offline check of REBUILD183. Read recorded ledgers only. Never fit or simulate.

python -B research/REBUILD183/audit.py --sources G1 T1 --limit 128 --training-only
python -B research/REBUILD183/audit.py --sources G1 T1 G2 T2 B1 B2 --limit 2048 --ablations
"""
import argparse
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from research.REBUILD180 import audit as ledger
from research.REBUILD180.plot import SCALE, font
from research.REBUILD182.audit import batch

ROOT = PROJECT/'runs'/'results'/'REBUILD183'
SOURCES = ('G1', 'T1', 'G2', 'T2')
VARIANTS = {'G': 'graph', 'T': 'pair', 'B': 'blind'}
ABLATIONS = ('uniform', 'identity', 'graph', 'history', 'prefix')
FACTORS = (.0625, .375, 1.)
DEV = (0, 32, 128, 256, 512, 768, 1024, 1536, 2048)
MAIN = (32, 512, 1024, 1536, 2048)
SCENES = {'dev': (183811, 183812, 183813), 'main': (183921, 183922, 183923)}
read, require, sha = ledger.read, ledger.require, ledger.sha


def seed(value, index, purpose):
    return int(np.random.SeedSequence([183, value, index, purpose]).generate_state(1)[0])


def trace_metrics(path, table, signature):
    """Factor labels are used after collection only. The observed table never enters a policy."""
    with np.load(path, allow_pickle=False) as z:
        x, factor = z['action_x'], z['s_factor']
        kernel, hardware = z['s_kernel'], z['s_hardware']
        require(z['action_z'].size == 0 and np.all(z['action_logz'] == 0), (path, 'Gaussian term'))
        require(kernel.shape == (12, 22) and hardware.shape == (12, 32)
                and np.all(kernel == kernel[0]) and np.all(hardware == hardware[0])
                and np.all((0 <= kernel) & (kernel < 32))
                and np.array_equal(np.sort(hardware[0]), np.repeat(np.arange(8), 4)), path)
        for ids in (kernel[0], hardware[0]):
            signature.update(ids.tobytes())
        for i, code in enumerate(kernel[0]):
            for j, host in enumerate(hardware[0]):
                key = int(code), int(host)
                require(table.setdefault(key, factor[0, i, j]) == factor[0, i, j], (path, key))
        tiers = factor[:, :, :, None] == FACTORS
        require(np.all(tiers.sum(2) == (8, 8, 16)), (path, 'factor tiers'))
        counts = (x[:, :, :, None]*tiers).sum((1, 2))
        od = z['y_od'].sum(2)
        require(np.all(od[x == 0] == 0) and np.all(od >= 0), (path, 'dispatch'))
        assignments = (od[:, :, :, None]*tiers).sum((0, 1, 2))
        # Verify the resource ledger at all twelve boundaries, not just the terminal sum.
        area = z['y_delay'] + z['y_age']
        increments = np.diff(area.reshape(4, 3), axis=1)
        costs = z['y_cost'].reshape(4, 3)
        require(np.allclose(increments, costs[:, 1:], rtol=3e-8, atol=1.e-3), path)
        return counts, assignments, area[::3]-costs[:, 0]


def window(rows, replica_counts, assignments):
    base = ledger.window(rows)
    base['mean_conditional_entropy'] = base.pop('entropy')
    base['mean_joint_entropy'] = float(np.mean([r['joint_entropy'] for r in rows]))
    n = sum(r['arrivals'] for r in rows)
    total = replica_counts.sum(0)
    dispatches = assignments.sum(0)
    parts = [math.fsum(r[k] for r in rows)*1000/n for k in
             ('cpu_s', 'wire_s', 'access_s', 'inherited_age_s')]
    require(math.isclose(sum(parts), base['ms'], rel_tol=3e-8), 'component sum')
    return dict(**base, requests=n, reward_s=-base['ms']/1000,
                cpu_wire_access_inherited_ms=parts, matrix_count=len(replica_counts),
                selected_share=(total/total.sum()).tolist(),
                avg_matrix_share=(replica_counts/replica_counts.sum(1, keepdims=True)).mean(0).tolist(),
                dispatch_share=(dispatches/dispatches.sum()).tolist())


def training(source, limit, paired, verify=False, known=None):
    folder = ROOT/source
    meta = read(folder/'run.json')
    cfg = meta['config']
    variant = VARIANTS[source[-1] if verify else source[0]]
    sid = cfg['seed'] if verify else 183000+int(source[-1])
    require(cfg['run'] == source and cfg['seed'] == sid and cfg['mode'] == 7
            and cfg['command'] == ('verify183' if verify else 'train183')
            and cfg['variant'] == variant and meta['init'] == 'random'
            and cfg['updates'] == (2 if verify else 2048) and 0 < limit <= cfg['updates']
            and meta['initial_seed'] == seed(sid, 0, 2)
            and meta['scenes'] == [seed(sid, j, 0) for j in range((cfg['updates']+3)//4)]
            and (folder/'step_0000.pt').is_file(), source)
    if limit == cfg['updates']:
        require(read(folder/'complete.json')['deployments'] == limit*12, source)
    with (folder/'updates.jsonl').open(encoding='utf8') as f:
        rows = [json.loads(line) for line in islice(f, limit)]
    require(len(rows) == limit, f'{source}: {len(rows)} of {limit} requested updates')
    signature, factors, table, carry = hashlib.sha256(), {}, {}, None
    copies, dispatches = [], []
    for k, r in enumerate(rows, 1):
        path = folder/r['trace']
        require(r['step'] == k and r['deployments'] == k*12 and r['length'] == 12
                and r['periods'] == 3 and r['temperature'] == 1.
                and r['seed'] == meta['scenes'][(k-1)//4]
                and r['block']['carrier'] == (seed(sid, k, 1) % 4 if k % 4 else None)
                and r['check']['extra'] == int(k % 4 != 0)
                and r['checkpoint'] == f'step_{k:04d}.pt' and (folder/r['checkpoint']).is_file()
                and r['trace'] == f'episode_{k:04d}.npz'
                and r['completed'] == r['arrivals'] > 0 and r['mean_s'] == -r['reward']
                and math.isclose(r['total_delay_s']/r['arrivals'], r['mean_s'])
                and 0 <= r['replay'] <= 1e-7, (source, k))
        # 180 checks coverage, RAM, SSD, exact action order/set, STOP, all dwell
        # coordinates and terminal balance. 182 checks warm carry and paired inputs.
        require(all(math.isfinite(t) for t in (*r['raw_norm'], *r['learning_rates'],
                                              r['displacement'], r['adv_rms'], r['entropy'])), path)
        r['joint_entropy'] = r['entropy']
        r['entropy'] = ledger.recorded(r, path)
        carry = batch(r, path, factors, signature, carry)
        placements, events, start_area = trace_metrics(path, table, signature)
        start = r['check']['start_metrics']
        require(np.allclose(start_area, start['delay']+start['age'], rtol=3.e-8, atol=.001), path)
        copies.append(placements)
        dispatches.append(events)
    fingerprint = signature.hexdigest()
    require(fingerprint == paired.setdefault(sid, fingerprint), f'unmatched samples: {source}')
    if known is not None:
        known.update(table)
    copies = np.concatenate(copies)
    dispatches = np.asarray(dispatches)
    def interval(i, j):
        return window(rows[i:j], copies[12*i:12*j], dispatches[i:j])
    # Never average averages and never backfill the first 31 entries.
    trailing = [-math.fsum(r['total_delay_s'] for r in rows[k-32:k])
                /sum(r['arrivals'] for r in rows[k-32:k]) if k >= 32 else None
                for k in range(1, limit+1)]
    return dict(run=source, version=meta['version'], dll_sha256=meta['dll_sha256'],
                seed=sid, init=meta['init'], variant=variant, input_sha256=fingerprint,
                temperature=1., updates=limit, count=limit*12, seconds=rows[-1]['elapsed'],
                extra=sum(r['check']['extra'] for r in rows), max_replay=max(r['replay'] for r in rows),
                max_absolute_area_error=max(r['check']['conservation_max'] for r in rows),
                weights=sha(folder/rows[-1]['checkpoint']), observed_id_pairs=len(table),
                total=interval(0, limit), blocks=[interval(i, i+32) for i in range(0, limit, 32)],
                curves=dict(step=[r['step'] for r in rows], reward_s=[r['reward'] for r in rows],
                            delay_ms=[r['mean_s']*1000 for r in rows], trailing_32_s=trailing,
                            individual_ms=[[t*1000 for t in r['individual']] for r in rows],
                            requests=[r['arrivals'] for r in rows], severe=[r['pending_10k'] for r in rows]),
                matrix_tier_counts=copies.tolist())


def flow(folder, data, periods, registry, known):
    """Check raw evaluation rows. Never impute unknown kernel/hardware pairs."""
    sid = data['seed']
    require(data['path'] == f'm7_s{sid}.jsonl' and data['mode'] == 7 and data['periods'] == periods, folder)
    path = folder/data['path']
    require(sha(path) == data['sha256'], path)
    rows = [json.loads(line) for line in path.read_text('utf8').splitlines()]
    require(len(rows) == periods and rows[-1]['remaining'] == 0
            and rows[-1]['arrived'] == rows[-1]['completed'] == data['n']
            == data['count'] == data['completed'] > 0, path)
    signature = hashlib.sha256()
    residence, replicas, sum_factors = 0., 0, 0.
    counts = np.zeros(3, dtype=np.int64)
    for i, r in enumerate(rows):
        require(r['seed'] == sid and r['mode'] == 7 and r['index'] == i and not r['reused']
                and r['done'] == (i+1 == periods) and r['draw'] == seed(sid, i, 3)
                and r['network'] == data['network'] and r['factor'] == data['factor']
                and r['stage_kernel'] == rows[0]['stage_kernel'] and r['host_model'] == rows[0]['host_model']
                and 0 <= r['replay'] <= 1e-7 and r['logz'] == 0 and math.isfinite(r['conditional_logp']),
                (path, i))
        signature.update((' '.join(str(r[k]) for k in ('seed', 'mode', 'index', 'draw', 'fingerprint',
                                                       'arrived', 'frame', 'network', 'factor'))+'\n').encode())
        x = np.unpackbits(np.frombuffer(bytes.fromhex(r['x_hex']), dtype=np.uint8)).reshape(22, 32)
        require(np.all(x.sum(1) > 0) and x.sum(1).tolist() == r['copies']
                and x.sum(0).tolist() == r['node_copies'], (path, i))
        if not i:
            factors = np.array([[known.get((k, h), np.nan) for h in r['host_model']]
                                for k in r['stage_kernel']], dtype=np.float64)
            complete = np.isfinite(factors).all()
            if complete:
                require(hashlib.sha256(factors.tobytes()).hexdigest() == r['factor'], path)
        if complete:
            selected = factors[x.astype(bool)]
            require(selected.sum() == r['selected_factor_sum'], path)
            counts += (selected[:, None] == FACTORS).sum(0)
        replicas += int(x.sum())
        sum_factors += r['selected_factor_sum']
        residence += r['request_s']
        require(r['arrived']-r['completed'] == r['remaining'] >= 0
                and (r['done'] or r['pending'] == r['remaining'])
                and math.isclose(r['request_s'], sum(r['parts']), rel_tol=3e-8, abs_tol=.001)
                and math.isclose(residence, r['cumulative_delay_s']+r['outstanding_age_s'],
                                 rel_tol=3e-8, abs_tol=.001), (path, i))
    require(signature.hexdigest() == data['inputs'] == registry.setdefault(sid, data['inputs']), path)
    require(math.isclose(residence, data['request_s'], rel_tol=3e-8)
            and math.isclose(residence/data['n'], data['mean_s'], rel_tol=3e-8)
            and np.allclose(np.sum([r['parts'] for r in rows], axis=0), data['parts'], rtol=3e-8)
            and max(r['pending'] for r in rows) == data['peak']
            and sum(r['pending'] > 10000 for r in rows) == data['severe']
            and sum(r['forced'] for r in rows) == data['forced']
            and periods == data['decisions'] == data['forced']+data['active']
            and max(r['replay'] for r in rows) == data['replay']
            and math.isclose(replicas/periods, data['mean_k']), path)
    return dict(seed=sid, n=data['n'], mean_ms=1000*data['mean_s'], severe=data['severe'],
                inputs=data['inputs'], mean_selected_factor=sum_factors/replicas,
                selected_share=(counts/replicas).tolist() if complete else None)


def panel(source, tag, step, result, registry, table):
    name = f'{tag}_{source}_{step:04d}'
    folder = ROOT/name
    report = read(folder/'summary.json')
    cfg, flows, a = report['config'], report['flows'], report['aggregate']['7']
    group = 'dev' if tag == 'dev' else 'main'
    periods = 12 if group == 'dev' else 168
    ablate = tag if tag in ABLATIONS else 'none'
    require(report['complete'] and cfg['command'] == 'evaluate183' and cfg['run'] == name
            and cfg['source'] == source and cfg['step'] == step and not cfg['fixed']
            and cfg['seeds'] == list(SCENES[group]) and cfg['periods'] == periods and cfg['modes'] == [7]
            and cfg['ablate'] == ablate and cfg['temp'] in (None, 1.) and report['temperature'] == 1.
            and report['variant'] == result['variant'] and report['dll_sha256'] == result['dll_sha256']
            and report['weight'] == sha(ROOT/source/f'step_{step:04d}.pt')
            and [r['seed'] for r in flows] == list(SCENES[group]), name)
    summaries = [json.loads(line) for line in (folder/'flows.jsonl').read_text('utf8').splitlines()]
    require(sorted(summaries, key=lambda v: v['seed']) == flows, name)
    individual = [flow(folder, f, periods, registry, table) for f in flows]
    n = sum(f['n'] for f in flows)
    total = math.fsum(f['request_s'] for f in flows)
    require(a['n'] == a['count'] == n and math.isclose(total, a['request_s'])
            and math.isclose(total/n, a['mean_s']) and max(f['peak'] for f in flows) == a['peak']
            and max(f['replay'] for f in flows) == a['replay']
            and np.allclose(a['parts_ms'], np.sum([r['parts'] for r in flows], axis=0)*1000/n)
            and all(a[key] == sum(f[key] for f in flows) for key in ('severe', 'forced', 'active', 'decisions')),
            name)
    return dict(**a, run=name, individual=individual, step=step, weight=report['weight'], ablate=ablate)


def comparisons(runs):
    """Paired request-weighted differences. Do not merge distinct training seeds."""
    rows = []
    for source, g in runs.items():
        if not source.startswith('G') or 'main' not in g:
            continue
        controls = [p+source[-1] for p in ('T', 'B') if p+source[-1] in runs]
        for tag in ('dev', 'main'):
            for record in g[tag]:
                ref = [v for key in controls for v in runs[key][tag] if v['step'] == record['step']]
                if tag == 'main' and record['step'] == 2048:
                    ref += list(g.get('ablations', {}).values())
                for other in ref:
                    require(record['n'] == other['n'], (record['run'], other['run']))
                    rows.append(dict(graph=record['run'], reference=other['run'],
                                     graph_minus_reference_ms=1000*(record['mean_s']-other['mean_s']),
                                     by_flow_ms=[a['mean_ms']-b['mean_ms'] for a, b in
                                                 zip(record['individual'], other['individual'])],
                                     severe_boundaries=[record['severe'], other['severe']]))
    return rows


INK, MUTED, GRID = '#132C41', '#466079', '#DBE5EB'
TEAL, ORANGE, PURPLE = '#006F68', '#BB5012', '#623CB3'
WIDTH, LEFT, RIGHT = 2310, 182, 2210


def axis_limit(peak):
    """Linear scale, always showing every observation and zero."""
    unit = 10.**math.floor(math.log10(max(peak, 1.e-9)))
    return math.ceil(peak*10/unit)*unit/10


def figure(r, evaluation=False):
    n = r['updates']
    height = 1690 if evaluation else 1730
    canvas = Image.new('RGB', (WIDTH*SCALE, height*SCALE), 'white')
    draw = ImageDraw.Draw(canvas)
    def pt(x, y):
        return round(SCALE*x), round(SCALE*y)

    def line(x, y, x2, y2, color, width=1):
        draw.line((pt(x, y), pt(x2, y2)), fill=color, width=max(1, round(SCALE*width)))

    def text(x, y, value, size=24, color=INK, bold=False, anchor='lm', limit=None):
        value = str(value)
        while limit and font(size, bold).getlength(value) > SCALE*limit and size > 12:
            size -= 1
        draw.text(pt(x, y), value, font=font(size, bold), fill=color, anchor=anchor)

    def dot(x, y, color, radius):
        draw.ellipse((pt(x-radius, y-radius), pt(x+radius, y+radius)), fill=color)

    def X(k):
        return LEFT+(RIGHT-LEFT)*k/n

    def axes(y, h, title, legend, limit, *, reward=False, percent=False):
        text(78, y, title, 32, INK, True)
        text(RIGHT, y, legend, 24, MUTED, anchor='rm', limit=1510)
        top, bottom = y+48, y+48+h
        def Y(v):
            return top-h*v/limit if reward else bottom-h*v/limit
        for i in range(6):
            v = limit*i/5*(-1 if reward else 1)
            label = '0' if i == 0 else f'{v:.0%}' if percent else f'{v:,.3f}' if reward else f'{v:,.1f}'
            line(LEFT, Y(v), RIGHT, Y(v), GRID if i else '#8093A6', 1.3)
            text(LEFT-17, Y(v), label.replace('-', '−'), 22, MUTED, anchor='rm', limit=145)
        for k in sorted({round(n*j/8) for j in range(9)}):
            line(X(k), top, X(k), bottom, '#EBF1F5')
            text(X(k), bottom+29, k, 22, INK, anchor='mm')
        text(LEFT-17, bottom+29, '更新次数', 22, MUTED, anchor='rm')
        return Y

    def series(steps, ys, Y, color, width=3, radius=0):
        points = [pt(X(k), Y(v)) for k, v in zip(steps, ys) if v is not None]
        if len(points) > 1:
            draw.line(points, fill=color, width=max(1, round(width*SCALE)), joint='curve')
        if radius or len(points) == 1:
            for k, v in zip(steps, ys):
                if v is not None:
                    dot(X(k), Y(v), color, radius or 4)

    label = {'graph': '图网络与身份交互', 'pair': '仅身份交互', 'blind': '无身份交互的图网络'}[r['variant']]
    text(78, 48, f'Agent-D    /    REBUILD183     ·     {r["run"]}    {label}', 28, TEAL, True)
    text(RIGHT, 48, f'随机初始化     /     种子 {r["seed"]}     /     恒温 1', 25, MUTED, anchor='rm')
    text(76, 114, '独立评估的全请求时延' if evaluation else '训练 Reward 与真实请求时延', 48, INK, True)
    text(RIGHT, 113, f'{n:,} 次 Actor 更新    ·    {12*n:,} 次计分部署', 30, INK, True, 'rm')
    line(78, 175, RIGHT, 175, GRID, 2)
    if evaluation:
        text(78, 213, '各检查点的横坐标为真实更新次数。深色为三条流按请求数加权的均值，橙点为单条流。仅连接实测检查点。', 25, MUTED)
        maximum = axis_limit(max(f['mean_ms'] for tag in ('dev', 'main') for p in r[tag]
                                 for f in p['individual']))
        for i, (tag, title) in enumerate([('dev', '开发集'), ('main', '独立长流')]):
            pts = r[tag]
            periods = 12 if tag == 'dev' else 168
            y = 282+647*i
            Y = axes(y, 330, f'0{i+1}    {title}时延（毫秒）',
                     f'每条流连续 {periods} 周期并自然结清     ·     第 {pts[-1]["step"]} 次更新后    {1000*pts[-1]["mean_s"]:,.3f} ms',
                     maximum)
            for p in pts:
                for f in p['individual']:
                    dot(X(p['step']), Y(f['mean_ms']), ORANGE, 5)
            series([p['step'] for p in pts], [1000*p['mean_s'] for p in pts], Y, TEAL, 3.5, 6)
            # A table keeps small differences legible when one observation is catastrophic.
            width = (RIGHT-310)/len(pts)
            for j, key in enumerate(('更新次数', '全请求均值（毫秒）', '过万边界数')):
                yy = y+470+j*44
                text(78, yy, key, 22, MUTED)
                for q, p in enumerate(pts):
                    value = [p['step'], f'{1000*p["mean_s"]:,.3f}', p['severe']][j]
                    text(310+(q+.5)*width, yy, value, 23, TEAL if j == 1 else INK, j == 1, 'mm', width-8)
        footer = '两图均为线性坐标且量程一致。过万边界按每个部署周期末未完成请求数 > 10,000 统计。包含所有失败与尾部结清。'
    else:
        c = r['curves']
        k = c['step']
        text(78, 213, '每批 4 条轨迹，每条 3 次部署，采样后更新一次。Reward 为全请求平均端到端时延的相反数。所有纵轴使用线性刻度。', 25, MUTED)
        Y = axes(285, 350, '01    原始 Reward（秒）',
                 '浅色为每批原值，深色为近 32 批按请求数加权的均值，越接近 0 越好。', axis_limit(-min(c['reward_s'])),
                 reward=True)
        series(k, c['reward_s'], Y, '#8DB5C6', 1.7, min(3, 780/n))
        series(k, c['trailing_32_s'], Y, TEAL, 4)
        Y = axes(800, 320, '02    原始时延（毫秒）',
                 '浅色点为各条轨迹的真实均值，橙线为当批按请求数加权的均值，越低越好。',
                 axis_limit(max(max(v) for v in c['individual_ms'])))
        for step, group in zip(k, c['individual_ms']):
            for v in group:
                dot(X(step), Y(v), '#A9BBCB', min(4, max(1, 860/n)))
        series(k, c['delay_ms'], Y, ORANGE, 2.1, min(3, 800/n))
        Y = axes(1281, 215, '03    最快档副本占比',
                 '仅作事后核查。紫线为每批实际部署的最快档占比，虚线为所有位置中最快档的比例（25%）。', 1., percent=True)
        for x in range(LEFT, RIGHT-10, 19):
            line(x, Y(.25), x+10, Y(.25), '#86909E', 2)
        counts = np.array(r['matrix_tier_counts']).reshape(n, 12, 3).sum(1)
        series(k, counts[:, 0]/counts.sum(1), Y, PURPLE, 1.7, min(3, 800/n))
        footer = ('包含所有失败。每条计分轨迹的起始积压年龄计入一次。32 批均值不补齐首 31 批。硬件倍率不作为奖励或训练输入。'
                  f'    过万边界 {r["total"]["severe"]:,} / {r["count"]:,}')
    line(78, height-84, RIGHT, height-84, GRID, 2)
    text(78, height-42, footer, 24, MUTED, limit=RIGHT-78)
    return canvas.resize((WIDTH, height), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', nargs='+', choices=SOURCES+('B1', 'B2'), default=SOURCES)
    parser.add_argument('--limit', type=int, choices=DEV[1:], default=2048)
    parser.add_argument('--training-only', action='store_true')
    parser.add_argument('--ablations', action='store_true',
                        help='Also require G uniform at step 0, and identity/graph/history/prefix at 2048.')
    args = parser.parse_args()
    if len(set(args.sources)) != len(args.sources):
        parser.error('Duplicate source')
    if args.ablations and (args.training_only or args.limit != 2048
                           or not any(s.startswith('G') for s in args.sources)):
        parser.error('--ablations requires full evaluation at step 2048 with G1 or G2')
    paired, registry, runs, scenes = {}, {}, {}, {}
    for source in args.sources:
        table = {}
        r = runs[source] = training(source, args.limit, paired, known=table)
        ids = read(ROOT/source/'run.json')['scenes']
        require(scenes.setdefault(r['seed'], ids) == ids, source)
        print(source, 'updates', r['updates'], 'ms', r['total']['ms'], 'replay', r['max_replay'], flush=True)
        if not args.training_only:
            schedule = (('dev', (0, 32, 512, 1024, 1536, 2048)), ('main', (32, 2048))) if (
                source.startswith('B')) else (('dev', DEV), ('main', MAIN))
            for name, steps in schedule:
                r[name] = [panel(source, name, k, r, registry, table) for k in steps if k <= args.limit]
                print(source, name, [(p['step'], round(1000*p['mean_s'], 3), p['severe']) for p in r[name]])
            if args.ablations and source.startswith('G'):
                r['ablations'] = {tag: panel(source, tag, 0 if tag == 'uniform' else 2048,
                                             r, registry, table) for tag in ABLATIONS}
    all_ids = sum(scenes.values(), []) + list(SCENES['dev']) + list(SCENES['main'])
    require(len(set(all_ids)) == len(all_ids), 'Overlapping external scenarios')
    require(len({r['dll_sha256'] for r in runs.values()}) == 1, 'Different simulator builds')
    notes = dict(factors=FACTORS, candidate_share=(.25, .25, .5),
                 tier_counts='Grouped by step, branch, period. Divide by the row sum for per-matrix shares.',
                 factor_caveat='Post-hoc only. Tier selection does not establish causal benefit or generalization.',
                 replay='Training-time score versus recorded action log probabilities. No new rollout.',
                 percentiles='Reported by the pooled evaluation histogram, not reconstructed from means.')
    phase = 'train' if args.training_only else 'full'
    if args.ablations:
        phase += '_ablations'
    suffix = f'{args.limit:04d}'
    out = ROOT/('audit_'+phase+'_'+suffix+'_'+'_'.join(args.sources)+'.json')
    payload = json.dumps(dict(**runs, notes=notes, paired=comparisons(runs)),
                         allow_nan=False, separators=(',', ':'))
    for source, result in runs.items():
        for evaluation in ([False] if args.training_only else [False, True]):
            path = ROOT/f'{"latency" if evaluation else "reward"}_{source}_{suffix}.png'
            with figure(result, evaluation) as im:
                im.save(path, dpi=(180, 180))
            print(path)
    out.write_text(payload, encoding='utf8')
    print(out)


if __name__ == '__main__':
    main()

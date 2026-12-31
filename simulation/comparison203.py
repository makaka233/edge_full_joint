"""Read-only cross-panel checks plus an independent summary for REBUILD203."""
import json
import numpy as np
from simulation.envelope203 import ROOT, SEEDS, aggregate, save


def combined():
    panels=[('p15','full'),('p16','search'),('p16row','row')]
    rows=[]
    for seed in SEEDS:
        audits=[json.loads((ROOT/d/f'{tag}_{seed}.json').read_text()) for d,tag in panels]
        joined=audits[0]
        for q,arm in zip(audits[1:],['search','row']):
            assert (q['seed'],q['requests'],q['dll'])==(seed,joined['requests'],joined['dll'])
            np.testing.assert_allclose(q['any_lb'],joined['any_lb'],rtol=1e-10)
            for k in ['layers','whole_service','easy','routed']:
                np.testing.assert_allclose(q['arms'][k]['ms'],joined['arms'][k]['ms'])
            joined['arms'][arm]=q['arms'][arm]
        def path(arm):
            folder=dict(pooled='p15',separate='p15',search='p16',row='p16row').get(arm,'p14')
            return ROOT/folder/f'{seed}_{arm}'
        probes={k:json.loads(path(k).with_suffix('.json').read_text())['open_probe_ms']
                for k in ('search','row','layers','easy','pooled','separate')}
        first=probes['search']['start']
        assert first==probes['row']['start']
        def layout(k):
            with np.load(path(k).with_suffix('.npz')) as z:return z['target'][0]
        x=layout(first)
        joined['start']=first
        joined['arms']['initial']=joined['arms'][first]
        audit={}
        for arm in ['search','row']:
            detail=probes[arm]
            for k,v in detail['start_values'].items():
                np.testing.assert_allclose(v,min(probes[k]['candidates']),atol=1e-7,rtol=1e-9)
            y=layout(arm)
            moves=int(np.count_nonzero(x!=y))
            assert moves==detail['changed']
            count=detail['probes']
            paid=48+sum(2+step[0]+min(3,step[0]) for step in detail['steps'])+14
            assert paid==count
            audit[arm]=dict(flips=moves,stages=int(np.any(x!=y,axis=1).sum()),
                quantity=int((x.sum(1)!=y.sum(1)).sum()),scored=count,
                probe_seconds=62*12+3*(count-62),selected=detail['selected'],
                estimate_gain_ms=detail['candidates'][0]-min(detail['candidates']))
        np.testing.assert_allclose(probes['search']['candidates'][0],probes['row']['candidates'][0],
                                   atol=1e-7,rtol=1e-9)
        joined['audit']=audit
        rows.append(joined)
    groups={}
    for name,part in [('first',rows[:8]),('second',rows[8:]),('all',rows)]:
        g=aggregate(part)
        c=g['arms']
        score=g['differences']['search_vs_easy']
        g['large_vs_easy']=bool(g['basic'] and score['ms']>=30 and score['pct']>=15)
        g['equal_probe_count']=sum(a['audit']['row']['scored']==a['audit']['search']['scored'] for a in part)
        g['required_for_scale']=min(.85*c['easy']['ms'],c['easy']['ms']-30)
        g['remaining_to_scale']=c['search']['ms']-g['required_for_scale']
        g['per_system']=dict(search_vs_row=sum(a['arms']['search']['ms']<a['arms']['row']['ms'] for a in part),
            passes_own_scale=[a['seed'] for a in part
                if a['arms']['search']['ms']<=min(.85*a['arms']['easy']['ms'],a['arms']['easy']['ms']-30)],
            misses_range=[a['seed'] for a in part if not (200<=a['arms']['search']['ms']<=400
                and 15<=100*a['arms']['search']['wire']/a['arms']['search']['ms']<=40)])
        g['component_savings']={arm:{k:a[k]-c['search'][k] for k in
            ('ms','upload','cpu','wire','middle','solo_cpu','wait_cpu','solo_wire','wait_net')}
            for arm,a in c.items() if arm!='search'}
        g['observed_gain_vs_easy_ms']=c['easy']['ms']-c['search']['ms']
        g['possible_gain_vs_easy_ceiling_ms']=c['easy']['ms']-g['any_lb']
        # Retrospective limit on selecting among completed layouts only.
        # This mixes no trajectories into a scored or proposed policy.
        oracle={}
        for key,methods in [('p14',('easy','layers','routed')),
                            ('equal',('easy','layers','routed','pooled','separate')),
                            ('all',('easy','layers','routed','pooled','separate','search','row'))]:
            val=sum(a['requests']*min(a['arms'][k]['ms'] for k in methods) for a in part)/g['n']
            oracle[key]=dict(ms=val,gain_pct=100*(1-val/c['easy']['ms']),
                             gap_to_required_ms=val-g['required_for_scale'])
        g['hindsight_only']=oracle
        g['audit_summary']={arm:dict(
            min_calls=min(a['audit'][arm]['scored'] for a in part),
            max_calls=max(a['audit'][arm]['scored'] for a in part),
            mean_flips=np.mean([a['audit'][arm]['flips'] for a in part]),
            total_probes=sum(a['audit'][arm]['probe_seconds'] for a in part),
            mean_stages=np.mean([a['audit'][arm]['stages'] for a in part]))
            for arm in ('search','row')}
        groups[name]=g
    save(ROOT/'p16'/'joint_comparison.json',dict(summary=groups,systems=rows))
    print('Systems',len(rows),'requests per method',groups['all']['n'])


if __name__=='__main__':
    combined()

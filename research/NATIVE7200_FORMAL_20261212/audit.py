"""Independent, read-only evidence checks. Never issues a release or loads weights."""
import argparse
import csv
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import re

from edge_joint.native7200.validation.acceptance_source_integrity import verify
from edge_joint.native7200.validation.compare_p9_tapes import sha
from edge_joint.native7200.validation.compare_resume import complete_run, checked_manifest
from edge_joint.native7200.validation.release_gate import REQUIRED_PHYSICAL_CASES, SOURCE_BLOBS, verify_blob
from edge_joint.native7200.validation.validate_official_metrics import validate

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT = PROJECT/'runs/results'/Path(__file__).parent.name


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def csv_rows(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def physical_cases(folder):
    assert all(verify_blob(key,value) for key,value in SOURCE_BLOBS.items())
    result = {}
    for case in REQUIRED_PHYSICAL_CASES:
        p = folder/case
        comparison = verify(case, folder/(case+'.json'))
        manifest = read(p/'manifest.json')
        assert manifest['case']==case
        for field in ('traffic','physics','layout','policy'):
            assert sha(p/(field+'.json'))==comparison['identity'][field+'_sha256']
        assert read(p/'physics.json')['contract']==sha(PROJECT/'configs/native7200/contract.json')
        traffic = [q for group in read(p/'traffic.json') for q in group]
        for side in ('python','native'):
            with (p/(side+'.jsonl')).open(encoding='utf8') as stream:
                assert json.loads(next(stream))==manifest
                arrivals, accounts, clocks = [], [], []
                for line in stream:
                    r = json.loads(line)
                    if r['kind']=='arrival':
                        arrivals.append(r)
                    elif r['kind']=='arrival_account':
                        accounts.append(r)
                    elif r['kind']=='boundary':
                        clocks.append((r['clock'],r['active']))
            assert len(arrivals)==len(traffic)
            for q,r in zip(traffic,arrivals,strict=True):
                for src,dst in [('user','uid'),('id','rid'),('access','access'),('service','service')]:
                    assert type(r[dst]) is int and q[src]==r[dst], (case,r)
                assert abs(q['arrival']-r['time_s'])<1e-7 and abs(q['arrival']+1.5-r['deadline_s'])<1e-7
            assert clocks[0][0]==7200 and clocks[0][1]>0 and clocks[1:]==[(7222,0)]
            assert [r['period'] for r in accounts]==[0,1]
            for r,group in zip(accounts,read(p/'traffic.json'),strict=True):
                assert r['arrived']==len(group)==r['completed']+r['timed_out']
                assert abs(r['reward_raw']+10*r['mean_penalized_s']+r['holding']+r['switching'])<1e-10
        result[case] = dict(records=comparison['comparison_records'],arrival=len(traffic),
                            active_at_7200=clocks[0][1],timeouts=sum(x['timed_out'] for x in accounts))
    return result


def arm(folder,seed,n,code):
    identity=read(folder/f'seed{seed}_run_identity.json')
    assert identity['configuration']==dict(seed=seed,steps=n,lifecycle_mode='variable',
        traffic_scale=1.,arrival_mode='source-thinning',advance_chunk_seconds=300)
    assert identity['code_sha256']==code
    assert identity['provenance']['checkpoint_interval_at_first_start']==8
    q=complete_run(folder,seed)
    report=validate(folder,seed,n)
    assert q['plan_periods']==n+14
    assert q['final_physics_verify']['conservation_error']<1e-5
    assert q['final_physics_verify']['capacity_error']<1e-5
    rows=csv_rows(folder/f'seed{seed}_raw.csv')
    eng=csv_rows(folder/f'seed{seed}_engineering.csv')
    assert rows[0]['action']=='BOOTSTRAP'
    actions=Counter(x['action'] for x in rows)
    assert actions==Counter(BOOTSTRAP=1,KEEP=q['T_keep'],REDEPLOY=q['D_executions'])
    for x,e in zip(rows,eng,strict=True):
        assert x['arrived']==e['arrivals']
        assert 28<=int(x['replicas'])<=896
        assert e['advance_chunk_seconds']=='300' and e['arrival_mode']=='source-thinning'
        assert 0<=int(e['pending_credits'])<=2 and int(e['active_requests'])>=0
        # Nonnegative total fees, not an independent reconstruction of separate fees.
        assert -float(x['reward_raw'])-.01*float(x['e2e_penalized_ms'])>=-1e-9
    assert all(int(b['events'])>=int(a['events']) for a,b in zip(eng,eng[1:]))
    assert min(q['D_steps'],q['S_steps'],q['T_steps'])>0
    report.update(actions=actions,events=int(eng[-1]['events']),
        request_weighted_penalized_ms=math.fsum(int(x['arrived'])*float(x['e2e_penalized_ms'])
                                                for x in rows)/q['requests'],
        worst_reward_gs=int(min(rows,key=lambda x:float(x['reward_raw']))['gs']),
        max_timeout_count=max(int(x['timed_out']) for x in rows),
        users=[min(int(x['active_users']) for x in eng),max(int(x['active_users']) for x in eng)])
    return report,rows,eng


def checkpoint(m,seed,n,boundary,code):
    assert m['code_sha256']==code and m['seed']==seed and m['total_periods']==n
    assert m['next_period']==boundary and m['physical_time']==7200*boundary
    assert m['physical_verify']['code']==0
    return m['files']['physical.bin']


def audit(out,stamp,local):
    a=out/'acceptance'
    gate=read(a/f'gate_{stamp}.json')
    assert gate['status']=='PASS' and gate['verified_branch_allowed'] and not gate['blockers']
    assert all(item['code']==0 for item in map(json.loads,(a/'commands.jsonl').read_text().splitlines())
               if stamp in item['log'])
    paired=physical_cases(a/f'p9_{stamp}')
    assert {k:v['records'] for k,v in paired.items()}==gate['checks']['p9_reference_record_counts']
    short,long=[out/f'formal{n}_seed13_14' for n in (168,336)]
    code=read(short/'seed13_run_identity.json')['code_sha256']
    for name,digest in code.items():
        if not name.startswith('artifacts/'):
            assert sha(PROJECT/name)==digest,name
    result=dict(scope='Supplementary record audit only. Does not issue a release.',
                local_files_checked=local,physical_cases=paired,runs={},prefix={})
    for seed in (13,14):
        x,r,e=arm(short,seed,168,code)
        y,s,f=arm(long,seed,336,code)
        assert r[:167]==s[:167]
        for left,right in zip(e,f[:168],strict=True):
            assert all(right[k]==v for k,v in left.items() if k!='rss_max_kib')
        cp=out/str(seed)/short.name/f'seed{seed}_checkpoints/gs00168'
        expected=checkpoint(read(cp/'manifest.json'),seed,168,168,code)
        assert checkpoint(read(long/f'seed{seed}_manifest168.json'),seed,336,168,code)==expected
        assert expected==(long/f'seed{seed}_physical168_sha256.txt').read_text().strip()
        result['prefix'][seed]=dict(pre_tail_sha256=expected,first167_equal=True,
                                   first168_engineering_equal=True,last_row_equal=r[-1]==s[167])
        status=read(long/f'seed{seed}_status.json')
        assert status['gs']==168 and status['status']=='PAUSED' and status['physical_seconds']==168*7200
        for n,folder,report in [(168,short,x),(336,long,y)]:
            src=out/str(seed)/folder.name
            logs=sorted((out/str(seed)/'acceptance').glob(f'formal{n}_seed{seed}_*.log'))
            indices=[]
            elapsed=0
            for log in logs:
                content=log.read_text(encoding='utf8')
                rows=re.findall(r'^GS (\d+) (\d+) .* elapsed_s ([\d.]+)$',content,re.M)
                assert rows and all(int(i[0])==seed for i in rows)
                indices.extend(int(i[1]) for i in rows)
                elapsed+=float(rows[-1][2])
            assert indices==list(range(n))
            if n==336:
                assert any(' resume ' in log.read_text().splitlines()[0] and
                           'gs00168' in log.read_text().splitlines()[0] for log in logs)
            report.update(through_last_gs_seconds=elapsed,seconds_per_gs=elapsed/n)
            if local:
                for step in (n-8,n):
                    checkpoint(checked_manifest(src/f'seed{seed}_checkpoints/gs{step:05d}'),
                               seed,n,step,code)
                report['evaluation_sha256']=sha(src/f'seed{seed}_evaluation.pt')
                if n==168 and seed==13:
                    assert report['evaluation_sha256']==read(a/f'p9_{stamp}/learned_S/policy.json')['model']
            result['runs'][f'{seed}_{n}']=report
    if (out/'memory.csv').exists():
        stats=csv_rows(out/'memory.csv')
        result['windows_peak_process_mib']=max(int(q['peak_rss_kib']) for q in stats)/1024
        sums={}
        for q in stats:
            t=int(datetime.fromisoformat(q['utc']).timestamp())
            sums.setdefault(t,{})[q['pid']]=int(q['rss_bytes'])
        result['windows_max_same_second_ws_mib']=max(sum(item.values()) for item in sums.values())/(1024**2)
    else:
        result['windows_memory']='not sampled'
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--stamp',required=True)
    parser.add_argument('--local',action='store_true',help='Also hash retained binary files on the execution host')
    args=parser.parse_args()
    if not __debug__:
        parser.error('Assertions required')
    audit(args.output,args.stamp,args.local)

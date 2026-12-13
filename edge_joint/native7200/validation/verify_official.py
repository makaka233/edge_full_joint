#!/usr/bin/env python3
"""Strict 168/336 physical-prefix checks with explicit deadline-tail semantics.

At GS167 last-second requests can compete with the *next* 168-GS episode's
new arrivals/layout. A standalone 168-run tail holds its last layout and thus
must NOT be blindly asserted equal to the full 336-run GS167 reward. The
pre-tail physical GS168 checkpoint is the causally correct comparison point.
"""
from pathlib import Path
import csv,json,sys,math,hashlib

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def rows(folder,seed,kind='raw'):
    with (Path(folder)/f'seed{seed}_{kind}.csv').open() as f:return list(csv.DictReader(f))

def verify(first,second):
    receipt=[]
    for seed in (13,14):
        a=rows(first,seed);b=rows(second,seed)
        assert len(a)==168 and len(b)==336,(seed,len(a),len(b))
        assert [int(x['gs']) for x in a]==list(range(168))
        assert [int(x['gs']) for x in b]==list(range(336))
        # The early 167 GS have a full real deadline horizon before GS168.
        assert a[:167]==b[:167],f'Seed{seed} changed GS0..166 physical results'
        ea=rows(first,seed,'engineering');eb=rows(second,seed,'engineering')
        assert len(ea)==168 and len(eb)==336
        for p in range(168):
            for k in ea[p]:
                if k=='rss_max_kib':continue  # OS high-water, not physical state
                assert ea[p][k]==eb[p][k],(seed,p,k)
        # Direct physical state before *either* episode's final deadline tail.
        prefix_sha=Path(second)/f'seed{seed}_physical168_sha256.txt'
        expected=sha(Path(first)/f'seed{seed}_checkpoints/gs00168/physical.bin')
        actual=prefix_sha.read_text().strip()
        assert actual==expected,f'Seed{seed}: pre-tail physical state split at GS168'
        for folder,steps in ((first,168),(second,336)):
            q=json.loads((Path(folder)/f'seed{seed}_summary.json').read_text())
            assert q['status']=='DONE' and q['gs']==steps
            assert q['traffic_scale']==1.0
            assert q['final_physics_verify']['code']==0
            assert q['final_physical_seconds'] >= steps*7200+1.5
            assert q['requests']==sum(int(x['arrived']) for x in rows(folder,seed))
            assert q['timeouts']==sum(int(x['timed_out']) for x in rows(folder,seed))
            assert all(math.isfinite(float(x['reward_raw'])) for x in rows(folder,seed))
        receipt.append(dict(seed=seed,first167_rewards_identical=True,
                            first168_pre_tail_physics_identical=True,
                            last_GS167_equal=(a[167]==b[167]),
                            last_GS167_boundary_caveat='Standalone final tail vs continued 336-GS next-layout competition',
                            final336_requests=sum(int(x['arrived']) for x in b),
                            final336_timeouts=sum(int(x['timed_out']) for x in b)))
    return receipt

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('Usage: python -m edge_joint.native7200.validation.verify_official <168_dir> <336_dir>')
    print(json.dumps(verify(*sys.argv[1:]),indent=2,ensure_ascii=False))

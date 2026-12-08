"""Audit proposed and actually installed D/T layouts from existing frozen window evidence."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

CASES=('923','924','925','926')
SEEDS=(20261113,20261117)
GS=(0,32,704)
CELLS=28*32


def save(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def decode(value):
    if len(value)!=CELLS//4:
        raise ValueError('Expected exactly 896 stage/host bits')
    return int(value,16)


def compare(a,b):
    h=(a^b).bit_count()
    return h,(a&b).bit_count()/(a|b).bit_count()


def run(frozen,native,output):
    output.mkdir(parents=True,exist_ok=True)
    budgets=[]; contrasts=[]; matched=[]; source=[]
    for case in CASES:
        identities=None
        for seed in SEEDS:
            data={}; hashes={}; counts={}
            for gs in GS:
                directory=frozen/f'native_{seed}_{gs}_{case}'
                s=json.loads((directory/'summary.json').read_text()); log=directory/'windows.csv'
                meta=native/'snapshots'/str(seed)/f'{gs}.json'; identity=json.loads(meta.read_text())
                weights=sha(meta.with_suffix('.pt'))
                if (s['case'],s['seed'],s['gs'],s['windows_sha256'],s['weights'])!=(case,seed,gs,sha(log),weights) or identity['checkpoint_sha256']!=weights:
                    raise ValueError(f'Unmatched frozen job {directory}')
                with log.open() as f:rows=list(csv.DictReader(f))
                arrivals=[(r['period'],r['trace_sha256'],r['external_sha256'],r['requests']) for r in rows]
                if identities is None:identities=arrivals
                if len(rows)!=168 or arrivals!=identities or [int(r['period']) for r in rows]!=list(range(1,169)):
                    raise ValueError(f'Misaligned frozen requests at {directory}')
                proposals=[decode(r['candidate_matrix']) for r in rows]; active=[decode(r['active_matrix']) for r in rows]
                commands=[r['action'] for r in rows]; previous=active[:-1]
                if commands[0]!='BOOTSTRAP' or proposals[0]!=active[0] or any(
                        label not in ('KEEP','REDEPLOY') or visible!=(proposed if label=='REDEPLOY' else old)
                        for label,proposed,visible,old in zip(commands[1:],proposals[1:],active[1:],previous)):
                    raise ValueError('Stored matrix execution differs from physical timing command')
                h=sum(float(r['holding_cost']) for r in rows); startup=float(rows[0]['switch_cost']);sw=sum(float(r['switch_cost']) for r in rows[1:]);
                if not math.isclose(h+sw+startup,s['fee'],abs_tol=1e-8):raise ValueError('Unexpected physical price')
                changes=sum(a!=b for a,b in zip(previous,active[1:]));new=sum(a!=b for a,b in zip(previous,proposals[1:]));
                budgets.append(dict(case=case,seed=seed,gs=gs,d_network_sha=identity['hashes']['D'],
                    native_d_steps=identity['counts']['D'],initial_replicas=active[0].bit_count(),
                    mean_active_replicas=mean(m.bit_count() for m in active),unique_proposals=len(set(proposals)),
                    successive_proposal_changes=sum(a!=b for a,b in zip(proposals,proposals[1:])),
                    proposals_different_from_predecision_active=new, bootstrap=1,keep=commands.count('KEEP'),
                    redeploy=commands.count('REDEPLOY'),executed_changes=changes,kept_different_proposal=new-changes,
                    noop_redeploy=commands.count('REDEPLOY')-changes,distinct_active=len(set(active)),
                    holding_fee=h,installation_fee=startup,switch_fee=sw,total_fee=s['fee']))
                data[gs]=(active,proposals);hashes[gs]=identity['hashes']['D'];counts[gs]=identity['counts']['D']
                source.append(dict(case=case,seed=seed,gs=gs,weights=weights,windows_sha256=s['windows_sha256']))
            for first,last in ((0,32),(32,704),(0,704)):
                old,oldp=data[first];new,newp=data[last]
                for p,(a,b,pa,pb) in enumerate(zip(old,new,oldp,newp),1):
                    distance,overlap=compare(a,b);dp,jp=compare(pa,pb)
                    matched.append(dict(case=case,seed=seed,start=first,end=last,period=p,
                                        active_hamming=distance,active_jaccard=overlap,
                                        proposal_hamming=dp,proposal_jaccard=jp))
                block=matched[-168:]; hd,ji=compare(old[0],new[0]);
                contrasts.append(dict(case=case,seed=seed,start=first,end=last,
                    D_parameter_hash_changed=hashes[first]!=hashes[last], D_native_step_delta=counts[last]-counts[first],
                    initial_old_replicas=old[0].bit_count(),initial_new_replicas=new[0].bit_count(),
                    initial_removed=(old[0]&~new[0]).bit_count(),initial_added=(new[0]&~old[0]).bit_count(),
                    initial_hamming=hd,initial_jaccard=ji, active_different_periods=sum(r['active_hamming']!=0 for r in block),
                    mean_active_hamming=mean(r['active_hamming'] for r in block),mean_active_hamming_fraction=mean(r['active_hamming']/CELLS for r in block),
                    mean_active_jaccard=mean(r['active_jaccard'] for r in block),mean_proposal_hamming=mean(r['proposal_hamming'] for r in block),
                    mean_proposal_jaccard=mean(r['proposal_jaccard'] for r in block)))
    save(output/'executed_by_case_seed_gs.csv',budgets)
    save(output/'cross_checkpoint_layouts.csv',contrasts)
    save(output/'cross_checkpoint_windows.csv',matched)
    (output/'verification.json').write_text(json.dumps(dict(frozen_trajectories=len(source),physical_windows=168*len(source),matched_period_comparisons=len(matched),sources=source),indent=2))
    print(f'{len(source)} frozen trajectories, {len(matched)} matched window contrasts')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frozen',type=Path,required=True);p.add_argument('--native',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.frozen,a.native,a.output)

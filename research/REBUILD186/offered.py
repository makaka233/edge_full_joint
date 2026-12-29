"""Post-hoc attribution only. No model call or simulator side effect."""
import argparse
import json
from pathlib import Path
import numpy as np


def describe(path, first, last):
    batches=[]
    updates=[json.loads(x) for x in (path/"updates.jsonl").read_text("utf8").splitlines() if x.strip()][:last]
    for row in updates[first-1:]:
        with np.load(path/row['trace']) as f:
            x,site,st=f['action_x'],f['s_nodes'],f['s_stages']
            delay=f['y_dwell']
            types=st[0,:,0].astype(int)
            families=np.where(st[0,:,6]==2,0,np.where(st[0,:,6]==8,2,1))
            n=x.sum(2)
            counts=f['y_windows'].sum((1,2))[:,types]
            factor=f['s_factor']
            # Hypothetical mean instantaneous demand if current arrivals use
            # the current placement for all stages until their completion.
            work=(st[:,:,3]*counts/7200./n)[:,:,None]*x*factor
            rho=work/site[:,None,:,0]
            peak=rho.sum(1).max(1)
            d=dict(matrices=np.ones(len(n)),over=(f['y_boundary_pending']>10000),
                   forced=f['action_forced'],copies_total=x.sum((1,2)),rho_max=peak,
                   implied_overload=peak>1,any_single_stage_exceeds=rho.max((1,2))>1,
                   observed_busy=(f['y_served'].sum(1)[:,:32].max(1)/7200),
                   cpu_peak=(f['y_served'].sum(1)[:,:32].max(1)/7200>.99),
                   wire_peak=(f['y_served'].sum(1)[:,32:].max(1)/7200>.99),
                   cold=np.equal(f['s_t'],0),cpu_s=delay[:,:704].sum(1),
                   wire_s=delay[:,704:2992].sum(1),k_stage=n)
            for j,name in enumerate(['P','I','V']):
                mask=families==j
                d[name+'_copies']=n[:,mask].sum(1)
                d[name+'_single']=(n[:,mask]==1).sum(1)
                d[name+'_demand']=work[:,mask,:].sum((1,2))
                d[name+'_time_per_job']=((x*st[:,:,3,None]*factor/site[:,None,:,0]).sum(2)/n)[:,mask].sum(1)
                d[name+'_dwell']=delay[:,:704].reshape(-1,22,32)[:,mask,:].sum((1,2))
            batches.append(d)
    totals={k:np.concatenate([x[k] for x in batches]).astype(float) for k in batches[0]}
    out={k:np.round(np.mean(v,axis=0),5).tolist() for k,v in totals.items()}
    out['scored']=len(totals['over'])
    out['cpu_fraction']=totals['cpu_s'].sum()/(totals['cpu_s'].sum()+totals['wire_s'].sum())
    for name in ['P','I','V']:
        out[name+'_share']=totals[name+'_dwell'].sum()/totals['cpu_s'].sum()
    cold=totals['cold'].astype(bool)
    if cold.any():
        out['cold_severe']=float(np.mean(totals['over'][cold]))
        out['cold_k']=float(np.mean(totals['copies_total'][cold]))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sources',nargs='+',default=['G1','T1'])
    p.add_argument('--range',type=int,nargs=2,action='append',required=True)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    base=Path('runs/results/REBUILD186')
    report={}
    for s in args.sources:
        for f,l in args.range:
            assert 1<=f<=l and (base/s/f'step_{l:04d}.pt').is_file()
            name=f'{s}_{f}_{l}'
            r=describe(base/s,f,l)
            assert r['scored']==(l-f+1)*12
            report[name]=r
            print(name,{k:round(float(v),3) for k,v in r.items() if k in ('over','cpu_peak','wire_peak','cold_severe','P_copies','I_copies','V_copies','I_single','V_single','I_share','V_share','rho_max','implied_overload','copies_total')})
    with (base/(args.out+'.json')).open('x',encoding='utf8') as file:
        json.dump(report,file,indent=2,allow_nan=False)

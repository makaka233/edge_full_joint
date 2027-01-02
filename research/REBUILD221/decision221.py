"""Quantify a low-information selector with identical access to offline trials.

This is a diagnostic after discovering the counterexample. The selection reads
only training observations. No extra offline simulator rollouts or online lookups.
"""
import json
from .audit221 import ROOT,records
from .limits221 import certificate


def select(train):
    data,ref=records([train])
    cost={name:1000*sum(z['delay'] for z in rows)/sum(z['q'] for z in rows)
          for name,(rows,_) in data.items()}
    return min(cost,key=cost.get),cost


def report(train,tags):
    method,fit=select(train)
    data,rows=records(tags)
    training={v['seed'] for v in records([train])[1]}
    assert not training.intersection(r['seed'] for r in rows)
    audit=json.loads((ROOT/('-'.join(tags)+'_audit.json')).read_text())
    h=audit['best_observed']['H']
    name=method+':'+h.split(':')[1]
    assert name in data
    # A policy whose search limit is 1 s may also stop early.
    assert all(r['design_s']<=1 for r in data[name][0])
    assert all(r['variant']==rows[0]['variant'] for r in records([train])[1])
    p=audit['best_observed']['P']
    for m in [p,h]:
        assert audit['ledgers'][m]['physical_trials'][2]==0
        assert audit['ledgers'][m]['limit']==[1.,1.,1.]
        assert all(audit['ledgers'][m][field][2]<=1 for field in ('wall','cpu'))
    X=audit['ms']
    O=X[audit['best_observed']['O']]
    B=X[audit['best_observed']['B']]
    P=min(X[p],X[name])
    H=X[h]
    w=audit['h_wired_share']
    bound=certificate(rows)
    upper=min(400.,O*.8,P*.85,P-30,B*.85,B-30)
    controls=dict(delay=200<=H<=400,wired=.15<=w<=.4,whole=H<=.80*O,
                  direct_pct=H<=.85*B,direct_ms=H<=B-30,
                  portfolio_pct=H<=.85*P,portfolio_ms=H<=P-30)
    q=sum(r['q'] for r in rows)
    avg=lambda k:sum(r[k] for r in data[h][0])*1000/q
    # For fixed observed H, ask whether simply removing contention could work.
    exclusive=avg('compute')-avg('cpu_contention')
    excess=exclusive+avg('upload')-.85*upper
    report=dict(training_ms=fit,chosen=method,external_requests=int(q),trial_counts=len(fit)*len(training),
                lower_ms=bound['lower_ms'],limit_ms=upper,O=O,B=B,P_search=X[p],P_rule=X[name],H=H,
                wired=w,checks=controls,exclusive_ms=exclusive,exclusive_reduction_ms=excess,
                rejection=not all(controls.values()),acceptance=None if all(controls.values()) else False)
    (ROOT/('-'.join(tags)+'_decision.json')).write_text(json.dumps(report,indent=2))
    print(tags,{k:v for k,v in report.items() if k!='training_ms'})


if __name__=='__main__':
    report('FitR',['CompareR','DecisionR','SchedB','SchedDP'])
    report('FitR',['TransferR','ConfirmR'])

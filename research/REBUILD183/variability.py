"""A descriptive readout of raw variability, with no feedback to learning."""
from pathlib import Path
import json
import numpy as np

R=Path(__file__).resolve().parents[2]/'runs'/'results'


def stats(exp,source,start,end):
    d=R/f'REBUILD{exp}'/source
    raw=[json.loads(line) for line in (d/'updates.jsonl').read_text('utf8').splitlines()[:end]]
    rows=raw[start-1:end]
    assert len(rows)==end-start+1
    paths=np.array([r['individual'] for r in rows])
    q=np.array([r['reward'] for r in rows])
    n=np.array([r['arrivals'] for r in rows])
    np.testing.assert_allclose(q,-paths.mean(1))
    ma=np.convolve(q*n,np.ones(32),'valid')/np.convolve(n,np.ones(32),'valid')
    u=[]
    for r in rows:
        with np.load(d/r['trace']) as ar:
            served=ar['y_served'].sum(1)/7200
            u.extend(zip(served[:,:32].max(1),served[:,32:].max(1)))
    u=np.asarray(u)
    return dict(start=start,end=end,rate_per_s=sum(x['new_arrivals'] for x in rows)/len(rows)/12/7200,
        cpu_wire_radio_ms=(1000*np.array([sum(x[a] for x in rows)
            for a in ('cpu_s','wire_s','access_s')])/n.sum()).tolist(),
        reward=float(q@n/n.sum()),min_reward=float(q.min()),worst_lane_s=float(paths.max()),
        peak_pending=max(x['pending_peak'] for x in rows),severity=sum(x['pending_10k'] for x in rows),
        raw_sd=q.std(),lane_sd=paths.std(),avg_range_s=np.ptp(paths,axis=1).mean(),
        median_peak_duty=np.median(u,axis=0).tolist(),max_duty=u.max(0).tolist(),
        saturation_count=(u>=.99).sum(0).tolist(),periods=len(u),
        mean_abs_adjacent_s=float(np.abs(np.diff(q)).mean()),
        ma32_mean_abs_adjacent_s=float(np.abs(np.diff(ma)).mean()) if len(ma)>1 else None)


if __name__=='__main__':
    out={}
    for e,name in ((182,'G1'),(183,'G1'),(183,'T1')):
        for a,b in ([(1,32)] if e==182 else [(1,32),(1,256),(129,256),(225,256)]):
            key=f'{e}_{name}_{a}_{b}'
            out[key]=r=stats(e,name,a,b)
            print(key, r['median_peak_duty'], r['max_duty'],r['saturation_count'],flush=True)
    (R/'REBUILD183'/'variability.json').write_text(json.dumps(out,indent=2),encoding='utf8')

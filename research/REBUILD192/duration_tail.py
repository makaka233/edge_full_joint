"""Tail cost bounds from exact logged all-arrival histograms, including clearance."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from .paired_runs import folder, require, inspect, percentile


def bounds(h,area):
    require(h.shape==(32768,) and h.dtype==np.int64 and (h>=0).all() and h[-1]==0
            and h.sum()>0 and np.isfinite(area) and area>0,"histogram or clipping")
    edge=np.exp2(np.arange(h.size)/512.-24.)
    lower=float(h[1:]@edge[1:])
    upper=float(h@edge)*2**(1/512)
    require(lower<=area<=upper,"inconsistent histogram")
    res={}
    for t in (16,128,1024,8192):
        mass=h[edge>=t]
        lo=float(mass@edge[edge>=t])
        hi=lo*2**(1/512)
        res[t]=dict(count=int(mass.sum()),fraction=float(mass.sum()/h.sum()),
                    contribution=[float(lo/h.sum()),float(hi/h.sum())],cost_share=[lo/area,hi/area])
    return dict(requests=int(h.sum()),area=area,mean=float(area/h.sum()),tail=res,
                quantiles=[percentile(h,v) for v in (.95,.99,.999,.9999)])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel(source,u):
    root=folder(f"{source}_dev_19401200_{u}")
    name=f"{source}-{u}-base"
    total=np.zeros(32768,dtype=np.int64)
    area=0.
    keys=[]
    stamps={}
    maximum=0.
    for ix in range(19401200,19401208):
        record=root/f"{ix}.json"
        row,=json.loads(record.read_bytes())[name]
        path=root/f"{ix}_{name}_0.npz"
        require((row["index"],row["steps"],row["split"])==(ix,336,"dev"),"wrong upstream")
        h,identity=inspect(row,path)
        with np.load(path,allow_pickle=False) as z:
            require(z["frames"][-1,23]==0,"missing settlement")
        total+=h
        maximum=max(maximum,row["maximum"])
        area+=row["total"]
        keys.append([ix,row["requests"],row["hash"],identity])
        for f in (record,path):
            stamps[f.name]=sha(f)
    return dict(**bounds(total,area),maximum=maximum,files=stamps),keys


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--out",required=True)
    p.add_argument("--through",type=int,choices=[512,1000,1536],required=True)
    args=p.parse_args()
    require(args.out.isidentifier(),"path")
    out=folder(args.out)
    require(not out.exists(),"existing output")
    v={}
    ref=None
    for u in (48,512,1000,1536):
        if u>args.through:
            continue
        for source in ("h10_quartet","ext_full_1","ext_simple_1"):
            item,keys=panel(source,u)
            if ref is None:
                ref=keys
            require(keys==ref,"independent exogenous changed")
            v[f"{source}_{u}"]=item
    out.mkdir()
    result=dict(inputs=ref,script_sha=sha(Path(__file__)),panels=v)
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(len(v),"panels matched")


if __name__=="__main__":
    main()

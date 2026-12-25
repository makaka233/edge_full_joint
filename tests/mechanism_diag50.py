"""Isolated 1-GS physical interventions on recorded first decisions. No learning."""
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import numpy as np
import torch
from training.command170 import prepare,config
from training.trainer170 import Trainer
from training.live166 import snapshot,check_frame
from training.live168 import audit,digest
from training.environment import read_routes

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
dll,lib,identity=prepare()
tr=Trainer(dll,lib,config("short",16601,50),identity)
routes=read_routes(dll)
# k, evaluation slot, packed X, first observation from the probe
samples=[[3,0,"0c004402080080180084c37901000000000010000f82f57920000000080300400180803900140000000008814460e3794000010412000220088247780008000000100000d000c17900010000002000008080208200400800",[7200,879551,879475,76,471686.1468849996,52.97631145070682,471739.123196454,0,110,"8298340593117812345","3558219161666365748"]],[3,1,"09010002024806201802dc7200100000000100041082bb242000000004040200403688e2404800000000010018a6c024000000081000000000b7b33880000000002100008884d4e100000080000040000402300004000048",[7200,880643,880584,59,406331.447957019,17.655810074416877,406349.1037670173,0,105,"6803289319675456990","8420840833049186900"]],[3,2,"002144008000002006e427c700100010000000812a7826dd000000202000000084e4824d400030002100000280ec2f6f010000000048028406048e6710000000020440001032a6e7800000000800100000008100c48b0008",[7200,879367,879259,108,467746.198556552,70.41278120010884,467816.6113377979,0,127,"1461140387466304225","4427390995672011117"]],[3,3,"000000900000000235008920000801040000200027808925001000004000402103850ba3004022000214004083678b290020000000020000238d9a651000008804000400a2c3caa780000000400005000001000000000004",[7200,877054,876990,64,508046.8878065542,15.754660745221372,508062.6424672961,0,109,"13895582216920220581","15753980878094477408"]],[6,0,"009040000000288001a4f539000800000000100046a0427900000100802102200fa6817808000402084008088a20e37960000004180200408064e5790100000080000000d2a2e37900010000001000000400008202008011",[7200,879551,879477,74,401597.2410663745,68.27399026224793,401665.51505662483,0,124,"8298340593117812345","3558219161666365748"]],[6,1,"44080000000004001806fd66001000000021000012a59530000000080400001042969ab808420000040003601a22c060200000001004020002969a36800000000000401088a2e0f100000080000100040101300200480008",[7200,880643,880589,54,428910.696802882,15.352505380882576,428926.04930827057,0,112,"6803289319675456990","8420840833049186900"]],[6,2,"4820e000400a002200f0aa6f00000010020010002a208f4501000000004800008ce4a6ef0000140084810000866e26cd0000002020000284082c07d710100000000400801ed62667800000000000400100010100a1000008",[7200,879367,879323,44,360569.3723744296,10.791408334986045,360580.1637827733,0,131,"1461140387466304225","4427390995672011117"]],[6,3,"00000090020400003d0e892580000108000024009ba7db2300010000400240013b200ba9004002000001004293c4882500100000002000203fa08ae400080000040005003ae18b2300000084500000000000200000100004",[7200,877054,876971,83,666231.3059485392,30.560460115770184,666261.8664086564,0,121,"13895582216920220581","15753980878094477408"]],[8,0,"080000820800089001e64179000100008004000046e4e13960000000900002600fe4e37904000000020080018a66b37900000104082300008064c5790100000000100000d2e4e67800080000000010000090440200002808",[7200,879551,800355,79196,179153037.03979477,110218842.62552354,289371879.6653091,0,132,"8298340593117812345","3558219161666365748"]],[8,1,"000a0000000800009283ece6001000000000601090a7b92020000000000402109a32e57205001002044006608284b2300000000814000000c806f07000010000000100048ab79abd00000080802000004840000000000108",[7200,880643,869939,10704,35541283.71711169,3285727.661516573,38827011.378628224,0,121,"6803289319675456990","8420840833049186900"]],[8,2,"00013000a001000004602eff00100000000410012ea6034f01000000004802048cf226c708008100c00a00208634a76700000020200000800c6c866d80000000020000801eccaec51000001000004000402044000180000a",[7200,879367,879312,55,366470.24004379817,16.420047775762214,366486.6600916186,0,133,"1461140387466304225","4427390995672011117"]],[8,3,"00000090020400003d0e892500080104000024009ba7db230001000040024001bb200ba9004002000001004293c488250010000000200020bfa08ae400000008040005003ae18b2300000080500000000000200080100004",[7200,877054,780530,96524,181194585.22173935,172596323.83176282,353790909.0534993,0,123,"13895582216920220581","15753980878094477408"]],[4,0,"04040080080000000064637800010000800000004500e37960000004022102000da0d639001004020040880888a2e1790000010098020060828285790008000000001000d0a0e17901000000001000000880400200002891",[7200,879551,809252,70299,165713068.4894989,90395293.80296613,256108362.29246596,0,118,"8298340593117812345","3558219161666365748"]],[4,1,"09010002024806201802dc7200100000000100041082bb342000000000000210403688e2404800000000010018a6c034000000081404000000b7b32880000000002140008884d4f100000080000000100402300004000048",[7200,880643,880573,70,893512.7024070614,28.93962490303693,893541.6420320661,0,109,"6803289319675456990","8420840833049186900"]],[4,2,"4820e000400a002200f0aa6f00000010020010002a208f4501000000004800008ce4a6ef0000140084810000866e26cd0000002020000284082c07d710100000000400801ed62667800000000000400100010100a1000008",[7200,879367,879323,44,360569.3723744296,10.791408334986045,360580.1637827733,0,131,"1461140387466304225","4427390995672011117"]],[4,3,"004000100200004033c18ba100000104400004003284092f002000004002000017c3cb63000100000010000297259a240010000000004021310988a50008008004000100b3868b2180000008100024000000228000040004",[7200,877054,831711,45343,123315228.79698248,44238953.599305704,167554182.39629254,0,114,"13895582216920220581","15753980878094477408"]],[7,0,"001004820040888901a4a338010000000010100046a6d37920000104102102600fa46179000000020a0020008a26e57940000000880200008064e4790001000000040000d2a4c37900080000800000000c80400000000810",[7200,879551,879452,99,755911.4458728421,97.24909667471911,756008.6949694727,0,128,"8298340593117812345","3558219161666365748"]],[7,1,"41000002040001001806f033000000800001400012a5abf620000000000400004296b57004421000000802481a22ec200000000814000210029690f0800000000000001088a2fa2c00100000002120040809000000400420",[7200,880643,833078,47565,122039235.73270404,49500827.600561954,171540063.333267,0,115,"6803289319675456990","8420840833049186900"]],[7,2,"00013000a001000004602eff00100000000410012ea6034f01000000004802048cf226c708008100c00a00208634a76700000020200000800c6c866d80000000020000801eccaec51000001000004000402044000180000a",[7200,879367,879312,55,366470.24004379817,16.420047775762214,366486.6600916186,0,133,"1461140387466304225","4427390995672011117"]],[7,3,"00000090020400003d0e892500080104000024009ba7db230001000040024001bb200ba9004002000001004293c488250010000000200020bfa08ae400000008040005003ae18b2300000080500000000000200080100004",[7200,877054,780530,96524,181194585.22173935,172596323.83176282,353790909.0534993,0,123,"13895582216920220581","15753980878094477408"]],[52,0,"08900002000088000084c62901000000000000010f808378400001041a0002600180d16804000080000000884460e77820000000000100000882c1680001000000100000d000617800280000000010008004640208400800",[7200,879551,782898,96653,201400864.9169265,150481274.49434102,351882139.41126025,0,100,"8298340593117812345","3558219161666365748"]],[52,1,"40001006000800200087f82000100000000100000096fef0300000080c040000c0b2912204402000044007000824923000010000000002000883cda080000040000040000026802b0000008000200000010a000002000008",[6988.232801614637,855039,704404,150635,141024324.30661294,386111906.0364178,527136230.3430302,2,97,"6803289319675456990","15793303367067557193"]],[52,2,"40019100200c200006682e4d10000000000000808a00824d800000000148000004b003cd002000004000002022728bc500000002a000028410e882c5000020100200100004e0025500100000080040010000400004870028",[7200,879367,879310,57,388132.52749895887,17.670844541162296,388150.19834354287,0,107,"1461140387466304225","4427390995672011117"]],[52,3,"000020000204004235008961000000880400000027808926001000004002008003a50a21000100000000010483478a290020000000004021238d9a258000000040002400a2c3ca2710080004000004000040021000100000",[7129.798839671814,868595,726920,141675,292443900.4477886,228367888.46436638,520811788.91215956,2,104,"13895582216920220581","857266406662385792"]]]
def emit(tag,**d):
    print(tag,json.dumps(d,separators=(",",":"),allow_nan=False),flush=True)
def unpack(a):
    return np.unpackbits(np.frombuffer(bytes.fromhex(a),dtype=np.uint8)).reshape(22,32).copy()
def pack(x):
    return np.packbits(x.ravel()).tobytes().hex()
def take(x):
    return np.flatnonzero(x).tolist()

def measures(s,x):
    f=s.initial
    check_frame(s.cat,f)
    cpu=f[:32]
    work=f[112:134]
    mb=f[134:156]
    links=s.cat.links
    bw=links[:,2]
    s.env.validate_layout(x)
    s.env.step(x)
    b=snapshot(s.env)
    r,v=b.report,b.values
    assert np.array_equal(v["installed"],x)
    t=r.time
    _,phys=audit(s.env)
    census=s.env.audit()
    sid=s.cat.stages[:,0].astype(int)
    demand=np.array(census["counts"])[sid]
    # Fraction of the GS required even with all hosting CPUs devoted to this stage.
    need=demand*work/(t*(x@cpu))
    # Necessary load from adjacent stages whose every eligible path uses an edge.
    forced=np.zeros(104)
    for a in range(1,22):
        if sid[a-1]==sid[a]:
            forced+=routes[x[a-1]>0][:,x[a]>0].min((0,1))*mb[a]*demand[a]
    forced/=t*bw
    res=v["residence"]
    ca,wa=res[:32],res[32:]
    i,l=int(ca.argmax()),int(wa.argmax())
    node=v["flow"]*work[:,None]/(t*cpu)
    link=v["entered"]*mb[:,None]/(t*bw)
    plan=v["planned"]*mb[:,None]/(t*bw)
    a=int(node[:,i].argmax())
    z=int(link[:,l].argmax())
    w=v["wire"].sum(1)
    q=int(w.argmax())
    top=int(need.argmax())
    area=b.risk["area"]
    # CPU dispatch includes transfers yet to reach CPU. Hop entry counts actual starts.
    return dict(t=t,n=r.arrived,c=r.completed,p=r.pending,delay=r.delay,age=r.age,area=area,
        arr=str(phys["arrivals"]),f=b.risk["reason"],high=b.risk["high"],
        cpu=float(ca.sum()),wire=float(wa.sum()),live=[phys["cpu"],phys["wire"]],
        cpuHot=[i,ca[i],cpu[i],v["busy"][i]/t,v["shared"][i]/t,node[:,i].sum(),a,node[a,i]],
        linkHot=[l,*links[l].tolist(),wa[l],v["busy"][32+l]/t,v["shared"][32+l]/t,
                 link[:,l].sum(),plan[:,l].sum(),z,link[z,l],forced[l]],
        stage=[q,w[q],int(sid[q]),int(v["live"][q].sum()),mb[q]],
        peaks=[node.sum(0).max(),link.sum(0).max(),top,need[top],forced.max()],
        service=[int(np.argmax(census["delay"])),max(census["delay"])],
        demand=digest([census["counts"],v["bins"],f,phys["arrivals"]]))

def intervene(x,k,j):
    # Deterministic generation independent of outcomes, with paired permutations
    # across versions. No deployment is used by train170.
    yield "raw",x
    for rep in (1,2):
        rng=np.random.default_rng(44000+10*j+rep)
        p=np.arange(32)
        for members in bycap[j]:
            p[members]=rng.permutation(members)
        assert np.array_equal(caps[j][p],caps[j])
        yield "node"+str(rep),x[:,p].copy()
        z=x.copy()
        for group in groups:
            for _ in range(3):
                for a,b in rng.permutation(list(combinations(group,2))):
                    left=rng.permutation(take(z[a]>z[b]))
                    right=rng.permutation(take(z[b]>z[a]))
                    count=min(len(left),len(right))
                    if count:
                        idx=np.r_[left[:count],right[:count]]
                        z[a,idx],z[b,idx]=z[b,idx],z[a,idx]
        yield "identity"+str(rep),z

def group_counts(x):
    return np.stack([x[g].sum(0) for g in groups])
caps,bycap,frames={},{},{}
for j in range(4):
    s=tr.fresh("evaluation",j)
    try:
        frames[j]=s.initial
        caps[j]=s.initial[32:96].reshape(2,32).T
        bycap[j]=[take((caps[j]==c).all(1)) for c in np.unique(caps[j],axis=0)]
        groups=[list(map(int,g)) for g in s.policy.actor.groups]
        need=s.cat.stages[:,6:].copy()
        if j==0:
            emit("GROUPS",groups=groups,stages=s.cat.stages.tolist())
        emit("FRAME",j=j,cpu=s.initial[:32].tolist(),work=s.initial[112:134].tolist(),
             mb=s.initial[134:156].tolist(),slots=caps[j].tolist())
    finally:s.close()

refs={(k,j):r for k,j,_,r in samples}
raw={(k,j):unpack(a) for k,j,a,_ in samples}
seen={}
demand={}
def run(cases):
    jobs=defaultdict(list)
    for k,j,tag,z in cases:
        x=raw[k,j]
        assert (z.sum(1)==x.sum(1)).all() and (z<=1).all()
        same=np.array_equal(group_counts(z),group_counts(x))
        if tag.startswith("identity"):
            assert same and np.array_equal(z.T@need,x.T@need)
        jobs[j,pack(z)].append([k,j,tag,int((x!=z).sum()),same])
    keys=list(jobs)
    with ThreadPoolExecutor(4) as pool:
        for start in range(0,len(keys),4):
            envs=[]
            try:
                futures={}
                for j,a in keys[start:start+4]:
                    if (j,a) in seen:continue
                    sess=tr.fresh("evaluation",j)
                    envs.append(sess)
                    assert np.array_equal(frames[j],sess.initial)
                    futures[j,a]=pool.submit(measures,sess,unpack(a))
                for key,future in futures.items():
                    seen[key]=future.result()
                for j,a in keys[start:start+4]:
                    m=seen[j,a]
                    if m["t"]==7200:
                        assert m["demand"]==demand.setdefault(j,m["demand"])
                    for k,_,tag,_,_ in jobs[j,a]:
                        if tag=="raw":
                            t,n,c,p,d,age,area,reason,reps,draw,arr=refs[k,j]
                            assert (m["t"],m["n"],m["c"],m["p"],m["f"],m["arr"])==(t,n,c,p,reason,arr)
                            assert unpack(a).sum()==reps
                            np.testing.assert_allclose([m["delay"],m["age"],m["area"]],[d,age,area],rtol=1e-10,atol=1e-8)
                    emit("CELL",tags=jobs[j,a],x=a,**m)
            finally:
                for future in futures.values():
                    future.exception()
                for sess in envs:sess.close()
run((k,j,tag,z) for (k,j),x in raw.items() for tag,z in intervene(x,k,j))

# Exploratory localization after the fixed panel. For every full-GS pair,
# test a single checkerboard correction toward the other observation, in
# BOTH directions. Select by prior placement agreement only. No outcome
# used to rank the alternatives. Record all skips.
def local():
    for k,base in [(4,3),(7,6),(8,6)]:
        for j in range(4):
            hot=seen[j,pack(raw[k,j])]
            a=hot["stage"][0] if hot["wire"]>=hot["cpu"] else hot["cpuHot"][6]
            group=next(g for g in groups if a in g)
            for origin,target in [(k,base),(base,k)]:
                x=raw[origin,j]
                ref=raw[target,j]
                options=[]
                for b in group:
                    if b==a:continue
                    for i in take((x[a]>x[b]) & (ref[a]==0)):
                        for l in take((x[a]<x[b]) & (ref[a]==1)):
                            z=x.copy()
                            z[a,[i,l]]=x[b,[i,l]]
                            z[b,[i,l]]=x[a,[i,l]]
                            options.append((int((z!=ref).sum()),b,i,l,z))
                if not options:
                    emit("SKIP",j=j,k=origin,target=target,stage=a)
                    continue
                _,b,i,l,z=min(options,key=lambda u:u[:4])
                assert int((x!=z).sum())==4
                yield origin,j,f"identity_local_to{target}_s{a}_{b}_n{i}_{l}",z
run(local())

# Only 10 differing bits in slot 3 between 6 and 7. Enumerate EVERY
# single 2x2 identity switch fully contained in this difference, both ways.
def isolate():
    j=3
    for k,target in [(6,7),(7,6)]:
        x=raw[k,j]
        other=raw[target,j]
        for g in groups:
            for a,b in combinations(g,2):
                both=(x[a]!=other[a]) & (x[b]!=other[b])
                for i in take(both & (x[a]>x[b])):
                    for l in take(both & (x[a]<x[b])):
                        z=x.copy()
                        z[a,[i,l]]=x[b,[i,l]]
                        z[b,[i,l]]=x[a,[i,l]]
                        yield k,j,f"identity_four_s{a}_{b}_n{i}_{l}",z
run(isolate())
emit("DONE",unique=len(seen),full=sum(m["t"]==7200 for m in seen.values()),demand=demand)

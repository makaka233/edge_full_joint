"""Build an interval witness only in a clean disposable Windows diagnostic checkout."""
import os
from pathlib import Path
if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("GITHUB_REF")!="refs/heads/experiment/AGENTD170-DIAG50":
    raise RuntimeError("not the disposable diagnostic job")

def edit(path,old,new):
    p=Path(path)
    s=p.read_text(encoding="utf8")
    assert s.count(old)==1,old
    p.write_text(s.replace(old,new),encoding="utf8")

hdr="simulation/native/interface166.hpp"
edit(hdr,"int horizon=168;", """int horizon=168;
    // A secondary audit only. No participation in scheduling or engine time.
    double probe_start=0;
    array<int,136> probe_xor{};
    array<long double,704> probe_solo{},probe_all{};""")
edit(hdr,"auto& c=timers[r];c.change(t,delta);","""auto& c=timers[r];
        if(r>=32 && r<136){
            // Exactly one active job => XOR of all cell ids gives its cell.
            if(c.active==1)probe_solo.at(probe_xor[r])+=
                static_cast<long double>(t)-max(probe_start,c.last);
            probe_xor[r]^=s;
            if(delta<0)probe_all[s]+=static_cast<long double>(t)-max(probe_start,wires.at(q.id).start);
        }
        c.change(t,delta);""")

bridge="simulation/native/interface168.cpp"
edit(bridge,"io(a.wire_time);","""io(a.probe_start);io(a.probe_xor);io(a.probe_solo);io(a.probe_all);
    io(a.wire_time);""")
p=Path(bridge)
p.write_text(p.read_text(encoding="utf8").replace("1680001","1680050")+"""
// Called exactly once after each physical step. No changes to original counters.
extern "C" FAST_API int diag_interval(void* x,double* out,size_t length){
    if(!x || length!=1408)return -1;
    try{
        auto& e=static_cast<simulation::Environment*>(x)->engine;
        auto& a=e.ledger166;
        const long double t=e.now;
        if(t<=a.probe_start)return -2;
        for(auto const& entry:a.wires){
            const auto& h=entry.second;
            a.probe_all.at(h.cell)+=t-max(a.probe_start,h.start);
        }
        for(int r=32;r<136;r++){
            auto& c=a.timers[r];
            if(c.active==1)a.probe_solo.at(a.probe_xor[r])+=t-max(a.probe_start,c.last);
        }
        for(int i=0;i<704;i++){
            out[i]=double(a.probe_all[i]);
            out[i+704]=double(a.probe_all[i]-a.probe_solo[i]);
        }
        a.probe_start=e.now;
        a.probe_all.fill(0);a.probe_solo.fill(0);
        return 0;
    }catch(...){return -3;}
}
""",encoding="utf8")

edit("training/live168.py","        y,m,d = targets(b,end,x)",'''        from dataclasses import replace
        fn=self.env.dll.diag_interval
        fn.argtypes=[ct.c_void_p,DoublePtr,ct.c_size_t]
        whole,overlap=buffer(self.env,fn,1408).reshape(2,22,32)
        try:
            y,m,d = targets(b,end,x)
        except AssertionError as exc:
            if str(exc) not in ("wire duration bounds","path pressure bounds"):
                raise
            w0,z0=(b.values[k] for k in ("wire","shared_wire"))
            w1,z1=(end.values[k] for k in ("wire","shared_wire"))
            dw,dz=w1-w0,z1-z0
            cell=np.unravel_index(np.maximum(-dw,dz-dw).argmax(),dw.shape)
            print("INTERVAL",json.dumps(dict(scene=self.config["scene"],gs=gs,cell=list(map(int,cell)),
                raw=[v[cell] for v in (w0,w1,z0,z1,dw,dz)],direct=[whole[cell],overlap[cell]],
                error=[float(np.max(abs(dw-whole))),float(np.max(abs(dz-overlap)))])),file=sys.stderr,flush=True)
            # Reuse every original acceptance bound. Only replace the two
            # interval differences for the supervised label, never the engine.
            left=replace(b,values=dict(b.values,wire=np.zeros_like(dw),shared_wire=np.zeros_like(dz)))
            right=replace(end,values=dict(end.values,wire=whole,shared_wire=overlap))
            y,m,d=targets(left,right,x)
        else:
            dw,dz=d["wire"],d["shared_wire"]
        match(b.values["wire"]+whole,end.values["wire"],"interval witness total")
        match(b.values["shared_wire"]+overlap,end.values["shared_wire"],"interval witness shared")''')

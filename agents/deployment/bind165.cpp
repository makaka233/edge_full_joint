// First-order bridge. All combinatorics, normalizers, draws and scores
// are provided by the unchanged REBUILD164 kernel.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "joint164.hpp"
#define REBUILD25_ACCEPTANCE
#define REBUILD29_ACCEPTANCE
#define REBUILD30_ACCEPTANCE
#define REBUILD47_CAPACITY
#define REBUILD51_OPEN
#define REBUILD58
#define REBUILD60
#define REBUILD61
#define REBUILD110
#define REBUILD111
#include "../../simulation/native/resource_profile.hpp"



namespace py=pybind11;
using namespace joint164;
using Two=std::array<V,2>;
Geometry full(const resource30::Profile& prof){
    std::vector<Group> groups={{{2,4},{}},{{16,18},{}},{{20,22},{}},{{22,24},{}},
                               {{8,232},{}},{{8,296},{}},{{8,328},{}}};
    for(int i=0;i<model::STAGE_COUNT;i++)for(auto& g:groups)
        if(g.cost.ram==model::STAGE_RAM[i] && g.cost.disk==model::STAGE_SSD[i])
            g.stages.push_back(i);
    std::vector<Cap> caps;I first;
    for(int j=0;j<32;j++)caps.push_back({int(prof.ram[j]),int(prof.ssd[j])});
    for(Cap c:std::vector<Cap>{{40,640},{40,640},{32,384},{32,384},{24,640}}){
        for(int j=0;j<32;j++)if(caps[j].ram==c.ram && caps[j].disk==c.disk &&
            std::find(first.begin(),first.end(),j)==first.end()){first.push_back(j);break;}
    }
    return Geometry(groups,caps,first);
}

Geometry setup(unsigned seed,bool tiny){
    if(tiny)return Geometry({{{1,2},{0,1}},{{2,1},{2}}},{{3,4},{3,4},{4,4}},{1});
    resource30::Profile p;p.reset(seed);return full(p);
}
Rows unpack(const V& a,Rows shape){
    size_t at=0;
    for(auto& row:shape)for(double& x:row)x=a.at(at++);
    require(at==a.size(),"extra residual scores");
    return shape;
}
V pack(const Rows& rows){
    V a;for(const auto& row:rows)a.insert(a.end(),row.begin(),row.end());return a;
}

// A seed is not a portable specification of a shuffled resource frame.
Geometry from_frame(const V& frame){
    require(frame.size()==157,"live resource frame length");
    resource30::Profile prof;
    for(int j=0;j<32;j++){
        double r=frame[32+j],s=frame[64+j];
        require(r>0 && s>0 && r<=10000 && s<=10000 &&
                r==std::floor(r) && s==std::floor(s),"invalid capacity");
        prof.ram[j]=r;prof.ssd[j]=s;
    }
    return full(prof);
}

struct Kernel {
    unsigned seed;
    bool toy;
    Geometry g;
    V initial;
    explicit Kernel(const V& frame):seed(0),toy(false),g(from_frame(frame)),initial(frame){}
    Kernel(unsigned s,bool tiny):seed(s),toy(tiny),g(setup(s,tiny)){}
    py::dict catalog() const {
        py::dict d;
        std::vector<I> groups,need(g.stages),capacity;
        std::vector<std::vector<I>> options;
        for(const auto& group:g.gs){
            groups.push_back(group.stages);
            for(int i:group.stages)need[i]={group.cost.ram,group.cost.disk};
        }
        for(int j=0;j<g.n;j++){
            capacity.push_back({g.caps[j].ram,g.caps[j].disk});
            options.emplace_back();
            for(int k:g.options[j])options.back().push_back(g.digits[k]);
        }
        d["groups"]=groups;d["need"]=need;d["caps"]=capacity;d["options"]=options;
        d["subsets"]=g.subsets;
        Rows stages(g.stages),nodes(g.n);
        std::vector<Rows> path;
        V bw;
        if(toy){
            stages={{0,0,2,1,2,1},{0,1,2,2,1,1},{1,0,1,1,1,2}};
            nodes={{2},{3},{4}};bw=V(6,1.);
            path.assign(3,Rows(3,V(6)));int e=0;
            for(int i=0;i<3;i++)for(int j=0;j<3;j++)if(i!=j)path[i][j][e++]=1;
        }else{
            resource30::Profile p;
            if(initial.empty())p.reset(seed);
            auto& a=p.frames.back();
            if(!initial.empty()){
                std::copy_n(initial.begin(),32,a.cpu.begin());
                std::copy_n(initial.begin()+112,22,a.work.begin());
                std::copy_n(initial.begin()+134,22,a.input.begin());
            }
            for(int s=0;s<model::SERVICE_COUNT;s++)for(int k=0;k<model::LEN[s];k++){
                int i=model::STAGES[model::START[s]+k];
                stages[i]={double(s),double(k),double(model::LEN[s]),a.work[i],a.input[i],model::OUTPUT[i]};
            }
            path.assign(32,Rows(32,V(104)));
            for(int j=0;j<32;j++){
                nodes[j]={a.cpu[j]};
                for(int k=0;k<32;k++)for(int h=0;h<model::ROUTE_L[j][k];h++)
                    path[j][k].at(model::ROUTE[j][k][h])+=1.;
            }
            for(int e=0;e<104;e++)bw.push_back(model::BANDWIDTH[e]);
        }
        d["stages"]=stages;d["nodes"]=nodes;d["routes"]=path;d["bandwidth"]=bw;
        return d;
    }
    // Read-only sufficients in exactly the same centered gauge as the DP.
    py::tuple statistics(const I& y,const V& a,const V& psi,const V& phi) const {
        require(int(y.size())==g.n,"Y length");
        for(int j=0;j<g.n;j++)
            require(y[j]>=0 && size_t(y[j])<g.options[j].size(),"Y option");
        Positions pos(g,a);
        Resource p(g,pos.resource(unpack(psi,g.shape())));
        Identity q(g,y,pos.identity(y,unpack(phi,identity_shape(g,y))));
        return py::make_tuple(p.logp(y),
            py::make_tuple(p.lz,pack(p.f),pack(p.marg)),
            py::make_tuple(q.lz,pack(q.f),pack(q.marg)));
    }
    py::tuple support(const I& y,bool include_resource) const {
        require(int(y.size())==g.n,"Y length");
        for(int j=0;j<g.n;j++)
            require(y[j]>=0 && size_t(y[j])<g.options[j].size(),"Y option");
        return py::make_tuple(include_resource ? Resource(g,g.shape()).lz : 0.,
                              Identity(g,y,identity_shape(g,y)).lz);
    }
    py::dict call(Pair gate,const Two& a,const Two& psi,py::function identity,
                  py::object action,uint64_t draw_seed,bool inference) const {
        std::array<Positions,2> pos{Positions(g,a[0]),Positions(g,a[1])};
        auto rf=[&](int z){return pos[z].resource(unpack(psi[z],g.shape()));};
        auto id=[&](int z,const I& y){
            V phi=identity(z,y).cast<V>();
            return pos[z].identity(y,unpack(phi,identity_shape(g,y)));
        };
        std::mt19937_64 rng(draw_seed);
        py::dict out;
        if(inference){
            require(action.is_none(),"cannot supply a matrix to inference");
            out["x"]=infer(g,gate,rf,id,rng);
            return out;
        }
        Joint m(g,gate,{rf(0),rf(1)});
        Record r;
        if(action.is_none())r=m.sample(rng,id);
        else r=m.evaluate(action.cast<Matrix>(),id);
        require(r.valid(),"matrix outside support");
        out["x"]=r.x;out["y"]=r.y;out["b"]=r.b;out["logs"]=V{r.lx,r.ly,r.lb};
        out["entropy"]=m.entropy(r);out["xi"]=r.xi;out["gamma"]=r.gamma;
        // Keep only sufficient adjoints, never the large native DP state.
        py::list jac;
        for(auto w:std::array<Pair,3>{{{1,1},{1,0},{0,1}}}){
            auto v=m.vjp(r,w[0],w[1]);
            Two da,df,du;
            for(int z=0;z<2;z++){
                da[z]=pos[z].vjp(r.y,v.resource[z],v.identity[z]);
                df[z]=pack(v.resource[z]);du[z]=pack(v.identity[z]);
            }
            jac.append(py::make_tuple(v.gate,da,df,du));
        }
        out["jac"]=jac;
        return out;
    }
};

PYBIND11_MODULE(_joint165,m){
    py::class_<Kernel>(m,"Kernel")
        .def(py::init<const V&>()).def(py::init<unsigned,bool>()).def("catalog",&Kernel::catalog).def("call",&Kernel::call)
        .def("statistics",&Kernel::statistics).def("support",&Kernel::support);
}

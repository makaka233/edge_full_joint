// Native independent oracle + first-order checks. No Actor, DDS or simulator calls.
#include "../agents/deployment/joint164.hpp"
#include <chrono>
#if defined(__linux__)
#include <sys/resource.h>
#endif
#include <iostream>
#include <iomanip>
#include <map>
#include <string>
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
#include "../simulation/native/resource_profile.hpp"

using namespace joint164;
using std::cout;
using RNG=std::mt19937_64;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start){
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
void near(double x,double y,double eps,const char *msg) {
    if(!(std::abs(x-y)<=eps)){
        std::cerr<<std::setprecision(17)<<msg<<" "<<x<<" != "<<y<<"\n";
        throw std::runtime_error(msg);
    }
}
template<class FN> void rejects(FN fn){
    try {fn();}catch(const std::invalid_argument&){return;}
    throw std::runtime_error("expected rejection");
}
Geometry full(unsigned seed){
    resource30::Profile prof;prof.reset(seed);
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
void physical(const Geometry& g,const Matrix& x){
    require(x.size()==704,"full layout size");
    int ram[32]={},disk[32]={};
    for(int i=0;i<22;i++){
        int sum=0;
        for(int j=0;j<32;j++){
            int b=x[i*32+j];require(b<2,"nonbinary");
            sum+=b;ram[j]+=int(model::STAGE_RAM[i])*b;disk[j]+=int(model::STAGE_SSD[i])*b;
        }
        require(sum>0,"uncovered stage");
    }
    for(int j=0;j<32;j++)require(ram[j]<=g.caps[j].ram&&disk[j]<=g.caps[j].disk,"overflow");
}
// Smooth deterministic fixture. t=0 and amplitude=0 means exactly uniform local logits.
struct Input {
    const Geometry& g;
    double t=0, amplitude=0, phase=0;
    double at(int z,int row,int k,bool id) const {
        return .13*row+.71*k+.9*z+.07*id+phase;
    }
    Pair gate()const{return {amplitude*.21+t*.41,-amplitude*.12-t*.26};}
    Rows rowset(int z,const I& y,bool id,bool tangent=false)const{
        Rows r=id?identity_shape(g,y):g.shape();
        for(int j=0;j<int(r.size());j++)for(int k=0;k<int(r[j].size());k++){
            double v=at(z,j,k,id);
            double b=id?.43*g.counts(y,(j+1)%g.n)[0]:0.;
            r[j][k]=tangent ? std::cos(2.31*v+b) :
                     amplitude*std::sin(v+b)+t*std::cos(2.31*v+b);
        }
        return r;
    }
    Heads resources()const{return {rowset(0,{},false),rowset(1,{},false)};}
    Rows operator()(int z,const I& y)const{return rowset(z,y,true);}
    double dot(const Grad& gr,const I& y)const{
        double sum=.41*gr.gate[0]-.26*gr.gate[1];
        for(int z=0;z<2;z++)for(int k=0;k<2;k++){
            auto tangent=rowset(z,y,k,true);auto& a=k?gr.identity[z]:gr.resource[z];
            for(int j=0;j<int(a.size());j++){
                near(std::accumulate(a[j].begin(),a[j].end(),0.),0.,1e-8,"shift gradient");
                sum+=std::inner_product(a[j].begin(),a[j].end(),tangent[j].begin(),0.);
            }
        }
        return sum;
    }
};
struct Cell {Matrix x; I y,b; Pair e{},u{}; double p=0;};
struct Totals {double J=0,H=0,HY=0,HB=0,pg=0,dH=0,dY=0,dB=0;};
Totals exhaustive(const Input& in,bool diag,RNG& rng){
    const auto& g=in.g;
    Joint joint(g,in.gate(),in.resources());
    std::map<I,std::vector<Cell>> sets;
    int count=0;
    // All binary matrices, independent integer legality check.
    for(int word=0;word<512;word++){
        Matrix x(9);bool ok=true;I y(3),b(6);
        for(int i=0;i<9;i++)x[i]=(word>>i)&1;
        for(int i=0;i<3;i++)if(!(x[3*i]+x[3*i+1]+x[3*i+2]))ok=false;
        for(int j=0;j<3;j++){
            int n=x[j]+x[3+j],l=x[6+j];
            if(n+2*l>3+(j==2)||2*n+l>4)ok=false;
            int code=n+3*l;
            y[j]=int(std::find(g.options[j].begin(),g.options[j].end(),code)-g.options[j].begin());
            b[j]=n==1?x[3+j]:0;
        }
        if(!ok){require(!joint.evaluate(x,in).valid(),"illegal positive mass");continue;}
        Cell a{x,y,b};count++;
        for(int z=0;z<2;z++){
            auto f=in.rowset(z,y,false),u=in(z,y);
            for(int j=0;j<3;j++){
                a.e[z]+=f[j][y[j]];
                a.u[z]+=u[j][b[j]]+u[j+3][0];
            }
        }
        sets[y].push_back(a);
    }
    require(count==174&&sets.size()==70,"oracle sizes");
    Pair norm{},weights=in.gate();
    double den=std::exp(weights[0])+std::exp(weights[1]);
    for(auto& item:sets)for(int z=0;z<2;z++)norm[z]+=std::exp(item.second.front().e[z]);
    Totals out;double mass=0,alternative=0,pgCentered=0,meanScore=0,err=0;
    std::map<Matrix,double> prob;
    for(auto& item:sets){
        Pair bnorm{};double py=0,conditional=0;
        for(auto& a:item.second)for(int z=0;z<2;z++)bnorm[z]+=std::exp(a.u[z]);
        for(auto& a:item.second){
            for(int z=0;z<2;z++)a.p+=std::exp(weights[z]+a.e[z]+a.u[z])/(den*norm[z]*bnorm[z]);
            py+=a.p;
        }
        out.HY-=py*std::log(py);
        for(auto& a:item.second){
            auto r=joint.evaluate(a.x,in);double p=a.p;
            require(r.valid()&&r.y==a.y&&r.b==a.b,"encoding");
            err=std::max(err,std::abs(r.lx-std::log(p)));
            near(r.ly,std::log(py),1e-11,"resource oracle");
            near(r.lb,std::log(p/py),1e-11,"identity oracle");
            prob[a.x]=p;
            double s=in.dot(joint.vjp(r),a.y),sy=in.dot(joint.vjp(r,1,0),a.y);
            double sb=in.dot(joint.vjp(r,0,1),a.y);
            near(s,sy+sb,1e-11,"score split");
            double reward=std::accumulate(a.x.begin(),a.x.end(),0.)+.77*a.x[1]*a.x[7]-.37*a.x[5];
            out.J+=p*reward;out.pg+=p*s*reward;mass+=p;meanScore+=p*s;
            pgCentered+=p*((reward-4.2)*sy+(reward-.25*a.y[1])*sb);
            conditional+=p*sb;
            out.H-=p*std::log(p);out.HB-=p*std::log(p/py);
            out.dH+=p*in.dot(joint.entropy_score(r),r.y);
            out.dY-=p*sy*r.ly;out.dB-=p*s*r.lb;
            alternative+=p*joint.entropy(r)[0];
        }
        near(conditional/py,0.,1e-11,"conditional baseline");
    }
    near(err,0,1e-11,"matrix oracle");near(meanScore,0,1e-11,"mean score");
    near(out.pg,pgCentered,1e-10,"baseline invariance");
    near(out.H,out.HY+out.HB,1e-11,"chain rule");near(alternative,out.H,1e-11,"mixture entropy");
    near(mass,1,1e-12,"total probability");
    if(diag){
        std::map<Matrix,int> hist;constexpr int draws=40000;
        for(int i=0;i<draws;i++)hist[joint.sample(rng,in).x]++;
        double tv=0,chi=0;
        for(auto& v:prob){double e=draws*v.second,d=hist[v.first]-e;tv+=std::abs(d)/(2*draws);chi+=d*d/e;}
        require(chi<340 && tv<.06,"sampling disagrees with enumeration");
        cout<<"toy legal="<<count<<" Y="<<sets.size()<<" mass="<<mass<<" max_log_err="<<err
            <<" H="<<out.H<<" score_mean="<<meanScore<<" sample_n="<<draws
            <<" total_variation="<<tv<<" chi2="<<chi<<"\n";
    }
    return out;
}
// Frozen v1.0 counterexample. The incorrect score intentionally drops
// the resource posterior term from d log q(B|Y).
double counterexample(const Geometry& g,double t,bool check){
    auto side=[&](int z){
        double sign=2*z-1;
        V a(9);
        for(int j=0;j<3;j++){
            a[j]=t*(j==0)+.12*j+.42*sign*(j-1);a[3+j]=-.2+.25*sign*j;
        }
        return Positions(g,a);
    };
    std::array<Positions,2> pos{side(0),side(1)};
    Heads f{g.shape(),g.shape()};
    for(int z=0;z<2;z++){
        for(int j=0;j<3;j++)for(int k=0;k<int(f[z][j].size());k++){
            auto& d=g.digits[g.options[j][k]];
            f[z][j][k]=.16*(j+1)*d[0]*d[1]-.25*d[0]+.39*(2*z-1)*d[1];
        }
        f[z]=pos[z].resource(std::move(f[z]));
    }
    auto id=[&](int z,const I& y){
        Rows phi=identity_shape(g,y);
        for(int j=0;j<3;j++)for(int k=0;k<int(phi[j].size());k++)
            phi[j][k]=.37*(g.subsets[0][g.counts(y,j)[0]][k]&1)*g.counts(y,(j+1)%3)[1];
        return pos[z].identity(y,std::move(phi));
    };
    Joint joint(g,{std::log(.57),std::log(.43)},std::move(f));
    struct Item {Record r;double G;};
    std::vector<Item> items;std::map<I,double> base;
    double J=0,pgY=0,pgB=0,wrong=0;
    for(int w=0;w<512;w++){
        Matrix x(9);for(int i=0;i<9;i++)x[i]=(w>>i)&1;
        auto r=joint.evaluate(x,id);if(!r.valid())continue;
        double G=std::accumulate(x.begin(),x.end(),0)+.9*x[0]*x[7]-.85*x[4]*x[8]+.4*(x[0]!=x[4]);
        J+=std::exp(r.lx)*G;
        if(check){base[r.y]+=std::exp(r.lb)*G;items.push_back({std::move(r),G});}
    }
    if(!check)return J;
    for(auto& a:items){
        auto& r=a.r;
        Grad dy=joint.vjp(r,1,0),db=joint.vjp(r,0,1);
        double p=std::exp(r.lx);
        for(int z=0;z<2;z++){
            auto dt=[&](const Grad& v){return pos[z].vjp(r.y,v.resource[z],v.identity[z])[0];};
            pgY+=p*(a.G-J)*dt(dy);pgB+=p*(a.G-base.at(r.y))*dt(db);
            db.resource[z]=g.shape();
            wrong+=p*(a.G-base.at(r.y))*dt(db);
        }
    }
    double eps=1e-5;
    double fd=(counterexample(g,t+eps,false)-counterexample(g,t-eps,false))/(2*eps);
    cout<<"toy frozen PG_Y="<<pgY<<" PG_B="<<pgB<<" total="<<pgY+pgB<<" FD="<<fd
        <<" wrong="<<pgY+wrong<<" error="<<std::abs(pgY+pgB-fd)<<"\n";
    near(pgY,.167260942793,1e-9,"v1 resource");near(pgB,.045394293996,1e-9,"v1 identity");
    near(pgY+wrong,.213998103145,1e-9,"negative control");near(pgY+pgB,fd,2e-8,"v1 policy derivative");
    return J;
}

void toy(RNG& rng){
    Geometry g({{{1,2},{0,1}},{{2,1},{2}}},{{3,4},{3,4},{4,4}},{1});
    auto flat=exhaustive({g},false,rng);near(flat.H,5.021797343737833,1e-11,"uniform H");
    near(flat.HY,std::log(70.),1e-11,"uniform HY");
    Input test{g,.13,.8};double e=1e-5;
    auto a=exhaustive(test,true,rng);test.t+=e;auto b=exhaustive(test,false,rng);
    test.t-=2*e;auto c=exhaustive(test,false,rng);
    auto diff=[e](double p,double q,double s){
        double d=std::abs((p-q)/(2*e)-s);near(d,0,2e-8,"toy derivative");return d;
    };
    double pg=diff(b.J,c.J,a.pg),dh=diff(b.H,c.H,a.dH),dy=diff(b.HY,c.HY,a.dY),db=diff(b.HB,c.HB,a.dB);
    cout<<"toy uniform_H="<<flat.H<<" grad_errors J="<<pg<<" H="<<dh<<" HY="<<dy<<" HB="<<db<<"\n";
    // Extreme finite scores and impossible coverage.
    counterexample(g,.27,true);
    Input zero{g};
    Heads large=zero.resources();
    for(auto& comp:large)for(auto& row:comp)row.back()=-180.;
    Joint extreme(g,{-480,0},large);
    auto rec=extreme.sample(rng,zero);
    require(extreme.res[0].logarithmic&&rec.gamma[0]>0&&rec.gamma[0]<1e-200,"extreme regime");
    near(extreme.evaluate(rec.x,zero).lx,rec.lx,1e-10,"extreme replay");
    near(zero.dot(extreme.vjp(rec),rec.y),zero.dot(extreme.vjp(rec),rec.y),0,"extreme VJP");
    Joint other(g,zero.gate(),zero.resources());
    // Same resource law. Only the first component assigns tiny probability
    // to the observed identity. Its resource score must survive cancellation.
    Matrix rare={1,0,0,0,1,0,0,0,1};
    auto odds=[&](int z,const I& y){
        auto u=identity_shape(g,y);u[0][0]=z==0?-100.:100.;return u;
    };
    auto tiny=other.evaluate(rare,odds);
    require(tiny.gamma[0]>0 && tiny.gamma[0]<1e-40,"rare posterior");
    auto dv=other.vjp(tiny);
    double scaled=dv.resource[0][0][tiny.y[0]]/tiny.gamma[0];
    near(scaled,1.-other.res[0].marg[0][tiny.y[0]],2e-13,"tiny posterior adjoint");
    near(dv.identity[1][0][0]/tiny.gamma[0],1.,2e-13,"near-certain selected score");
    cout<<"toy rare_posterior="<<tiny.gamma[0]<<" scaled_resource_score="<<scaled<<"\n";
    rejects([&]{other.vjp(rec);});rejects([&]{other.entropy(rec);});
    require(other.res[0].logp({0,0,0})==neg && other.res[0].logp({0,-1,0})==neg,"Y rejection");
    Identity cond(g,rec.y,zero(0,rec.y));
    auto badB=rec.b;badB[0]=99;require(cond.logp(badB)==neg,"B rejection");
    auto bad=g.shape();bad[0][0]=neg;rejects([&]{Resource fail(g,bad);});
    bad[0][0]=std::numeric_limits<double>::quiet_NaN();rejects([&]{Resource fail(g,bad);});
    bad[0][0]=-1200;rejects([&]{Resource fail(g,bad);});
    Geometry singleton({{{1,1},{0}}},{{1,1},{0,0}},{0});
    Input single{singleton};Joint only(singleton,single.gate(),single.resources());
    auto one=only.sample(rng,single);
    near(one.lx,0,1e-14,"singleton");near(only.entropy(one)[0],0,1e-14,"singleton H");
    require(one.x==Matrix({1,0}),"unique assignment");
    Geometry impossible({{{2,2},{0,1}}},{{2,2}},{});rejects([&]{Resource fail(impossible,impossible.shape());});
}

struct Stats{
    double sum=0,sq=0;int n=0;
    void add(double v){require(std::isfinite(v),"nonfinite sample");sum+=v;sq+=v*v;n++;}
    double mean()const{return sum/n;}
    double se()const{return std::sqrt(std::max(0.,sq/n-mean()*mean())/(n-1));}
};
double choose(int n,int k){
    if(k>n)return 0.;
    double v=1.;for(int i=0;i<k;i++)v*=double(n-i)/(i+1);return v;
}
double count_B(const Geometry& g,const I& y){
    double log_count=0;
    for(int a=0;a<int(g.m.size());a++){
        long double n=0;
        for(int k=0;k<=g.m[a];k++){
            long double t=choose(g.m[a],k);
            for(int j=0;j<g.n;j++)t*=choose(g.m[a]-k,g.counts(y,j)[a]);
            n+=(k%2?-t:t);
        }
        require(n>0,"identity inclusion exclusion");log_count+=std::log(n);
    }
    return log_count;
}
void witnesses(const Geometry& g,const Joint& flat,const Input& zero){
    I hosts, blocked(704), hits(704);
    for(int j=0;j<32;j++)if(g.caps[j].disk>=328)hosts.push_back(j);
    require(hosts.size()==23,"universal hosts");
    int checked=0,forbidden=0;
    auto audit=[&](const Matrix& x,int K){
        physical(g,x);
        require(std::accumulate(x.begin(),x.end(),0)==K && flat.evaluate(x,zero).valid(),"support witness");
        ++checked;
        for(int p=0;p<704;p++)hits[p]+=x[p];
    };
    Matrix x(704);
    for(int t=0;t<23;t++){
        x.assign(704,0);
        for(int i=0;i<22;i++)x[32*i+hosts[(i+t)%23]]=1;
        audit(x,22);
    }
    for(int j=0;j<32;j++)if(g.caps[j].disk<328)for(int i=0;i<22;i++){
        int p=32*i+j;x[p]=1;
        if(model::STAGE_RAM[i]<=g.caps[j].ram && model::STAGE_SSD[i]<=g.caps[j].disk)audit(x,23);
        else {require(!flat.evaluate(x,zero).valid(),"forced zero accepted");blocked[p]=1;++forbidden;}
        x[p]=0;
    }
    require(forbidden==45,"forced-zero count");
    for(int p=0;p<704;p++)require(hits[p]<checked && (hits[p]>0)==(!blocked[p]),"bit support");
    int upper=0;
    for(const auto& opts:g.options){
        int best=0;
        for(int id:opts){
            const I& c=g.digits[id];
            best=std::max(best,std::accumulate(c.begin(),c.end(),0)+c[1]+c[2]+2*c[3]);
        }
        upper+=best;
    }
    require(upper==235 && upper-g.m[1]-g.m[2]-2*g.m[3]==225,"K upper bound");
    x.assign(704,0);I cursor(7);int r26=0,r40=0,large=0;
    for(int j=0;j<32;j++){
        auto put=[&](int h){int i=g.gs[h].stages[cursor[h]++%g.m[h]];x[32*i+j]=1;};
        int r=g.caps[j].ram;bool special=r==26 && r26++==0;
        for(int a=0;a<(special?5:6);a++)put(0);
        if(special)put(1);
        else if(r==32)put(2);
        else if(r==36 || (r==40 && r40++==0)){put(1);put(4);}
        else if(r==40)put(3);
        else if(g.caps[j].disk==256)put(4);
        else put(large++<8?5:6);
    }
    require(cursor==I({191,3,3,2,10,8,8}),"maximum layout");
    int K=225;audit(x,K);
    for(int i=0;i<22;i++){
        bool keep=false;
        for(int j=0;j<32;j++)if(x[32*i+j]){
            if(!keep){keep=true;continue;}
            x[32*i+j]=0;audit(x,--K);
        }
    }
    require(K==22,"K range");
    cout<<"704 support mutable="<<704-forbidden<<" forced_zero="<<forbidden<<" K=22..225 legal_witnesses="<<checked<<"\n";
}

// Analytic *conditional* mixture oracle at full size. The production law
// still has its full support. The event E = {Y0,Y1} is only for this test.
void orbit(const Geometry& g,const Joint& flat){
    I hosts;
    for(int j=0;j<32;j++)if(g.caps[j].disk>=328)hosts.push_back(j);
    int j=hosts.at(17),row=3*32+hosts.at(6);
    auto make=[&](int a,int b){
        Matrix x(704);int off=0;
        for(int h=1;h<7;h++)for(int i=0;i<g.m[h];i++){
            int s=g.gs[h].stages[h==3?(i^b):i];
            x[32*s+hosts[off++]]=1;
        }
        for(int s:g.gs[0].stages){
            x[32*s+hosts[16]]=1;x[32*s+j]=a;
        }
        physical(g,x);return x;
    };
    auto logit=[](double p){return std::log(p/(1-p));};
    Pair alpha{.35,.65},pa{.2,.8},gate{};
    double pb[2][2]={{.1,.7},{.6,.3}};
    Heads f{g.shape(),g.shape()};
    require(g.options[j][6]==6,"six lights index");
    for(int z=0;z<2;z++){
        f[z][j][6]=logit(pa[z]);
        // Single tilted column: Z_z/Z_uniform = 1 + marginal*(odds-1).
        double ratio=1+flat.res[0].marg[j][6]*std::expm1(f[z][j][6]);
        gate[z]=std::log(alpha[z]*ratio*(1-pa[z]));
    }
    auto id=[&](int z,const I& y){
        auto u=identity_shape(g,y);int a=g.counts(y,j)[0]==6;
        u[row][1]=logit(pb[z][a]);return u;
    };
    Joint model(g,gate,f);
    double le=addlog(model.evaluate(make(0,0),id).ly,model.evaluate(make(1,0),id).ly);
    const double ref[2][2]={{.304,.106},{.385,.205}};
    double mass=0,H=0,HY=0,dH=0,deriv=0,err=0,alt=0;
    auto h=[](double p){return -p*std::log(p);};
    for(int z=0;z<2;z++)alt+=h(alpha[z])+alpha[z]*(h(pa[z])+h(1-pa[z]));
    for(int a=0;a<2;a++)for(int b=0;b<2;b++){
        auto r=model.evaluate(make(a,b),id);
        double p=2592*std::exp(r.lx-le),s=model.vjp(r).gate[1]-(alpha[1]-r.alpha[1]);
        err=std::max(err,std::abs(p-ref[a][b]));
        mass+=p;deriv+=p*s;H-=p*(r.lx-le);HY-=p*(r.ly-le);dH-=p*s*(1+r.lx-le);
        for(int z=0;z<2;z++)alt+=p*(r.xi[z]*r.conditional_H[z]-h(r.gamma[z]));
    }
    near(err,0,2e-12,"orbit cell");near(mass,1,2e-12,"orbit mass");
    near(H,9.152423641826761,1e-11,"orbit H");near(alt,H,1e-11,"orbit decomposition");
    near(HY,.6768585467349507,1e-11,"orbit HY");near(deriv,0,1e-11,"orbit score");
    near(dH,-.008317968732308445,1e-11,"orbit entropy gradient");
    cout<<"704 conditional_oracle size=10368 max_cell_err="<<err<<" H="<<H<<" HY="<<HY
        <<" HB="<<H-HY<<" dH_gate1="<<dH<<" abs_err_H="<<std::abs(H-9.152423641826761)<<"\n";
}

// Propagate through the shared position logits (704 entries per component).
// All test residuals are held fixed. No network optimization is performed.
void position_checks(const Geometry& g,const Matrix& x){
    Input f{g,.12,.23};
    std::array<V,2> a{V(704),V(704)},da{};
    for(int z=0;z<2;z++)for(int i=0;i<704;i++)a[z][i]=.12*std::sin(.718*i+2*z);
    auto run=[&](const std::array<V,2>& in,bool grad){
        std::array<Positions,2> pos{Positions(g,in[0]),Positions(g,in[1])};
        auto ff=f.resources();
        for(int z=0;z<2;z++)ff[z]=pos[z].resource(std::move(ff[z]));
        Joint m(g,f.gate(),std::move(ff));
        auto r=m.evaluate(x,[&](int z,const I& y){return pos[z].identity(y,f(z,y));});
        if(grad){
            Grad score=m.vjp(r);
            for(int z=0;z<2;z++){
                da[z]=pos[z].vjp(r.y,score.resource[z],score.identity[z]);
                for(int i=0;i<704;i++){
                    require(std::isfinite(da[z][i]),"position score finite");
                    if(model::STAGE_SSD[i/32]>g.caps[i%32].disk)
                        near(da[z][i],0.,0.,"gradient on impossible bit");
                }
            }
            // Check each shared position coordinate at the exact incoming
            // adjoints. This tests the local pullback separately from the DP.
            auto contract=[](const Rows& v,const Rows& w){
                double total=0;
                for(int i=0;i<int(v.size());i++)
                    total+=std::inner_product(v[i].begin(),v[i].end(),w[i].begin(),0.);
                return total;
            };
            double worst=0;
            for(int z=0;z<2;z++){
                V v=a[z];
                auto objective=[&](){
                    Positions p(g,v);
                    return contract(p.resource(g.shape()),score.resource[z])
                          +contract(p.identity(r.y,identity_shape(g,r.y)),score.identity[z]);
                };
                for(int i=0;i<704;i++){
                    v[i]=a[z][i]+1.e-5;double hi=objective();
                    v[i]=a[z][i]-1.e-5;double lo=objective();
                    v[i]=a[z][i];
                    double e=std::abs(da[z][i]-(hi-lo)/2.e-5);
                    near(e,0.,1.e-8,"position coordinate");worst=std::max(worst,e);
                }
            }
            cout<<"704 local_position_coordinates=1408 max_abs_err="<<worst<<"\n";
        }
        return r.lx;
    };
    run(a,true);
    double maxerr=0,eps=1e-5;RNG rng(7182);
    for(int d=0;d<6;d++){
        auto plus=a,minus=a;double v=0;
        for(int z=0;z<2;z++)for(int i=0;i<704;i++){
            double delta=(rng()&1)?1.:-1.;
            plus[z][i]+=eps*delta;minus[z][i]-=eps*delta;v+=da[z][i]*delta;
        }
        double diff=std::abs(v-(run(plus,false)-run(minus,false))/(2*eps));
        near(diff,0.,3e-7,"position chain rule");maxerr=std::max(maxerr,diff);
    }
    cout<<"704 shared_position_VJP logits=1408 directions=6 max_abs_err="<<maxerr<<"\n";
}

// Full table suffix recursion in physical column order, no split, no
// state pruning. Compare the normalizer and every local score adjoint.
// Reconstruct transitions from counts independently of Geometry::next.
void reference(const Geometry& g,const Resource& r){
    std::vector<I> trans(g.D);
    for(const I& opts:g.options)for(int id:opts)if(trans[id].empty()){
        auto& tr=trans[id];tr.resize(g.D);
        for(int d=0;d<g.D;d++){
            int stride=1;
            for(int h=0;h<int(g.m.size());h++){
                int rem=(d/stride)%(g.m[h]+1)-(id/stride)%(g.m[h]+1);
                if(rem>0)tr[d]+=rem*stride;
                stride*=1+g.m[h];
            }
            require(tr[d]==g.next[id][d],"transition table");
        }
    }
    Rows suffix(g.n+1,V(g.D));
    suffix[g.n][0]=1;
    for(int j=g.n-1;j>=0;j--)for(int k=0;k<int(g.options[j].size());k++){
        const I& tr=trans[g.options[j][k]];double w=std::exp(r.f[j][k]);
        for(int d=0;d<g.D;d++)suffix[j][d]+=w*suffix[j+1][tr[d]];
    }
    double Z=suffix[0].back(),maxerr=0;
    V prefix(g.D);prefix.back()=1;int entries=0;
    for(int j=0;j<g.n;j++){
        V next(g.D);
        for(int k=0;k<int(g.options[j].size());k++){
            const I& tr=trans[g.options[j][k]];double w=std::exp(r.f[j][k]),p=0;
            for(int d=0;d<g.D;d++){
                next[tr[d]]+=prefix[d]*w;
                p+=prefix[d]*w*suffix[j+1][tr[d]];
            }
            maxerr=std::max(maxerr,std::abs(p/Z-r.marg[j][k]));++entries;
        }
        prefix.swap(next);
    }
    near(std::log(Z),r.lz,2e-11,"dense recurrence Z");
    near(maxerr,0.,2e-11,"dense recurrence marginal");require(entries==1980,"local option count");
    cout<<"704 dense_reference entries="<<entries<<" abs_logZ_err="<<std::abs(std::log(Z)-r.lz)
        <<" max_marginal_err="<<maxerr<<"\n";
}
void permutation(const Geometry& g,const Joint& source,const Record& base,const Input& f){
    auto caps=g.caps;std::reverse(caps.begin(),caps.end());
    I left;for(int j:g.left.columns)left.push_back(g.n-1-j);
    Geometry alt(g.gs,caps,left);
    auto rows=[&](Rows r){
        for(int i=0;i<int(r.size());i+=g.n)std::reverse(r.begin()+i,r.begin()+i+g.n);
        return r;
    };
    auto ff=f.resources();for(auto& z:ff)z=rows(std::move(z));
    Joint target(alt,f.gate(),std::move(ff));Matrix x=base.x;
    for(int i=0;i<g.stages;i++)std::reverse(x.begin()+i*g.n,x.begin()+(i+1)*g.n);
    physical(alt,x);
    auto rr=target.evaluate(x,[&](int z,I y){
        std::reverse(y.begin(),y.end());return rows(f(z,y));
    });
    near(base.lx,rr.lx,2e-10,"node permutation logpi");
    auto a=source.vjp(base),b=target.vjp(rr);
    double worst=0;int checked=0;
    auto compare=[&](const Rows& v,const Rows& w){
        for(int j=0;j<int(v.size());j++)for(int k=0;k<int(v[j].size());k++){
            double d=std::abs(v[j][k]-w.at(j).at(k));near(d,0.,2e-10,"node permutation VJP");
            worst=std::max(worst,d);++checked;
        }
    };
    for(int z=0;z<2;z++){
        near(a.gate[z],b.gate[z],2e-10,"permuted gate");
        compare(a.resource[z],rows(b.resource[z]));compare(a.identity[z],rows(b.identity[z]));
    }
    cout<<"704 permutation logits="<<checked<<" max_grad_err="<<worst
        <<" logpi_err="<<std::abs(base.lx-rr.lx)<<"\n";
}

void full_checks(const Geometry& g,int n,RNG& rng){
    require(g.stages==22&&g.n==32&&g.D==16128,"wrong catalogue");
    require(g.left.ops+g.right.ops==15702454,"wrong transition count");
    Input zero{g};
    {
        Joint flat(g,zero.gate(),zero.resources());
        witnesses(g,flat,zero);orbit(g,flat);
        double mean=0;
        for(int j=0;j<g.n;j++)for(int k=0;k<int(g.options[j].size());k++){
            auto& d=g.digits[g.options[j][k]];
            mean+=std::accumulate(d.begin(),d.end(),0)*flat.res[0].marg[j][k];
        }
        near(mean,108.523284348365,2e-9,"reference mean");
        near(flat.res[0].H,124.452907298004,2e-9,"reference entropy");
        for(int i=0;i<32;i++){
            auto r=flat.sample(rng,zero);physical(g,r.x);
            near(-r.lb,count_B(g,r.y),1e-9,"identity count oracle");
            near(flat.vjp(r).gate[0],0.,1e-10,"same component");
        }
        Matrix bad(704);require(!flat.evaluate(bad,zero).valid(),"missing accepted");
        bad.assign(704,1);require(!flat.evaluate(bad,zero).valid(),"overflow accepted");
        bad[0]=2;require(!flat.evaluate(bad,zero).valid(),"binary accepted");
        cout<<"704 zero HY="<<flat.res[0].H<<" E_K="<<mean<<" identity_count_oracles=32\n";
    }
    Input f{g,.12,.23};Joint model(g,f.gate(),f.resources());
    auto base=model.sample(rng,f);physical(g,base.x);
    RNG audit_rng(89241);
    double replay_error=0;
    for(int i=0;i<12;i++){
        auto twin=audit_rng;
        Matrix x=infer(g,f.gate(),[&](int z){return f.rowset(z,{},false);},f,audit_rng);
        physical(g,x);
        auto a=model.sample(twin,f);
        require(x==a.x && twin==audit_rng,"inference and joint RNG mismatch");
        replay_error=std::max(replay_error,std::abs(a.lx-model.evaluate(x,f).lx));
    }
    near(replay_error,0.,1e-11,"fast replay");
    cout<<"704 inference_joint_identical=12 max_logpi_err="<<replay_error<<"\n";
    position_checks(g,base.x);
    reference(g,model.res[0]);reference(g,model.res[1]);
    permutation(g,model,base,f);
    // Partition invariance and log semiring versus the fast path.
    {
        Geometry alternate(g.gs,g.caps,{});
        Resource other(alternate,f.rowset(0,{},false));
        near(other.logp(base.y),model.res[0].logp(base.y),1e-9,"split Z");
        Resource logtest(g,f.rowset(0,{},false),true);
        near(logtest.logp(base.y),model.res[0].logp(base.y),1e-9,"log Z");
        for(int j=0;j<g.n;j++)for(int k=0;k<int(g.options[j].size());k++){
            near(other.marg[j][k],model.res[0].marg[j][k],2e-10,"split marginal");
            near(logtest.marg[j][k],model.res[0].marg[j][k],2e-10,"log marginal");
        }
    }
    double e=1e-5;
    auto fixed=[&](double h){
        Input k=f;k.t+=h;Joint alt(g,k.gate(),k.resources());return alt.evaluate(base.x,k);
    };
    auto plus=fixed(e),minus=fixed(-e);
    auto err=[&](double wy,double wb){
        double d=std::abs(f.dot(model.vjp(base,wy,wb),base.y)
                 -(wy*(plus.ly-minus.ly)+wb*(plus.lb-minus.lb))/(2*e));
        near(d,0.,1e-7,"704 score derivative");return d;
    };
    double dx=err(1,1),dy=err(1,0),db=err(0,1);
    cout<<"704 VJP central_abs_err X="<<dx<<" Y="<<dy<<" B="<<db
        <<" logpi="<<base.lx<<" logY="<<base.ly<<" logB="<<base.lb<<"\n";
    Stats hx,hy,hb,ex,ey,eb,diff,grad,kcount;
    for(int i=0;i<n;i++){
        auto r=model.sample(rng,f);physical(g,r.x);
        auto a=r.surprise(),b=model.entropy(r);
        near(a[0],a[1]+a[2],1e-10,"path entropy");
        near(b[0],b[1]+b[2],1e-10,"decomposed entropy");
        hx.add(a[0]);hy.add(a[1]);hb.add(a[2]);ex.add(b[0]);ey.add(b[1]);eb.add(b[2]);
        diff.add(a[0]-b[0]);kcount.add(std::accumulate(r.x.begin(),r.x.end(),0));
        grad.add(f.dot(model.vjp(r),r.y));
        {
            auto replay=model.evaluate(r.x,f);
            replay_error=std::max(replay_error,std::abs(r.lx-replay.lx));
            near(r.lx,replay.lx,1e-10,"replayed logpi");near(r.ly,replay.ly,1e-10,"replayed logY");
        }
    }
    cout<<"704 draws="<<n<<" legal="<<n<<" replay_max_err="<<replay_error<<" mean_K="<<kcount.mean()
        <<" direct H="<<hx.mean()<<" SE="<<hx.se()<<" HY="<<hy.mean()<<" HB="<<hb.mean()
        <<" decomposed H="<<ex.mean()<<" SE="<<ex.se()<<" HY="<<ey.mean()<<" HB="<<eb.mean()
        <<" paired_diff="<<diff.mean()<<" paired_SE="<<diff.se()
        <<" mean_score="<<grad.mean()<<" score_SE="<<grad.se()<<"\n";
    require(std::abs(diff.mean())<=6*diff.se()+1e-8,"entropy MC check");
    require(std::abs(grad.mean())<=6*grad.se()+1e-8,"mean score check");
}
volatile double sink164=0;
template<class Fn> void bench(const char* name,int repeats,Fn fn){
    V times;double all=0;
    for(int i=-2;i<repeats;i++){
        auto t=Clock::now();double a=fn(i);double ms=elapsed(t);
        sink164+=a;if(i>=0){times.push_back(ms);all+=ms;}
    }
    cout<<"raw_ms "<<name;
    for(double v:times)cout<<" "<<v;
    cout<<"\n";
    std::sort(times.begin(),times.end());
    auto q=[&](double p){return times[size_t(std::ceil(p*repeats))-1];};
    cout<<"bench "<<name<<" n="<<repeats<<" p50_ms="<<q(.5)<<" p95_ms="<<q(.95)
        <<" mean_ms="<<all/repeats<<" per_second="<<1000*repeats/all<<"\n";
}
void bench_full(const Geometry& g,int n,RNG& rng){
    Input f{g,.12,.23};
    std::array<V,2> a{V(704),V(704)};
    bench("infer_fresh_one_component",n,[&](int i){
        f.phase=.024*i;
        auto x=infer(g,f.gate(),[&](int z){return f.rowset(z,{},false);},f,rng);
        physical(g,x);return double(std::accumulate(x.begin(),x.end(),0));
    });
    bench("fresh_two_component_sample_entropy_vjp",n,[&](int i){
        f.phase=.024*i;
        Joint model(g,f.gate(),f.resources());auto r=model.sample(rng,f);
        physical(g,r.x);
        return r.lx+model.entropy(r)[0]+model.vjp(r).resource[0][0][0];
    });
    bench("fresh_positions_to_sample_entropy_and_back",n,[&](int i){
        f.phase=.024*i;
        for(int z=0;z<2;z++)for(int k=0;k<704;k++)a[z][k]=.12*std::sin(.718*k+2*z+f.phase);
        std::array<Positions,2> pos{Positions(g,a[0]),Positions(g,a[1])};
        auto ff=f.resources();
        for(int z=0;z<2;z++)ff[z]=pos[z].resource(std::move(ff[z]));
        Joint m(g,f.gate(),std::move(ff));
        auto v=m.sample(rng,[&](int z,const I& y){return pos[z].identity(y,f(z,y));});
        physical(g,v.x);
        Grad dv=m.vjp(v);
        double total=v.lx+m.entropy(v)[0];
        for(int z=0;z<2;z++){
            auto u=pos[z].vjp(v.y,dv.resource[z],dv.identity[z]);
            total+=std::inner_product(u.begin(),u.end(),u.begin(),0.);
        }
        return total;
    });
    Joint model(g,f.gate(),f.resources());
    bench("cached_Y_tables_sample_entropy_vjp",n*8,[&](int){
        auto r=model.sample(rng,f);physical(g,r.x);
        return r.lx+model.entropy(r)[0]+model.vjp(r).resource[0][0][0];
    });
}
int main(int argc,char** argv){
    try{
        require(argc==4,"usage: check seed draws repeats");
        auto seed=unsigned(std::stoul(argv[1]));int n=std::stoi(argv[2]),r=std::stoi(argv[3]);
        require(n>=128&&r>=1&&r<=100000,"draws>=128 and 1..100000 repeats");
        cout<<std::setprecision(12)<<std::unitbuf<<"REBUILD164 seed="<<seed<<" C++="<<__cplusplus<<"\n";
        RNG rng(seed);toy(rng);
        auto t=Clock::now();auto g=full(seed);
        cout<<"geometry_ms="<<elapsed(t)<<" D="<<g.D<<" forward_edges="<<g.left.ops+g.right.ops<<"\n";
        full_checks(g,n,rng);
        bench_full(g,r,rng);
#if defined(__linux__)
        struct rusage ru{};
        if(getrusage(RUSAGE_SELF,&ru)==0)cout<<"whole_test_peak_RSS_KiB="<<ru.ru_maxrss<<"\n";
#endif
        cout<<"PASS REBUILD164 kernel only, no training. checksum="<<sink164<<"\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}

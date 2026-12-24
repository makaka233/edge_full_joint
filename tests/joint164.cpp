// Native independent oracle + first-order checks. No Actor, DDS or simulator calls.
#include "../agents/deployment/joint164.hpp"
#include <chrono>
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
    Input far{g,0,900};Joint extreme(g,far.gate(),far.resources());
    require(extreme.res[0].logarithmic && extreme.sample(rng,far).valid(),"extreme regime");
    auto bad=g.shape();bad[0][0]=neg;rejects([&]{Resource fail(g,bad);});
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
void full_checks(const Geometry& g,int n,RNG& rng){
    require(g.stages==22&&g.n==32&&g.D==16128,"wrong catalogue");
    require(g.left.ops+g.right.ops==15702454,"wrong transition count");
    Input zero{g};
    {
        Joint flat(g,zero.gate(),zero.resources());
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
        if(i<64){
            auto replay=model.evaluate(r.x,f);
            near(r.lx,replay.lx,1e-10,"replayed logpi");near(r.ly,replay.ly,1e-10,"replayed logY");
        }
    }
    cout<<"704 draws="<<n<<" legal="<<n<<" mean_K="<<kcount.mean()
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
    std::sort(times.begin(),times.end());
    auto q=[&](double p){return times[size_t(std::ceil(p*repeats))-1];};
    cout<<"bench "<<name<<" n="<<repeats<<" p50_ms="<<q(.5)<<" p95_ms="<<q(.95)
        <<" mean_ms="<<all/repeats<<" per_second="<<1000*repeats/all<<"\n";
}
void bench_full(const Geometry& g,int n,RNG& rng){
    Input f{g,.12,.23};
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
        cout<<"PASS REBUILD164 kernel only, no training. checksum="<<sink164<<"\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}

#pragma once
// REBUILD164. Conditional log potentials in, one binary matrix and exact
// first-order scores out. No simulator, optimizer, trained parameters or repair.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace joint164 {
using V = std::vector<double>;
using I = std::vector<int>;
using Matrix = std::vector<unsigned char>; // stage-major
using Rows = std::vector<V>;
using Index = uint16_t;
struct Cap { int ram, disk; };
struct Group { Cap cost; I stages; };
inline void require(bool ok, const char *msg) {
    if (!ok) throw std::invalid_argument(msg);
}
inline constexpr double neg = -std::numeric_limits<double>::infinity();
inline double addlog(double a, double b) {
    if (a < b) std::swap(a,b);
    return b==neg ? a : a+std::log1p(std::exp(b-a));
}
inline double positive_exp(double x) {
    if(x==neg)return 0.; // structural zero
    double v=std::exp(x);
    require(std::isfinite(v)&&v>0.,"positive probability outside FP64 range");
    return v;
}
inline double center(V& v) {
    require(!v.empty(),"empty logits");
    for (double x:v) require(std::isfinite(x),"nonfinite logits");
    double mx=*std::max_element(v.begin(),v.end());
    for (double& x:v) {
        x-=mx;
        require(std::isfinite(x) && x>=-1.e7,"logit range outside validated domain");
    }
    return - *std::min_element(v.begin(),v.end());
}
inline int bits(unsigned u) {
    int n=0;
    for (;u;u&=u-1) ++n;
    return n;
}
inline int draw(const V& logw, std::mt19937_64& rng, double& logp) {
    // Exponential race on log weights. No summing a tiny tail into a CDF.
    double best=neg,z=neg;
    int k=-1;
    for(int i=0;i<(int)logw.size();++i) {
        if(logw[i]==neg) continue;
        require(std::isfinite(logw[i]),"bad transition mass");
        z=addlog(z,logw[i]);
        // Refill the upper tail to avoid capping the Gumbel at ~37.
        // Each leading all-ones block scales 1-U by 2^-52.
        uint64_t block=rng()>>12;
        int filled=0;
        while(block==((uint64_t(1)<<52)-1)){++filled;block=rng()>>12;}
        double u=(double(block)+0.5)*0x1p-52;
        double noise=filled ? filled*(52.*std::log(2.))-std::log1p(-u)
                            : -std::log(-std::log(u));
        double v=logw[i]+noise;
        if (v>best) {best=v;k=i;}
    }
    require(k>=0,"dead end");
    logp+=logw[k]-z;
    return k;
}
struct Plan {
    I columns;
    std::vector<std::vector<Index>> active;
    uint64_t ops=0;
};
struct Geometry {
    std::vector<Group> gs;
    std::vector<Cap> caps;
    int n,stages=0,D=1;
    I m;
    std::vector<I> digits, options;
    std::vector<std::vector<Index>> next;
    std::vector<std::vector<I>> subsets; // [group][k] -> bitmasks
    Plan left,right;
    Geometry(std::vector<Group> g,std::vector<Cap> c,I first)
        :gs(std::move(g)),caps(std::move(c)),n(int(caps.size())) {
        require(n>0 && n<=32 && !gs.empty(),"node count or groups");
        for (const auto& a:gs) {
            int k=int(a.stages.size());
            require(k>=1 && k<=6 && a.cost.ram>0 && a.cost.disk>0,"stage class");
            stages+=k; m.push_back(k); D*=k+1;
            require(D<=65535,"deficit table too large");
            std::vector<I> row(k+1);
            for(int mask=0;mask<(1<<k);mask++) row[bits(mask)].push_back(mask);
            subsets.push_back(std::move(row));
        }
        I seen(stages);
        for(const auto& a:gs)for(int i:a.stages)
            require(i>=0 && i<stages && !seen[i]++,"stage partition");
        digits.assign(D,I(m.size())); options.resize(n);
        next.resize(D);
        for(int a=0;a<D;a++) {
            int t=a; int64_t ram=0,disk=0;
            for(int h=0;h<(int)m.size();h++) {
                int k=t%(m[h]+1); t/=m[h]+1;
                digits[a][h]=k;
                ram+=int64_t(k)*gs[h].cost.ram; disk+=int64_t(k)*gs[h].cost.disk;
            }
            for(int j=0;j<n;j++) {
                if(ram>caps[j].ram || disk>caps[j].disk) continue;
                options[j].push_back(a);
                if(next[a].empty())next[a].resize(D);
            }
        }
        for(int a=0;a<D;a++) if(!next[a].empty())
            for(int d=0;d<D;d++) {
                int k=0;
                for(int h=int(m.size())-1;h>=0;h--)
                    k=k*(1+m[h])+std::max(0,digits[d][h]-digits[a][h]);
                next[a][d]=Index(k);
            }
        seen.assign(n,0);
        for(int j:first) require(j>=0 && j<n && !seen[j]++,"partition");
        I rest;
        for(int j=0;j<n;j++)if(!seen[j])rest.push_back(j);
        std::stable_sort(rest.begin(),rest.end(),[&](int a,int b){
            return options[a].size()>options[b].size();
        });
        left=plan(first);right=plan(rest);
    }
    Plan plan(const I& cols) const {
        Plan p; p.columns=cols;
        std::vector<Index> active{Index(D-1)};
        for(int j:cols) {
            require(j>=0 && j<n && !options[j].empty(),"negative capacity");
            p.active.push_back(active);
            p.ops+=active.size()*options[j].size();
            if(int(active.size())==D)continue;
            std::vector<unsigned char> mark(D);
            for(int a:options[j]) for(auto d:active) mark[next[a][d]]=1;
            active.clear();
            for(int d=0;d<D;d++)if(mark[d])active.push_back(Index(d));
        }
        return p;
    }
    Rows shape() const {
        Rows v;for(const I& k:options)v.emplace_back(k.size(),0.);
        return v;
    }
    // Y is the vector of column-local option indices, in physical node order.
    const I& counts(const I& y,int j) const {return digits.at(options.at(j).at(y.at(j)));}
    bool legal(const I& y) const {
        if(int(y.size())!=n)return false;
        int d=D-1;
        for(int j=0;j<n;j++){
            if(y[j]<0||y[j]>=int(options[j].size()))return false;
            d=next[options[j][y[j]]][d];
        }
        return d==0;
    }
    bool decode(const Matrix& x,I& y,std::vector<I>& masks) const {
        if(int(x.size())!=n*stages)return false;
        for(int i=0;i<stages;i++) {
            int k=0;
            for(int j=0;j<n;j++) {if(x[i*n+j]>1)return false;k+=x[i*n+j];}
            if(!k)return false;
        }
        masks.assign(m.size(),I(n));y.resize(n);
        for(int j=0;j<n;j++) {
            int a=0;
            for(int h=int(m.size())-1;h>=0;h--) {
                for(int i=0;i<m[h];i++)masks[h][j]|=int(x[gs[h].stages[i]*n+j])<<i;
                a=a*(1+m[h])+bits(masks[h][j]);
            }
            const I& col=options[j];
            auto it=std::lower_bound(col.begin(),col.end(),a);
            if(it==col.end()||*it!=a)return false;
            y[j]=int(it-col.begin());
        }
        return true;
    }
};

// DP uses positive masses in the normal regime. For large score ranges,
// switch the entire component to log semiring (same combinatorial support).
template<bool Log> struct Ring {
    static constexpr double zero=Log?neg:0., one=Log?0.:1.;
    static double plus(double a,double b){if constexpr(Log)return addlog(a,b);else return a+b;}
    static double prod(double a,double b){if constexpr(Log)return a+b;else return a*b;}
    static double value(double a){if constexpr(Log)return a;else return a==0?neg:std::log(a);}
    static double weight(double a){if constexpr(Log)return a;else return std::exp(a);}
};

struct Resource {
    const Geometry& g;
    Rows f,marg,prefixL,prefixR,tailR;
    double lz=0,H=0;
    bool logarithmic;
    Resource(const Geometry& geo,Rows logits,bool force_log=false)
        :Resource(geo,std::move(logits),force_log,false){}
    static I draw_only(const Geometry& g,Rows table,std::mt19937_64& rng){
        return Resource(g,std::move(table),false,true).sample(rng);
    }
private:
    Resource(const Geometry& geo,Rows logits,bool force_log,bool sample_only)
         :g(geo),f(std::move(logits)) {
        require(int(f.size())==g.n,"resource row count");
        double span=0;
        for(int j=0;j<g.n;j++){
            require(f[j].size()==g.options[j].size(),"resource option count");
            span+=center(f[j]);
        }
        logarithmic=force_log||span>500;
        if(sample_only && !logarithmic){
            // For inference the left prefix and right backward messages suffice.
            // No right forward table or marginal pass is needed.
            V terminal=forward<false>(g.left,prefixL);
            lz=backward<false,false>(g.right,prefixR,std::move(terminal),&tailR);
            require(std::isfinite(lz),"empty coverage or invalid normalizer");
            for(auto& v:prefixL)v=cumulative<false>(std::move(v));
        }else{
            marg=g.shape();
            if(logarithmic)build<true>();else build<false>();
        }
    }
    template<bool L> V cumulative(V x) const {
        using S=Ring<L>;
        int w=1;
        for(int size:g.m) {
            int step=w*(size+1);
            for(int k=0;k<g.D;k+=step)for(int i=k+w;i<k+step;i++)
                x[i]=S::plus(x[i],x[i-w]);
            w=step;
        }
        // complement of a mixed-radix index d is D-1-d
        std::reverse(x.begin(),x.end());return x;
    }
    template<bool L> V forward(const Plan& p,Rows& hist) {
        using S=Ring<L>;
        hist.assign(p.columns.size()+1,V(g.D,S::zero));
        hist[0].back()=S::one;
        for(int k=0;k<int(p.columns.size());k++) {
            int j=p.columns[k];const V& a=hist[k];V& b=hist[k+1];
            for(int h=0;h<int(f[j].size());h++) {
                auto& tr=g.next[g.options[j][h]];
                double w=S::weight(f[j][h]);
                for(auto i:p.active[k]) {
                    auto l=tr[i]; b[l]=S::plus(b[l],S::prod(w,a[i]));
                }
            }
        }
        return cumulative<L>(hist.back());
    }
    template<bool L,bool Marg=true> double backward(const Plan& p,const Rows& hist,V terminal,Rows* keep) {
        using S=Ring<L>;
        if(keep)keep->resize(p.columns.size()+1);
        for(int k=int(p.columns.size())-1;k>=0;k--){
            int j=p.columns[k];
            V b(g.D,S::zero);
            for(int h=0;h<int(f[j].size());h++) {
                auto& tr=g.next[g.options[j][h]];
                double w=S::weight(f[j][h]),mass=S::zero;
                for(auto i:p.active[k]) {
                    double v=S::prod(w,terminal[tr[i]]);
                    b[i]=S::plus(b[i],v);
                    if constexpr(Marg)mass=S::plus(mass,S::prod(hist[k][i],v));
                }
                if constexpr(Marg)marg[j][h]=positive_exp(S::value(mass)-lz);
            }
            if(keep)(*keep)[k+1]=std::move(terminal);
            terminal=std::move(b);
        }
        return S::value(terminal.back());
    }
    template<bool L> void build() {
        using S=Ring<L>;
        V a=forward<L>(g.left,prefixL),b=forward<L>(g.right,prefixR);
        double z=S::zero;
        for(int i=0;i<g.D;i++)z=S::plus(z,S::prod(a[i],prefixR.back()[i]));
        lz=S::value(z);
        require(std::isfinite(lz),"empty coverage or invalid normalizer");
        double r=backward<L>(g.right,prefixR,std::move(a),&tailR);
        double l=backward<L>(g.left,prefixL,std::move(b),nullptr);
        require(std::abs(r-lz)<1e-6 && std::abs(l-lz)<1e-6,"inconsistent partition");
        H=lz;
        for(int j=0;j<g.n;j++){
            double mass=0;
            for(int k=0;k<int(f[j].size());k++){
                H-=marg[j][k]*f[j][k];mass+=marg[j][k];
            }
            require(std::abs(mass-1)<1e-6,"bad resource marginal");
        }
        prefixR.clear();
        for(auto& v:prefixL)v=cumulative<L>(std::move(v));
    }
public:
    double logp(const I& y) const {
        double lp=-lz;
        if(!g.legal(y))return neg;
        for(int j=0;j<g.n;j++)lp+=f[j].at(y[j]);
        return lp;
    }
    I sample(std::mt19937_64& rng) const {
        int d=g.D-1;I y(g.n);double path=0;
        auto one=[&](int j,const V& tail){
            V v=f[j];
            for(int k=0;k<int(v.size());k++){
                double q=tail[g.next[g.options[j][k]][d]];
                v[k]+=logarithmic?q:Ring<false>::value(q);
            }
            y[j]=draw(v,rng,path);
            d=g.next[g.options[j][y[j]]][d];
        };
        for(int k=0;k<int(g.right.columns.size());k++)one(g.right.columns[k],tailR[k+1]);
        for(int k=int(g.left.columns.size())-1;k>=0;k--)one(g.left.columns[k],prefixL[k]);
        require(!d && std::abs(path-logp(y))<1e-6,"bad resource path");return y;
    }
};

// Identity row h*n+j uses masks of size Y_hj, increasing bitmask order.
// The row scores can depend on the entire Y but not other sampled masks.
inline Rows identity_shape(const Geometry& g,const I& y){
    require(g.legal(y),"infeasible resource counts");
    Rows out;
    for(int h=0;h<int(g.m.size());h++)for(int j=0;j<g.n;j++)
        out.emplace_back(g.subsets[h][g.counts(y,j)[h]].size(),0.);
    return out;
}
struct Identity {
    const Geometry& g;
    I y;
    Rows f,marg;
    std::vector<Rows> tail;
    double lz=0,H=0;
    const I& opts(int h,int j) const {return g.subsets[h][g.counts(y,j)[h]];}
    Identity(const Geometry& geo,I counts,Rows logits)
         :g(geo),y(std::move(counts)),f(std::move(logits)),marg(identity_shape(g,y)) {
        require(f.size()==marg.size(),"identity rows");
        for(int t=0;t<int(f.size());t++){
            require(f[t].size()==marg[t].size(),"identity row shape");
            center(f[t]);
        }
        for(int h=0;h<int(g.m.size());h++){
            int d=1<<g.m[h];
            Rows b(g.n+1,V(d,neg));
            b[g.n][0]=0;
            for(int j=g.n-1;j>=0;j--){
                int t=h*g.n+j;const I& masks=opts(h,j);
                for(int k=0;k<int(masks.size());k++)for(int i=0;i<d;i++)
                    b[j][i]=addlog(b[j][i],f[t][k]+b[j+1][i&~masks[k]]);
            }
            double z=b[0].back();
            require(std::isfinite(z),"infeasible identity");
            lz+=z;H+=z;
            V pref(d,neg);pref.back()=0;
            for(int j=0;j<g.n;j++){
                int t=h*g.n+j;const I& masks=opts(h,j);V a(d,neg);double total=0;
                for(int k=0;k<int(masks.size());k++){
                    double q=neg;
                    for(int i=0;i<d;i++)if(pref[i]!=neg){
                        int l=i&~masks[k]; double v=pref[i]+f[t][k];
                        a[l]=addlog(a[l],v);q=addlog(q,v+b[j+1][l]);
                    }
                    marg[t][k]=positive_exp(q-z);
                    total+=marg[t][k];H-=marg[t][k]*f[t][k];
                }
                require(std::abs(total-1)<1e-6,"bad identity marginal");
                pref.swap(a);
            }
            tail.push_back(std::move(b));
        }
    }
    I encode(const std::vector<I>& masks) const {
        I out;
        for(int h=0;h<int(g.m.size());h++)for(int j=0;j<g.n;j++){
            auto& o=opts(h,j);
            auto it=std::find(o.begin(),o.end(),masks.at(h).at(j));
            require(it!=o.end(),"mask mismatched to Y");
            out.push_back(int(it-o.begin()));
        }
        return out;
    }
    double logp(const I& b) const {
        double lp=-lz;
        if(b.size()!=f.size())return neg;
        for(int h=0;h<int(g.m.size());h++){
            int missing=(1<<g.m[h])-1;
            for(int j=0;j<g.n;j++){
                int t=h*g.n+j;
                if(b[t]<0||b[t]>=int(f[t].size()))return neg;
                missing&=~opts(h,j)[b[t]];
                lp+=f[t][b[t]];
            }
            if(missing)return neg;
        }
        return lp;
    }
    Matrix sample(std::mt19937_64& rng) const {
        Matrix x(g.n*g.stages);I b;double path=0;
        for(int h=0;h<int(g.m.size());h++){
            int d=(1<<g.m[h])-1;
            for(int j=0;j<g.n;j++){
                const auto& o=opts(h,j);
                V v=f[h*g.n+j];
                for(int k=0;k<int(o.size());k++)v[k]+=tail[h][j+1][d&~o[k]];
                int k=draw(v,rng,path);
                b.push_back(k);d&=~o[k];
                for(int i=0;i<g.m[h];i++)x[g.gs[h].stages[i]*g.n+j]=(o[k]>>i)&1;
            }
            require(!d,"missing stage");
        }
        require(std::abs(path-logp(b))<1e-6,"bad identity path");return x;
    }
};
// Shared position scores a feed both levels. Residual scores Psi/phi arrive
// in the same ragged layout consumed by Resource and Identity. The two
// returning adjoints of those residuals are already stored in Grad.
struct Positions {
    const Geometry& g;
    Rows subsets,means; // row = group*n+j, subset indexed by the raw mask
    Positions(const Geometry& geo,const V& a):g(geo){
        require(int(a.size())==g.n*g.stages,"position dimensions");
        for(double x:a)require(std::isfinite(x)&&std::abs(x)<=1e7,"invalid position score");
        for(int h=0;h<int(g.m.size());h++)for(int j=0;j<g.n;j++){
            V scores(1<<g.m[h]),avg(g.m[h]+1);
            for(int k=0;k<=g.m[h];k++){
                double z=neg;
                for(int mask:g.subsets[h][k]){
                    for(int i=0;i<g.m[h];i++)if(mask&(1<<i))
                        scores[mask]+=a[g.gs[h].stages[i]*g.n+j];
                    z=addlog(z,scores[mask]);
                }
                avg[k]=z-std::log(double(g.subsets[h][k].size()));
            }
            subsets.push_back(std::move(scores));means.push_back(std::move(avg));
        }
    }
    Rows resource(Rows psi) const {
        require(int(psi.size())==g.n,"psi rows");
        for(int j=0;j<g.n;j++){
            require(psi[j].size()==g.options[j].size(),"psi columns");
            for(int k=0;k<int(psi[j].size());k++){
                const I& a=g.digits[g.options[j][k]];
                for(int h=0;h<int(g.m.size());h++)psi[j][k]+=means[h*g.n+j][a[h]];
            }
        }
        return psi;
    }
    Rows identity(const I& y,Rows phi) const {
        require(phi.size()==means.size()&&g.legal(y),"phi rows or Y");
        for(int t=0;t<int(phi.size());t++){
            int h=t/g.n;
            const I& opts=g.subsets[h][g.counts(y,t%g.n)[h]];
            require(phi[t].size()==opts.size(),"phi masks");
            for(int k=0;k<int(opts.size());k++)phi[t][k]+=subsets[t][opts[k]];
        }
        return phi;
    }
    V vjp(const I& y,const Rows& df,const Rows& du) const {
        require(int(df.size())==g.n&&du.size()==means.size()&&g.legal(y),"position adjoints");
        V da(g.n*g.stages);
        for(int j=0;j<g.n;j++){
            require(df[j].size()==g.options[j].size(),"df columns");
            for(int h=0;h<int(g.m.size());h++){
                int t=h*g.n+j,chosen=g.counts(y,j)[h];
                V dl(g.m[h]+1);
                for(int k=0;k<int(df[j].size());k++)
                    dl[g.digits[g.options[j][k]][h]]+=df[j][k];
                require(du[t].size()==g.subsets[h][chosen].size(),"du masks");
                for(int k=1;k<=g.m[h];k++){
                    const I& opts=g.subsets[h][k];
                    double logsum=means[t][k]+std::log(double(opts.size()));
                    for(int l=0;l<int(opts.size());l++){
                        int mask=opts[l];
                        double w=dl[k]==0 ? 0. : dl[k]*positive_exp(subsets[t][mask]-logsum);
                        if(k==chosen)w+=du[t][l];
                        for(int i=0;i<g.m[h];i++)if(mask&(1<<i))
                            da[g.gs[h].stages[i]*g.n+j]+=w;
                    }
                }
            }
        }
        return da;
    }
};
using Pair=std::array<double,2>;
using Heads=std::array<Rows,2>;
inline Pair logs(Pair a){
    V v{a[0],a[1]};center(v);
    double z=addlog(v[0],v[1]);return {v[0]-z,v[1]-z};
}
inline Pair probabilities(Pair a){
    auto l=logs(a);return {positive_exp(l[0]),positive_exp(l[1])};
}
// Each evaluation owns its sufficient statistics, not a graph of DP states.
struct Grad { Pair gate{}; Heads resource,identity; };
struct Record {
    std::shared_ptr<const int> version;
    Matrix x;
    I y,b;
    double ly=neg,lx=neg,lb=neg;
    Pair alpha{},xi{},gamma{},conditional_H{};
    Heads identity_marg;
    bool valid() const {return std::isfinite(lx);}
    // direct H(X), H(Y), H(B|Y) Monte Carlo contributions in nats
    std::array<double,3> surprise() const {return {-lx,-ly,-lb};}
};
inline void fill_score(Rows& score,const Rows& marg,const I& indices,double scale) {
    require(indices.size()==marg.size(),"score shape");
    score=marg;
    for(int j=0;j<int(score.size());j++){
        // Recover 1-p_selected from the other cells when p_selected rounds to 1.
        double rest=0;
        for(int k=0;k<int(score[j].size());k++)if(k!=indices[j]){
            rest+=score[j][k];score[j][k]*=-scale;
        }
        score[j].at(indices[j])=scale*rest;
    }
}
struct Joint {
    const Geometry& g;
    const std::shared_ptr<const int> version=std::make_shared<const int>(0);
    const Pair la;
    const std::array<Resource,2> res;
    Joint(const Geometry& geo, Pair gate, Heads f, bool force_log=false)
        :g(geo),la(logs(gate)),res{{Resource(g,std::move(f[0]),force_log),
                                    Resource(g,std::move(f[1]),force_log)}}{}
    // callback(z, y) supplies the conditional identity logits for this invocation.
    template<class Fn> Record evaluate(const Matrix& x, const Fn& scores) const {
        Record r;r.version=version;r.x=x;std::vector<I> masks;
        if(!g.decode(x,r.y,masks))return r;
        Pair a{},c{};
        for(int z=0;z<2;z++){
            Identity q(g,r.y,scores(z,r.y));
            if(z==0)r.b=q.encode(masks);
            a[z]=la[z]+res[z].logp(r.y);
            c[z]=a[z]+q.logp(r.b);
            r.conditional_H[z]=q.H;
            r.identity_marg[z]=std::move(q.marg);
        }
        r.ly=addlog(a[0],a[1]);r.lx=addlog(c[0],c[1]);r.lb=r.lx-r.ly;
        r.alpha=probabilities(la);r.xi=probabilities(a);r.gamma=probabilities(c);
        require(r.valid()&&r.ly<1e-6&&r.lb<1e-6,"invalid mixture");return r;
    }
    // Draw once. The selected identity table is built once and reused.
    template<class Fn> Record sample(std::mt19937_64& rng,const Fn& scores) const {
        Record r;r.version=version;double gate_path=0;
        int chosen=draw({la[0],la[1]},rng,gate_path);
        r.y=res[chosen].sample(rng);
        Pair a{},c{};
        for(int i=0;i<2;i++){
            int z=chosen^i;
            Identity q(g,r.y,scores(z,r.y));
            if(i==0){
                r.x=q.sample(rng);
                I check;std::vector<I> masks;
                require(g.decode(r.x,check,masks)&&r.y==check,"sample audit");
                r.b=q.encode(masks);
            }
            a[z]=la[z]+res[z].logp(r.y);c[z]=a[z]+q.logp(r.b);
            r.conditional_H[z]=q.H;r.identity_marg[z]=std::move(q.marg);
        }
        r.ly=addlog(a[0],a[1]);r.lx=addlog(c[0],c[1]);r.lb=r.lx-r.ly;
        r.alpha=probabilities(la);r.xi=probabilities(a);r.gamma=probabilities(c);
        require(r.valid()&&r.ly<1e-6&&r.lb<1e-6,"invalid sample");return r;
    }
    // VJP for wy*log p(Y) + wb*log q(B|Y). With (1,1) this is d log pi.
    // Use the same immutable Joint instance that created this record.
    Grad vjp(const Record& r,double wy=1,double wb=1) const {
        require(r.version==version&&r.valid()&&std::isfinite(wy)&&std::isfinite(wb),"invalid VJP");
        Grad out;
        // Use the smaller probabilities to evaluate each binary difference.
        auto delta=[](Pair a,Pair b){
            return a[0]+b[0]<=a[1]+b[1] ? a[0]-b[0] : b[1]-a[1];
        };
        double post=delta(r.gamma,r.xi);
        double d=wy==wb ? wb*delta(r.gamma,r.alpha)
                        : wy*delta(r.xi,r.alpha)+wb*post;
        out.gate={d,-d};
        for(int z=0;z<2;z++){
            // Do not form xi+(gamma-xi) when gamma is many orders smaller.
            double v=wy==wb ? wb*r.gamma[z] :
                     std::abs(wy-wb)<std::abs(wy)
                      ? (wy-wb)*r.xi[z]+wb*r.gamma[z]
                      : wy*r.xi[z]+wb*(z==0?post:-post);
            fill_score(out.resource[z],res[z].marg,r.y,v);
            fill_score(out.identity[z],r.identity_marg[z],r.b,wb*r.gamma[z]);
        }
        return out;
    }
    // Unbiased on-policy estimate of d H(X) with x held fixed in the score.
    Grad entropy_score(const Record& r) const {return vjp(r,-1-r.lx,-1-r.lx);}
    // H(X)=H(Z)+E_z H(Y|z)+E_Y sum xi H(B|Y,z)-E_X H(Z|X).
    // The companion estimator for H(Y) uses xi instead of gamma.
    std::array<double,3> entropy(const Record& r) const {
        require(r.version==version&&r.valid(),"invalid entropy record");
        auto h=[](double p){return p==0?0.:-p*std::log(p);};
        double x=0,y=0;
        for(int z=0;z<2;z++){
            double v=h(r.alpha[z])+r.alpha[z]*res[z].H;
            x+=v+r.xi[z]*r.conditional_H[z]-h(r.gamma[z]);
            y+=v-h(r.xi[z]);
        }
        return {x,y,x-y};
    }
};
// Minimal inference path: does not evaluate the other component.
template<class FF,class FB>
inline Matrix infer(const Geometry& g,Pair gate,const FF& resource,const FB& identity,
                    std::mt19937_64& rng){
    auto a=logs(gate);double lp=0;
    int z=draw({a[0],a[1]},rng,lp);
    I y=Resource::draw_only(g,resource(z),rng);
    Matrix x=Identity(g,y,identity(z,y)).sample(rng);
    I test;std::vector<I> masks;
    require(g.decode(x,test,masks)&&test==y,"inference audit");return x;
}
} // namespace joint164

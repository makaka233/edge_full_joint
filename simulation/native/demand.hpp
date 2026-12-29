#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>
#ifdef AGENTD174
#include <sstream>
#include <type_traits>
#endif

// Exogenous Poisson opportunities, independent of placement and completion.
// Only an idle source generates a request at an opportunity (environment.hpp).
namespace demand {
#ifdef AGENTD174
struct DemandSnapshot174;
#endif
constexpr double hour = 3600.0;
constexpr int population[] = {1400, 1000, 800, 300};
constexpr double preference[4][5] = {
    {.31,.22,.17,.13,.17}, {.16,.20,.14,.34,.16},
    {.13,.15,.34,.12,.26}, {.13,.26,.12,.10,.39}
};
constexpr double human_wait=14.;
constexpr double device_rate[] = {1./8,1./6,1./16};
constexpr double max_activity=.33;
constexpr double device_min[] = {.65, .65, .90};
constexpr double device_max[] = {1.50, 1.50, 1.10};
// Device counts per even/odd access point in each region.
constexpr int devices[4][2][3] = {
    {{3,1,9}, {3,0,9}}, {{4,0,8}, {4,1,8}},
    {{7,2,6}, {7,1,7}}, {{3,9,5}, {3,10,5}}
};

struct Random {
    std::mt19937_64 engine;
    explicit Random(uint64_t seed) : engine(seed) {}
    double unit() {
        // Open interval, including after rounding to double.
        return ((engine() >> 12) + .5) * 0x1p-52;
    }
    int index(int count) {
        if (count<=0) throw std::logic_error("empty source set");
        return std::uniform_int_distribution<int>(0,count-1)(engine);
    }
    double wait(double mean) { return -std::log(unit())*mean; }
    double normal() { return std::normal_distribution<double>{}(engine); }
};

inline double ramp(double elapsed, double duration) {
    if (elapsed<0) return 0;
    return duration==0 ? 1 : std::min(1.,elapsed/duration);
}

struct Pulse {
    double start, rise, hold, duration, target;
    double weight(double t) const {
        const double age=t-start;
        if (age>=duration) return 0;
        return ramp(age,rise)*(1-ramp(age-hold,duration-hold));
    }
};

inline double blend(double x, double y, double w) {
    if (w==0 || x==y) return x;
    if (w==1) return y;
    return x+(y-x)*w;
}

struct Curve {
    double from=0, target=0, start=0, duration=0;
    std::vector<Pulse> pulses; // oldest first
    double baseline(double t) const { return blend(from,target,ramp(t-start,duration)); }
    double value(double t) const {
        double x=baseline(t);
        for (const auto& p:pulses) x=blend(x,p.target,p.weight(t));
        return x;
    }
    void expire(double t) {
        pulses.erase(std::remove_if(pulses.begin(),pulses.end(),
            [t](const Pulse& p){return t-p.start>=p.duration;}),pulses.end());
    }
    // Conservative bounds between two event times. Covers a short peak even
    // when both endpoints are outside the peak.
    std::pair<double,double> bounds(double a, double b) const {
        double lo=baseline(a), hi=baseline(b);
        if (lo>hi) std::swap(lo,hi);
        for (const auto& p:pulses) {
            double l=p.weight(a), h=p.weight(b);
            if (l>h) std::swap(l,h);
            if (a-p.start<=p.hold && b-p.start>=p.rise) h=1;
            lo=blend(lo,p.target,p.target<lo?h:l);
            hi=blend(hi,p.target,p.target>hi?h:l);
        }
        return {lo,hi};
    }
};

enum Field { Users=0, Activity=1, Preference=2, Device=7, Fields=10 };
using Region = std::array<Curve,Fields>;
struct Change {
    std::array<bool,Fields> selected{};
    std::array<double,Fields> target{};
};

class Dynamics {
#ifdef AGENTD174
    friend struct DemandSnapshot174;
#endif
    Random rng;
    double next_long, next_short;
    static double base(int r, int i) {
        if (i==Users) return population[r];
        if (i==Activity) return .30;
        if (i<Device) return preference[r][i-Preference];
        return 1; // relative frequency
    }

    Change draw(int r, double t, bool permanent) {
        Change c;
        auto& use=c.selected;
        const double main=rng.unit();
        use[Users]=main<.30;
        use[Activity]=use[Users] ? rng.unit()<.5 :
                      main<.50 || (main<.75 && rng.unit()<.2);
        const bool p=use[Users] ? rng.unit()<.5 : main>=.50 && main<.75;
        for (int i=Preference;i<Device;++i) use[i]=p;
        if (main>=.75 || rng.unit()<.10) use[Device+rng.index(3)]=true;
        const double level=permanent ? 1 : rng.unit();
        const double scale=permanent ? 1 : (level<.80 ? .20 : level<.95 ? .55 : 1);
        // Small and medium pulses keep the previous noise scales.
        const bool strong=permanent || level>=.95;
        std::array<double,5> direction{};
        if (p) {
            double norm;
            do {
                double mean=0;
                for (auto& v:direction) {v=rng.normal();mean+=v/5;}
                norm=0;
                for (auto& v:direction) {v-=mean;norm+=std::abs(v);}
            } while (norm==0);
            const double amplitude=(strong ? .16 : .06)*std::abs(rng.normal())/norm;
            for (auto& v:direction) v*=amplitude;
        }
        for (int i=0;i<Fields;++i) {
            const double b=regions[r][i].baseline(t);
            c.target[i]=b;
            if (!use[i]) continue;
            double noise;
            if (i==Users) noise=(strong ? .15 : .11)*population[r]*rng.normal();
            else if (i==Activity) noise=(strong ? .015 : .010)*rng.normal();
            else if (i<Device) noise=direction[i-Preference];
            else noise=(strong && i<Device+2 ? .30 : .055)*rng.normal();
            c.target[i]=b+(permanent ? .4*(base(r,i)-b) : 0)+scale*noise;
            if (i==Users) c.target[i]=std::round(c.target[i]);
        }
        return c;
    }

    bool valid(const std::array<Change,4>& changes, double t, bool permanent) const {
        int lower=0, upper=0;
        bool significant=false;
        for (int r=0;r<4;++r) {
            const auto& region=regions[r];
            const auto& u=region[Users];
            const auto& c=changes[r];
            const auto& y=c.target;
            double low=u.baseline(t), high=low;
            auto include=[&](double x){low=std::min(low,x);high=std::max(high,x);};
            if (!(permanent && c.selected[Users])) include(u.target);
            for (const auto& pulse:u.pulses) include(pulse.target);
            include(y[Users]);
            lower+=int(std::floor(low)); upper+=int(std::ceil(high));
            if (y[Users]<0 || y[Activity]<.27 || y[Activity]>max_activity) return false;

            double variation=0, delta=0;
            const double before=u.baseline(t)*region[Activity].baseline(t);
            for (int i=Preference;i<Device;++i) {
                if (y[i]<0) return false;
                variation+=std::abs(y[i]-base(r,i));
                delta+=std::abs(y[Users]*y[Activity]*y[i]-before*region[i].baseline(t));
            }
            if (variation>.24) return false;
            double size=delta/(.30*population[r]);
            for (int i=Device;i<Fields;++i) {
                if (y[i]<device_min[i-Device] || y[i]>device_max[i-Device]) return false;
                size=std::max(size,std::abs(y[i]-region[i].baseline(t)));
            }
            significant|=size>=.08;
        }
        return lower>=2500 && upper<=4500 && (!permanent || significant);
    }

    void apply(int r, const Change& c, double t, bool permanent) {
        const double duration=permanent ? 0 : hour*std::exp(.65*rng.normal());
        for (int i=0;i<Fields;++i) {
            if (!c.selected[i]) continue;
            // Preference coordinates are a single block with a common clock.
            int end=i==Preference ? Device : i+1;
            const bool instant=rng.unit()<.2;
            double rise=0, hold=0;
            if (permanent) {
                if (!instant) rise=rng.wait(3*hour);
            } else {
                rise=rng.unit()*duration;
                hold=rng.unit()*duration;
                if (rise>hold) std::swap(rise,hold);
                if (instant) rise=0;
            }
            for (int j=i;j<end;++j) {
                auto& curve=regions[r][j];
                if (permanent) {
                    curve.from=curve.baseline(t);
                    curve.target=c.target[j];
                    curve.start=t;
                    curve.duration=rise;
                } else curve.pulses.push_back({t,rise,hold,duration,c.target[j]});
            }
            i=end-1;
        }
    }

public:
    std::array<Region,4> regions{};
    explicit Dynamics(uint64_t seed) : rng(seed), next_long(rng.wait(96*hour)),
                                      next_short(rng.wait(2.4*hour)) {
        for (int r=0;r<4;++r)
            for (int i=0;i<Fields;++i)
                regions[r][i].from=regions[r][i].target=base(r,i);
    }
    double next_event() const { return std::min(next_long,next_short); }
    bool next_is_long() const { return next_long<=next_short; }
    void advance_event() {
        const double t=next_event();
        const bool permanent=next_long<=next_short;
        const int first=rng.index(4);
        bool affected[4];
        for (int r=0;r<4;++r) {
            affected[r]=first==r || rng.unit()<.20;
            for (auto& curve:regions[r]) curve.expire(t);
        }
        std::array<Change,4> changes{};
        do {
            for (int r=0;r<4;++r) {
                if (affected[r]) changes[r]=draw(r,t,permanent);
                else for (int i=0;i<Fields;++i)
                    changes[r].target[i]=regions[r][i].baseline(t);
            }
        } while (!valid(changes,t,permanent));
        for (int r=0;r<4;++r)
            if (affected[r]) apply(r,changes[r],t,permanent);
        if (permanent) next_long=t+rng.wait(96*hour);
        else next_short=t+rng.wait(2.4*hour);
    }
};

struct Source {
    int64_t id;
    int access;
};

class People {
#ifdef AGENTD174
    friend struct DemandSnapshot174;
#endif
    Random rng;
    double offset;
    int region;
    int64_t serial=0;
    std::array<int,8> counts{};
    std::vector<Source> active, inactive;

    void join(int local) {
        // Each region owns one residue class. IDs 0..459 belong to devices.
        inactive.push_back({460+region+4*serial++,8*region+local});
        ++counts[local];
    }
    int choose_access(bool joining) {
        auto range=std::minmax_element(counts.begin(),counts.end());
        int wanted=joining ? *range.first : *range.second;
        int choices[8], n=0;
        for (int j=0;j<8;++j) if (counts[j]==wanted) choices[n++]=j;
        return choices[rng.index(n)];
    }
    static Source take(std::vector<Source>& pool,int i) {
        const Source chosen=pool[i];
        pool[i]=pool.back();
        pool.pop_back();
        return chosen;
    }
    void leave() {
        int local=choose_access(false), ticket=rng.index(counts[local]);
        for (auto* pool:{&active,&inactive}) {
            for (int i=0;i<int(pool->size());++i) {
                if ((*pool)[i].access%8==local && ticket--==0) {
                    take(*pool,i);
                    --counts[local];
                    return;
                }
            }
        }
        throw std::logic_error("user count mismatch");
    }
    void reconcile(int users, int target) {
        while (size()<users) join(choose_access(true));
        while (size()>users) leave();
        while (active_count()<target)
            active.push_back(take(inactive,rng.index(int(inactive.size()))));
        while (active_count()>target)
            inactive.push_back(take(active,rng.index(active_count())));
    }
public:
    People(int r,uint64_t seed) : rng(seed),offset(rng.unit()),region(r) {
        // At baseline, traffic APs 24,26,28,30 have 38 users, odd APs 37.
        for (int j=0;j<8;++j) {
            int count=population[r]/8+(r==3 && j%2==0);
            for (int i=0;i<count;++i) join(j);
        }
        reconcile(population[r],int(.30*population[r]+offset));
    }
    int size() const {return int(active.size()+inactive.size());}
    int active_count() const {return int(active.size());}
    int attached(int local) const {return counts.at(local);}
    const Source& source(int i) const {return active.at(i);}
    void sync(const Region& r,double t) {
        int u=int(std::round(r[Users].value(t)));
        reconcile(u,int(std::floor(u*r[Activity].value(t)+offset)));
    }
    // Split only intervals which may cross an integer population or activity
    // threshold. This keeps identity changes even between Poisson candidates.
    void follow(const Region& r,double a,double b) {
        auto u=r[Users].bounds(a,b);
        auto f=r[Activity].bounds(a,b);
        int n=int(std::round(u.first));
        if (n==int(std::round(u.second)) &&
            std::floor(n*f.first+offset)==std::floor(n*f.second+offset)) {
            reconcile(n,int(std::floor(n*f.first+offset)));
            return;
        }
        double mid=a+(b-a)/2;
        if (mid==a || mid==b) {sync(r,b);return;}
        follow(r,a,mid);
        follow(r,mid,b);
    }
};

struct Arrival {
    double time;
    int64_t id;
    Source source;
    int service;
};

#ifdef REBUILD27_MODE
static_assert(REBUILD27_MODE==1 || REBUILD27_MODE==2);

// Acceptance only. Both modes share all event times, source draws and
// marginal rates. The second mode couples the human mark to the region.
class JointDemand {
    Random rng;
    Curve weight, phase;
    std::array<Curve,5> human_mass{};
    std::array<Curve,3> device_mass{};
public:
    uint64_t long_count=0, short_count=0;
    explicit JointDemand(uint64_t seed):rng(seed+7){}

    void event(double t,bool permanent) {
        if(permanent)++long_count; else ++short_count;
        const double alpha=.35+.20*rng.unit();
        const double level=permanent?1.:rng.unit();
        const double scale=level<.80?.20:(level<.95?.55:1.);
        const double length=permanent?0.:hour*std::exp(.65*rng.normal());
        const bool instant=rng.unit()<.20;
        double rise=permanent?rng.wait(3*hour):length*rng.unit();
        double hold=length*rng.unit();
        if(!permanent && rise>hold)std::swap(rise,hold);
        if(instant)rise=0.;
        // One interpolation clock for weight and masses preserves their sum.
        auto update=[&](Curve& curve,double target) {
            curve.expire(t);
            const double base=curve.baseline(t);
            if(permanent) {
                curve.from=base;
                curve.target=target;
                curve.start=t;
                curve.duration=rise;
            } else {
                curve.pulses.push_back({t,rise,hold,length,blend(base,target,scale)});
            }
        };
        update(weight,alpha);
        update(phase,rng.unit());
        std::array<double,5> simplex{};
        double sum=0.;
        for(double& x:simplex){x=-std::log(rng.unit());sum+=x;}
        for(int i=0;i<5;++i)update(human_mass[i],alpha*simplex[i]/sum);

        // The shared device target redistributes nominal opportunities.
        constexpr double rate[]={136*device_rate[0],96*device_rate[1],228*device_rate[2]};
        double mean=0., norm=0.;
        std::array<double,3> shift{};
        for(double& x:shift){x=rng.normal();mean+=x/3.;}
        for(int i=0;i<3;++i){
            shift[i]-=mean;
            const double bound=rate[i]*std::min(1.-device_min[i],device_max[i]-1.);
            norm=std::max(norm,std::abs(shift[i])/bound);
        }
        for(int i=0;i<3;++i)
            update(device_mass[i],alpha*(1.+(norm>0?shift[i]/norm/rate[i]:0.)));
    }

    double fraction(double t) const {return weight.value(t);}
    double device(int k,double t,double alpha,double local) const {
        return (1.-alpha)*local+device_mass[k].value(t);
    }
    int human(int r,double t,double p,double alpha,const Region& local,
              const std::array<People,4>& people) const {
        int k=0;
        if(p>=alpha){
            p=(p-alpha)/(1.-alpha);
            while(k<4 && (p-=local[Preference+k].value(t))>=0)++k;
            return k;
        }
        if constexpr(REBUILD27_MODE==2){
            // Partition the unit circle in proportion to current active counts.
            // Mixing these conditional uniforms with those same weights yields
            // a global uniform, even when the active population changes.
            int prefix=0,total=0;
            for(int j=0;j<4;++j){
                if(j<r)prefix+=people[j].active_count();
                total+=people[j].active_count();
            }
            const double u=phase.value(t)+(prefix+people[r].active_count()*(p/alpha))/total;
            p=alpha*(u-std::floor(u));
        }
        while(k<4 && (p-=human_mass[k].value(t))>=0)++k;
        return k;
    }
};
#endif

#ifdef REBUILD28_ACCEPTANCE
#if !defined(REBUILD25_ACCEPTANCE) || defined(REBUILD27_MODE)
#error "REBUILD28 needs a separate acceptance build"
#endif
// Draw one whole-network state. Keep the old event process solely as a clock
// so the same seeds retain their REBUILD27 event times and event types.
class RegionalDemand {
    Dynamics events;
    Random rng;

    template<size_t N>
    std::array<double,N> dirichlet(std::array<double,N> shape) {
        double sum=0;
        for (double& x:shape) {
            x=std::gamma_distribution<double>(x,1.)(rng.engine);
            sum+=x;
        }
        if (!(sum>0)) throw std::logic_error("invalid demand distribution");
        for (double& x:shape) x/=sum;
        return shape;
    }

public:
    std::array<Region,4> regions;
    std::array<Curve,4> frequency{};
    uint64_t long_count=0, short_count=0;

    explicit RegionalDemand(uint64_t seed)
        : events(seed),rng(seed+7),regions(events.regions) {
        for (auto& f:frequency) f.from=f.target=1.;
    }
    double next_event() const {return events.next_event();}
    void advance_event() {
        const double t=next_event();
        const bool permanent=events.next_is_long();
        if (permanent) ++long_count; else ++short_count;
        events.advance_event();

        // All coordinates share the interpolation clock. This preserves
        // populations in aggregate and preference sums even for nested pulses.
        const double level=permanent?1.:rng.unit();
        const double scale=level<.80?.20:(level<.95?.55:1.);
        const double duration=permanent?0.:hour*std::exp(.65*rng.normal());
        double rise=permanent?rng.wait(3*hour):duration*rng.unit();
        double hold=permanent?0.:duration*rng.unit();
        if (!permanent && rise>hold) std::swap(rise,hold);
        if (rng.unit()<.20) rise=0;
        auto update=[&](Curve& c,double x) {
            c.expire(t);
            const double base=c.baseline(t);
            if (permanent) {
                c.from=base;
                c.target=x;
                c.start=t;
                c.duration=rise;
            } else {
                c.pulses.push_back({t,rise,hold,duration,blend(base,x,scale)});
            }
        };

        // The sum of two independent uniforms gives the symmetric triangle.
        const double first=rng.unit();
        const double n=2500+1000*(first+rng.unit());
        std::array<double,4> shape{};
        for (int r=0;r<4;++r) shape[r]=8.*population[r]/3500.;
        const auto spatial=dirichlet(shape);
        const auto hot=dirichlet<5>({1,1,1,1,1});
        const double alpha=.45+.20*rng.unit();
        std::array<double,3> common{};
        for (double& v:common) v=.5*(rng.unit()-.5);
        for (int r=0;r<4;++r) {
            auto& area=regions[r];
            update(area[Users],n*(.45*population[r]/3500.+.55*spatial[r]));
            update(area[Activity],.24+.12*rng.unit());
            update(frequency[r],.85+.30*rng.unit());
            std::array<double,5> local{};
            for (int s=0;s<5;++s) local[s]=10*preference[r][s];
            const auto mix=dirichlet(local);
            for (int s=0;s<5;++s)
                update(area[Preference+s],(.9-alpha)*preference[r][s]+alpha*hot[s]+.1*mix[s]);
            for (int s=0;s<3;++s)
                update(area[Device+s],1.+common[s]+.30*(rng.unit()-.5));
        }
    }
};
#endif

#ifdef REBUILD29_ACCEPTANCE
#if !defined(REBUILD25_ACCEPTANCE) || defined(REBUILD27_MODE) || defined(REBUILD28_ACCEPTANCE)
#error "REBUILD29 needs a separate acceptance build"
#endif
namespace transfer {
template<size_t N> using Vector=std::array<double,N>;

// Water filling with positive weights. Each non-final pass exhausts a slot.
template<size_t N>
Vector<N> allocate(double amount,Vector<N> room,const Vector<N>& weight) {
    Vector<N> result{};
    for (size_t pass=0;pass<N && amount>1e-13;++pass) {
        double total=0;
        for (size_t i=0;i<N;++i) if (room[i]>0) total+=weight[i];
        if (total==0) break;
        const double unit=amount/total;
        for (size_t i=0;i<N;++i) {
            const double x=std::min(room[i],unit*weight[i]);
            room[i]-=x;
            amount-=x;
            result[i]+=x;
        }
    }
    if (std::abs(amount)>1e-10) throw std::logic_error("transfer capacity");
    return result;
}

// Each mask partitions probability coordinates into donors and recipients.
// No placement or simulator outcome participates in this calculation.
template<size_t N> struct Shares {
    Vector<N> x{}, lower{}, upper{};
    static constexpr int end=(1<<N)-1;
    double capacity(int mask) const {
        double give=0, take=0;
        for (size_t i=0;i<N;++i) {
            if (mask & (1<<i)) take+=upper[i]-x[i];
            else give+=x[i]-lower[i];
        }
        return std::min(give,take);
    }
    double maximum() const {
        double cap=0;
        for (int m=1;m<end;++m) cap=std::max(cap,capacity(m));
        return cap;
    }
    Vector<N> shift(double amount,const Vector<N>& score) const {
        double mean=0, best=-1e100;
        for (double v:score) mean+=v/N;
        int mask=0;
        for (int m=1;m<end;++m) {
            if (capacity(m)+1e-12<amount) continue;
            double value=0;
            for (size_t i=0;i<N;++i) if (m & (1<<i)) value+=score[i]-mean;
            if (value>best) {best=value;mask=m;}
        }
        if (!mask) throw std::logic_error("no feasible transfer");
        Vector<N> plus{},minus{},weights{},y{};
        for (size_t i=0;i<N;++i) {
            const bool add=mask & (1<<i);
            if (add) plus[i]=std::max(0.,upper[i]-x[i]);
            else minus[i]=std::max(0.,x[i]-lower[i]);
            weights[i]=std::exp(add?score[i]:-score[i]);
        }
        const auto take=allocate(amount,plus,weights);
        const auto give=allocate(amount,minus,weights);
        double variation=0,sum=0;
        for (size_t i=0;i<N;++i) {
            y[i]=x[i]+take[i]-give[i];
            if (y[i]<lower[i]-1e-10 || y[i]>upper[i]+1e-10)
                throw std::logic_error("share bounds");
            sum+=y[i];
            variation+=.5*std::abs(y[i]-x[i]);
        }
        if (std::abs(sum-1)>1e-9 || std::abs(variation-amount)>1e-9)
            throw std::logic_error("share conservation");
        return y;
    }
};

struct Triangle {
    double low,mode,high;
    // Invert the CDF conditional on the feasible interval, without retries.
    double draw(double u,double cap=1.) const {
        if (cap<=low) return cap;
        const double a=(mode-low)*(high-low), b=(high-mode)*(high-low);
        if (cap<high)
            u*=cap<mode?(cap-low)*(cap-low)/a:1-(high-cap)*(high-cap)/b;
        return u<(mode-low)/(high-low)?low+std::sqrt(u*a):high-std::sqrt((1-u)*b);
    }
};

class SpatialDemand {
#ifdef AGENTD174
    friend struct ::demand::DemandSnapshot174;
#endif
    Dynamics events;
    Random rng;
    static constexpr double nominal=122.25;
    // Only the long trend determines the origin of the next event.
    std::array<Curve,8> service{};
    std::array<std::array<Curve,4>,8> spatial{};
    Curve intensity{};
    static double base(int s,int r) {
        if (s<5) return population[r]*.30*preference[r][s]/human_wait;
        return 4*(devices[r][0][s-5]+devices[r][1][s-5])*device_rate[s-5];
    }
public:
    std::array<Region,4> regions;
    std::array<Curve,4> frequency{};
    uint64_t long_count=0,short_count=0;
    // Header and two 8 x 4 opportunity matrices, in service-major order.
    std::vector<Vector<76>> audit;
    explicit SpatialDemand(uint64_t seed):events(seed),rng(seed+7),regions(events.regions) {
        for (auto& f:frequency) f.from=f.target=1.;
        intensity.from=intensity.target=nominal;
        for (int s=0;s<8;++s) {
            double sum=0;
            for (int r=0;r<4;++r) sum+=base(s,r);
            service[s].from=service[s].target=sum/nominal;
            for (int r=0;r<4;++r)
                spatial[s][r].from=spatial[s][r].target=base(s,r)/sum;
        }
    }
    double next_event() const {return events.next_event();}
    void advance_event() {
        const double t=next_event();
        const bool permanent=events.next_is_long();
        if (permanent) ++long_count; else ++short_count;
        events.advance_event();
        const double level=permanent?1.:rng.unit();
        const double scale=level<.80?.20:(level<.95?.55:1.);
        const double duration=permanent?0.:hour*std::exp(.65*rng.normal());
        double rise=permanent?rng.wait(3*hour):duration*rng.unit();
        double hold=permanent?0.:duration*rng.unit();
        if (!permanent && rise>hold) std::swap(rise,hold);
        if (rng.unit()<.20) rise=0;
        auto update=[&](Curve& c,double target) {
            c.expire(t);
            const double x=c.baseline(t);
            if (permanent) c={x,target,t,rise,std::move(c.pulses)};
            else c.pulses.push_back({t,rise,hold,duration,blend(x,target,scale)});
        };

        const double total=nominal*Triangle{.85,1.,1.15}.draw(rng.unit(),1.15);
        Shares<8> p;
        std::array<Shares<4>,8> q{};
        Vector<8> scores{},weights{},capacity{},priority{};
        for (int s=0;s<8;++s) {
            double sum=0;
            for (int r=0;r<4;++r) sum+=base(s,r);
            p.x[s]=service[s].baseline(t);
            p.lower[s]=(s<5?.30:.70)*sum/nominal;
            p.upper[s]=(s<5?2.4:1.3)*sum/nominal;
            scores[s]=rng.normal();
            for (int r=0;r<4;++r) {
                double share=base(s,r)/sum;
                q[s].x[r]=spatial[s][r].baseline(t);
                q[s].lower[r]=(s<5?.30:.50)*share;
                q[s].upper[r]=s<5?.75:std::min(1.,1.6*share);
            }
        }
        const Triangle business{.06,.18,.35}, geography{.12,.35,.48};
        const double u=rng.unit(),v=rng.unit(),pmax=p.maximum();
        const double move=business.draw(u,pmax);
        const auto next=p.shift(move,scores);
        double qmax=0;
        for (int s=0;s<8;++s) {
            weights[s]=.5*(p.x[s]+next[s]);
            capacity[s]=weights[s]*q[s].maximum();
            priority[s]=weights[s]*(.5+rng.unit());
            qmax+=capacity[s];
        }
        const double distance=geography.draw(v,qmax);
        const auto shares=allocate(distance,capacity,priority);
        const double rho=rng.unit();
        Vector<4> common{};
        for (auto& g:common) g=rng.normal();
        Vector<76> record{t,double(permanent),scale,rise,duration,rho,
                          business.draw(u),pmax,move,geography.draw(v),qmax,distance};
        std::array<Vector<4>,8> rates{};
        Vector<4> human{};
        double all=0;
        for (int s=0;s<8;++s) {
            Vector<4> direction{};
            for (int r=0;r<4;++r)
                direction[r]=std::sqrt(rho)*common[r]+std::sqrt(1.-rho)*rng.normal();
            const auto dest=q[s].shift(shares[s]/weights[s],direction);
            for (int r=0;r<4;++r) {
                rates[s][r]=total*next[s]*dest[r];
                record[12+4*s+r]=intensity.baseline(t)*p.x[s]*q[s].x[r];
                record[44+4*s+r]=rates[s][r];
                if (s<5) {human[r]+=rates[s][r];all+=rates[s][r];}
                if (permanent) update(spatial[s][r],dest[r]);
            }
            if (permanent) update(service[s],next[s]);
        }
        if (permanent) update(intensity,total);
        audit.push_back(record);

        // Realize the target via population, activity, frequency and preferences.
        // Reserve two users for rounding the four regional counts.
        const double low=std::max(.24*.85,human_wait*all/4498.);
        const double high=std::min(.36*1.15,human_wait*all/2502.);
        if (low>high) throw std::logic_error("infeasible human rate");
        for (int r=0;r<4;++r) {
            const double product=blend(low,high,rng.unit());
            const double active=blend(std::max(.24,product/1.15),
                                      std::min(.36,product/.85),rng.unit());
            auto& area=regions[r];
            update(area[Users],human_wait*human[r]/product);
            update(area[Activity],active);
            update(frequency[r],product/active);
            for (int s=0;s<5;++s) update(area[Preference+s],rates[s][r]/human[r]);
            for (int s=5;s<8;++s) update(area[Device+s-5],rates[s][r]/base(s,r));
        }
    }
};
} // namespace transfer
#endif

class Generator {
#ifdef AGENTD174
    friend struct DemandSnapshot174;
#endif
    // Thinning ceiling, including one rounding allowance per region.
    static constexpr double ceiling=500;
#ifdef AGENTD183
    // Synthetic heavy inference. Change the candidate clock itself, never
    // discard a generated request or change the mark acceptance function.
    static constexpr double interval_scale=32.;
#else
    static constexpr double interval_scale=1.;
#endif
    static_assert((4500*max_activity+4)/human_wait
                  +136*device_rate[0]*device_max[0]+96*device_rate[1]*device_max[1]
                  +228*device_rate[2]*device_max[2]<ceiling);
#ifdef REBUILD29_ACCEPTANCE
    static_assert((4500*.36+4)*1.15/human_wait+47.25*1.15*1.3*1.6<ceiling);
    transfer::SpatialDemand dynamics;
#elif defined(REBUILD28_ACCEPTANCE)
    static_assert(((4500+2)*.36+4)*1.15/human_wait+47.25*1.4<ceiling);
    RegionalDemand dynamics;
#else
    Dynamics dynamics;
#endif
#ifdef REBUILD27_MODE
    JointDemand joint;
#endif
    std::array<People,4> people;
    std::array<std::array<std::vector<Source>,3>,4> equipment;
    Random clock, marks;
    double candidate, last=0, horizon=0;
    int64_t request=0;

    void follow(double time) {
        for (int r=0;r<4;++r) people[r].follow(dynamics.regions[r],last,time);
        last=time;
    }
    void advance_sources(double time) {
        while (dynamics.next_event()<=time) {
            follow(dynamics.next_event());
#ifdef REBUILD27_MODE
            joint.event(last,dynamics.next_is_long());
#endif
            dynamics.advance_event();
            for (int r=0;r<4;++r) people[r].sync(dynamics.regions[r],last);
        }
        follow(time);
    }

    // Independent thinning gives each eligible source its instantaneous
    // intensity. While busy its marks have no effect, including on RNG use.
    template<class Emit>
    void sample(double t, Emit& emit) {
        double draw=ceiling*marks.unit();
#ifdef AGENTD179
        // An external stress stream. Increase every service intensity together.
        // Thinning keeps both the candidate clock and genuine arrival precision.
        static_assert(1.2*((4500*.36+4)*1.15/human_wait+47.25*1.15*1.3*1.6)<ceiling);
        if(burst179 && std::fmod(t,6*7200.)<900.)draw/=1.2;
#endif
#ifdef REBUILD27_MODE
        const double alpha=joint.fraction(t);
#endif
        for (int r=0;r<4;++r) {
            const auto& curves=dynamics.regions[r];
            double human=people[r].active_count()/human_wait;
#if defined(REBUILD28_ACCEPTANCE) || defined(REBUILD29_ACCEPTANCE)
            human*=dynamics.frequency[r].value(t);
#endif
            if (draw<human) {
                Source s=people[r].source(marks.index(people[r].active_count()));
                double p=marks.unit();
#ifdef REBUILD27_MODE
                int k=joint.human(r,t,p,alpha,curves,people);
#else
                int k=0;
                while (k<4 && (p-=curves[Preference+k].value(t))>=0) ++k;
#endif
                emit(Arrival{t,request++,s,k});
                return;
            }
            draw-=human;
            for (int k=0;k<3;++k) {
                const auto& pool=equipment[r][k];
                double multiplier=curves[Device+k].value(t);
#ifdef REBUILD27_MODE
                multiplier=joint.device(k,t,alpha,multiplier);
#endif
                double rate=pool.size()*device_rate[k]*multiplier;
                if (draw<rate) {
                    emit(Arrival{t,request++,pool[marks.index(int(pool.size()))],5+k});
                    return;
                }
                draw-=rate;
            }
        }
    }
public:
#ifdef AGENTD179
    bool burst179=false;
#endif
#ifdef REBUILD27_MODE
    const JointDemand& joint_metrics() const {return joint;}
#elif defined(REBUILD29_ACCEPTANCE)
    const transfer::SpatialDemand& joint_metrics() const {return dynamics;}
#elif defined(REBUILD28_ACCEPTANCE)
    const RegionalDemand& joint_metrics() const {return dynamics;}
#endif
    explicit Generator(uint64_t seed)
        : dynamics(seed),
#ifdef REBUILD27_MODE
          joint(seed),
#endif
          people{{People(0,seed+1),People(1,seed+2),
                                 People(2,seed+3),People(3,seed+4)}},
          clock(seed+5),marks(seed+6),candidate(interval_scale*clock.wait(1./ceiling)) {
        int id=0;
        for (int j=0;j<32;++j)
            for (int k=0;k<3;++k)
                for (int i=0;i<devices[j/8][j%2][k];++i)
                    equipment[j/8][k].push_back({id++,j});
        if (id!=460) throw std::logic_error("equipment catalog mismatch");
    }
    // Calls for [a,b) and [b,c) use the same random draws as one for [a,c).
    template<class Emit>
    void until(double end, Emit emit) {
        if (!std::isfinite(end) || end<horizon) throw std::invalid_argument("invalid horizon");
        while (candidate<end) {
            advance_sources(candidate);
            sample(candidate,emit);
            candidate+=interval_scale*clock.wait(1./ceiling);
        }
        horizon=end;
    }
};
#ifdef AGENTD174
#include "demand_snapshot174.hpp"
#endif
} // namespace demand

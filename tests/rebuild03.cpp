// REBUILD03 correctness checks. Reuse the production implementation directly.
#include "../simulation/native/native_api.cpp"
#include <filesystem>

namespace {
void check(bool ok,const char* reason) {
    if(!ok)throw runtime_error(reason);
}
bool near(double a,double b,double tol=1e-9){return abs(a-b)<=tol;}
const uint8_t* bytes(const Layout& layout){return reinterpret_cast<const uint8_t*>(&layout);}

Layout reference() {
    // Union of the stage locations from section 3.8. The fixed S chooses
    // destinations independently of the flow fractions in that calculation.
    const vector<vector<int>> nodes={
        {1,14,19,25},
        {1,14,19,25},
        {2,12,23,28},
        {6,9,23,28},
        {2,12,23,28},
        {5,10,18,28},
        {5,10,18,28},
        {5,10,18,28},
        {4,13,17,29},
        {4,8,17,29},
        {4,13,17,29},
        {3,15,17,29},
        {3,15,21,29},
        {3,15,21,29},
        {0,12,16,23,27},
        {0,11,16,20,27},
        {0,12,16,23,27},
        {2,12,22,24,25},
        {2,12,22,24,26,31},
        {2,12,22,24,25},
        {1,14,23,25},
        {1,14,23,25}
    };
    Layout m{};
    for(int k=0;k<STAGE_COUNT;++k)for(int v:nodes.at(k))m[k][v]=1;
    return m;
}

void catalog_and_layout(const Layout& good) {
    check(near(CPU_REFERENCE_WORK,.01),"reference CPU workload");
    check(accumulate(begin(CPU),end(CPU),0.)==384,"CPU sum");
    check(accumulate(begin(NODE_RAM),end(NODE_RAM),0.)==544,"RAM sum");
    check(accumulate(begin(NODE_SSD),end(NODE_SSD),0.)==4608,"SSD sum");
    int stage=0;
    for(int s=0;s<SERVICE_COUNT;s++){
        check(START[s]==stage,"chain start");
        for(int k=0;k<LEN[s];++k,++stage){
            check(STAGES[stage]==stage,"stage ID");
            if(k)check(INPUT[stage]==OUTPUT[stage-1],"data size mismatch");
        }
    }
    check(stage==22,"catalog length");
    Engine e;
    Input req{0,0,460,0,0};
    check(fast_add_arrivals(&e,&req,1)<0,"accepted request before placement");
    e.set_layout(good);
    auto reject=[&](Layout bad,int length=LAYOUT_SIZE){
        check(fast_set_layout_checked(&e,bytes(bad),length)!=0 && e.eligible==good,
              "failed layout changed engine");
    };
    reject(good,28*32);
    auto bad=good;bad.back().fill(0);reject(bad);
    bad=good;bad.back()[31]=2;reject(bad);
    bad=good;bad[6][1]=1;reject(bad); // only RAM
    bad=good;bad[12][5]=1;reject(bad); // only SSD
    req.service=8;
    check(fast_add_arrivals(&e,&req,1)<0,"accepted old service ID");
    cout<<"PASS catalog, RAM/SSD, coverage, atomic validation\n";
}

void check_conservation(Engine& e) {
    double work=0,cap=0;
    check(fast_verify(&e,&work,&cap)==0,"resource conservation");
    cout<<"  work_error="<<work<<" capacity_error="<<cap<<"\n";
}

void boundary(Layout old) {
    old[0].fill(0);old[0][0]=1;
    auto next=old;
    next[0].fill(0);next[0][4]=1;
    next[1].fill(0);next[1][4]=1;
    Engine e;
    e.use_compact_requests();
    e.set_layout(old);
    const RequestId id=int64_t(INT32_MAX)+42;
    Input one{7199.995,id,460,0,0};
    e.job_ctr=INT32_MAX;
    e.add_batch(&one,1);
    e.advance(7200);
    auto first=simulation::score(e,1);
    check(first.pending()==1 && near(first.age,.005) && e.R(id).dest==0,"old dispatch");
    check(e.job_ctr>INT32_MAX && e.R(id).active_job>INT32_MAX,"counter narrowing");
    e.set_layout(next);
    e.advance(7200.003);
    check(e.R(id).dest==4 && e.R(id).active_res>=32 && e.inflight_cpu_work[4]==.36,
          "new stage dispatch");
    e.advance(7200.1);
    auto last=simulation::score(e,1);
    check(last.completed==1 && near(last.delay,.0397333333333333),"cross-period S1");
    check(near(last.area()-first.area(),.0347333333333333),"cross-period area");
    check_conservation(e);
    Engine tie;
    tie.set_layout(old);
    Input left{7200-.004,0,460,0,0},right{7200,1,461,0,0};
    tie.add_batch(&left,1);tie.advance(7200);
    check(tie.R(0).dest==0,"equal-time old operation must dispatch first");
    tie.set_layout(next);tie.add_batch(&right,1);tie.advance(7200.005);
    check(tie.R(1).dest==4 && tie.periods[0].arrived==1 && tie.periods[1].arrived==1,
          "new arrival used old layout or wrong cohort");
    cout<<"PASS 64-bit counters, boundary ordering and S1 delay="<<last.delay<<"\n";
}

void resource_sharing(const Layout& m) {
    Engine e;e.set_layout(m);
    auto rates=[&](int idx,double a,double b,double ratio){
        auto& resource=e.resources[idx];
        resource.jobs={{0,1,0,a,0},{1,2,0,b,0}};
        e.allocate(idx);
        check(near(resource.jobs[0].rate/resource.jobs[1].rate,ratio),"sharing weight");
        check(near(resource.jobs[0].rate+resource.jobs[1].rate,resource.cap),"sharing sum");
    };
    rates(0,.01,.03,2);
    rates(32,.25,1,.5);
    rates(136,.25,1,1);
    Engine fixed;
    auto layout=m;
    layout[14].fill(0);layout[14][2]=layout[14][3]=1;
    layout[15].fill(0);layout[15][2]=1;
    fixed.set_layout(layout);
    Input video{0,0,0,3,5};
    fixed.add_batch(&video,1);fixed.advance(.004);
    check(fixed.R(0).dest==2,"fixed S downstream score");
    cout<<"PASS CPU, directed link, radio allocation and fixed S\n";
}

void demand_checks(){
    using namespace demand;
    int total=0,active=0;
    for(int r=0;r<4;++r){
        People p(r,45+r);
        total+=p.size();active+=p.active_count();
        if(r==3)check(p.attached(0)==38 && p.attached(1)==37,"traffic baseline");
        Region curves{};
        curves[Users].from=curves[Users].target=p.size();
        curves[Activity].from=curves[Activity].target=.3;
        curves[Users].pulses.push_back({0,1,2,3,double(p.size()+11)});
        p.follow(curves,0,1.5);
        check(p.size()==population[r]+11,"joins");
        p.follow(curves,1.5,4);
        check(p.size()==population[r],"departures");
        for(int j=0;j<8;++j)check(abs(p.attached(j)-p.size()/8.)<=1,"balanced APs");
    }
    check(total==3500 && active==1050,"initial population");
    Curve c;
    c.from=c.target=1;
    c.pulses={{0,1,4,5,2},{1,0,2,3,3}};
    check(c.value(2)==3 && c.value(4)==2 && c.value(5)==1,"overlap order");

    Dynamics d(17);
    bool changed=false;
    for(int i=0;i<100;++i){
        double t=d.next_event();
        d.advance_event();
        int count=0;
        for(int r=0;r<4;++r){
            const auto& region=d.regions[r];
            count+=int(round(region[Users].value(t)));
            double activity=region[Activity].value(t);
            check(activity>=.28 && activity<=.32,"activity bounds");
            double sum=0,variation=0;
            for(int k=0;k<5;++k){
                double p=region[Preference+k].value(t);
                check(p>=0,"negative probability");
                sum+=p;variation+=abs(p-preference[r][k]);
                changed|=region[Preference+k].target!=preference[r][k];
            }
            check(near(sum,1) && variation<=.100000001,"preference bounds");
            for(int k=0;k<3;k++){
                auto f=region[Device+k].value(t);
                check(f>=.9 && f<=1.1,"device bounds");
                changed|=region[Device+k].target!=1;
            }
            changed|=region[Users].target!=population[r] || region[Activity].target!=.3;
        }
        check(count>=2500 && count<=4500,"population bounds");
    }
    check(changed,"missing long-term event");
    Generator a(17),b(17);
    vector<Arrival> stream;
    a.until(60,[&](Arrival row){stream.push_back(row);});
    size_t i=0;
    auto compare=[&](Arrival row){
        const auto& expected=stream.at(i++);
        check(row.id==expected.id && row.id==int64_t(i-1) && row.time==expected.time &&
              row.source.id==expected.source.id && row.source.access==expected.source.access &&
              row.service==expected.service,"chunked arrival mismatch");
        check((row.source.id<460)==(row.service>=5),"source class");
    };
    b.until(13.37,compare);b.until(60,compare);
    check(i==stream.size() && i>0,"arrival count");
    cout<<"PASS population, preference, device and time bounds, overlap, split stream n="<<i<<"\n";
}

void environment_check(const Layout& m,const string& path){
    using namespace simulation;
    Environment env(17,1);
    array<double,observation_size> obs{};
    check(rebuild03_observe(&env,obs.data(),obs.size())==0,"initial history");
    check(isnan(obs[0]) && isnan(obs[demand_size]) && obs.back()==0,"missing vs zero");
    check(rebuild03_step(&env,bytes(m),sizeof(m))==0,"first step");
    auto before=env.report();
    check(before.pending()>0 && before.age>0,"missing tail case");
    check(rebuild03_observe(&env,obs.data(),obs.size())==8,"first history");
    check(isnan(obs[8*rates_per_bin]) && obs[demand_size+1]==1,"observation order");
    double arrivals=accumulate(obs.begin(),obs.begin()+8*rates_per_bin,0.)*bin;
    check(near(arrivals,before.arrived,1e-6),"history sum");
    double report[7];
    check(rebuild03_report(&env,report,7)==0 && isnan(report[6]),"premature mean");
    env.save(path);
    Environment resumed(17,1);
    resumed.restore(path);
    array<double,observation_size> restored{};
    check(resumed.observe(restored.data(),restored.size())==8 &&
          memcmp(obs.data(),restored.data(),sizeof(obs))==0,"restored history");
    env.step(m);resumed.step(m);
    auto final=env.report();
    check(env.done() && resumed.done() && final.completed==final.arrived &&
          before.arrived==final.arrived && final.area()>=before.area(),"settlement");
    check(env.engine.periods.size()>1 && env.engine.periods[1].arrived>0,"tail traffic");
    check(resumed.report().delay==final.delay && resumed.engine.now==env.engine.now &&
          resumed.engine.stats.completed==env.engine.stats.completed,"resumed tail mismatch");
    check_conservation(env.engine);
    cout<<"PASS 7200s, history, checkpoint, normal tail. arrived="<<final.arrived
        <<" pending_at_H="<<before.pending()<<" final_mean_s="<<final.delay/final.arrived
        <<" terminal_s="<<env.engine.now<<"\n";
}
} // namespace

int main(int argc,char** argv){
    try{
        if(argc!=2)throw invalid_argument("pass the REBUILD03 output directory");
        const filesystem::path out(argv[1]);
        auto layout=reference();
        ofstream matrix(out/"reference.bin",ios::binary);
        matrix.write(reinterpret_cast<const char*>(&layout),sizeof(layout));matrix.close();
        check(bool(matrix),"write test matrix");
        cout<<setprecision(16);
        catalog_and_layout(layout);
        boundary(layout);
        resource_sharing(layout);
        demand_checks();
        environment_check(layout,(out/"boundary.state").string());
        return 0;
    }catch(const exception& e){cerr<<"FAIL: "<<e.what()<<"\n";return 1;}
}

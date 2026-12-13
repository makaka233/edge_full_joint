// Opt-in compiled P9/V1 exact-event kernel for FROZEN LoadAwareHeuristic.
// No short-window approximation: all arrivals, stages, resource sharing and deadlines executed.
// The original Python P9 source is preserved. This kernel is NOT a validated learned-S runner.
#include "scenario.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include <numeric>
#include <random>
#include <unordered_map>
#include <sstream>
#include <type_traits>
#ifdef FAST_USE_SCIPY_BLAS
#include <cblas.h>
extern "C" void scipy_cblas_sgemm(const CBLAS_LAYOUT, const CBLAS_TRANSPOSE, const CBLAS_TRANSPOSE,
    const int,const int,const int,const float,const float*,const int,
    const float*,const int,const float,float*,const int);
#define cblas_sgemm scipy_cblas_sgemm
#endif
using namespace std;
using namespace model;
constexpr double DEADLINE=1.5;
struct Input {double t; int32_t id;int64_t user;int32_t access,service;};
struct Event {double at;uint64_t serial;int type,idx,gen,owner;};
// type 0=resource [priority 0], 1=deadline [priority 1], 2=arrival [priority 2]
struct Later {
 bool operator()(const Event&a,const Event&b)const{
  if(a.at!=b.at)return a.at>b.at;
  if(a.type!=b.type)return a.type>b.type;
  return a.serial>b.serial;
 }
};
struct Req {
 double at=0,finish=-1;
 int32_t id=-1,access=-1,service=-1; int64_t user=-1;
 int stage=0,src=0,dest=-1,active_res=-1,active_job=-1,state=0;
 // state 0=not arrived, 1=active, 2=completed, 3=timed out
};
struct Job {int owner,id,hop;double remaining,rate;};
struct Resource {double cap=0,last=0,submitted=0,served=0,discarded=0;
 double submitted_comp=0,served_comp=0,discarded_comp=0;
 int gen=0;vector<Job> jobs;
};
inline void kahan(double&total,double&corr,double increment){
 double y=increment-corr;double t=total+y;corr=(t-total)-y;total=t;
}
struct PeriodScore {int arrived=0,done=0,timed_out=0;double delay_sum=0.,completed_delay_sum=0.;};
// Optional evaluation ledger. Each row contains actual simulated seconds, even
// on deadline cancellation. The reward ledger continues to charge 11.5 s.
struct RequestMetrics {
 int32_t id;
 uint8_t service,timeout,colocated,boundaries;
 double arrival,e2e,radio,first,inter,cpu;
};
struct ActiveMetrics {RequestMetrics row;double since;};
static_assert(sizeof(RequestMetrics)==56 && sizeof(ActiveMetrics)==64,"metrics ABI changed");
using SchedulerCB=int (*)(int,double,int,const float*,const unsigned char*);
using TerminalCB=void (*)(int,double,int);
struct StageSample {
 float obs[768],next_obs[768];
 uint8_t mask[32],next_mask[32];
 int32_t action;float reward;int32_t terminal,stage,owner,policy_version,dispatch_period,timed_out;
};
struct PendingStage {
 float obs[768];uint8_t mask[32];int action,stage,policy_version,dispatch_period;
 double ready;
};
struct Stat {uint64_t events=0,stale=0,decisions=0,completed=0,timeouts=0;
 double work_error=0,cap_error=0;
};
class Engine{
public:
 // Opt-in wall timers, independent of simulated time and checkpoint state.
 bool profiling=false;
 uint64_t pick_ns=0,inference_ns=0,network_calls=0,dispatch_hash=0;
 // Snapshot, heuristic, link work, nonfinal/final observations and counts.
 array<uint64_t,7> feature_profile{};
 using Timer=chrono::steady_clock;
 static uint64_t elapsed_ns(Timer::time_point start){
   return chrono::duration_cast<chrono::nanoseconds>(Timer::now()-start).count();
 }
 // Diagnostic-only ordered event output; disabled in all formal training runs.
 ofstream trace_fd;
 uint64_t trace_rows=0,trace_limit=0;
 void enable_trace(const string&path,const string&manifest_path,uint64_t limit){
   ifstream in(manifest_path);if(!in)throw runtime_error("P9 manifest not readable");
   string manifest;getline(in,manifest);
   if(manifest.empty()||manifest.find("\"kind\":\"manifest\"")==string::npos)
     throw runtime_error("P9 trace manifest must have compact kind:manifest header");
   trace_fd.open(path);if(!trace_fd)throw runtime_error("P9 output trace not writable");
   trace_fd<<manifest<<'\n';
   trace_limit=limit;
 }
 bool trace_active()const{return trace_fd.is_open()&&trace_rows<trace_limit;}
 void trace_begin(const char*kind){
   trace_fd<<setprecision(17)<<"{\"kind\":\""<<kind<<"\",\"sequence\":"<<trace_rows++;
 }
 void trace_finish(){trace_fd<<"}\n";}
 void trace_layout(double activated_at){
   if(!trace_active())return;
   trace_begin("layout");trace_fd<<",\"time_s\":"<<activated_at<<",\"mask\":\"";
   for(int k=0;k<28;k++)for(int n=0;n<32;n++)trace_fd<<(eligible[k][n]?'1':'0');
   trace_fd<<'"';trace_finish();
 }
 void trace_kkt(int idx){
   if(!trace_active())return;
   const auto&r=resources[idx];trace_begin("kkt");
   trace_fd<<",\"time_s\":"<<now<<",\"resource\":"<<idx
           <<",\"capacity\":"<<r.cap<<",\"jobs\":[";
   for(size_t i=0;i<r.jobs.size();++i){
     if(i)trace_fd<<',';
     const auto&j=r.jobs[i];trace_fd<<'['<<j.id<<','<<j.remaining<<','<<j.rate<<']';
   }
   trace_fd<<']';trace_finish();
 }
 void trace_request(const char*kind,int rid,int stage_override=-1,int node_override=-1){
   if(!trace_active())return;
   const auto &r=R(rid);trace_begin(kind);
   trace_fd<<",\"time_s\":"<<now<<",\"rid\":"<<rid;
   if(string(kind)=="arrival"){
     trace_fd<<",\"uid\":"<<r.user<<",\"access\":"<<r.access
             <<",\"service\":"<<r.service;
   }else if(string(kind)=="dispatch"){
     trace_fd<<",\"stage\":"<<(stage_override<0?STAGES[START[r.service]+r.stage]:stage_override)
             <<",\"node\":"<<r.dest;
   }else if(string(kind)=="stage_finish"){
     trace_fd<<",\"stage\":"<<stage_override<<",\"node\":"<<(node_override<0?r.dest:node_override)
             <<",\"terminal\":"<<(r.state==2?"true":"false");
   }else if(string(kind)=="timeout"){
     trace_fd<<",\"stage\":"<<stage_override<<",\"resource\":"<<r.active_res;
   }
   trace_finish();
 }
 double now=0;
 vector<Req> requests;
 bool compact_requests=false;
 vector<Req> ring_requests;
 vector<Input> pending_arrivals;
 uint64_t max_ring_slots=0;
 // Per-engine copies keep the compiled reference scenario immutable. All
 // dispatch features, caches and physical jobs read the same effective tables.
 double CPU[32],WORK[28],INPUT[28],OUTPUT[28];
 double PATH_TIME[32][32];
 array<Resource,168> resources;
 // Diagnostic clocks only. A restored fork starts a new measurement interval.
 double wired_epoch=0.;
 array<double,104> wired_busy{},wired_shared{};
 priority_queue<Event,vector<Event>,Later> heap;
 array<array<float,32>,28> next_full;
 // Derived only: rebuilt on layout changes and physical checkpoint restore.
 array<array<float,32>,28> next_comm;
 struct Host {int node; double idle_seconds;};
 array<vector<Host>,28> hosts_by_speed;
 float node_pressure_log[32]{},stage_pressure_log[28]{};
 array<array<unsigned char,32>,28> eligible{};
 bool has_switch=false;double switch_at=7200.;string switch_layout="";bool switched=false;
 Stat stats;
 bool native_s_enabled=false,native_s24_enabled=false,stage_record_enabled=false;
 bool s_resource_q_prior=false;
 std::vector<float> native_s24_weights;
 double external_stage_work_per_second[28]{};
 double stage_pressure[28]{}, node_pressure[32]{},inflight_cpu_work[32]{};
 bool callback_24_mode=false;
 float fc_weight[32][16]{},fc_bias[32]{},adv_weight[32]{},adv_bias=0;
 float explore_epsilon=0.f;std::mt19937_64 srng{123456};std::mt19937_64 stage_rng{0x71CB66C39EF2015AULL};
 std::uniform_real_distribution<double> unit{0.,1.};
 std::unordered_map<int,PendingStage> stage_pending;
 std::vector<StageSample> stage_reservoir;
 uint64_t stage_observed=0;
 uint64_t stage_total_observed=0;
 uint64_t stage_total_terminal=0;
 uint64_t stage_total_timeout=0;
 int policy_version=0,collection_period=0;
 int stage_sample_cap=4096;
 SchedulerCB scheduler_callback=nullptr;
 TerminalCB terminal_callback=nullptr;
 vector<PeriodScore> periods;
 bool whole_chain=false,metrics_enabled=false;
 map<int,ActiveMetrics> active_metrics; // Stable checkpoint order, active requests only.
 vector<RequestMetrics> finished_metrics;
 static bool chain_layout(const array<array<unsigned char,32>,28>&layout){
   for(int s=0;s<10;s++)for(int i=1;i<LEN[s];i++)
     if(layout[STAGES[START[s]+i]]!=layout[STAGES[START[s]]])return false;
   return true;
 }
 void account_segment(const Req&r,int resource){
   auto&m=active_metrics.at(r.id);
   const double dt=now-m.since;m.since=now;
   if(resource>=136)m.row.radio+=dt;
   else if(resource<32)m.row.cpu+=dt;
   else if(r.stage==0)m.row.first+=dt;
   else m.row.inter+=dt;
 }
 void finish_metrics(const Req&r){
   auto&row=active_metrics.at(r.id).row;
   row.e2e=r.finish-r.at;row.timeout=(r.state==3);
   finished_metrics.push_back(row);
   active_metrics.erase(r.id);
 }
 Engine(const string&layout){
  if(layout!="A"&&layout!="B")throw runtime_error("layout must A or B");
  copy_tables(model::CPU,model::WORK,model::INPUT,model::OUTPUT);
  std::memcpy(PATH_TIME,model::PATH_TIME,sizeof(PATH_TIME));
  set_layout(layout);
  for(int i=0;i<104;i++)resources[32+i].cap=BANDWIDTH[i];
  for(int i=0;i<32;i++)resources[136+i].cap=300.;
 }
 void copy_tables(const double*cpu,const double*work,const double*input,const double*output){
   std::copy_n(cpu,32,CPU);std::copy_n(work,28,WORK);
   std::copy_n(input,28,INPUT);std::copy_n(output,28,OUTPUT);
   for(int i=0;i<32;i++)resources[i].cap=CPU[i];
 }
 void set_city(const double*cpu,const double*work,const double*input,const double*output){
   if(now!=0.||serial!=0)throw runtime_error("city must be set before arrivals");
   auto validate=[](const double*data,int n){
     for(int i=0;i<n;i++)if(!(data[i]>0.)||!std::isfinite(data[i]))
       throw runtime_error("invalid city parameter");
   };
   validate(cpu,32);validate(work,28);validate(input,28);validate(output,28);
   for(int s=0;s<10;s++)for(int i=1;i<LEN[s];i++)
     if(output[STAGES[START[s]+i-1]]!=input[STAGES[START[s]+i]])
       throw runtime_error("inconsistent city stage boundary");
   copy_tables(cpu,work,input,output);
   rebuild_next();
 }
 void set_city_links(const double*mbps){
   if(now!=0.||serial!=0)throw runtime_error("link rates must be set before arrivals");
   for(int i=0;i<104;i++)
     if(!(mbps[i]>0. && mbps[i]<=model::BANDWIDTH[i]))
       throw runtime_error("invalid usable link bandwidth");
   // Registered route order is fixed. Every transfer competes on the same
   // directed resource whose full-rate time enters P3 and the observations.
   for(int i=0;i<104;i++)resources[32+i].cap=mbps[i];
   for(int a=0;a<32;a++)for(int b=0;b<32;b++){
     double seconds=0.;
     for(int h=0;h<ROUTE_L[a][b];h++)seconds+=1./mbps[ROUTE[a][b][h]];
     PATH_TIME[a][b]=seconds;
   }
   rebuild_next();
 }
 void set_layout(const string&layout){
   if(layout!="A"&&layout!="B")throw runtime_error("layout must be A/B");
   for(auto&row:eligible)row.fill(0);
   for(int j=0;j<10;j++){
     int n=(layout=="A"?A_HOSTS:B_HOSTS)[j];
     for(int k=0;k<28;k++)eligible[k][n]=1;
   }
   rebuild_next();
 }
 void set_matrix(const string&path){
   ifstream in(path,ios::binary);if(!in)throw runtime_error("matrix not found: "+path);
   char data[28*32];in.read(data,sizeof(data));if(in.gcount()!=sizeof(data))throw runtime_error("wrong matrix size");
   for(int k=0;k<28;k++){
     int c=0;for(int n=0;n<32;n++){
        auto v=(unsigned char)data[k*32+n];if(v>1)throw runtime_error("invalid matrix entry");
        eligible[k][n]=v;c+=v;
     }
     if(!c)throw runtime_error("uncovered stage");
   }
   rebuild_next();
 }
 void set_stage_work_rates(const double* work){
   for(int k=0;k<28;k++){
     if(!std::isfinite(work[k])||work[k]<0)throw runtime_error("invalid stage workload rate");
     external_stage_work_per_second[k]=work[k];
   }
   rebuild_pressure();
 }
 void rebuild_pressure(){
   for(int n=0;n<32;n++)node_pressure[n]=0.;
   for(int k=0;k<28;k++){
     double total=0.;
     for(int n=0;n<32;n++)if(eligible[k][n])total+=CPU[n];
     stage_pressure[k]=external_stage_work_per_second[k]/max(total,1.e-12);
     stage_pressure_log[k]=float(log1p(max(stage_pressure[k],0.)));
     for(int n=0;n<32;n++)if(eligible[k][n])node_pressure[n]+=stage_pressure[k];
   }
   for(int n=0;n<32;n++)node_pressure_log[n]=float(log1p(max(node_pressure[n],0.)));
 }
 void rebuild_next(){
   for(int stage=0;stage<28;stage++){
     auto&hosts=hosts_by_speed[stage];
     hosts.clear();
     for(int node=0;node<32;node++)if(eligible[stage][node])
       hosts.push_back({node,WORK[stage]/CPU[node]});
     sort(hosts.begin(),hosts.end(),[](Host a,Host b){return a.idle_seconds<b.idle_seconds;});
   }
   for(int stage=0;stage<28;stage++)for(int src=0;src<32;src++){
     double best=numeric_limits<double>::infinity();
     float comm=numeric_limits<float>::infinity();
     for(const auto&host:hosts_by_speed[stage]){
       const int node=host.node;
       comm=min(comm,float(PATH_TIME[src][node]*INPUT[stage]));
       best=min(best,PATH_TIME[src][node]*INPUT[stage]+WORK[stage]/CPU[node]);
     }
     next_comm[stage][src]=comm;
     next_full[stage][src]=float(best);
   }
   rebuild_pressure();
 }
 void use_compact_requests(){
   if(!requests.empty())throw runtime_error("bounded requests must be enabled before any arrivals");
   compact_requests=true;
   ring_requests.assign(8192,Req{});
   max_ring_slots=ring_requests.size();
 }
 Req& R(int rid){
   if(rid<0)throw runtime_error("negative request identity");
   if(!compact_requests){
      if(rid>=int(requests.size())||requests[rid].id!=rid)throw runtime_error("request identity missing");
      return requests[rid];
   }
   Req&q=ring_requests[size_t(rid)%ring_requests.size()];
   if(q.id!=rid)throw runtime_error("bounded request identity missing");
   return q;
 }
 void activate_compact(const Input&x){
   if(ring_requests.empty())throw runtime_error("bounded ring not configured");
   // Normal arrivals use O(1) modulo-slot collision detection. Scanning all
   // slots per arrival would turn this bounded-memory design into O(N * 8192).
   auto active_slot=[&](const Req&q){return q.id>=0 && q.at+DEADLINE>now+1.e-10;};
   auto conflicts=[&](size_t sz){
      if(sz==ring_requests.size())
        return active_slot(ring_requests[size_t(x.id)%sz]);
      for(const auto &q:ring_requests)
        if(active_slot(q)&&size_t(q.id)%sz==size_t(x.id)%sz)return true;
      return false;
   };
   if(conflicts(ring_requests.size())){
     size_t n=ring_requests.size()*2;
     while(conflicts(n)){n*=2;if(n>1u<<24)throw runtime_error("bounded ring capacity overflow");}
     vector<Req> next(n);
     for(auto&old:ring_requests)if(old.id>=0&&old.at+DEADLINE>now+1.e-10){
       auto&dst=next[size_t(old.id)%n];
       if(dst.id>=0)throw runtime_error("ring rehash conflict");
       dst=old;
     }
     ring_requests.swap(next);max_ring_slots=max(max_ring_slots,uint64_t(n));
   }
   Req&q=ring_requests[size_t(x.id)%ring_requests.size()];
   if(q.id>=0&&q.at+DEADLINE>now+1.e-10)throw runtime_error("ring overwrote active deadline");
   q=Req{};q.id=x.id;q.at=x.t;q.user=x.user;q.access=x.access;q.service=x.service;q.src=x.access;
 }
 uint64_t serial=0;int job_ctr=0;
 void push(double t,int type,int idx,int gen,int owner){
  if(t<now-1.e-8)throw runtime_error("event time reversed");
  heap.push(Event{t,++serial,type,idx,gen,owner});
 }
 void settle(int idx){
  Resource&r=resources[idx];double dt=now-r.last;
  if(dt < -1e-8)throw runtime_error("negative settling dt");
   if(idx>=32&&idx<136&&!r.jobs.empty()){
     const double interval=max(0.,now-max(wired_epoch,r.last));
     wired_busy[idx-32]+=interval;
     if(r.jobs.size()>=2)wired_shared[idx-32]+=interval;
   }
  for(Job& j:r.jobs){double amount=min(j.remaining,max(0.,dt)*j.rate);
    j.remaining-=amount;kahan(r.served,r.served_comp,amount);
  }
  r.last=now;
 }
 void allocate(int idx){
  Resource&r=resources[idx];r.gen++;
  if(r.jobs.empty()){trace_kkt(idx);return;}
  double sum_root=0.;
  if(idx>=136){
    double rate=r.cap/r.jobs.size();
    for(auto&j:r.jobs)j.rate=rate;
  }else{
    for(const auto&j:r.jobs)sum_root+=sqrt(max(j.remaining,1.e-14));
    for(auto&j:r.jobs)j.rate=r.cap*sqrt(max(j.remaining,1.e-14))/sum_root;
  }
  double sum_rate=0,dt=numeric_limits<double>::infinity();
  for(const auto&j:r.jobs){sum_rate+=j.rate;dt=min(dt,j.remaining/j.rate);}
  stats.cap_error=max(stats.cap_error,abs(sum_rate-r.cap));
  push(now+max(dt,1.e-10),0,idx,r.gen,-1);
  trace_kkt(idx);
 }
 void add(int idx,double work,int owner,int hop){
  if(!(work>0))throw runtime_error("nonpositive resource work");
  settle(idx);
  Resource&r=resources[idx];int jid=++job_ctr;
  r.jobs.push_back(Job{owner,jid,hop,work,0.});
  kahan(r.submitted,r.submitted_comp,work);
  R(owner).active_res=idx;
  R(owner).active_job=jid;
  allocate(idx);
 }
 void cancel(int idx,int jid){
  Resource&r=resources[idx];settle(idx);
  auto pos=find_if(r.jobs.begin(),r.jobs.end(),[&](const Job &x){return x.id==jid;});
  if(pos==r.jobs.end())throw runtime_error("cancel task missing");
  kahan(r.discarded,r.discarded_comp,max(0.,pos->remaining));
  r.jobs.erase(pos);allocate(idx);
 }
 void resource_done(int idx,int generation){
  Resource&r=resources[idx];
  if(r.gen!=generation){stats.stale++;return;}
  settle(idx);
  vector<Job> done;
  auto it=remove_if(r.jobs.begin(),r.jobs.end(),[&](const Job&j){
    if(j.remaining<=max(1.e-8,j.rate*1.e-8)){
      done.push_back(j);kahan(r.served,r.served_comp,j.remaining);return true;
    }
    return false;
  });
  if(done.empty()){allocate(idx);return;}
  r.jobs.erase(it,r.jobs.end());
  allocate(idx);
  for(const Job&j:done){
    Req&req=R(j.owner);
    if(metrics_enabled)account_segment(req,idx);
    req.active_res=-1;req.active_job=-1;
    if(idx>=136){ready(j.owner);}
    else if(idx<32){finish_stage(j.owner);}
    else{transmit(j.owner,j.hop+1);}
  }
 }
 void offer_stage(const PendingStage&old,const float* next,const unsigned char*next_mask,
                  double when,bool terminal,bool timed_out,int owner){
   StageSample sample{};
   std::memcpy(sample.obs,old.obs,sizeof(sample.obs));
   if(next)std::memcpy(sample.next_obs,next,sizeof(sample.next_obs));
   std::memcpy(sample.mask,old.mask,sizeof(sample.mask));
   if(next_mask)std::memcpy(sample.next_mask,next_mask,sizeof(sample.next_mask));
   else std::memset(sample.next_mask,1,sizeof(sample.next_mask));
   sample.action=old.action;
   sample.reward=float(-(when-old.ready+(timed_out?10.:0.)));
   sample.terminal=terminal?1:0;sample.stage=old.stage;sample.owner=owner;
   sample.policy_version=old.policy_version;sample.dispatch_period=old.dispatch_period;
   sample.timed_out=timed_out?1:0;
   stage_total_observed++;stage_total_terminal+=terminal;stage_total_timeout+=timed_out;
   stage_observed++;
   if(int(stage_reservoir.size())<stage_sample_cap)stage_reservoir.push_back(sample);
   else{
     uint64_t j=std::uniform_int_distribution<uint64_t>(0,stage_observed-1)(stage_rng);
     if(j<uint64_t(stage_sample_cap))stage_reservoir[size_t(j)]=sample;
   }
 }
 void finish_stage_sample(int rid,double when,bool timed_out){
   if(!stage_record_enabled)return;
   auto it=stage_pending.find(rid);
   if(it==stage_pending.end())throw runtime_error("missing source stage decision");
   offer_stage(it->second,nullptr,nullptr,when,true,timed_out,rid);
   stage_pending.erase(it);
 }
#ifndef FAST_USE_SCIPY_BLAS
 // Derived cache only. Rebuild after every weight install or physical restore.
 // Adjacent lanes are independent output neurons; each accumulator still visits
 // input features in the original order, starting from that neuron's bias.
 float enc1[24][64],enc2[64][64],adv[128][64];
 template<int D>
 static void transpose64(float (&dst)[D][64],const float*src){
   for(int j=0;j<64;j++)for(int d=0;d<D;d++)dst[d][j]=src[j*D+d];
 }
 void pack_s24(){
   const float*w=native_s24_weights.data();
   transpose64(enc1,w);
   w+=64*24+64;
   transpose64(enc2,w);
   w+=64*64+64;
   transpose64(adv,w);
 }
 template<int D>
 static inline void dense64(const float (&wt)[D][64],const float*x,const float*b,float*out){
   float z[64];
   copy_n(b,64,z);
   for(int d=0;d<D;d++){
     const float value=x[d];
     for(int j=0;j<64;j++)z[j]+=wt[d][j]*value;
   }
   for(int j=0;j<64;j++)out[j]=max(z[j],0.f);
 }
 // Two nodes from the SAME observation. Tiling by 32 outputs lets the
 // independent accumulators share each loaded weight vector.
 template<int D>
 static inline void encode_pair(const float (&wt)[D][64],const float*x,const float*y,
                                const float*b,float*out_x,float*out_y){
   for(int offset=0;offset<64;offset+=32){
     float zx[32],zy[32];
     copy_n(b+offset,32,zx);
     copy_n(b+offset,32,zy);
     for(int d=0;d<D;d++){
       for(int j=0;j<32;j++){
         const float w=wt[d][offset+j];
         zx[j]+=w*x[d];
         zy[j]+=w*y[d];
       }
     }
     for(int j=0;j<32;j++){
       out_x[offset+j]=max(zx[j],0.f);
       out_y[offset+j]=max(zy[j],0.f);
     }
   }
 }
#endif
 void set_native_s24_weights(const float*data,int count,float epsilon,unsigned seed){
   if(count!=14081)throw runtime_error("Expected exact P7 24->64->64 Dueling advantage parameter shape");
   native_s24_weights.assign(data,data+count);
#ifndef FAST_USE_SCIPY_BLAS
   pack_s24();
#endif
   native_s24_enabled=true;native_s_enabled=false;stage_record_enabled=true;
   explore_epsilon=epsilon;
   if(seed!=0){
     srng.seed(seed);
     // P7 uniformly sampled stage replay is independent of the S epsilon RNG.
     stage_rng.seed(uint64_t(seed)^0x71CB66C39EF2015AULL);
   }
 }
 int native_action24(const float*obs,const unsigned char*mask){
   if(native_s24_weights.size()!=14081)throw runtime_error("P7 S weights not installed");
   const float*p=native_s24_weights.data();
   // encoder0 W(64,24),b64, encoder2 W(64,64),b64, advantage0 W(64,128),b64, advantage2 W64,b1
   const float*W1=p; const float*b1=W1+64*24;
   const float*W2=b1+64;const float*b2=W2+64*64;
   const float*WA=b2+64;const float*bA=WA+64*128;
   const float*WO=bA+64;const float bias=WO[64];
   float h[32][64],global[64]{};
#ifdef FAST_USE_SCIPY_BLAS
   float h1[32][64];
   cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,32,64,24,1.f,obs,24,W1,24,0.f,&h1[0][0],64);
   for(int n=0;n<32;n++)for(int j=0;j<64;j++)h1[n][j]=max(0.f,h1[n][j]+b1[j]);
   cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,32,64,64,1.f,&h1[0][0],64,W2,64,0.f,&h[0][0],64);
   for(int n=0;n<32;n++)for(int j=0;j<64;j++){
     h[n][j]=max(0.f,h[n][j]+b2[j]);
     global[j]+=h[n][j]/32.f;
   }
   float joined[32][128];
   for(int n=0;n<32;n++)for(int j=0;j<64;j++){
     joined[n][j]=h[n][j];joined[n][j+64]=global[j];
   }
   float a[32][64];
   cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,32,64,128,1.f,&joined[0][0],128,WA,128,0.f,&a[0][0],64);
   int best=-1;float bestval=-numeric_limits<float>::infinity();
   for(int n=0;n<32;n++)if(mask[n]){
     float score=bias;
     for(int j=0;j<64;j++)score+=WO[j]*max(0.f,a[n][j]+bA[j]);
     if(s_resource_q_prior){
       const float* f=obs+n*24;
       float cpur=f[0]*20.f;
       float own=f[8]*2.f;
       float service=own/std::max(cpur,std::numeric_limits<float>::epsilon());
       float extra=std::expm1(f[16])+std::expm1(f[17])+std::expm1(f[18]);
       float physical=service+extra+f[5];
       score-=std::log1p(physical);  // centering is action invariant
     }
     if(score>bestval){bestval=score;best=n;}
   }
   return best;
#else
   for(int n=0;n<32;n+=2){
     float x[64],y[64];
     encode_pair(enc1,obs+n*24,obs+(n+1)*24,b1,x,y);
     encode_pair(enc2,x,y,b2,h[n],h[n+1]);
     for(int j=0;j<64;j++){
       global[j]+=h[n][j]/32.f;
       global[j]+=h[n+1][j]/32.f;
     }
   }
   float joined[128];
   copy_n(global,64,joined+64);
   float bestval=-numeric_limits<float>::infinity();int best=-1;
   for(int n=0;n<32;n++)if(mask[n]){
     float advantage=bias;
     float a[64];
     copy_n(h[n],64,joined);
     dense64(adv,joined,bA,a);
     for(int j=0;j<64;j++)advantage+=WO[j]*a[j];
     // Same original P7 resource prior as the BLAS branch above. The scalar
     // fallback must not silently disable an enabled policy input on Windows.
     if(s_resource_q_prior){
       const float* f=obs+n*24;
       float cpur=f[0]*20.f;
       float own=f[8]*2.f;
       float service=own/std::max(cpur,std::numeric_limits<float>::epsilon());
       float extra=std::expm1(f[16])+std::expm1(f[17])+std::expm1(f[18]);
       float physical=service+extra+f[5];
       advantage-=std::log1p(physical);  // centering is action invariant
     }
     if(advantage>bestval){bestval=advantage;best=n;}
   }
   return best;
#endif
 }
 void set_native_s_weights(const float*data,float epsilon,unsigned seed){
   int off=0;
   for(int h=0;h<32;h++)for(int j=0;j<16;j++)fc_weight[h][j]=data[off++];
   for(int h=0;h<32;h++)fc_bias[h]=data[off++];
   for(int h=0;h<32;h++)adv_weight[h]=data[off++];
   adv_bias=data[off++];
   native_s_enabled=true;native_s24_enabled=false;stage_record_enabled=true;
   explore_epsilon=epsilon;
   if(seed!=0)srng.seed(seed);
 }
 int native_action(const float*obs,const unsigned char* mask){
   int best=-1;float bestv=-std::numeric_limits<float>::infinity();
   for(int n=0;n<32;n++)if(mask[n]){
      const float*features=obs+n*16;
      float advantage=adv_bias;
      for(int h=0;h<32;h++){
         float z=fc_bias[h];
         for(int j=0;j<16;j++)z+=fc_weight[h][j]*features[j];
         advantage+=adv_weight[h]*std::max(z,0.f);
      }
      if(advantage>bestv){best=n;bestv=advantage;}
   }
   return best;
 }
 // Price the same continuation that execution allows. The whole-chain flag
 // applies even while comparing first hosts, before a request is pinned.
 float next_idle_seconds(int following,int node) const{
   if(following<0)return 0.f;
   return whole_chain ? float(WORK[following]/CPU[node]) : next_full[following][node];
 }
 int pick(int rid,int stage){
  auto mark=profiling?Timer::now():Timer::time_point{};
  auto record=[&](int slot){
    const auto end=Timer::now();
    feature_profile[slot]+=chrono::duration_cast<chrono::nanoseconds>(end-mark).count();
    mark=end;
  };
  Req&q=R(rid);const int src=q.src;
  // Whole-chain comparisons use the same scheduler for the first stage.
  // Subsequent dispatches have exactly one admissible host, the previous one.
  const bool pinned=whole_chain&&q.stage>0;
  if(pinned&&!eligible[stage][src])throw runtime_error("whole-chain host removed");
  array<double,32> remaining{};array<int,32> counts{};
  for(int i=0;i<32;i++){
    const Resource&r=resources[i];counts[i]=int(r.jobs.size());double dt=now-r.last;
    for(const auto&j:r.jobs)remaining[i]+=max(0.,j.remaining-j.rate*dt);
  }
  array<int,104> linkcounts{};
  for(int i=0;i<104;i++)linkcounts[i]=int(resources[32+i].jobs.size());
  if(profiling)record(0);
  int best=-1;double best_score=numeric_limits<double>::infinity();
  int following=-1;
  if(q.stage+1<LEN[q.service])following=STAGES[START[q.service]+q.stage+1];
  // Callbacks and learned actions (including exploration) overwrite this score.
  if(!scheduler_callback&&!native_s_enabled&&!native_s24_enabled){
   for(int node=0;node<32;node++)if(eligible[stage][node]&&(!pinned||node==src)){
    int path_load=0;
    for(int h=0;h<ROUTE_L[src][node];h++)path_load+=linkcounts[ROUTE[src][node][h]];
    // Exact frozen P3 feature construction: first casts the 32 feature rows to float32.
    float feat0=float(CPU[node]/20.);
    float feat2=float(remaining[node]/20.);
    float feat4=float(double(path_load)/20.);
    float feat5=float(PATH_TIME[src][node]*INPUT[stage]);
    float feat8=float(WORK[stage]/2.);
    float feat14=next_idle_seconds(following,node);
    double capacity=max(double(feat0*20.f),1.e-6);
    double queued=max(double(feat2*20.f),0.);
    double stage_work=max(double(feat8*2.f),0.);
    double path_sec=max(double(feat5),0.);
    double queued_hops=max(double(feat4*20.f),0.);
    double score=(queued+stage_work)/capacity+path_sec*(1.+.06*queued_hops)+.45*max(double(feat14),0.);
    if(score<best_score){best=node;best_score=score;}
   }
  }
  if(scheduler_callback||native_s_enabled||native_s24_enabled||stage_record_enabled){
    if(profiling)record(1);
    int dims=(native_s24_enabled||callback_24_mode)?24:16;
    float obs[32*24]={};unsigned char mask[32]={};
    double link_work[104]{};
    if(dims==24){for(int i=0;i<104;i++){
      const auto&r=resources[32+i];double remain=0.,dt=now-r.last;
      for(const auto&j:r.jobs)remain+=max(0.,j.remaining-j.rate*dt);
      link_work[i]=remain/r.cap;
    }}
    if(profiling)record(2);
    // Current CPU costs depend on the destination, not on the source.
    // Never retain these values after this dispatch.
    double compute[32];
    bool nonnegative=true;
    if(dims==24&&following>=0){
      for(const auto&host:hosts_by_speed[following]){
        const int m=host.node;
        const double queued=remaining[m]+inflight_cpu_work[m];
        nonnegative &= queued>=0.;
        compute[m]=(queued+WORK[following])/CPU[m];
      }
    }
    const float age=dims==24?float(log1p(max(now-q.at,0.))):0.f;
    for(int node=0;node<32;node++){
       mask[node]=eligible[stage][node]&&(!pinned||node==src);
       int len=ROUTE_L[src][node];int pathload=0;
       for(int h=0;h<len;h++)pathload+=linkcounts[ROUTE[src][node][h]];
       float *f=&obs[node*dims];
       f[0]=float(CPU[node]/20.);f[1]=float(counts[node]/10.);
       f[2]=float(remaining[node]/20.);f[3]=float(double(len)/10.);
       f[4]=float(double(pathload)/20.);
       f[5]=float(PATH_TIME[src][node]*INPUT[stage]);
       f[6]=float(src==node);f[7]=float(mask[node]);
       f[8]=float(WORK[stage]/2.);f[9]=float(INPUT[stage]/4.);
       f[10]=dims==24?float(OUTPUT[stage]/4.):0.f;f[11]=float(stage/27.);
       const bool has_next=following>=0&&(!whole_chain||eligible[following][node]);
       if(has_next){f[12]=float(eligible[following][node]);
         f[13]=whole_chain?0.f:next_comm[following][node];
         f[14]=next_idle_seconds(following,node);f[15]=1.f;
       }
       if(dims==24){
          double route_work=0.,bottleneck=0.;
          for(int h=0;h<len;h++){
             const int link=ROUTE[src][node][h];
             route_work+=link_work[link];bottleneck=max(bottleneck,link_work[link]);
          }
          f[16]=float(log1p(max(remaining[node]/CPU[node],0.)));
          f[17]=float(log1p(max(inflight_cpu_work[node]/CPU[node],0.)));
          f[18]=float(log1p(max(route_work,0.)));
          f[19]=float(log1p(max(bottleneck,0.)));
          f[20]=node_pressure_log[node];
          f[21]=stage_pressure_log[stage];
          double nxt=0.;
          if(has_next&&whole_chain){
             nxt=compute[node];
          }else if(has_next){
             nxt=numeric_limits<double>::infinity();
             for(const auto&host:hosts_by_speed[following]){
                // Ordered idle CPU time lower-bounds every remaining cost.
                // Even a tiny negative queued residual disables early exit.
                if(nonnegative&&host.idle_seconds>=nxt)break;
                const int m=host.node;
                if(compute[m]>=nxt)continue;
                double route=0.;
                for(int h=0;h<ROUTE_L[node][m];h++)route+=link_work[ROUTE[node][m][h]];
                double cost=PATH_TIME[node][m]*INPUT[following]+route+compute[m];
                nxt=min(nxt,cost);
             }
          }
          f[22]=float(log1p(max(nxt,0.)));
          f[23]=age;
       }
    }
    if(profiling){
      record(following>=0?3:4);
      ++feature_profile[following>=0?5:6];
    }
    auto it=stage_pending.find(rid);
    if(stage_record_enabled&&it!=stage_pending.end()){
      offer_stage(it->second,obs,mask,now,false,false,rid);
      stage_pending.erase(it);
    }
    if(scheduler_callback){
      best=scheduler_callback(rid,now,stage,obs,mask);
    }else if(native_s_enabled||native_s24_enabled){
      if(unit(srng)<explore_epsilon){
        int legal[32],count=0;
        for(int n=0;n<32;n++)if(mask[n])legal[count++]=n;
        best=legal[std::uniform_int_distribution<int>(0,count-1)(srng)];
      }else{
        const auto start=profiling?Timer::now():Timer::time_point{};
        best=native_s24_enabled?native_action24(obs,mask):native_action(obs,mask);
        if(profiling){inference_ns+=elapsed_ns(start);++network_calls;}
      }
    }
    if(best<0||best>=32||!mask[best])throw runtime_error("invalid learned S action");
    if(stage_record_enabled){
      PendingStage ps{};std::memcpy(ps.obs,obs,sizeof(obs));
      std::memcpy(ps.mask,mask,sizeof(mask));
      ps.ready=now;ps.action=best;ps.stage=stage;ps.policy_version=policy_version;ps.dispatch_period=collection_period;
      stage_pending[rid]=ps;
    }
  }
  if(best<0)throw runtime_error("no deployed stage");
  stats.decisions++;
  return best;
 }
 void ready(int rid){
  Req&r=R(rid);if(r.state!=1)return;
  int stage=STAGES[START[r.service]+r.stage];
  const auto start=profiling?Timer::now():Timer::time_point{};
  r.dest=pick(rid,stage);
  if(metrics_enabled&&r.stage>0){
    auto&row=active_metrics.at(rid).row;
    row.boundaries++;row.colocated+=(r.src==r.dest);
  }
  if(profiling){
    pick_ns+=elapsed_ns(start);
    for(int v:{rid,stage,r.dest})dispatch_hash=(dispatch_hash^uint32_t(v))*1099511628211ULL;
  }
  inflight_cpu_work[r.dest]+=WORK[stage];
  transmit(rid,0);
  trace_request("dispatch",rid,stage);
 }
 void transmit(int rid,int hop){
  Req&r=R(rid);if(r.state!=1)return;
  int src=r.src,dst=r.dest,stage=STAGES[START[r.service]+r.stage];
  if(hop>=ROUTE_L[src][dst]){
    inflight_cpu_work[dst]-=WORK[stage];
    if(abs(inflight_cpu_work[dst])<1.e-10)inflight_cpu_work[dst]=0.;
    if(inflight_cpu_work[dst]<-1.e-7)throw runtime_error("inflight CPU underflow");
    add(dst,WORK[stage],rid,hop);
  }
  else add(32+ROUTE[src][dst][hop],INPUT[stage],rid,hop);
 }
 void finish_stage(int rid){
  Req&r=R(rid);if(r.state!=1)return;
  int original_stage=STAGES[START[r.service]+r.stage];
  int finished_node=r.dest;
  r.src=r.dest;
  if(r.stage+1>=LEN[r.service]){
    finish_stage_sample(rid,now,false);
    r.state=2;r.finish=now;stats.completed++;
    if(metrics_enabled)finish_metrics(r);
    int p=int(r.at/7200.);while(int(periods.size())<=p)periods.push_back({});
    periods[p].done++;periods[p].delay_sum+=now-r.at;periods[p].completed_delay_sum+=now-r.at;
    if(terminal_callback)terminal_callback(rid,now,0);
  }
  else{r.stage++;ready(rid);}
  trace_request("stage_finish",rid,original_stage,finished_node);
 }
 void arrival(int rid){
  Req&r=R(rid);if(r.state!=0)throw runtime_error("duplicate arrival");
  r.state=1;
  if(metrics_enabled){
    ActiveMetrics m{};
    m.row.id=r.id;m.row.service=uint8_t(r.service);m.row.arrival=m.since=r.at;
    if(!active_metrics.emplace(r.id,m).second)throw runtime_error("duplicate active metrics id");
  }
  int p=int(r.at/7200.);while(int(periods.size())<=p)periods.push_back({});
  periods[p].arrived++;
  int first=STAGES[START[r.service]];
  add(136+r.access,INPUT[first],rid,0);
  push(r.at+DEADLINE,1,-1,-1,rid);
  trace_request("arrival",rid);
 }
 void deadline(int rid){
  Req&r=R(rid);if(r.state!=1)return;
  int original_stage=STAGES[START[r.service]+r.stage];
  int original_resource=r.active_res;
  if(r.active_res<0)throw runtime_error("missing active job");
  if(metrics_enabled)account_segment(r,r.active_res);
  if(r.active_res>=32&&r.active_res<136){
    int stage=STAGES[START[r.service]+r.stage];
    inflight_cpu_work[r.dest]-=WORK[stage];
    if(abs(inflight_cpu_work[r.dest])<1.e-10)inflight_cpu_work[r.dest]=0.;
    if(inflight_cpu_work[r.dest]<-1.e-7)throw runtime_error("cancel inflight CPU underflow");
  }
  cancel(r.active_res,r.active_job);
  r.active_res=r.active_job=-1;
  finish_stage_sample(rid,now,true);
  r.state=3;r.finish=now;stats.timeouts++;
  if(metrics_enabled)finish_metrics(r);
  int p=int(r.at/7200.);while(int(periods.size())<=p)periods.push_back({});
  periods[p].timed_out++;periods[p].delay_sum+=11.5;
  if(terminal_callback)terminal_callback(rid,now,1);
  if(trace_active()){
    trace_begin("timeout");trace_fd<<",\"time_s\":"<<now<<",\"rid\":"<<rid
              <<",\"stage\":"<<original_stage<<",\"resource\":"<<original_resource;
    trace_finish();
  }
 }
 // Versioned native P9-V1 physical checkpoint: restore event heap, active
 // jobs, work accumulators, deadlines and stage attribution. Pointers forbidden.
 template<class T> static void write_pod(ofstream&f,const T&v){
   static_assert(std::is_trivially_copyable<T>::value,"POD state required");
   f.write(reinterpret_cast<const char*>(&v),sizeof(T));
   if(!f)throw runtime_error("native checkpoint write failed");
 }
 template<class T> static void read_pod(ifstream&f,T&v){
   static_assert(std::is_trivially_copyable<T>::value,"POD state required");
   f.read(reinterpret_cast<char*>(&v),sizeof(T));
   if(!f)throw runtime_error("native checkpoint truncated");
 }
 template<class T> static void write_vector(ofstream&f,const vector<T>&a){
   static_assert(std::is_trivially_copyable<T>::value,"POD vector required");
   uint64_t n=a.size();write_pod(f,n);
   if(n)f.write(reinterpret_cast<const char*>(a.data()),n*sizeof(T));
   if(!f)throw runtime_error("native checkpoint vector write failed");
 }
 // Req is 64 bytes under the frozen C++ ABI, including four unnamed
 // alignment-padding bytes before user. Raw write_vector<Req> leaked allocator
 // noise into the physical checkpoint SHA despite equal physical fields.
 // Emit the SAME frozen ABI layout with canonical zeroed padding, without
 // changing a single request value, event, RNG or scheduling operation.
 static void write_req_vector(ofstream&f,const vector<Req>&a){
   const uint64_t n=a.size();write_pod(f,n);
   for(const auto &r:a){
     array<char,sizeof(Req)> buffer{};
#define PACK_REQ(field) memcpy(buffer.data()+offsetof(Req,field), &r.field, sizeof(r.field))
     PACK_REQ(at);PACK_REQ(finish);PACK_REQ(id);PACK_REQ(access);
     PACK_REQ(service);PACK_REQ(user);PACK_REQ(stage);PACK_REQ(src);
     PACK_REQ(dest);PACK_REQ(active_res);PACK_REQ(active_job);PACK_REQ(state);
#undef PACK_REQ
     f.write(buffer.data(),buffer.size());
   }
   if(!f)throw runtime_error("canonical request checkpoint write failed");
 }
 // Other POD checkpoint records have unnamed ABI padding too. Canonicalize
 // only the on-disk representation, retaining native field sizes/offsets.
 static void write_job_vector(ofstream&f,const vector<Job>&a){
   const uint64_t n=a.size();write_pod(f,n);
   for(const auto&r:a){
     array<char,sizeof(Job)> buf{};
#define PACK_JOB(field) memcpy(buf.data()+offsetof(Job,field),&r.field,sizeof(r.field))
     PACK_JOB(owner);PACK_JOB(id);PACK_JOB(hop);
     PACK_JOB(remaining);PACK_JOB(rate);
#undef PACK_JOB
     f.write(buf.data(),buf.size());
   }
   if(!f)throw runtime_error("canonical job checkpoint write failed");
 }
 static void write_input_vector(ofstream&f,const vector<Input>&a){
   const uint64_t n=a.size();write_pod(f,n);
   for(const auto&r:a){
     array<char,sizeof(Input)> buf{};
#define PACK_INPUT(field) memcpy(buf.data()+offsetof(Input,field),&r.field,sizeof(r.field))
     PACK_INPUT(t);PACK_INPUT(id);PACK_INPUT(user);
     PACK_INPUT(access);PACK_INPUT(service);
#undef PACK_INPUT
     f.write(buf.data(),buf.size());
   }
   if(!f)throw runtime_error("canonical input checkpoint write failed");
 }
 static void write_period_vector(ofstream&f,const vector<PeriodScore>&a){
   const uint64_t n=a.size();write_pod(f,n);
   for(const auto&r:a){
     array<char,sizeof(PeriodScore)> buf{};
#define PACK_PERIOD(field) memcpy(buf.data()+offsetof(PeriodScore,field),&r.field,sizeof(r.field))
     PACK_PERIOD(arrived);PACK_PERIOD(done);PACK_PERIOD(timed_out);
     PACK_PERIOD(delay_sum);PACK_PERIOD(completed_delay_sum);
#undef PACK_PERIOD
     f.write(buf.data(),buf.size());
   }
   if(!f)throw runtime_error("canonical period checkpoint write failed");
 }
 template<class T> static void read_vector(ifstream&f,vector<T>&a,uint64_t max_items){
   static_assert(std::is_trivially_copyable<T>::value,"POD vector required");
   uint64_t n;read_pod(f,n);
   if(n>max_items)throw runtime_error("native checkpoint vector exceeds limit");
   a.resize(n);
   if(n)f.read(reinterpret_cast<char*>(a.data()),n*sizeof(T));
   if(!f)throw runtime_error("native checkpoint vector truncated");
 }
 void save_checkpoint(const string&filename){
   if(scheduler_callback||terminal_callback)
     throw runtime_error("callback pointers cannot be serialized");
   if(!finished_metrics.empty())throw runtime_error("drain terminal metrics before checkpoint");
   ofstream f(filename,ios::binary|ios::trunc);
   if(!f)throw runtime_error("native checkpoint open failed");
   const char magic[16]="P9FMLFLOWV4CHK";
   f.write(magic,16);
   write_pod(f,CPU);write_pod(f,WORK);write_pod(f,INPUT);write_pod(f,OUTPUT);
   write_pod(f,now);write_pod(f,serial);write_pod(f,job_ctr);
   write_pod(f,compact_requests);write_pod(f,max_ring_slots);
   write_pod(f,stats);write_pod(f,has_switch);write_pod(f,switch_at);
   write_pod(f,switched);
   write_pod(f,native_s_enabled);write_pod(f,native_s24_enabled);
   write_pod(f,stage_record_enabled);write_pod(f,callback_24_mode);write_pod(f,s_resource_q_prior);
   write_pod(f,explore_epsilon);
   write_pod(f,policy_version);write_pod(f,collection_period);
   write_pod(f,stage_total_observed);write_pod(f,stage_total_terminal);write_pod(f,stage_total_timeout);
   f.write(reinterpret_cast<const char*>(eligible.data()),sizeof(eligible));
   f.write(reinterpret_cast<const char*>(inflight_cpu_work),sizeof(inflight_cpu_work));
   f.write(reinterpret_cast<const char*>(external_stage_work_per_second),sizeof(external_stage_work_per_second));
   f.write(reinterpret_cast<const char*>(fc_weight),sizeof(fc_weight));
   f.write(reinterpret_cast<const char*>(fc_bias),sizeof(fc_bias));
   f.write(reinterpret_cast<const char*>(adv_weight),sizeof(adv_weight));
   write_pod(f,adv_bias);
   write_vector(f,native_s24_weights);
   write_req_vector(f,requests);write_req_vector(f,ring_requests);
   write_input_vector(f,pending_arrivals);write_period_vector(f,periods);
   write_pod(f,whole_chain);write_pod(f,metrics_enabled);
   write_pod(f,uint64_t(active_metrics.size()));
   for(const auto&kv:active_metrics)write_pod(f,kv.second);
   for(const auto&r:resources){
     write_pod(f,r.cap);write_pod(f,r.last);
     write_pod(f,r.submitted);write_pod(f,r.served);write_pod(f,r.discarded);
     write_pod(f,r.submitted_comp);write_pod(f,r.served_comp);write_pod(f,r.discarded_comp);
     write_pod(f,r.gen);write_job_vector(f,r.jobs);
   }
   auto events=heap;
   uint64_t total=events.size();write_pod(f,total);
   while(!events.empty()){write_pod(f,events.top());events.pop();}
   uint64_t m=stage_pending.size();write_pod(f,m);
   for(const auto &kv:stage_pending){write_pod(f,kv.first);write_pod(f,kv.second);}
   write_vector(f,stage_reservoir);write_pod(f,stage_observed);
   std::ostringstream os;os<<srng;
   string rng_state=os.str();uint64_t len=rng_state.size();write_pod(f,len);
   f.write(rng_state.data(),len);
   std::ostringstream stage_os;stage_os<<stage_rng;
   string stage_state=stage_os.str();uint64_t stage_len=stage_state.size();write_pod(f,stage_len);
   f.write(stage_state.data(),stage_len);
   if(!f)throw runtime_error("native checkpoint write failed");
 }
 void restore_checkpoint(const string&filename){
   if(scheduler_callback||terminal_callback)
      throw runtime_error("cannot restore into callback engine");
   ifstream f(filename,ios::binary);
   if(!f)throw runtime_error("native checkpoint missing");
   char header[16]{};f.read(header,16);
   if((std::memcmp(header,"P9FMLFLOWV4CHK",15)!=0 || header[15]!=0))throw runtime_error("native checkpoint schema mismatch");
   auto check_table=[&](const auto&table){
     array<char,sizeof(table)> saved{};
     f.read(saved.data(),saved.size());
     if(!f||memcmp(saved.data(),table,saved.size())!=0)throw runtime_error("native checkpoint scenario mismatch");
   };
   check_table(CPU);check_table(WORK);check_table(INPUT);check_table(OUTPUT);
   read_pod(f,now);read_pod(f,serial);read_pod(f,job_ctr);
   read_pod(f,compact_requests);read_pod(f,max_ring_slots);
   read_pod(f,stats);read_pod(f,has_switch);read_pod(f,switch_at);
   read_pod(f,switched);read_pod(f,native_s_enabled);read_pod(f,native_s24_enabled);
   read_pod(f,stage_record_enabled);read_pod(f,callback_24_mode);read_pod(f,s_resource_q_prior);
   read_pod(f,explore_epsilon);
   read_pod(f,policy_version);read_pod(f,collection_period);
   read_pod(f,stage_total_observed);read_pod(f,stage_total_terminal);read_pod(f,stage_total_timeout);
   f.read(reinterpret_cast<char*>(eligible.data()),sizeof(eligible));
   f.read(reinterpret_cast<char*>(inflight_cpu_work),sizeof(inflight_cpu_work));
   f.read(reinterpret_cast<char*>(external_stage_work_per_second),sizeof(external_stage_work_per_second));
   f.read(reinterpret_cast<char*>(fc_weight),sizeof(fc_weight));
   f.read(reinterpret_cast<char*>(fc_bias),sizeof(fc_bias));
   f.read(reinterpret_cast<char*>(adv_weight),sizeof(adv_weight));
   read_pod(f,adv_bias);
   read_vector(f,native_s24_weights,20000);
   read_vector(f,requests,10000000);read_vector(f,ring_requests,1<<24);
   read_vector(f,pending_arrivals,2000000);read_vector(f,periods,1000000);
   read_pod(f,whole_chain);read_pod(f,metrics_enabled);
   if(whole_chain&&!chain_layout(eligible))throw runtime_error("invalid whole-chain checkpoint");
   active_metrics.clear();finished_metrics.clear();
   uint64_t count;read_pod(f,count);
   const auto&tab=compact_requests?ring_requests:requests;
   if(count>tab.size()||(!metrics_enabled&&count))throw runtime_error("invalid active metrics count");
   for(uint64_t i=0;i<count;i++){
     ActiveMetrics m;read_pod(f,m);
     const auto&r=R(m.row.id);
     if(r.state!=1||r.service!=m.row.service||r.at!=m.row.arrival||
        !active_metrics.emplace(r.id,m).second)throw runtime_error("invalid active metrics row");
   }
   if(metrics_enabled)for(const auto&r:tab)
     if(r.state==1&&!active_metrics.count(r.id))throw runtime_error("missing active metrics row");
   for(auto&r:resources){
     double cap;read_pod(f,cap);
     if(cap!=r.cap)throw runtime_error("checkpoint resource capacity mismatch");
     read_pod(f,r.last);
     read_pod(f,r.submitted);read_pod(f,r.served);read_pod(f,r.discarded);
     read_pod(f,r.submitted_comp);read_pod(f,r.served_comp);read_pod(f,r.discarded_comp);
     read_pod(f,r.gen);read_vector(f,r.jobs,100000);
   }
   uint64_t events;read_pod(f,events);
   if(events>2000000)throw runtime_error("checkpoint event heap too big");
   while(!heap.empty())heap.pop();
   for(uint64_t i=0;i<events;i++){Event item;read_pod(f,item);heap.push(item);}
   uint64_t stage_count;read_pod(f,stage_count);
   if(stage_count>100000)throw runtime_error("checkpoint stage pending too big");
   stage_pending.clear();
   for(uint64_t i=0;i<stage_count;i++){
     int key;PendingStage item;read_pod(f,key);read_pod(f,item);
     stage_pending.emplace(key,item);
   }
   read_vector(f,stage_reservoir,4096);read_pod(f,stage_observed);
   uint64_t rnglen;read_pod(f,rnglen);
   if(rnglen>20000)throw runtime_error("checkpoint RNG state too large");
   string state(rnglen,'\0');f.read(state.data(),rnglen);
   std::istringstream in(state);in>>srng;
   uint64_t stage_rng_len;read_pod(f,stage_rng_len);
   if(stage_rng_len>20000)throw runtime_error("checkpoint stage RNG too large");
   string stage_state(stage_rng_len,'\0');f.read(stage_state.data(),stage_rng_len);
   std::istringstream in_stage(stage_state);in_stage>>stage_rng;
   if(!f || !in || !in_stage)throw runtime_error("checkpoint RNG state corrupt");
   wired_epoch=now;wired_busy.fill(0.);wired_shared.fill(0.);
   if(compact_requests&&ring_requests.empty())throw runtime_error("checkpoint bounded ring missing");
   if(native_s24_enabled&&native_s24_weights.size()!=14081)
      throw runtime_error("checkpoint S24 weights missing");
#ifndef FAST_USE_SCIPY_BLAS
   if(native_s24_enabled)pack_s24();
#endif
   rebuild_next();
 }
 void read_input(const string&path,double end){
  ifstream fin(path,ios::binary);if(!fin)throw runtime_error("cannot read input");
  Input x;vector<Input> all;
  while(fin.read(reinterpret_cast<char*>(&x),sizeof(x))){
    if(x.t<end+DEADLINE+1.e-6)all.push_back(x);
  }
  sort(all.begin(),all.end(),[](const Input&a,const Input&b){if(a.t!=b.t)return a.t<b.t;return a.id<b.id;});
  int mx=-1;for(const auto&a:all)mx=max(mx,a.id);
  requests.resize(mx+1);
  for(const auto&a:all){
    if(a.id<0||a.access<0||a.access>=32||a.service<0||a.service>=10)throw runtime_error("illegal arrival");
    Req&q=requests[a.id];
    if(q.id!=-1)throw runtime_error("duplicate recorded id");
    q.id=a.id;q.at=a.t;q.user=a.user;q.access=a.access;q.service=a.service;q.src=a.access;
    push(a.t,2,-1,-1,a.id);
  }
  cerr<<"read "<<all.size()<<" actual external arrivals through t="<<end+DEADLINE<<"\n";
 }
 void add_batch(const Input*input,int count){
  for(int j=0;j<count;j++){
    const auto &x=input[j];
    if(x.id<0||x.access<0||x.access>=32||x.service<0||x.service>=10)
      throw runtime_error("invalid external arrival");
    if(compact_requests){
       int index=int(pending_arrivals.size());
       pending_arrivals.push_back(x);
       push(x.t,2,-1,-1,index);
    }else{
       if(x.id>=int(requests.size()))requests.resize(x.id+1);
       Req&q=requests[x.id];if(q.id!=-1)throw runtime_error("duplicate request id");
       q.id=x.id;q.at=x.t;q.user=x.user;q.access=x.access;q.service=x.service;q.src=x.access;
       push(x.t,2,-1,-1,x.id);
    }
  }
 }
 void advance(double end){
  if(end<now)throw runtime_error("macro time decreased");
  while(!heap.empty()&&heap.top().at<=end){
    Event e=heap.top();heap.pop();now=e.at;stats.events++;
    if(stats.events%3000000==0){
      std::cerr<<"NATIVE_EVENTS "<<stats.events<<" physical_now="<<std::setprecision(15)<<now
        <<" heap="<<heap.size()<<" processed="<<stats.completed+stats.timeouts<<"\n";
    }
    if(e.type==0)resource_done(e.idx,e.gen);
    else if(e.type==1)deadline(e.owner);
    else if(e.type==2){
      if(compact_requests){const auto x=pending_arrivals.at(size_t(e.owner));activate_compact(x);arrival(x.id);}
      else arrival(e.owner);
    }
    else throw runtime_error("bad event type");
  }
  now=end;
  if(compact_requests && std::abs(std::fmod(end,7200.))<1.e-7){
     // Client contract: all injected arrivals belong to the completed macro.
     // No event of type arrival can remain after the boundary.
     auto heap_copy=heap;
     while(!heap_copy.empty()){
       if(heap_copy.top().type==2)throw runtime_error("future scheduled arrivals beyond completed macro");
       heap_copy.pop();
     }
     pending_arrivals.clear();
  }
 }
 void run(double end){
  while(!heap.empty()&&heap.top().at<=end+DEADLINE+1.e-8){
    Event e=heap.top();heap.pop();now=e.at;stats.events++;
    if(has_switch&&!switched&&e.at>switch_at){
      // The first event after the macro switch must retain its TRUE event
      // timestamp; rewinding 'now' to switch_at corrupts resource settling.
      // Only layout eligibility changes at the switch, not any active jobs.
      set_layout(switch_layout);switched=true;trace_layout(switch_at);
    }
    if(e.type==0)resource_done(e.idx,e.gen);
    else if(e.type==1)deadline(e.owner);
    else if(e.type==2){
      if(compact_requests){const auto x=pending_arrivals.at(size_t(e.owner));activate_compact(x);arrival(x.id);}
      else arrival(e.owner);
    }
    else throw runtime_error("bad event type");
  }
  if(has_switch&&!switched&&switch_at<=end){now=switch_at;set_layout(switch_layout);switched=true;trace_layout(switch_at);}
  now=end+DEADLINE+1e-6;
  for(int i=0;i<168;i++)settle(i);
  for(const auto&r:resources){
    double rest=0;for(const auto&j:r.jobs)rest+=j.remaining;
    stats.work_error=max(stats.work_error,abs(r.submitted-r.served-r.discarded-rest));
  }
 }
 void write_output(const string&path,double end){
  ofstream o(path,ios::binary);if(!o)throw runtime_error("write failed");
  for(const Req&r:requests)if(r.id!=-1&&r.at<end){
    int32_t id=r.id;uint8_t status=uint8_t(r.state);double finish=r.finish;
    o.write((char*)&id,4);o.write((char*)&status,1);o.write((char*)&finish,8);
  }
 }
};
#ifndef FAST_ENGINE_LIBRARY
int main(int argc,char**argv){
 try{
  string pathin="",pathout="",layout="A",matin="",matnext="",switch_to="",trace_path="",manifest_path="";double end=7200;uint64_t trace_limit=50000;
  for(int i=1;i<argc;i++){
   string x=argv[i];if(i+1>=argc)throw runtime_error("missing flag value");
   if(x=="--in")pathin=argv[++i];
   else if(x=="--out")pathout=argv[++i];
   else if(x=="--layout")layout=argv[++i];
   else if(x=="--end")end=stod(argv[++i]);
   else if(x=="--matrix")matin=argv[++i];
   else if(x=="--matrix-next")matnext=argv[++i];
   else if(x=="--switch")switch_to=argv[++i];
   else if(x=="--trace")trace_path=argv[++i];
   else if(x=="--trace-manifest")manifest_path=argv[++i];
   else if(x=="--trace-limit")trace_limit=stoull(argv[++i]);
   else throw runtime_error("unknown argument "+x);
  }
  if(pathin.empty()||pathout.empty())throw runtime_error("--in and --out required");
  auto t0=chrono::steady_clock::now();Engine sim(layout);
  if(!matin.empty())sim.set_matrix(matin);
  if(!trace_path.empty()){
    if(manifest_path.empty())throw runtime_error("--trace-manifest is required with --trace");
    sim.enable_trace(trace_path,manifest_path,trace_limit);
  }
  if(!switch_to.empty()||!matnext.empty()){
    sim.has_switch=true;sim.switch_layout=switch_to;
    if(!matnext.empty())throw runtime_error("matrix-next not yet implemented; do not pretend switch worked");
  }
  sim.read_input(pathin,end);sim.run(end);sim.write_output(pathout,end);
  if(sim.trace_fd.is_open())sim.trace_fd.flush();
  double t=chrono::duration<double>(chrono::steady_clock::now()-t0).count();
  cout<<setprecision(16)<<"{\"layout\":\""<<layout<<"\",\"physical_seconds\":"<<end
      <<",\"wall_seconds\":"<<t<<",\"events\":"<<sim.stats.events
      <<",\"decisions\":"<<sim.stats.decisions<<",\"completed\":"<<sim.stats.completed
      <<",\"timed_out\":"<<sim.stats.timeouts<<",\"stale\":"<<sim.stats.stale
      <<",\"capacity_error\":"<<sim.stats.cap_error<<",\"work_error\":"<<sim.stats.work_error<<"}\n";
  if(sim.stats.work_error>1.e-6||sim.stats.cap_error>1.e-8)return 3;
  return 0;
 }catch(const exception&e){cerr<<"native_exact failure: "<<e.what()<<"\n";return 2;}
}

#endif  // FAST_ENGINE_LIBRARY

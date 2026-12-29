#include "scenario.hpp"
#ifdef AGENTD183
#include "execution183.hpp"
#ifndef AGENTD182
#error "183 relies on the 182 hardware and finite-arrival configuration"
#endif
#endif
#ifdef AGENTD182
#include "execution182.hpp"
#if !defined(AGENTD181_FINITE) || !defined(REBUILD121_EXACT)
#error "AGENTD182 requires finite arrivals and exact work accounting"
#endif
#endif
#ifdef AGENTD181
#include "network181.hpp"
#endif
#ifdef REBUILD30_ACCEPTANCE
#include "resource_profile.hpp"
#endif
#if defined(REBUILD27_MODE) && !defined(REBUILD25_ACCEPTANCE)
#error "REBUILD27_MODE requires the acceptance build"
#endif
#ifdef REBUILD25_ACCEPTANCE
#define PLACEMENT_DIAGNOSTICS
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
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
// Finish-PF uses the minimum work in the active service catalog.
constexpr double CPU_REFERENCE_WORK=*min_element(WORK,WORK+STAGE_COUNT);
static_assert(CPU_REFERENCE_WORK>0.);
using RequestId = int64_t;
using Layout = array<array<uint8_t,32>,STAGE_COUNT>;
struct Input {double t; RequestId id; int64_t user; int32_t access,service;};

Layout checked_layout(const uint8_t* data,size_t length,
                      const double* ram_limit=NODE_RAM,const double* ssd_limit=NODE_SSD) {
  if (!data || length != LAYOUT_SIZE) throw runtime_error("expected 704 layout bytes");
  Layout result{};
  array<double,32> ram{}, ssd{};
  for (int k=0; k<STAGE_COUNT; ++k) {
    bool covered=false;
    for (int v=0; v<32; ++v) {
      auto bit=data[32*k+v];
      if (bit>1) throw runtime_error("non-binary layout");
      if (!bit) continue;
      ram[v]+=STAGE_RAM[k];
      ssd[v]+=STAGE_SSD[k];
      if (ram[v]>ram_limit[v]) throw runtime_error("RAM exceeded at node "+to_string(v));
      if (ssd[v]>ssd_limit[v]) throw runtime_error("SSD exceeded at node "+to_string(v));
      result[k][v]=1;
      covered=true;
    }
    if (!covered) throw runtime_error("missing stage "+to_string(k+1));
  }
  return result;
}

Layout read_matrix(const string& path) {
  ifstream in(path,ios::binary);
  array<uint8_t,LAYOUT_SIZE> data{};
  if (!in.read(reinterpret_cast<char*>(data.data()),data.size()) || in.peek()!=EOF)
    throw runtime_error("expected a 704-byte matrix file: "+path);
  return checked_layout(data.data(),data.size());
}
struct Event {double at;uint64_t serial;int type,idx;int64_t gen;RequestId owner;};
// type 0=resource [priority 0], 2=arrival [priority 2]
struct Later {
 bool operator()(const Event&a,const Event&b)const{
  if(a.at!=b.at)return a.at>b.at;
  if(a.type!=b.type)return a.type>b.type;
  return a.serial>b.serial;
 }
};
struct Req {
#ifdef REBUILD30_ACCEPTANCE
 uint32_t frame=0;
#endif
#ifdef PLACEMENT_DIAGNOSTICS
 double last_completion=0, elapsed[4]{};
 double cpu_seconds[3]{}, wired_seconds[3]{};
 unsigned char host[3]{};
#endif
 double at=0,finish=-1;
 RequestId id=-1; int32_t access=-1,service=-1; int64_t user=-1;
 int stage=0,src=0,dest=-1,active_res=-1,state=0; int64_t active_job=-1;
 // state 0=not arrived, 1=active, 2=completed
};
struct Job {
 RequestId owner; int64_t id; int hop;double remaining,rate;
#ifdef REBUILD60
 double weight=0,tag=0;
#endif
};
#ifdef REBUILD60
#include "virtual_queue.hpp"
#endif
// Derived at CPU allocation only. Never serialized or used to advance time.
struct CpuTotals {
 double work=0.,rate=0.,first_finish=-1.;
};
struct Resource
#ifdef REBUILD60
 : gps::Queue
#endif
{
 double cap=0,last=0,submitted=0,served=0,discarded=0;
 double submitted_comp=0,served_comp=0,discarded_comp=0;
 int64_t gen=0;
#ifndef REBUILD60
 vector<Job> jobs;
#endif
 double left(const Job& j,double dt) const {
#ifdef REBUILD60
   return residual(j,cap*dt);
#else
   return max(0.,j.remaining-j.rate*dt);
#endif
 }
 double backlog(double dt) const {
#ifdef REBUILD60
   return outstanding(cap*dt);
#else
   double total=0.;
   for(const auto& j:jobs)total+=left(j,dt);
   return total;
#endif
 }
 double share(const Job& j) const {
#ifdef REBUILD60
   return cap*j.weight/sum.weights;
#else
   return j.rate;
#endif
 }
#ifdef REBUILD25_ACCEPTANCE
 double busy_seconds=0,shared_seconds=0;
 void account(double dt){
   if(!jobs.empty())busy_seconds+=dt;
   if(jobs.size()>1)shared_seconds+=dt;
 }
#endif
};
inline void kahan(double&total,double&corr,double increment){
 double y=increment-corr;double t=total+y;corr=(t-total)-y;total=t;
}
struct PeriodScore {int arrived=0,done=0,timed_out=0;double delay_sum=0.,completed_delay_sum=0.;};
using SchedulerCB=int (*)(RequestId,double,int,const float*,const unsigned char*);
using TerminalCB=void (*)(RequestId,double,int);
struct StageSample {
 float obs[768],next_obs[768];
 uint8_t mask[32],next_mask[32];
 int32_t action;float reward;int32_t terminal,stage,policy_version,dispatch_period,timed_out; RequestId owner;
};
struct PendingStage {
 float obs[768];uint8_t mask[32];int action,stage,policy_version,dispatch_period;
 double ready;
};
struct Stat {uint64_t events=0,stale=0,decisions=0,completed=0,timeouts=0;
 double work_error=0,cap_error=0;
};
#ifdef REBUILD58
#include "risk.hpp"
#endif
#ifdef AGENTD181
class Engine: public Network181 {
#else
class Engine{
#endif
public:
#ifdef REBUILD58
 RiskClock risk;
#endif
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
#ifdef AGENTD174
 // A physical fork copies value-owned state only. Never share a trace file.
 struct ForkTrace : ofstream {
   ForkTrace()=default;
   ForkTrace(const ForkTrace& src) : ofstream() {
     if(src.is_open())throw logic_error("cannot fork an active trace");
   }
 } trace_fd;
#else
 ofstream trace_fd;
#endif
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
   for(int k=0;k<STAGE_COUNT;k++)for(int n=0;n<32;n++)trace_fd<<(eligible[k][n]?'1':'0');
   trace_fd<<'"';trace_finish();
 }
 void trace_kkt(int idx){
   if(!trace_active())return;
   const auto&r=resources[idx];trace_begin("kkt");
   trace_fd<<",\"time_s\":"<<now<<",\"resource\":"<<idx
           <<",\"capacity\":"<<r.cap<<",\"jobs\":[";
   for(size_t i=0;i<r.jobs.size();++i){
     if(i)trace_fd<<',';
     const auto&j=r.jobs[i];trace_fd<<'['<<j.id<<','<<r.left(j,0)<<','<<r.share(j)<<']';
   }
   trace_fd<<']';trace_finish();
 }
 void trace_request(const char*kind,RequestId rid,int stage_override=-1,int node_override=-1){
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
   }
   trace_finish();
 }
 double now=0;
 vector<Req> requests;
 bool compact_requests=false;
 vector<Req> ring_requests;
#ifdef REBUILD51_OPEN
 // Owner IDs survive arbitrary lifetimes. Reuse slots only after completion.
 // The stack order is part of the snapshot (history scans in slot order).
 unordered_map<RequestId,size_t> live_slots;
 vector<size_t> free_slots;
 void restore_slots(ifstream& f){
   read_vector(f,free_slots,ring_requests.size());
   live_slots.clear();
   vector<bool> free(ring_requests.size());
   for(size_t slot:free_slots){
     if(slot>=free.size() || free[slot])throw runtime_error("invalid free slot");
     free[slot]=true;
   }
   for(size_t i=0;i<ring_requests.size();++i){
     const auto& q=ring_requests[i];
     if(free[i]){
       if(q.state!=2)throw runtime_error("invalid completed slot");
     }else if(q.state!=1 || q.id<0 || !live_slots.emplace(q.id,i).second){
       throw runtime_error("invalid live slot");
     }
   }
 }
#endif
 vector<Input> pending_arrivals;
 // Installed only by the generated environment. Raw input tapes are unchanged.
 function<bool(Input&)> on_opportunity;
 function<void(const Req&)> on_completion;
 uint64_t max_ring_slots=0;
 array<Resource,168> resources;
#ifdef AGENTD173
#if !defined(REBUILD111) || !defined(REBUILD121_EXACT) || defined(REBUILD129_LOAD)
#error "AGENTD173 requires the full open demand, dynamic quota and exact in-flight profiles"
#endif
 // Passive, period-local diagnostics. Never sampled by the scheduler.
 int scored_periods=0;
 array<double,STAGE_COUNT*32> dispatch173{};
 array<double,STAGE_COUNT*104> link_mbit173{};
#ifdef AGENTD174
 array<vector<int>,STAGE_COUNT> deployed174;
 vector<Job> due174;
 array<double,STAGE_COUNT*136+32> dwell174{};
 double period_start174=0;
#ifdef AGENTD175
#include "feedback175.hpp"
#endif
 // Each request has exactly one active resource. Charge a finished visit
 // before changing the stage or last_completion. On the right boundary
 // charge only the still-open fragment, and start its next fragment afresh.
 void charge174(const Req& q,int resource) {
   if(q.at>=double(scored_periods)*7200.)return; // unscored tail arrivals
   if(resource<0 || resource>=168)throw logic_error("missing active resource");
   const int stage=STAGES[START[q.service]+q.stage];
   const int key=resource<32?stage*32+resource:
       resource<136?704+stage*104+(resource-32):2992+(resource-136);
   const double begin=resource>=136?q.at:q.last_completion;
   dwell174[key]+=now-max(period_start174,begin);
 }
#endif
 double busy173(int i) const {
   const auto& r=resources[i];
   return r.busy_seconds+(r.jobs.empty()?0.:now-r.last);
 }
#endif
#ifdef REBUILD138_AUDIT
 array<double,22*104> entered138{};
 double radio138=0.;
#endif
#ifdef REBUILD95_AUDIT
 // Passive counters for one open first period. No heap, priority or time changes.
 array<int,2> watch95{{-1,-1}};
 array<array<int,2>,136> active95{};
 array<double,136> overlap95{}, residence95{};
 array<double,22*32> dispatch95{};
 void change95(int idx,RequestId owner,int delta){
   if(idx>=136 || watch95[0]<0)return;
   const Req& q=R(owner);
   int key=(START[q.service]+q.stage)*32+q.dest;
   for(int k=0;k<2;++k){
     if(watch95[k]==key && (active95[idx][k]+=delta)<0)
       throw runtime_error("REBUILD95 negative count");
   }
 }
#endif
#ifdef REBUILD25_ACCEPTANCE
 enum Comparison { ShortestPath=1, EqualCPU=2, EqualWired=4 };
 unsigned comparison=0;
#endif
 array<CpuTotals,32> cpu_totals{};
#ifdef REBUILD60
 gps::Calendar heap;
#else
 priority_queue<Event,vector<Event>,Later> heap;
#endif
 array<array<float,32>,STAGE_COUNT> next_full;
 // Derived only: rebuilt on layout changes and physical checkpoint restore.
 array<array<float,32>,STAGE_COUNT> next_comm;
 struct Host {int node; double idle_seconds;};
 array<vector<Host>,STAGE_COUNT> hosts_by_speed;
 float node_pressure_log[32]{},stage_pressure_log[STAGE_COUNT]{};
 Layout eligible{};
 bool layout_ready=false;

 Stat stats;
 bool native_s_enabled=false,native_s24_enabled=false,stage_record_enabled=false;
 bool s_resource_q_prior=false;
 std::vector<float> native_s24_weights;
 double external_stage_work_per_second[STAGE_COUNT]{};
 double stage_pressure[STAGE_COUNT]{}, node_pressure[32]{},inflight_cpu_work[32]{};
#ifdef REBUILD121_AUDIT
 // Binary64 work in [1/8,2) is a multiple of 2^-55 Gcycles. A 4x
 // accelerator lowers the minimum to 1/32, requiring two more bits.
#ifdef AGENTD183
 // Effective binary64 work lies in [2^-7,2). The existing 2^32 ledger
 // magnitude check bounds scaled values by 2^91, inside signed 128 bits.
 static constexpr double scale121=0x1p59, quantum121=0x1p-59;
#elif defined(AGENTD182)
 static constexpr double scale121=0x1p57, quantum121=0x1p-57;
#else
 static constexpr double scale121=0x1p55, quantum121=0x1p-55;
#endif
 using Units121=__int128;
 struct Flight121 {int stage,dst; uint32_t frame; double work;};
 struct Balance121 {
   Units121 exact=0, rounding=0, cleanup=0;
   double shadow=0,peak=0,worst=0;
   int64_t sent=0,received=0,carry=0,peak_count=0,cleared=0;
 };
 unordered_map<RequestId,Flight121> pending121;
#ifdef REBUILD130_TAIL
 uint64_t tail_checks130=0;
 array<double,5> first_tail130{};
#endif
 array<Balance121,32> balance121{};
 static Units121 units121(double value){
   if(!isfinite(value) || abs(value)>0x1p32)throw runtime_error("121 out of range");
   auto u=static_cast<Units121>(value*scale121);
   if(double(u)*quantum121!=value)throw runtime_error("121 inexact conversion");
   return u;
 }
 Flight121 flight121(const Req&q,int stage) const {
   auto expected=uint32_t(q.at/7200.);
#ifdef AGENTD173
   // The settlement traffic uses the last scored frame, even in short tests.
   if(scored_periods>0 && expected>=uint32_t(scored_periods)){
     if(q.at>now || profile.frames.size()!=size_t(scored_periods))
       throw runtime_error("invalid settlement frame");
     expected=uint32_t(scored_periods-1);
   }
#elif defined(REBUILD130_TAIL)
   // The 168-period study freezes the last frame for new background traffic.
   if(expected>=168){
     if(q.at<168*7200. || q.at>now || profile.frames.size()!=168)
       throw runtime_error("130 invalid settlement");
     expected=167;
   }
#endif
   if(q.state!=1 || q.dest<0 || q.dest>=32 || q.frame!=expected
      || stage!=STAGES[START[q.service]+q.stage])throw runtime_error("121 wrong request metadata");
   const double amount=profile.frames.at(q.frame).work.at(stage);
   if(!(amount>=0.125 && amount<2.))throw runtime_error("121 invalid catalog");
#ifdef AGENTD182
   return {stage,q.dest,q.frame,amount*execution182.factor[stage][q.dest]};
#else
   return {stage,q.dest,q.frame,amount};
#endif
 }
 static bool same121(const Flight121&a,const Flight121&b){
   return a.stage==b.stage && a.dst==b.dst && a.frame==b.frame && a.work==b.work;
 }
 void account121(const Req&q,int stage,bool dispatch){
   auto entry=flight121(q,stage);
#ifdef REBUILD130_TAIL
   if(q.at>=168*7200. && tail_checks130++==0)
     first_tail130={now,q.at,double(uint32_t(q.at/7200.)),double(q.frame),double(profile.frames.size())};
#endif
   const int dst=entry.dst;
   auto& b=balance121[dst];
   double work=work_for(q,stage);
   if(entry.work!=work)throw runtime_error("121 wrong work");
   if(dispatch){
     if(!pending121.emplace(q.id,entry).second)throw runtime_error("121 duplicate dispatch");
     ++b.sent;
   }else{
     auto it=pending121.find(q.id);
     if(it==pending121.end() || !same121(entry,it->second))throw runtime_error("121 mismatch");
     pending121.erase(it);
     ++b.received;
   }
   const auto change=units121(dispatch?work:-work);
   b.exact+=change;
   if(b.exact<0)throw runtime_error("121 negative exact work");
   const double raw=dispatch?b.shadow+work:b.shadow-work;
   b.rounding+=units121(raw)-units121(b.shadow)-change;
   b.shadow=raw;
   if(!dispatch && abs(raw)<1.e-10){
     if(raw!=0)++b.cleared;
     b.cleanup-=units121(raw);
     b.shadow=0.;
   }
   if(units121(b.shadow)!=b.exact+b.rounding+b.cleanup)
     throw runtime_error("121 residual mismatch");
   const auto count=b.sent+b.carry-b.received;
   b.peak_count=max(b.peak_count,count);
   b.peak=max(b.peak,double(b.exact)*quantum121);
   b.worst=max(b.worst,abs(double(b.rounding+b.cleanup)*quantum121));
#ifdef REBUILD121_EXACT
   inflight_cpu_work[dst]=double(b.exact)*quantum121;
#else
   if(inflight_cpu_work[dst]!=b.shadow)throw runtime_error("121 diverged from original");
#endif
 }
 // Independently scan active wired transfers at a stopped or saved boundary.
 void scan121(bool restore){
   if(!compact_requests)throw runtime_error("121 expected compact environment");
   if(restore){pending121.clear();balance121={};}
   array<Units121,32> sums{};
   size_t count=0;
   for(const auto& q:ring_requests){
     if(q.state!=1 || q.active_res<32 || q.active_res>=136)continue;
     auto entry=flight121(q,STAGES[START[q.service]+q.stage]);
     ++count;
     sums[q.dest]+=units121(entry.work);
     if(restore){
       if(!pending121.emplace(q.id,entry).second)throw runtime_error("121 duplicate on restore");
       ++balance121[q.dest].carry;
     }else if(!same121(entry,pending121.at(q.id)))throw runtime_error("121 wire mismatch");
   }
   if(count!=pending121.size())throw runtime_error("121 wire count");
   for(int i=0;i<32;++i){
     auto& b=balance121[i];
     if(restore){
       b.exact=sums[i];
       b.shadow=double(b.exact)*quantum121;
       b.rounding=units121(b.shadow)-b.exact;
       if(inflight_cpu_work[i]!=b.shadow)throw runtime_error("121 invalid saved balance");
     }
     if(b.exact!=sums[i])throw runtime_error("121 wire work");
   }
 }
#endif
 bool callback_24_mode=false;
 float fc_weight[32][16]{},fc_bias[32]{},adv_weight[32]{},adv_bias=0;
 float explore_epsilon=0.f;std::mt19937_64 srng{123456};std::mt19937_64 stage_rng{0x71CB66C39EF2015AULL};
 std::uniform_real_distribution<double> unit{0.,1.};
 std::unordered_map<RequestId,PendingStage> stage_pending;
 std::vector<StageSample> stage_reservoir;
 uint64_t stage_observed=0;
 uint64_t stage_total_observed=0;
 uint64_t stage_total_terminal=0;
 uint64_t stage_total_timeout=0;
 int policy_version=0,collection_period=0;
 int stage_sample_cap=4096;
 SchedulerCB scheduler_callback=nullptr;
 TerminalCB terminal_callback=nullptr;
#ifdef ENV_ACCEPTANCE
 // Instrumented comparison build only. Production event scheduling is unchanged.
 int (*review_pick)(Engine&,RequestId,int)=nullptr;
 void (*review_arrival)(Engine&,RequestId)=nullptr;
 double review_stop=numeric_limits<double>::infinity();
#endif
 vector<PeriodScore> periods;
 Engine(){
  for(int i=0;i<32;i++)resources[i].cap=CPU[i];
  for(int i=0;i<104;i++)resources[32+i].cap=BANDWIDTH[i];
  for(int i=0;i<32;i++)resources[136+i].cap=300.;
 }
#ifdef REBUILD30_ACCEPTANCE
 resource30::Profile profile;
#ifdef AGENTD183
 Execution183 execution182;
#elif defined(AGENTD182)
 Execution182 execution182;
#endif
 void initialize_resources(uint64_t seed){
#ifdef AGENTD182
   execution182.reset(seed,profile.change181_mode!=0);
#endif
#ifdef AGENTD181
   reset_network181(seed, profile.change181_mode & 4);
   for(int e=0;e<104;++e)resources[32+e].cap=BANDWIDTH[e];
#endif
   profile.reset(seed);
   for(int i=0;i<32;++i)resources[i].cap=profile.frames.back().cpu[i];
 }
 void change_resources(){
#ifndef REBUILD60
   const double previous=profile.frames.back().reference;
#endif
   profile.advance();
   const auto& current=profile.frames.back();
   for(int n=0;n<32;++n){
     auto& r=resources[n];
#ifdef REBUILD60
     if(r.cap==current.cpu[n])continue;
#else
     if(r.cap==current.cpu[n] && previous==current.reference)continue;
#endif
     // All events at the boundary ran with the previous rates. Only affected
     // CPU queues need a new finish event. Old generations are ignored.
     settle(n);
     r.cap=current.cpu[n];
     allocate(n);
   }
 }
#endif
 Layout validate(const uint8_t* data,size_t length) const {
#ifdef REBUILD30_ACCEPTANCE
   return checked_layout(data,length,profile.ram.data(),profile.ssd.data());
#else
   return checked_layout(data,length);
#endif
 }
 double reference_work() const {
#ifdef REBUILD30_ACCEPTANCE
   return profile.frames.back().reference;
#else
   return CPU_REFERENCE_WORK;
#endif
 }
 double execution_work(double catalog,int stage,int node) const {
#ifdef AGENTD182
   return catalog*execution182.factor[stage][node];
#else
   return catalog;
#endif
 }
 double work_at(const Req& q,int stage,int node) const {
#ifdef REBUILD30_ACCEPTANCE
   return execution_work(profile.frames[q.frame].work[stage],stage,node);
#else
   return WORK[stage];
#endif
 }
 // Only use the committed destination after dispatch. P3's candidate
 // evaluation must supply the hypothetical node explicitly.
 double work_for(const Req& q,int stage) const {
   return work_at(q,stage,q.dest);
 }
 double input_for(const Req& q,int stage) const {
#ifdef REBUILD30_ACCEPTANCE
   return profile.frames[q.frame].input[stage];
#else
   return INPUT[stage];
#endif
 }
 float following_cost(const Req& q,int stage,int src) const {
#ifdef REBUILD30_ACCEPTANCE
   // Old requests retain their own input and work, with today's placement
   // and CPU capacities. The cached table represents new requests only.
   if(q.frame+1!=profile.frames.size()){
     double best=numeric_limits<double>::infinity();
     for(const auto& host:hosts_by_speed[stage]){
       const int n=host.node;
       best=min(best,PATH_TIME[src][n]*input_for(q,stage)+work_at(q,stage,n)/resources[n].cap);
     }
     return float(best);
   }
#endif
   return next_full[stage][src];
 }
 void set_layout(const Layout& candidate){
   static_assert(sizeof(Layout)==LAYOUT_SIZE);
   eligible=validate(reinterpret_cast<const uint8_t*>(&candidate),sizeof(candidate));
   layout_ready=true;
   rebuild_next();
   trace_layout(now);
 }
 void set_stage_work_rates(const double* work){
   for(int k=0;k<STAGE_COUNT;k++){
     if(!std::isfinite(work[k])||work[k]<0)throw runtime_error("invalid stage workload rate");
     external_stage_work_per_second[k]=work[k];
   }
   rebuild_pressure();
 }
 void rebuild_pressure(){
   for(int n=0;n<32;n++)node_pressure[n]=0.;
   for(int k=0;k<STAGE_COUNT;k++){
     double total=0.;
     for(int n=0;n<32;n++)if(eligible[k][n])total+=resources[n].cap;
     stage_pressure[k]=external_stage_work_per_second[k]/max(total,1.e-12);
     stage_pressure_log[k]=float(log1p(max(stage_pressure[k],0.)));
     for(int n=0;n<32;n++)if(eligible[k][n])node_pressure[n]+=stage_pressure[k];
   }
   for(int n=0;n<32;n++)node_pressure_log[n]=float(log1p(max(node_pressure[n],0.)));
 }
 void rebuild_next(){
#ifdef REBUILD30_ACCEPTANCE
   const auto& work=profile.frames.back().work;
   const auto& input=profile.frames.back().input;
#else
   const auto& work=WORK;
   const auto& input=INPUT;
#endif
   for(int stage=0;stage<STAGE_COUNT;stage++){
     auto&hosts=hosts_by_speed[stage];
     hosts.clear();
#ifdef AGENTD174
     auto& active=deployed174[stage];
     active.clear();
     for(int n=0;n<32;++n)if(eligible[stage][n])active.push_back(n);
#endif
     for(int node=0;node<32;node++)if(eligible[stage][node])
       hosts.push_back({node,execution_work(work[stage],stage,node)/resources[node].cap});
     sort(hosts.begin(),hosts.end(),[](Host a,Host b){return a.idle_seconds<b.idle_seconds;});
   }
   for(int stage=0;stage<STAGE_COUNT;stage++)for(int src=0;src<32;src++){
     double best=numeric_limits<double>::infinity();
     float comm=numeric_limits<float>::infinity();
     for(const auto&host:hosts_by_speed[stage]){
       const int node=host.node;
       comm=min(comm,float(PATH_TIME[src][node]*input[stage]));
       best=min(best,PATH_TIME[src][node]*input[stage]+host.idle_seconds);
     }
     next_comm[stage][src]=comm;
     next_full[stage][src]=float(best);
   }
   rebuild_pressure();
 }
 void use_compact_requests(){
   if(!requests.empty())throw runtime_error("bounded requests must be enabled before any arrivals");
   compact_requests=true;
#ifdef REBUILD51_OPEN
   ring_requests.reserve(1024);
#else
   ring_requests.assign(8192,Req{});
#endif
   max_ring_slots=ring_requests.size();
 }
 Req& R(RequestId rid){
   if(rid<0)throw runtime_error("negative request identity");
   if(!compact_requests){
      if(size_t(rid)>=requests.size()||requests[rid].id!=rid)throw runtime_error("request identity missing");
      return requests[rid];
   }
#ifdef REBUILD51_OPEN
   Req&q=ring_requests[live_slots.at(rid)];
#else
   Req&q=ring_requests[size_t(rid)%ring_requests.size()];
#endif
   if(q.id!=rid)throw runtime_error("bounded request identity missing");
   return q;
 }
 void activate_compact(const Input&x){
#ifdef REBUILD51_OPEN
   const size_t slot=free_slots.empty()?ring_requests.size():free_slots.back();
   if(!live_slots.emplace(x.id,slot).second)throw runtime_error("duplicate request id");
   if(free_slots.empty()){
     ring_requests.emplace_back();
     max_ring_slots=ring_requests.size();
   }else free_slots.pop_back();
   Req&q=ring_requests[slot];
#else
   if(ring_requests.empty())throw runtime_error("bounded ring not configured");
   // Normal arrivals use O(1) modulo-slot collision detection. Scanning all
   // slots per arrival would turn this bounded-memory design into O(N * 8192).
   auto active_slot=[](const Req&q){return q.state==1;};
   auto conflicts=[&](size_t sz){
      if(sz==ring_requests.size())
        return active_slot(ring_requests[size_t(x.id)%sz]);
      for(const auto &q:ring_requests)
        if(active_slot(q)&&size_t(q.id)%sz==size_t(x.id)%sz)return true;
      return false;
   };
   if(conflicts(ring_requests.size())){
     size_t n=ring_requests.size()*2;
     while(n<=(1u<<24) && conflicts(n))n*=2;
     if(n>(1u<<24))throw runtime_error("bounded ring capacity overflow");
     vector<Req> next(n);
     for(auto&old:ring_requests)if(active_slot(old)){
       auto&dst=next[size_t(old.id)%n];
       if(dst.id>=0)throw runtime_error("ring rehash conflict");
       dst=old;
     }
     ring_requests.swap(next);max_ring_slots=max(max_ring_slots,uint64_t(n));
   }
   Req&q=ring_requests[size_t(x.id)%ring_requests.size()];
   if(active_slot(q))throw runtime_error("ring overwrote active request");
#endif
   q=Req{};q.id=x.id;q.at=x.t;q.user=x.user;q.access=x.access;q.service=x.service;q.src=x.access;
 }
 uint64_t serial=0;int64_t job_ctr=0;
 void push(double t,int type,int idx,int64_t gen,RequestId owner){
  if(t<now-1.e-8)throw runtime_error("event time reversed");
  heap.push(Event{t,++serial,type,idx,gen,owner});
 }
#ifdef REBUILD60
 // Only touched resources advance. The reference also integrates every job.
 void settle_resource_at(Resource& r){
   const double dt=now-r.last;
   if(dt<0)throw runtime_error("resource time reversed");
#ifdef AGENTD175
   const auto idx175=&r-resources.data();
   if(f175.enabled && idx175<136)
     f175.meters[idx175].advance(now-period_start174,r.jobs.size(),r.sum.weights);
#endif
#ifdef REBUILD95_AUDIT
   const auto idx95=&r-resources.data();
#ifdef REBUILD138_AUDIT
   if(idx95>=136)radio138+=dt*r.jobs.size();
#endif
   if(idx95<136){
     residence95[idx95]+=dt*r.jobs.size();
     if(active95[idx95][0] && active95[idx95][1])overlap95[idx95]+=dt;
   }
#endif
   r.account(dt);
   if(!r.jobs.empty() && dt>0){
#ifdef REBUILD60_REFERENCE
     for(auto& j:r.jobs)j.remaining=max(0.,j.remaining-dt*j.rate);
#endif
     r.sum.advance(r.cap*dt);
     kahan(r.served,r.served_comp,r.cap*dt);
   }
   r.last=now;
 }
 void settle(int idx){settle_resource_at(resources[idx]);}
 void allocate(int idx,const Job* incoming=nullptr){
   auto& r=resources[idx];
   if(incoming){
     settle(idx);
     double weight=1.;
     if(idx<32 && !(comparison & EqualCPU))
       weight=CPU_REFERENCE_WORK/(CPU_REFERENCE_WORK+incoming->remaining);
     else if(idx>=32 && idx<136 && !(comparison & EqualWired))
       weight=1./sqrt(incoming->remaining);
     r.join(*incoming,weight);
#ifdef AGENTD175
     if(f175.enabled && idx<136)change175(idx,incoming->owner,1,weight);
#endif
#ifdef REBUILD95_AUDIT
     change95(idx,incoming->owner,1);
#endif
   }
   ++r.gen;
   if(r.jobs.empty()){
     heap.cancel(idx);
   }else{
     if(!(r.sum.weights>0))throw runtime_error("nonpositive service weights");
     double when=now+max(1.e-10,r.next(r.cap));
     if(when<=now)when=nextafter(now,numeric_limits<double>::infinity());
     push(when,0,idx,r.gen,-1);
   }
   trace_kkt(idx);
 }
#else
 static void serve(Resource&r,Job&j,double dt){
  double amount=min(j.remaining,max(0.,dt)*j.rate);
  j.remaining-=amount;
  kahan(r.served,r.served_comp,amount);
 }
 void settle(int idx){
  if(idx<32)cpu_totals[idx]={};
  Resource&r=resources[idx];double dt=now-r.last;
  if(dt < -1e-8)throw runtime_error("negative settling dt");
#ifdef REBUILD25_ACCEPTANCE
  r.account(dt);
#endif
  for(Job& j:r.jobs)serve(r,j,dt);
  r.last=now;
 }
 // Fuse the CPU passes without changing any reduction order. On insertion
 // only the old jobs receive service, then the new job contributes last.
 void allocate_cpu(int idx,const Job* incoming){
  Resource&r=resources[idx];
  CpuTotals totals;
  double sum_weight=0.;
  auto weigh=[&](Job&j){
    totals.work+=j.remaining;
    j.rate=1./(1.+j.remaining/reference_work());
#ifdef REBUILD25_ACCEPTANCE
    if(comparison & EqualCPU)j.rate=1.;
#endif
    sum_weight+=j.rate;
  };
  if(incoming){
    double dt=now-r.last;
    if(dt < -1e-8)throw runtime_error("negative settling dt");
#ifdef REBUILD25_ACCEPTANCE
    r.account(dt);
#endif
    for(auto&j:r.jobs){
      serve(r,j,dt);
      weigh(j);
    }
    r.last=now;
    r.jobs.push_back(*incoming);
    weigh(r.jobs.back());
  }else{
    for(auto&j:r.jobs)weigh(j);
  }
  totals.first_finish=numeric_limits<double>::infinity();
  for(auto&j:r.jobs){
    j.rate=r.cap*j.rate/sum_weight;
    totals.rate+=j.rate;
    totals.first_finish=min(totals.first_finish,j.remaining/j.rate);
  }
  cpu_totals[idx]=totals;
  stats.cap_error=max(stats.cap_error,abs(totals.rate-r.cap));
  push(now+max(totals.first_finish,1.e-10),0,idx,r.gen,-1);
  trace_kkt(idx);
 }
 void allocate(int idx,const Job* incoming=nullptr){
  Resource&r=resources[idx];r.gen++;
  if(!incoming&&r.jobs.empty()){trace_kkt(idx);return;}
  if(idx<32){allocate_cpu(idx,incoming);return;}
  if(incoming){
    settle(idx);
    r.jobs.push_back(*incoming);
  }
  double sum_root=0.;
  bool equal_share=idx>=136;
#ifdef REBUILD25_ACCEPTANCE
  equal_share=equal_share || (comparison & EqualWired);
#endif
  if(equal_share){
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
#endif
 void add(int idx,double work,RequestId owner,int hop){
  if(!(work>0))throw runtime_error("nonpositive resource work");
  Resource&r=resources[idx];int64_t jid=++job_ctr;
  Job incoming{owner,jid,hop,work,0.};
  kahan(r.submitted,r.submitted_comp,work);
  auto& owner_req=R(owner);
  owner_req.active_res=idx;
  owner_req.active_job=jid;
  allocate(idx,&incoming);
 }
 void resource_done(int idx,int64_t generation){
  Resource&r=resources[idx];
  if(r.gen!=generation){stats.stale++;return;}
  settle(idx);
#if defined(AGENTD174) && !defined(AGENTD174_REFERENCE)
  // A completion can enqueue work but never recursively completes an event.
  auto& done=due174;
  done.clear();
#else
  vector<Job> done;
#endif
#ifdef REBUILD60
  // Remove the full set against the pre-event slope, then release in id order.
  r.take_due(r.cap,done);
  for(const auto& j:done){
#ifdef AGENTD175
    if(f175.enabled && idx<136)change175(idx,j.owner,-1,-j.weight);
#endif
#ifdef REBUILD95_AUDIT
    change95(idx,j.owner,-1);
#endif
    const double adjustment=j.weight*(j.tag-r.sum.clock);
    kahan(r.served,r.served_comp,adjustment);
    r.sum.adjust(-j.weight,-adjustment);
  }
  if(r.jobs.empty()){
    if(abs(r.sum.work)>1.e-5 || abs(r.sum.weights)>1.e-7)
      throw runtime_error("GPS empty queue imbalance");
    r.sum={};
  }
#else
  auto it=remove_if(r.jobs.begin(),r.jobs.end(),[&](const Job&j){
    if(j.remaining<=max(1.e-8,j.rate*1.e-8)){
      done.push_back(j);kahan(r.served,r.served_comp,j.remaining);return true;
    }
    return false;
  });
  if(done.empty()){allocate(idx);return;}
  r.jobs.erase(it,r.jobs.end());
#endif
  allocate(idx);
  for(const Job&j:done){
    Req&req=R(j.owner);
#ifdef AGENTD174
    charge174(req,idx);
#endif
#ifdef PLACEMENT_DIAGNOSTICS
    const int component=idx>=136?0:(idx<32?3:(req.stage==0?1:2));
    req.elapsed[component]+=now-(idx>=136?req.at:req.last_completion);
    if(idx<136){
      if(req.stage>=3)throw runtime_error("stage diagnostics need a larger chain buffer");
      if(idx<32){
        req.cpu_seconds[req.stage]=now-req.last_completion;
        req.host[req.stage]=idx;
      }else req.wired_seconds[req.stage]+=now-req.last_completion;
    }
    req.last_completion=now;
#endif
    req.active_res=-1;req.active_job=-1;
    if(idx>=136){ready(j.owner);}
    else if(idx<32){finish_stage(j.owner);}
    else{transmit(j.owner,j.hop+1);}
  }
 }
 void offer_stage(const PendingStage&old,const float* next,const unsigned char*next_mask,
                  double when,bool terminal,bool timed_out,RequestId owner){
   StageSample sample{};
   std::memcpy(sample.obs,old.obs,sizeof(sample.obs));
   if(next)std::memcpy(sample.next_obs,next,sizeof(sample.next_obs));
   std::memcpy(sample.mask,old.mask,sizeof(sample.mask));
   if(next_mask)std::memcpy(sample.next_mask,next_mask,sizeof(sample.next_mask));
   else std::memset(sample.next_mask,1,sizeof(sample.next_mask));
   sample.action=old.action;
   sample.reward=float(-(when-old.ready));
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
 void finish_stage_sample(RequestId rid,double when,bool timed_out){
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
 // Until the first finish, the sum is linear in time. Fixed S only reads
 // float(work/20). Use an interval enclosing the original sequential sum,
 // otherwise compute it exactly below. No interval result enters physics.
 bool fixed_work(int node,double dt,double& work)const{
   const size_t n=resources[node].jobs.size();
   const auto&t=cpu_totals[node];
   if(n<64 || n>(1u<<24) || dt<0. || dt>=t.first_finish)return false;
   const double used=dt*t.rate;
   const double estimate=t.work-used;
   // Both ordered nonnegative sums have error <= gamma_n times their
   // magnitude. Allow for product, subtraction, clamping and endpoint
   // rounding too. The +1 keeps the enclosure absolute near zero.
   const double error=4.*numeric_limits<double>::epsilon()*(n+8)*(t.work+used+1.);
   const double lower=max(0.,estimate-error),upper=estimate+error;
   if(!isfinite(upper) || float(lower/20.)!=float(upper/20.))return false;
   work=estimate;
   return true;
 }
 int pick(RequestId rid,int stage){
#if defined(AGENTD183) && !defined(AGENTD183_P3)
  // Counter-based uniform routing. Never inspect queue lengths, execution
  // times, future stages or generation order. A fork has identical random
  // choices for the same request ID, stage and set of eligible replicas.
  {
    const auto& choices=deployed174[stage];
    const uint64_t count=choices.size();
    if(!count)throw runtime_error("no deployed stage");
    uint64_t key=Feedback175::mix(profile.seed^0x9f6adc1745b131aaULL);
    key=Feedback175::mix(key^uint64_t(R(rid).id));
    key=Feedback175::mix(key^uint64_t(stage));
    uint64_t draw;
    do { draw=Feedback175::mix(key++); } while(draw<(uint64_t(0)-count)%count);
    ++stats.decisions;
    return choices[draw%count];
  }
#endif
#ifdef ENV_ACCEPTANCE
  if(review_pick)return review_pick(*this,rid,stage);
#endif
  auto mark=profiling?Timer::now():Timer::time_point{};
  auto record=[&](int slot){
    const auto end=Timer::now();
    feature_profile[slot]+=chrono::duration_cast<chrono::nanoseconds>(end-mark).count();
    mark=end;
  };
  Req&q=R(rid);const int src=q.src;
#ifdef REBUILD25_ACCEPTANCE
  if(comparison & ShortestPath){
    int closest=-1;
    for(int node=0;node<32;++node)
      if(eligible[stage][node] && (closest<0 || PATH_TIME[src][node]<PATH_TIME[src][closest]))
        closest=node;
    if(closest<0)throw runtime_error("no deployed stage");
    stats.decisions++;
    return closest;
  }
#endif
  array<double,32> remaining{};array<int,32> counts{};
  const bool full_obs=scheduler_callback||native_s_enabled||native_s24_enabled||stage_record_enabled;
#if defined(AGENTD174) && !defined(AGENTD174_REFERENCE)
  if(full_obs)
#endif
  for(int i=0;i<32;i++){
    if(!full_obs&&!eligible[stage][i])continue;
    const Resource&r=resources[i];counts[i]=int(r.jobs.size());double dt=now-r.last;
#ifndef REBUILD60
    if(!full_obs&&fixed_work(i,dt,remaining[i]))continue;
#endif
    remaining[i]=r.backlog(dt);
  }
  array<int,104> linkcounts{};
#if defined(AGENTD174) && !defined(AGENTD174_REFERENCE)
  if(full_obs)
#endif
  for(int i=0;i<104;i++)linkcounts[i]=int(resources[32+i].jobs.size());
  if(profiling)record(0);
  int best=-1;double best_score=numeric_limits<double>::infinity();
  int following=-1;
  if(q.stage+1<LEN[q.service])following=STAGES[START[q.service]+q.stage+1];
  // Callbacks and learned actions (including exploration) overwrite this score.
  if(!scheduler_callback&&!native_s_enabled&&!native_s24_enabled){
#if defined(AGENTD174) && !defined(AGENTD174_REFERENCE)
   // Enumerate the identical legal hosts in ascending node order, preserving
   // P3's float casts and first-minimum tie rule. Read live path counts only.
   for(int node:deployed174[stage]){
    const auto& candidate=resources[node];
    remaining[node]=candidate.backlog(now-candidate.last);
    int path_load=0;
    for(int h=0;h<ROUTE_L[src][node];h++)
      path_load+=int(resources[32+ROUTE[src][node][h]].jobs.size());
#else
   for(int node=0;node<32;node++)if(eligible[stage][node]){
    int path_load=0;
    for(int h=0;h<ROUTE_L[src][node];h++)path_load+=linkcounts[ROUTE[src][node][h]];
#endif
    // Exact frozen P3 feature construction: first casts the 32 feature rows to float32.
    float feat0=float(resources[node].cap/20.);
    float feat2=float(remaining[node]/20.);
    float feat4=float(double(path_load)/20.);
    float feat5=float(PATH_TIME[src][node]*input_for(q,stage));
    float feat8=float(work_at(q,stage,node)/2.);
    float feat14=following<0?0.f:following_cost(q,following,node);
    double capacity=max(double(feat0*20.f),1.e-6);
    double queued=max(double(feat2*20.f),0.);
    double stage_work=max(double(feat8*2.f),0.);
    double path_sec=max(double(feat5),0.);
    double queued_hops=max(double(feat4*20.f),0.);
    double score=(queued+stage_work)/capacity+path_sec*(1.+.06*queued_hops)+.45*max(double(feat14),0.);
    if(score<best_score){best=node;best_score=score;}
   }
  }
  if(full_obs){
    if(profiling)record(1);
    int dims=(native_s24_enabled||callback_24_mode)?24:16;
    float obs[32*24]={};unsigned char mask[32]={};
    double link_work[104]{};
    if(dims==24){for(int i=0;i<104;i++){
      const auto&r=resources[32+i];
      link_work[i]=r.backlog(now-r.last)/r.cap;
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
       mask[node]=eligible[stage][node];
       int len=ROUTE_L[src][node];int pathload=0;
       for(int h=0;h<len;h++)pathload+=linkcounts[ROUTE[src][node][h]];
       float *f=&obs[node*dims];
       f[0]=float(CPU[node]/20.);f[1]=float(counts[node]/10.);
       f[2]=float(remaining[node]/20.);f[3]=float(double(len)/10.);
       f[4]=float(double(pathload)/20.);
       f[5]=float(PATH_TIME[src][node]*INPUT[stage]);
       f[6]=float(src==node);f[7]=float(mask[node]);
       f[8]=float(WORK[stage]/2.);f[9]=float(INPUT[stage]/4.);
       f[10]=dims==24?float(OUTPUT[stage]/4.):0.f;f[11]=float(stage/double(STAGE_COUNT-1));
       if(following>=0){f[12]=float(eligible[following][node]);
         f[13]=next_comm[following][node];f[14]=next_full[following][node];f[15]=1.f;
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
          if(following>=0){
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
 void ready(RequestId rid){
  Req&r=R(rid);if(r.state!=1)return;
  int stage=STAGES[START[r.service]+r.stage];
  const auto start=profiling?Timer::now():Timer::time_point{};
  r.dest=pick(rid,stage);
#ifdef AGENTD173
  dispatch173[stage*32+r.dest]+=1.;
#ifdef AGENTD175
  if(f175.enabled)dispatch175(r,stage);
#endif
#endif
#ifdef REBUILD95_AUDIT
  dispatch95[stage*32+r.dest]+=1.;
#endif
  if(profiling){
    pick_ns+=elapsed_ns(start);
    for(RequestId v:array<RequestId,3>{rid,stage,r.dest})dispatch_hash=(dispatch_hash^uint64_t(v))*1099511628211ULL;
  }
#ifndef REBUILD121_EXACT
  inflight_cpu_work[r.dest]+=work_for(r,stage);
#endif
#ifdef REBUILD121_AUDIT
  account121(r,stage,true);
#endif
  transmit(rid,0);
  trace_request("dispatch",rid,stage);
 }
 void transmit(RequestId rid,int hop){
  Req&r=R(rid);if(r.state!=1)return;
  int src=r.src,dst=r.dest,stage=STAGES[START[r.service]+r.stage];
  if(hop>=ROUTE_L[src][dst]){
#ifndef REBUILD121_EXACT
    inflight_cpu_work[dst]-=work_for(r,stage);
    if(abs(inflight_cpu_work[dst])<1.e-10)inflight_cpu_work[dst]=0.;
#endif
#ifdef REBUILD121_AUDIT
    account121(r,stage,false);
#endif
    if(inflight_cpu_work[dst]<-1.e-7){
#ifdef REBUILD120_EXCEPTION
      // Only inspect the already-failed state. Never clamp or continue.
      size_t on_wire=0;
      double outstanding=0.;
      for(const auto& q:ring_requests){
        if(q.state!=1 || q.id==rid || q.dest!=dst || q.active_res<32 || q.active_res>=136)continue;
        ++on_wire;
        outstanding+=work_for(q,STAGES[START[q.service]+q.stage]);
      }
      ostringstream msg;
      msg<<setprecision(17)<<"inflight CPU underflow; now="<<now<<" dst="<<dst
         <<" rid="<<rid<<" stage="<<stage<<" frame="<<r.frame<<" hop="<<hop
         <<" work="<<work_for(r,stage)<<" balance="<<inflight_cpu_work[dst]
         <<" compact="<<compact_requests<<" on_wire="<<on_wire<<" outstanding="<<outstanding;
      throw runtime_error(msg.str());
#else
      throw runtime_error("inflight CPU underflow");
#endif
    }
    add(dst,work_for(r,stage),rid,hop);
  }
  else {
#ifdef REBUILD138_AUDIT
    entered138[stage*104+ROUTE[src][dst][hop]]+=1.;
#endif
#ifdef AGENTD173
    // Actual hop entries (including carry-in stages), not planned routes.
    link_mbit173[stage*104+ROUTE[src][dst][hop]]+=input_for(r,stage);
#endif
    add(32+ROUTE[src][dst][hop],input_for(r,stage),rid,hop);
  }
 }
 void finish_stage(RequestId rid){
  Req&r=R(rid);if(r.state!=1)return;
  int original_stage=STAGES[START[r.service]+r.stage];
  int finished_node=r.dest;
#ifdef AGENTD175
  if(f175.enabled)++f175.completions[original_stage*32+finished_node];
#endif
  r.src=r.dest;
  if(r.stage+1>=LEN[r.service]){
    finish_stage_sample(rid,now,false);
    r.state=2;r.finish=now;stats.completed++;
    int p=int(r.at/7200.);while(int(periods.size())<=p)periods.push_back({});
    periods[p].done++;periods[p].delay_sum+=now-r.at;periods[p].completed_delay_sum+=now-r.at;
    if(on_completion)on_completion(r);
    if(terminal_callback)terminal_callback(rid,now,0);
  }
  else{r.stage++;ready(rid);}
  trace_request("stage_finish",rid,original_stage,finished_node);
#ifdef REBUILD51_OPEN
  if(compact_requests && r.state==2){
    free_slots.push_back(size_t(&r-ring_requests.data()));
    live_slots.erase(rid);
  }
#endif
 }
 void arrival(RequestId rid){
  Req&r=R(rid);if(r.state!=0)throw runtime_error("duplicate arrival");
#ifdef ENV_ACCEPTANCE
  if(review_arrival)review_arrival(*this,rid);
#endif
  r.state=1;
#ifdef REBUILD30_ACCEPTANCE
  r.frame=uint32_t(profile.frames.size()-1);
#endif
  int p=int(r.at/7200.);while(int(periods.size())<=p)periods.push_back({});
  periods[p].arrived++;
  int first=STAGES[START[r.service]];
  add(136+r.access,input_for(r,first),rid,0);
  trace_request("arrival",rid);
 }
 // Acceptance builds have extended request records and resource clocks.
#if defined(REBUILD121_EXACT)
#ifndef REBUILD121_AUDIT
#error "REBUILD121_EXACT requires REBUILD121_AUDIT"
#endif
#ifdef AGENTD183_P3
 static constexpr char snapshot_tag[16]="AGENTD183BP3v1";
#elif defined(AGENTD183)
 static constexpr char snapshot_tag[16]="AGENTD183Bv1";
#elif defined(AGENTD182)
 static constexpr char snapshot_tag[16]="AGENTD182v1";
#elif defined(AGENTD181_FINITE)
 static constexpr char snapshot_tag[16]="AGENTD181Bv1";
#elif defined(AGENTD181)
 static constexpr char snapshot_tag[16]="AGENTD181v1";
#elif defined(AGENTD179)
 static constexpr char snapshot_tag[16]="AGENTD179v1";
#elif defined(AGENTD174)
 static constexpr char snapshot_tag[16]="AGENTD174v1";
#elif defined(AGENTD173)
 static constexpr char snapshot_tag[16]="AGENTD173";
#else
 static constexpr char snapshot_tag[16]="R121EXACT";
#endif
#elif defined(REBUILD111) && defined(REBUILD60_REFERENCE)
 static constexpr char snapshot_tag[16]="REBUILD111REF";
#elif defined(REBUILD111)
 static constexpr char snapshot_tag[16]="REBUILD111GPS";
#elif defined(REBUILD110) && defined(REBUILD60_REFERENCE)
 static constexpr char snapshot_tag[16]="REBUILD110REF";
#elif defined(REBUILD110)
 static constexpr char snapshot_tag[16]="REBUILD110GPS";
#elif defined(REBUILD61) && defined(REBUILD60_REFERENCE)
 static constexpr char snapshot_tag[16]="REBUILD61DIRECT";
#elif defined(REBUILD61)
 static constexpr char snapshot_tag[16]="REBUILD61GPS";
#elif defined(REBUILD60_REFERENCE)
 static constexpr char snapshot_tag[16]="REBUILD60DIRECT";
#elif defined(REBUILD60)
 static constexpr char snapshot_tag[16]="REBUILD60GPS";
#elif defined(REBUILD58)
 static constexpr char snapshot_tag[16]="REBUILD58RISK";
#elif defined(REBUILD51_OPEN)
 static constexpr char snapshot_tag[16]="REBUILD51OPEN";
#elif defined(REBUILD47_CAPACITY)
 static constexpr char snapshot_tag[16]="REBUILD47CAP";
#elif defined(REBUILD30_ACCEPTANCE)
 static constexpr char snapshot_tag[16]="REBUILD30RES";
#elif defined(REBUILD29_ACCEPTANCE)
 static constexpr char snapshot_tag[16]="REBUILD29SHIFT";
#elif defined(REBUILD28_ACCEPTANCE)
 static constexpr char snapshot_tag[16]="REBUILD28REGION";
#elif defined(REBUILD27_MODE) && REBUILD27_MODE==1
 static constexpr char snapshot_tag[16]="REBUILD27JOINT";
#elif defined(REBUILD27_MODE) && REBUILD27_MODE==2
 static constexpr char snapshot_tag[16]="REBUILD27SPACE";
#elif defined(REBUILD25_ACCEPTANCE)
 static constexpr char snapshot_tag[16]="REBUILD25TEST1";
#elif defined(PLACEMENT_DIAGNOSTICS)
 static constexpr char snapshot_tag[16]="REBUILD25DIAG1";
#else
 static constexpr char snapshot_tag[16]="REBUILD25SIM01";
#endif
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
#ifdef REBUILD30_ACCEPTANCE
     PACK_REQ(frame);
#endif
     PACK_REQ(at);PACK_REQ(finish);PACK_REQ(id);PACK_REQ(access);
     PACK_REQ(service);PACK_REQ(user);PACK_REQ(stage);PACK_REQ(src);
     PACK_REQ(dest);PACK_REQ(active_res);PACK_REQ(active_job);PACK_REQ(state);
#ifdef PLACEMENT_DIAGNOSTICS
     PACK_REQ(last_completion);PACK_REQ(elapsed);PACK_REQ(cpu_seconds);
     PACK_REQ(wired_seconds);PACK_REQ(host);
#endif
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
#ifdef REBUILD60
     PACK_JOB(weight);PACK_JOB(tag);
#endif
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
   ofstream f(filename,ios::binary|ios::trunc);
   if(!f)throw runtime_error("native checkpoint open failed");
   f.write(snapshot_tag,sizeof(snapshot_tag));
#ifdef REBUILD25_ACCEPTANCE
   write_pod(f,comparison);
#endif
#ifdef REBUILD30_ACCEPTANCE
   write_pod(f,profile.seed);
   write_pod(f,uint64_t(profile.frames.size()));
#ifdef AGENTD182
   write_pod(f,profile.change181_mode);
#endif
#endif
   write_pod(f,now);write_pod(f,serial);write_pod(f,job_ctr);
   write_pod(f,compact_requests);write_pod(f,max_ring_slots);
   write_pod(f,stats);write_pod(f,layout_ready);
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
#ifdef REBUILD51_OPEN
   write_vector(f,free_slots);
#endif
   write_input_vector(f,pending_arrivals);write_period_vector(f,periods);
   for(const auto&r:resources){
     write_pod(f,r.cap);write_pod(f,r.last);
     write_pod(f,r.submitted);write_pod(f,r.served);write_pod(f,r.discarded);
     write_pod(f,r.submitted_comp);write_pod(f,r.served_comp);write_pod(f,r.discarded_comp);
#ifdef REBUILD25_ACCEPTANCE
     write_pod(f,r.busy_seconds);write_pod(f,r.shared_seconds);
#endif
     write_pod(f,r.gen);write_job_vector(f,r.jobs);
#ifdef REBUILD60
     write_pod(f,r.sum);
#endif
   }
   auto events=heap;
   uint64_t total=events.size();write_pod(f,total);
   while(!events.empty()){write_pod(f,events.top());events.pop();}
   uint64_t m=stage_pending.size();write_pod(f,m);
   // Long-lived transitions survive a restore. Hash bucket order is not state.
   vector<RequestId> owners;
   owners.reserve(m);
   for(const auto &kv:stage_pending)owners.push_back(kv.first);
   sort(owners.begin(),owners.end());
   for(RequestId id:owners){write_pod(f,id);write_pod(f,stage_pending.at(id));}
   write_vector(f,stage_reservoir);write_pod(f,stage_observed);
   std::ostringstream os;os<<srng;
   string rng_state=os.str();uint64_t len=rng_state.size();write_pod(f,len);
   f.write(rng_state.data(),len);
   std::ostringstream stage_os;stage_os<<stage_rng;
   string stage_state=stage_os.str();uint64_t stage_len=stage_state.size();write_pod(f,stage_len);
   f.write(stage_state.data(),stage_len);
   if(!f)throw runtime_error("native checkpoint write failed");
 }
 void restore_checkpoint(const string&filename,const Engine*frozen=nullptr){
   cpu_totals={};
   if(scheduler_callback||terminal_callback)
      throw runtime_error("cannot restore into callback engine");
   ifstream f(filename,ios::binary);
   if(!f)throw runtime_error("native checkpoint missing");
   char header[16]{};f.read(header,16);
   if(std::memcmp(header,snapshot_tag,sizeof(header))!=0)throw runtime_error("native checkpoint schema mismatch");
#ifdef REBUILD25_ACCEPTANCE
   read_pod(f,comparison);
   if(comparison>7)throw runtime_error("invalid comparison flags");
#endif
#ifdef REBUILD30_ACCEPTANCE
   uint64_t seed,count;
   read_pod(f,seed);read_pod(f,count);
   if(seed!=profile.seed||!count||count>100000)throw runtime_error("invalid resource history");
#ifdef AGENTD182
   int saved_mode;
   read_pod(f,saved_mode);
   if(saved_mode!=profile.change181_mode)throw runtime_error("invalid execution profile");
   execution182.reset(seed,profile.change181_mode!=0);
#endif
#ifdef AGENTD181
   reset_network181(seed,profile.change181_mode & 4);
#endif
   profile.reset(seed);
   while(profile.frames.size()<count)profile.advance();
#endif
   read_pod(f,now);read_pod(f,serial);read_pod(f,job_ctr);
   read_pod(f,compact_requests);read_pod(f,max_ring_slots);
   read_pod(f,stats);read_pod(f,layout_ready);
   read_pod(f,native_s_enabled);read_pod(f,native_s24_enabled);
   read_pod(f,stage_record_enabled);read_pod(f,callback_24_mode);read_pod(f,s_resource_q_prior);
   read_pod(f,explore_epsilon);
   read_pod(f,policy_version);read_pod(f,collection_period);
   read_pod(f,stage_total_observed);read_pod(f,stage_total_terminal);read_pod(f,stage_total_timeout);
   f.read(reinterpret_cast<char*>(eligible.data()),sizeof(eligible));
   if(layout_ready)validate(reinterpret_cast<const uint8_t*>(&eligible),sizeof(eligible));
   f.read(reinterpret_cast<char*>(inflight_cpu_work),sizeof(inflight_cpu_work));
   f.read(reinterpret_cast<char*>(external_stage_work_per_second),sizeof(external_stage_work_per_second));
   f.read(reinterpret_cast<char*>(fc_weight),sizeof(fc_weight));
   f.read(reinterpret_cast<char*>(fc_bias),sizeof(fc_bias));
   f.read(reinterpret_cast<char*>(adv_weight),sizeof(adv_weight));
   read_pod(f,adv_bias);
   read_vector(f,native_s24_weights,20000);
   read_vector(f,requests,10000000);
#ifdef REBUILD51_OPEN
   read_vector(f,ring_requests,max_ring_slots);
   restore_slots(f);
#else
   read_vector(f,ring_requests,1<<24);
#endif
   read_vector(f,pending_arrivals,2000000);read_vector(f,periods,1000000);
   for(auto&r:resources){
     read_pod(f,r.cap);read_pod(f,r.last);
     read_pod(f,r.submitted);read_pod(f,r.served);read_pod(f,r.discarded);
     read_pod(f,r.submitted_comp);read_pod(f,r.served_comp);read_pod(f,r.discarded_comp);
#ifdef REBUILD25_ACCEPTANCE
     read_pod(f,r.busy_seconds);read_pod(f,r.shared_seconds);
#endif
     read_pod(f,r.gen);read_vector(f,r.jobs,compact_requests ? ring_requests.size() : requests.size());
#ifdef REBUILD60
     read_pod(f,r.sum);
     r.rebuild();
#endif
   }
   uint64_t events;read_pod(f,events);
   if(events>2000000)throw runtime_error("checkpoint event heap too big");
   while(!heap.empty())heap.pop();
   for(uint64_t i=0;i<events;i++){Event item;read_pod(f,item);heap.push(item);}
   uint64_t stage_count;read_pod(f,stage_count);
   if(stage_count>100000)throw runtime_error("checkpoint stage pending too big");
   stage_pending.clear();
   for(uint64_t i=0;i<stage_count;i++){
     RequestId key;PendingStage item;read_pod(f,key);read_pod(f,item);
     stage_pending.emplace(key,item);
   }
   read_vector(f,stage_reservoir,4096);read_pod(f,stage_observed);
   uint64_t rnglen;read_pod(f,rnglen);
   if(rnglen>20000)throw runtime_error("checkpoint RNG state too large");
   string state(rnglen,'\0');f.read(state.data(),rnglen);
   uint64_t stage_rng_len;read_pod(f,stage_rng_len);
   if(stage_rng_len>20000)throw runtime_error("checkpoint stage RNG too large");
   string stage_state(stage_rng_len,'\0');f.read(stage_state.data(),stage_rng_len);
   if(!f)throw runtime_error("checkpoint RNG state truncated");
   if(frozen){
     // A live comparison fork already owns an unchanged source engine.
     // Check its RNG serialization against the file before copying the
     // standard engines by value, avoiding platform text extraction.
     std::ostringstream expected,expected_stage;
     expected<<frozen->srng;expected_stage<<frozen->stage_rng;
     if(expected.str()!=state || expected_stage.str()!=stage_state)
       throw runtime_error("checkpoint RNG differs from frozen source");
     srng=frozen->srng;stage_rng=frozen->stage_rng;
   }else{
     std::istringstream in(state);in>>srng;
     std::istringstream in_stage(stage_state);in_stage>>stage_rng;
     if(!in || !in_stage)throw runtime_error("checkpoint RNG state corrupt");
   }
#ifdef REBUILD30_ACCEPTANCE
   for(int n=0;n<32;++n)if(resources[n].cap!=profile.frames.back().cpu[n])
     throw runtime_error("resource checkpoint capacity mismatch");
#ifdef AGENTD182
   for(int e=0;e<104;++e)if(resources[32+e].cap!=BANDWIDTH[e])
      throw runtime_error("link checkpoint capacity mismatch");
#endif
   for(const auto& q:ring_requests)if(q.state==1 && q.frame>=profile.frames.size())
     throw runtime_error("resource checkpoint request mismatch");
#endif
#ifndef REBUILD51_OPEN
   if(compact_requests&&ring_requests.empty())throw runtime_error("checkpoint bounded ring missing");
#endif
   if(native_s24_enabled&&native_s24_weights.size()!=14081)
      throw runtime_error("checkpoint S24 weights missing");
#ifndef FAST_USE_SCIPY_BLAS
   if(native_s24_enabled)pack_s24();
#endif
#ifdef REBUILD121_EXACT
   scan121(true);
#endif
   rebuild_next();
 }
 void read_input(const string&path,double end){
  ifstream fin(path,ios::binary);if(!fin)throw runtime_error("cannot read input");
  if(!layout_ready)throw runtime_error("set layout before arrivals");
  Input x;vector<Input> all;
  while(fin.read(reinterpret_cast<char*>(&x),sizeof(x))){
    if(!isfinite(x.t)||x.t<0||x.id<0||x.id>INT32_MAX)throw runtime_error("invalid finite tape");
    all.push_back(x);
  }
  if(fin.gcount()!=0)throw runtime_error("truncated finite tape");
  sort(all.begin(),all.end(),[](const Input&a,const Input&b){if(a.t!=b.t)return a.t<b.t;return a.id<b.id;});
  // Finite REBUILD03 tapes have contiguous zero-based IDs.
  requests.resize(all.size());
  for(const auto&a:all){
    if(size_t(a.id)>=requests.size()||a.access<0||a.access>=32||a.service<0||a.service>=SERVICE_COUNT)throw runtime_error("illegal arrival");
    Req&q=requests[a.id];
    if(q.id!=-1)throw runtime_error("duplicate recorded id");
    q.id=a.id;q.at=a.t;q.user=a.user;q.access=a.access;q.service=a.service;q.src=a.access;
    push(a.t,2,-1,-1,a.id);
  }
  cerr<<"read "<<all.size()<<" external arrivals from finite input tape, score before t="<<end<<"\n";
 }
 void add_batch(const Input*input,int count){
  if(!layout_ready||count<0||(count&&!input))throw runtime_error("missing layout or arrivals");
  for(int j=0;j<count;j++){
    const auto &x=input[j];
    if(!isfinite(x.t)||x.t<now||x.id==INT64_MAX)throw runtime_error("invalid time or id");
    if(x.id<0||x.access<0||x.access>=32||x.service<0||x.service>=SERVICE_COUNT)
      throw runtime_error("invalid external arrival");
    if(compact_requests){
       int index=int(pending_arrivals.size());
       pending_arrivals.push_back(x);
       push(x.t,2,-1,-1,index);
    }else{
       if(size_t(x.id)>=requests.size())requests.resize(x.id+1);
       Req&q=requests[x.id];if(q.id!=-1)throw runtime_error("duplicate request id");
       q.id=x.id;q.at=x.t;q.user=x.user;q.access=x.access;q.service=x.service;q.src=x.access;
       push(x.t,2,-1,-1,x.id);
    }
  }
 }
 bool settled(int cohorts) const {
   if(cohorts<=0)return false;
   for(int p=0;p<cohorts && p<int(periods.size());++p)
     if(periods[p].arrived!=periods[p].done)return false;
   return true;
 }
 void advance(double end,int stop_after_cohorts=0){
  if(!isfinite(end)||end<now)throw runtime_error("macro time decreased");
  while(!heap.empty()&&heap.top().at<=end){
#ifdef REBUILD58
    if(risk.before(heap.top().at)){now=risk.state.time;return;}
#endif
#ifdef ENV_ACCEPTANCE
     if(review_stop<=heap.top().at){now=review_stop;return;}
#endif
    Event e=heap.top();heap.pop();now=e.at;stats.events++;
    const auto before=stats.completed;
    if(e.type==0)resource_done(e.idx,e.gen);
    else if(e.type==2){
      if(compact_requests){
        auto x=pending_arrivals.at(size_t(e.owner));
        if(on_opportunity && !on_opportunity(x))continue;
        activate_compact(x);
        arrival(x.id);
      }
      else arrival(e.owner);
    }
    else throw runtime_error("bad event type");
    if(stop_after_cohorts && stats.completed!=before && settled(stop_after_cohorts))return;
  }
#ifdef ENV_ACCEPTANCE
   if(review_stop<=end){now=review_stop;return;}
#endif
#ifdef REBUILD58
   if(risk.before(end)){now=risk.state.time;return;}
#endif
   now=end;
  if(compact_requests && std::fmod(end,7200.)==0){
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
  // Offline EXE: use all supplied background traffic and drain the finite tape.
  // The online DLL instead advances to explicit boundaries without draining.
  while(!heap.empty()){
    Event e=heap.top();heap.pop();now=e.at;stats.events++;

    if(e.type==0)resource_done(e.idx,e.gen);
    else if(e.type==2){
      if(compact_requests){const auto x=pending_arrivals.at(size_t(e.owner));activate_compact(x);arrival(x.id);}
      else arrival(e.owner);
    }
    else throw runtime_error("bad event type");
  }

  now=max(now,end);
  for(auto&r:resources){settle_resource_at(r);}
  for(const auto&r:resources){
    double rest=0;for(const auto&j:r.jobs)rest+=r.left(j,0);
    stats.work_error=max(stats.work_error,abs(r.submitted-r.served-r.discarded-rest));
  }
 }
#ifndef REBUILD60
 void settle_resource_at(Resource&r){
  cpu_totals={};
  double dt=now-r.last;
  if(dt<-1e-8)throw runtime_error("resource event after stop");
#ifdef REBUILD25_ACCEPTANCE
  r.account(dt);
#endif
  for(auto&j:r.jobs)serve(r,j,dt);
  r.last=now;
 }
#endif
 void write_output(const string&path,double end){
  ofstream o(path,ios::binary);if(!o)throw runtime_error("write failed");
  for(const Req&r:requests)if(r.id!=-1&&r.at<end){
    int32_t id=r.id;uint8_t status=uint8_t(r.state);double finish=r.finish;
    o.write((char*)&id,4);o.write((char*)&status,1);o.write((char*)&finish,8);
  }
 }
};
#include "environment.hpp"

#ifndef FAST_ENGINE_LIBRARY
int main(int argc,char**argv){
 try{
  int periods=0,tail_budget=1;
  uint64_t seed=0;
  string resume;
  string pathin="",pathout="",matin="",trace_path="",manifest_path="";double end=7200;uint64_t trace_limit=50000;
  for(int i=1;i<argc;i++){
   string x=argv[i];if(i+1>=argc)throw runtime_error("missing flag value");
   if(x=="--in")pathin=argv[++i];
   else if(x=="--periods")periods=stoi(argv[++i]);
   else if(x=="--seed")seed=stoull(argv[++i]);
   else if(x=="--tail-periods")tail_budget=stoi(argv[++i]);
   else if(x=="--resume")resume=argv[++i];
   else if(x=="--out")pathout=argv[++i];
   else if(x=="--end")end=stod(argv[++i]);
   else if(x=="--matrix")matin=argv[++i];
   else if(x=="--trace")trace_path=argv[++i];
   else if(x=="--trace-manifest")manifest_path=argv[++i];
   else if(x=="--trace-limit")trace_limit=stoull(argv[++i]);
   else throw runtime_error("unknown argument "+x);
  }
  if(periods!=0){
    if(!pathin.empty() || !trace_path.empty())throw runtime_error("separate generated and tape inputs");
    return simulation::run_environment(seed,periods,tail_budget,matin,pathout,resume);
  }
  if(pathin.empty()||pathout.empty()||!resume.empty())throw runtime_error("use --periods N or finite --in, with --matrix and --out");
  auto t0=chrono::steady_clock::now();Engine sim;
  if(!trace_path.empty()){
    if(manifest_path.empty())throw runtime_error("--trace-manifest is required with --trace");
    sim.enable_trace(trace_path,manifest_path,trace_limit);
  }
  sim.set_layout(read_matrix(matin));
  sim.read_input(pathin,end);sim.run(end);sim.write_output(pathout,end);
  if(sim.trace_fd.is_open())sim.trace_fd.flush();
  double t=chrono::duration<double>(chrono::steady_clock::now()-t0).count();
  cout<<setprecision(16)<<"{\"layout\":\"external\",\"physical_seconds\":"<<end
      <<",\"wall_seconds\":"<<t<<",\"events\":"<<sim.stats.events
      <<",\"decisions\":"<<sim.stats.decisions<<",\"completed\":"<<sim.stats.completed
      <<",\"timed_out\":"<<sim.stats.timeouts<<",\"stale\":"<<sim.stats.stale
      <<",\"capacity_error\":"<<sim.stats.cap_error<<",\"work_error\":"<<sim.stats.work_error<<"}\n";
  if(sim.stats.work_error>1.e-6||sim.stats.cap_error>1.e-8)return 3;
  return 0;
 }catch(const exception&e){cerr<<"native_exact failure: "<<e.what()<<"\n";return 2;}
}

#endif  // FAST_ENGINE_LIBRARY

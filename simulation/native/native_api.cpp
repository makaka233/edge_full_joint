#define FAST_ENGINE_LIBRARY
#include "native_exact.cpp"
#if defined(_WIN32)
#define FAST_API __declspec(dllexport)
#else
#define FAST_API
#endif
extern "C" {
struct MacroStats {int arrived,completed,timed_out,pending;double mean_penalized_s;};
FAST_API void* fast_create_empty(){try{return new Engine();}catch(...){return nullptr;}}
FAST_API void fast_profile_start(void*x){
 auto&e=*reinterpret_cast<Engine*>(x);
 e.pick_ns=e.inference_ns=e.network_calls=0;
 e.feature_profile.fill(0);
 e.dispatch_hash=14695981039346656037ULL;
 e.profiling=true;
}
FAST_API void fast_profile_read(void*x,uint64_t*out){
 auto&e=*reinterpret_cast<Engine*>(x);
 out[0]=e.pick_ns;out[1]=e.inference_ns;out[2]=e.network_calls;out[3]=e.dispatch_hash;
}
FAST_API void fast_profile_features(void*x,uint64_t*out){
 const auto& profile=reinterpret_cast<Engine*>(x)->feature_profile;
 std::copy(profile.begin(),profile.end(),out);
}
FAST_API int fast_use_bounded(void*x){
 try{reinterpret_cast<Engine*>(x)->use_compact_requests();return 0;}catch(...){return -1;}
}
FAST_API uint64_t fast_heap_size(void*x){return reinterpret_cast<Engine*>(x)->heap.size();}
FAST_API uint64_t fast_bounded_capacity(void*x){return reinterpret_cast<Engine*>(x)->max_ring_slots;}
FAST_API uint64_t fast_stored_arrivals(void*x){auto&a=*reinterpret_cast<Engine*>(x);return a.compact_requests?a.pending_arrivals.size():a.requests.size();}
FAST_API double fast_now(void*x){return reinterpret_cast<Engine*>(x)->now;}
FAST_API void fast_destroy(void*x){delete reinterpret_cast<Engine*>(x);}
FAST_API int fast_enable_event_trace(void*x,const char*path,const char*manifest,uint64_t limit){
 try{reinterpret_cast<Engine*>(x)->enable_trace(path,manifest,limit);return 0;}
 catch(...){return -1;}
}
FAST_API int fast_flush_event_trace(void*x){
 try{auto&e=*reinterpret_cast<Engine*>(x);if(e.trace_fd.is_open())e.trace_fd.flush();return 0;}
 catch(...){return -1;}
}
FAST_API int fast_save_state(void*x,const char*filename){
 try{reinterpret_cast<Engine*>(x)->save_checkpoint(filename);return 0;}
 catch(...){return -1;}
}
FAST_API int fast_restore_state(void*x,const char*filename){
 try{reinterpret_cast<Engine*>(x)->restore_checkpoint(filename);return 0;}
 catch(...){return -1;}
}
FAST_API int fast_set_layout_checked(void*x,const uint8_t*mask,size_t bytes){
 try {
   if(!x || !mask || bytes!=LAYOUT_SIZE)return -1;
   Layout next{};
   std::memcpy(&next,mask,bytes);
   reinterpret_cast<Engine*>(x)->set_layout(next);
   return 0;
 }catch(...){return -1;}
}
// Read-only D diagnostics. Neither call settles a resource or advances time.
FAST_API void fast_read_layout(void*x,uint8_t*out){
 const auto&e=*reinterpret_cast<Engine*>(x);
 for(int i=0;i<STAGE_COUNT;i++)for(int j=0;j<32;j++)out[i*32+j]=e.eligible[i][j];
}
// Per arrival cohort: count, pending, completed seconds, unfinished age in seconds.
// Only arrived requests contribute, even if future rows are already buffered.
FAST_API int fast_cohort_ages(void*x,int count,double*out){
 const auto&e=*reinterpret_cast<Engine*>(x);
 if(count<0)return -1;
 std::fill(out,out+4*count,0.);
 for(int p=0;p<count && size_t(p)<e.periods.size();p++){
   const auto&q=e.periods[p];
   if(q.timed_out)return -1;
   out[4*p]=q.arrived;out[4*p+1]=q.arrived-q.done;
   out[4*p+2]=q.completed_delay_sum;
 }
 const auto&tab=e.compact_requests?e.ring_requests:e.requests;
 for(const auto&r:tab)if(r.state==1){
   const int p=int(r.at/7200.);
   if(p>=0 && p<count)out[4*p+3]+=e.now-r.at;
 }
 return 0;
}
FAST_API void fast_set_callbacks(void*x,SchedulerCB choose,TerminalCB done){
 Engine&a=*reinterpret_cast<Engine*>(x);a.scheduler_callback=choose;a.terminal_callback=done;
}
FAST_API int fast_add_arrivals(void*x,const Input* rows,int count){
 try{
   auto& a=*reinterpret_cast<Engine*>(x);
   a.add_batch(rows,count);return 0;
 }catch(...){return -1;}
}
FAST_API int fast_advance(void*x,double end){
 try{reinterpret_cast<Engine*>(x)->advance(end);return 0;}catch(...){return -1;}
}
FAST_API int fast_score_detail(void*x,int p,double*out){
 try{auto&e=*reinterpret_cast<Engine*>(x);
 if(p<0||p>=int(e.periods.size()))return -1;
 const auto&q=e.periods[p];
 out[0]=q.arrived;out[1]=q.arrived-q.done-q.timed_out;
 out[2]=q.completed_delay_sum;return 0;
 }catch(...){return -1;}
}
FAST_API int fast_score(void*x,int p,MacroStats*out){
 try{
  auto&a=*reinterpret_cast<Engine*>(x);
  if(p<0||p>=int(a.periods.size()))return -1;
  auto&s=a.periods[p];
  out->arrived=s.arrived;out->completed=s.done;out->timed_out=s.timed_out;
  out->pending=s.arrived-s.done-s.timed_out;
  out->mean_penalized_s=(s.arrived && !out->pending && !s.timed_out)
    ? s.completed_delay_sum/s.arrived : numeric_limits<double>::quiet_NaN();
  return 0;
 }catch(...){return -1;}
}
FAST_API int fast_snapshot_state(void*x,double*cpu_stage,double*inflight_stage,double*wired_work){
 try{
  auto&e=*reinterpret_cast<Engine*>(x);
  std::fill(cpu_stage,cpu_stage+STAGE_COUNT*32,0.);
  std::fill(inflight_stage,inflight_stage+STAGE_COUNT*32,0.);
  std::fill(wired_work,wired_work+104,0.);
  for(int n=0;n<32;n++){
   const auto&r=e.resources[n];const double dt=e.now-r.last;
   for(const auto&j:r.jobs){
    auto&req=e.R(j.owner);if(req.state!=1)continue;
    int k=STAGES[START[req.service]+req.stage];
    cpu_stage[k*32+n]+=r.left(j,dt);
   }
  }
  for(int link=0;link<104;link++){
   const auto&r=e.resources[32+link];const double dt=e.now-r.last;
   wired_work[link]=r.backlog(dt);
  }
  const auto&tab=e.compact_requests?e.ring_requests:e.requests;
  for(const auto&req:tab)if(req.state==1&&req.dest>=0&&req.dest<32&&
    req.active_res>=32&&req.active_res<136){
     int k=STAGES[START[req.service]+req.stage];
#ifdef AGENTD182
     inflight_stage[k*32+req.dest]+=e.work_for(req,k);
#else
     inflight_stage[k*32+req.dest]+=WORK[k];
#endif
  }
  return 0;
 }catch(...){return -1;}
}
FAST_API void fast_paths(double* paths,double*caps){
 for(int a=0;a<32;a++)for(int b=0;b<32;b++)paths[a*32+b]=PATH_TIME[a][b];
 for(int i=0;i<104;i++)caps[i]=BANDWIDTH[i];
}
FAST_API int fast_active(void*x){auto&a=*reinterpret_cast<Engine*>(x);
 int n=0;auto &tab=(a.compact_requests?a.ring_requests:a.requests);for(auto&req:tab)if(req.state==1)n++;return n;}
FAST_API int fast_verify(void*x,double*work,double*capacity){
 try{auto&a=*reinterpret_cast<Engine*>(x);a.stats.work_error=0.;
 for(int i=0;i<168;i++){
   a.settle(i);auto &r=a.resources[i];double remaining=0.;
   for(const auto&j:r.jobs)remaining+=r.left(j,0);
   a.stats.work_error=max(a.stats.work_error,abs(r.submitted-r.served-r.discarded-remaining));
 }
 *work=a.stats.work_error;*capacity=a.stats.cap_error;
 return int(a.stats.work_error>1e-6 || a.stats.cap_error>1e-8);
 }catch(...){return -1;}
}
FAST_API int fast_set_native_s24(void*x,const float*data,int count,float epsilon,unsigned seed){
 try{reinterpret_cast<Engine*>(x)->set_native_s24_weights(data,count,epsilon,seed);return 0;}
 catch(...){return -1;}
}
FAST_API int fast_set_work_rates(void*x,const double*data){
 try{reinterpret_cast<Engine*>(x)->set_stage_work_rates(data);return 0;}
 catch(...){return -1;}
}
FAST_API void fast_set_s_resource_prior(void*x,int enabled){
 reinterpret_cast<Engine*>(x)->s_resource_q_prior=(enabled!=0);
}
FAST_API int fast_native_choose24(void*x,const float*obs,const uint8_t*mask){
 try{return reinterpret_cast<Engine*>(x)->native_action24(obs,mask);}
 catch(...){return -1;}
}
FAST_API void fast_use_callback24(void*x,int enabled){reinterpret_cast<Engine*>(x)->callback_24_mode=enabled!=0;}
FAST_API int fast_set_native_s(void*x,const float*data,float epsilon,unsigned seed){
 try{reinterpret_cast<Engine*>(x)->set_native_s_weights(data,epsilon,seed);return 0;}
 catch(...){return -1;}
}
FAST_API void fast_s_collection(void*x,int enabled){
 reinterpret_cast<Engine*>(x)->stage_record_enabled=(enabled!=0);
}
FAST_API int fast_native_choose(void*x,const float*features,const uint8_t*mask){
 try{return reinterpret_cast<Engine*>(x)->native_action(features,mask);}
 catch(...){return -1;}
}
FAST_API int fast_sample_size(){return sizeof(StageSample);}
FAST_API int fast_drain_samples(void*x,void*dest,int max_bytes){
 try{
  auto&a=*reinterpret_cast<Engine*>(x);
  int n=int(a.stage_reservoir.size());
  if(max_bytes<n*int(sizeof(StageSample)))return -1;
  if(n)std::memcpy(dest,a.stage_reservoir.data(),n*sizeof(StageSample));
  a.stage_reservoir.clear();a.stage_observed=0;
  return n;
 }catch(...){return -1;}
}
FAST_API void fast_set_training_clock(void*x,int version,int period){
 auto& e=*reinterpret_cast<Engine*>(x);e.policy_version=version;e.collection_period=period;
}
FAST_API uint64_t fast_total_stage_observed(void*x){return reinterpret_cast<Engine*>(x)->stage_total_observed;}
FAST_API uint64_t fast_total_stage_terminal(void*x){return reinterpret_cast<Engine*>(x)->stage_total_terminal;}
FAST_API uint64_t fast_total_stage_timeout(void*x){return reinterpret_cast<Engine*>(x)->stage_total_timeout;}
FAST_API uint64_t fast_pending_stages(void*x){return reinterpret_cast<Engine*>(x)->stage_pending.size();}
FAST_API void fast_aggregate(void*x,double*out){
 auto&a=*reinterpret_cast<Engine*>(x);
 for(int i=0;i<6;i++)out[i]=0.;
 for(int i=0;i<168;i++){
   auto &r=a.resources[i];int k=i<32?0:i<136?1:2;
   out[k]+=r.jobs.size();
   if(k<2){double dt=a.now-r.last;
     out[3+k]+=r.backlog(dt);
   }
 }
}
FAST_API void fast_engine_statistics(void*x,uint64_t*out){
 auto &a=*reinterpret_cast<Engine*>(x);
 out[0]=a.stats.events;out[1]=a.stats.stale;
 out[2]=a.stats.decisions;out[3]=a.stats.completed;
 out[4]=a.stats.timeouts;out[5]=a.heap.size();
}
FAST_API uint64_t fast_decisions(void*x){return reinterpret_cast<Engine*>(x)->stats.decisions;}

// Read-only inputs for Agent-D. Row indices match observe() and checked_layout().
// nodes: CPU, RAM, SSD. links: source, destination, Mbps. stages: service,
// position (zero-based), length, Gcycles, input/output Mbit, RAM, SSD.
FAST_API int rebuild04_catalog(double* nodes,size_t nn,double* links,size_t ne,
                              double* stages,size_t ns){
 if(!nodes || !links || !stages || nn!=32*3 || ne!=104*3 || ns!=STAGE_COUNT*8)
   return -1;
 array<bool,104> seen{};
 for(int v=0;v<32;++v){
   nodes[3*v]=CPU[v];
   nodes[3*v+1]=NODE_RAM[v];
   nodes[3*v+2]=NODE_SSD[v];
   for(int w=0;w<32;++w){
     if(ROUTE_L[v][w]!=1)continue;
     const int e=ROUTE[v][w][0];
     if(e<0 || e>=104 || seen[e])return -2;
     seen[e]=true;
     links[3*e]=v;
     links[3*e+1]=w;
     links[3*e+2]=BANDWIDTH[e];
   }
 }
 if(count(seen.begin(),seen.end(),true)!=104)return -2;
 for(int s=0;s<SERVICE_COUNT;++s){
   for(int p=0;p<LEN[s];++p){
     const int k=STAGES[START[s]+p];
     double* row=stages+8*k;
     row[0]=s; row[1]=p; row[2]=LEN[s];
     row[3]=WORK[k]; row[4]=INPUT[k]; row[5]=OUTPUT[k];
     row[6]=STAGE_RAM[k]; row[7]=STAGE_SSD[k];
   }
 }
 return 0;
}

// REBUILD03 online interface. Environment handles are distinct from fast_* Engine handles.
#ifdef REBUILD138_AUDIT
FAST_API void* rebuild138_create(uint64_t resources,int periods,uint64_t demand){
 try{return new simulation::Environment(resources,periods,demand);}catch(...){return nullptr;}
}
FAST_API int rebuild138_read(void* x,double* out,size_t n){
 if(!x || !out || n!=22*104+1)return -1;
 const auto& e=static_cast<simulation::Environment*>(x)->engine;
 std::copy(e.entered138.begin(),e.entered138.end(),out);
 double radio=e.radio138;
 for(int i=136;i<168;++i){
   const auto& r=e.resources[i];
   radio+=(e.now-r.last)*r.jobs.size();
 }
 out[22*104]=radio;
 return 0;
}
#endif
FAST_API void* rebuild03_create(uint64_t seed,int periods){
 try{return new simulation::Environment(seed,periods);}catch(...){return nullptr;}
}
FAST_API void rebuild03_destroy(void* x){
 delete static_cast<simulation::Environment*>(x);
}
#ifdef AGENTD179
#ifdef AGENTD183
FAST_API int agentd183_ids(const void* x,int32_t* out,size_t length){
 if(!x || !out || length!=STAGE_COUNT+32)return -1;
 const auto& a=static_cast<const simulation::Environment*>(x)->engine.execution182;
 out=std::copy_n(a.kernel,STAGE_COUNT,out);
 std::copy_n(a.hardware,32,out);
 return 0;
}
#endif
#ifdef AGENTD182
FAST_API int agentd182_factor(const void* x,double* out,size_t length){
 if(!x || !out || length!=STAGE_COUNT*32)return -1;
 const auto& a=static_cast<const simulation::Environment*>(x)->engine;
 for(const auto& row:a.execution182.factor)out=std::copy_n(row,32,out);
 return 0;
}
// Regression-only independent CPU ledger in Gcycles. No event or clock advances.
FAST_API int agentd182_work(void* x,double* out,size_t length){
 if(!x || !out || length!=64)return -1;
 auto& e=static_cast<simulation::Environment*>(x)->engine;
 try {
    e.scan121(false);
    for(int n=0;n<32;++n){
       out[n]=e.resources[n].submitted;
       out[n+32]=e.inflight_cpu_work[n];
    }
    return 0;
 }catch(...){return -2;}
}
#endif
#ifdef AGENTD181
// Per-environment values. No process-global topology changes or route caches.
FAST_API int agentd181_network(void* x,double* links,size_t n,double* paths,size_t length){
 if(!x || !paths || !links || n!=104*3 || length!=32*32*104)return -1;
 const auto& a=static_cast<simulation::Environment*>(x)->engine;
 for(int e=0;e<104;++e){
    links[3*e]=a.endpoints181[e][0];
    links[3*e+1]=a.endpoints181[e][1];
    links[3*e+2]=a.resources[32+e].cap;
    if(links[3*e+2]!=a.BANDWIDTH[e])return -2;
 }
 std::fill_n(paths,length,0.);
 for(int i=0;i<32;++i)for(int j=0;j<32;++j)
    for(int h=0;h<a.ROUTE_L[i][j];++h)paths[(32*i+j)*104+a.ROUTE[i][j][h]]+=1.;
 return 0;
}
#endif
FAST_API int agentd179_configure(void* x,int scenario){
 if(!x)return -1;
 try{static_cast<simulation::Environment*>(x)->configure179(scenario);return 0;}
 catch(...){return -1;}
}
FAST_API int agentd179_shorten(void* x,int endpoint){
 if(!x)return -1;
 try{static_cast<simulation::Environment*>(x)->shorten179(endpoint);return 0;}
 catch(...){return -1;}
}
#endif
#ifdef AGENTD175
FAST_API int agentd175_count(const void* x){
 if(!x)return -1;
 return int(static_cast<const simulation::Environment*>(x)->engine.f175.samples.size());
}
FAST_API int agentd175_feedback(const void* x,double* out,size_t n){
 if(!x || !out)return -1;
 try{return static_cast<const simulation::Environment*>(x)->engine.f175.read(out,n);}
 catch(...){return -1;}
}
FAST_API int agentd175_carry(void* x,double* out,size_t n){
 if(!x || !out)return -1;
 try{return static_cast<simulation::Environment*>(x)->engine.carry175(out,n);}
 catch(...){return -1;}
}
#endif
#ifdef AGENTD174
FAST_API void* agentd174_fork(void* src){
 if(!src)return nullptr;
 try{
   auto& env=*static_cast<simulation::Environment*>(src);
   auto child=std::make_unique<simulation::Environment>(env);
   env.share_inputs174(*child);
   return child.release();
 }
 catch(...){return nullptr;}
}
FAST_API int agentd174_dwell(const void* src,double* out,size_t n){
 if(!src || !out || n!=3024)return -1;
 const auto& dwell=static_cast<const simulation::Environment*>(src)->engine.dwell174;
 static_assert(std::tuple_size<decltype(Engine::dwell174)>::value==3024);
 std::copy(dwell.begin(),dwell.end(),out);
 return 0;
}
FAST_API int agentd174_fingerprint(void* src,uint64_t* out,size_t n){
 if(!src || !out || n!=4)return -1;
 const auto& env=*static_cast<const simulation::Environment*>(src);
 out[0]=env.metrics().fingerprint;
 out[1]=env.engine.stats.events;
 out[2]=env.engine.stats.decisions;
 out[3]=env.engine.stats.completed;
 return 0;
}
#endif
#ifdef REBUILD160_LATENCY_AUDIT
FAST_API int rebuild160_latency_schema(int64_t* out,size_t n){
 if(!out || n!=7)return -1;
 using H=simulation::LatencyHistogram160;
 const int64_t values[]={160,1,SERVICE_COUNT,H::bins,H::min_exponent,H::max_exponent,H::mantissa_bits};
 std::copy_n(values,7,out);
 return 0;
}
// Pure classifier for auditing bin boundaries without advancing any engine.
FAST_API int rebuild160_latency_bucket(double seconds){
 return simulation::LatencyHistogram160::bucket(seconds);
}
FAST_API int rebuild160_latency_read(void* x,uint64_t* counts,size_t n,uint64_t* meta,size_t m){
 using H=simulation::LatencyHistogram160;
 if(!x || !counts || n!=SERVICE_COUNT*H::bins || !meta || m!=SERVICE_COUNT+2)return -1;
 const auto& env=*static_cast<const simulation::Environment*>(x);
 const auto& histogram=env.latency160;
 std::copy(histogram.counts.begin(),histogram.counts.end(),counts);
 for(int s=0;s<SERVICE_COUNT;++s)meta[s]=uint64_t(env.metrics().completions[s]);
 meta[SERVICE_COUNT]=histogram.updates;
 meta[SERVICE_COUNT+1]=histogram.invalid;
 return 0;
}
#endif
#ifdef REBUILD129_LOAD
FAST_API int rebuild129_select(void* x,int arm){
 if(!x || arm<0 || arm>2)return -1;
 auto& env=*static_cast<simulation::Environment*>(x);
 if(env.engine.now!=0 || env.counts129[0])return -2;
 env.arm129=arm;
 return 0;
}
FAST_API int rebuild129_streams(void* x,uint64_t* out,size_t n){
 if(!x || !out || n!=6)return -1;
 const auto& env=*static_cast<simulation::Environment*>(x);
 std::copy(env.counts129.begin(),env.counts129.end(),out);
 std::copy(env.hash129.begin(),env.hash129.end(),out+3);
 return env.arm129;
}
#endif
#ifdef REBUILD95_AUDIT
FAST_API int rebuild95_watch(void* x,int a,int b){
 if(!x || a<0 || b<0 || a>=704 || b>=704 || a==b)return -1;
 auto& e=static_cast<simulation::Environment*>(x)->engine;
 if(e.now!=0.)return -1;
 e.watch95={a,b};
 return 0;
}
FAST_API int rebuild95_read(void* x,double* out,size_t n){
 if(!x || !out || n!=704+272)return -1;
 const auto& e=static_cast<simulation::Environment*>(x)->engine;
 std::copy(e.dispatch95.begin(),e.dispatch95.end(),out);
 for(int j=0;j<136;++j){
   const auto& r=e.resources[j];
   double dt=e.now-r.last;
   if(size_t(e.active95[j][0]+e.active95[j][1])>r.jobs.size())return -1;
   out[704+j]=e.overlap95[j]+(e.active95[j][0] && e.active95[j][1]?dt:0.);
   out[840+j]=e.residence95[j]+dt*r.jobs.size();
 }
 return 0;
}
#endif
#ifdef REBUILD93_AUDIT
FAST_API int rebuild93_order(void* x,uint64_t key){
 if(!x)return -1;
 auto& env=*static_cast<simulation::Environment*>(x);
 if(env.engine.now!=0.)return -1;
 env.permute93=key!=0;
 env.order93.seed(key);
 return 0;
}
FAST_API int rebuild93_minutes(void* x,double* out,size_t length){
 if(!x || !out)return -1;
 const auto& samples=static_cast<simulation::Environment*>(x)->samples93;
 if(length!=4*samples.size())return -1;
 for(const auto& row:samples)out=std::copy(row.begin(),row.end(),out);
 return 0;
}
#endif
FAST_API int rebuild03_observe(void* x,double* out,size_t length){
 if(!x)return -1;
 try{return static_cast<simulation::Environment*>(x)->observe(out,length);}
 catch(...){return -1;}
}
#ifdef AGENTD173
FAST_API int agentd173_feedback(void* x,double* out,size_t length){
 if(!x)return -1;
 try{return static_cast<const simulation::Environment*>(x)->feedback173(out,length);}
 catch(...){return -1;}
}
#endif
FAST_API int rebuild10_observe(void* x,double* out,size_t length){
 if(!x)return -1;
 try{return static_cast<simulation::Environment*>(x)->observe_extended(out,length);}
 catch(...){return -1;}
}
// Audit only. Neither external stream checksums nor outcomes enter observe().
#ifdef REBUILD30_ACCEPTANCE
#ifdef REBUILD58
#ifdef REBUILD60
FAST_API int rebuild60_version(){
#ifdef REBUILD60_REFERENCE
 return 601;
#else
 return 600;
#endif
}
#endif
FAST_API int rebuild58_risk(void* x,double* out,size_t n){
 if(!x || !out || n!=4)return -1;
 const auto& env=*static_cast<simulation::Environment*>(x);
 const auto& r=env.engine.risk.state;
 out[0]=r.area;out[1]=r.high;out[2]=double(r.pending);out[3]=r.time;
 return r.reason;
}
#elif defined(REBUILD51_OPEN)
FAST_API int rebuild51_open_version(){return 51;}
#elif defined(REBUILD47_CAPACITY)
FAST_API int rebuild47_capacity_version(){return 47;}
#endif
// [source, destination, directed link]. Read the engine's fixed paths verbatim.
FAST_API int rebuild32_routes(double* paths,size_t length){
 if(!paths || length!=32*32*104)return -1;
 std::fill_n(paths,length,0.);
 for(int i=0;i<32;++i)for(int j=0;j<32;++j){
   for(int h=0;h<ROUTE_L[i][j];++h){
     const int e=ROUTE[i][j][h];
     if(e<0 || e>=104)return -2;
     paths[(32*i+j)*104+e]+=1.;
   }
 }
 return 0;
}
// Current exogenous inputs only. No outcome or future-frame information.
FAST_API int rebuild30_resources(void* x,double* out,size_t length){
 if(!x || !out || length!=157)return -1;
 const auto& e=static_cast<simulation::Environment*>(x)->engine;
 const auto& profile=e.profile;
 const auto& f=profile.frames.back();
 for(int n=0;n<32;++n)out[n]=e.resources[n].cap;
 std::copy(profile.ram.begin(),profile.ram.end(),out+32);
 std::copy(profile.ssd.begin(),profile.ssd.end(),out+64);
 std::copy(f.alpha.begin(),f.alpha.end(),out+96);
 std::copy(f.beta.begin(),f.beta.end(),out+104);
 std::copy(f.work.begin(),f.work.end(),out+112);
 std::copy(f.input.begin(),f.input.end(),out+134);
 out[156]=e.reference_work();
 return 0;
}
FAST_API int rebuild30_audit(void* x,double* out,size_t length){
 if(!x || !out || length!=5)return -1;
 const auto& e=static_cast<simulation::Environment*>(x)->engine;
 double error=0,capacity=e.stats.cap_error;
 for(const auto& r:e.resources){
   double outstanding=0,allocated=0;
   for(const auto& job:r.jobs){
     outstanding+=r.left(job,0);
     allocated+=r.share(job);
   }
#ifdef REBUILD60
   error=std::max(error,std::abs(r.sum.work-outstanding));
#endif
   error=std::max(error,std::abs(r.submitted-r.served-r.discarded-outstanding));
   if(!r.jobs.empty())capacity=std::max(capacity,std::abs(allocated-r.cap));
 }
 size_t live=0,changed=0;
 for(const auto& q:e.ring_requests)if(q.state==1){
   const auto& frames=e.profile.frames;
   if(q.frame!=std::min(size_t(q.at/7200.),frames.size()-1))return -2;
   ++live;
   if(frames[q.frame].alpha[q.service]!=frames.back().alpha[q.service])++changed;
 }
 out[0]=error;out[1]=capacity;out[2]=double(live);out[3]=double(changed);
 out[4]=double(e.profile.frames.size());
 return 0;
}
#endif
#ifdef REBUILD29_ACCEPTANCE
FAST_API int rebuild29_event(void* x,size_t index,double* out,size_t length){
 if(!x || !out || length!=76)return -1;
 const auto& log=static_cast<simulation::Environment*>(x)->joint_metrics().audit;
 if(index>=log.size())return -1;
 std::copy(log[index].begin(),log[index].end(),out);
 return 0;
}
#endif
#if defined(REBUILD27_MODE) || defined(REBUILD28_ACCEPTANCE) || defined(REBUILD29_ACCEPTANCE)
FAST_API int rebuild27_audit(void* x,uint64_t* out,size_t length){
 if(!x || !out || length!=68)return -1;
 const auto& env=*static_cast<simulation::Environment*>(x);
 const auto& c=env.metrics();
 std::copy(c.opportunities.begin(),c.opportunities.end(),out);
 std::copy(c.admitted.begin(),c.admitted.end(),out+32);
 out[64]=c.sources;
 out[65]=env.joint_metrics().long_count;
 out[66]=env.joint_metrics().short_count;
#ifdef REBUILD30_ACCEPTANCE
 out[67]=30;
#elif defined(REBUILD29_ACCEPTANCE)
 out[67]=29;
#elif defined(REBUILD28_ACCEPTANCE)
 out[67]=28;
#else
 out[67]=REBUILD27_MODE;
#endif
 return 0;
}
#endif
#ifdef REBUILD25_ACCEPTANCE
FAST_API int rebuild25_compare(void* x,unsigned flags){
#ifdef REBUILD60
 if(flags & ~6u)return -1;
#endif
 if(!x || flags>7)return -1;
 auto& engine=static_cast<simulation::Environment*>(x)->engine;
 if(engine.now!=0 || engine.layout_ready)return -1;
 engine.comparison=flags;
 return 0;
}
// Read incomplete busy intervals without settling jobs or advancing time.
FAST_API int rebuild25_audit(void* x,double* out,size_t length){
 if(!x || !out || length!=5+2*136)return -1;
 const auto& env=*static_cast<simulation::Environment*>(x);
 const auto& metric=env.metrics();
 std::copy(metric.elapsed.begin(),metric.elapsed.end(),out);
 out[4]=double(metric.peak);
 for(int i=0;i<136;++i){
   const auto& r=env.engine.resources[i];
   const double dt=env.engine.now-r.last;
   out[5+i]=r.busy_seconds+(r.jobs.empty()?0.:dt);
   out[5+136+i]=r.shared_seconds+(r.jobs.size()>1?dt:0.);
 }
 return 0;
}
#endif
FAST_API int rebuild10_audit(void* x,int64_t* counts,double* delay,size_t size,uint64_t* marks){
 if(!x || !counts || !delay || size!=SERVICE_COUNT || !marks)return -1;
 const auto& c=static_cast<simulation::Environment*>(x)->metrics();
 copy(c.arrivals.begin(),c.arrivals.end(),counts);
 copy(c.delays.begin(),c.delays.end(),delay);
 marks[0]=c.marks;
 marks[1]=c.fingerprint;
 return 0;
}
#ifdef REBUILD111
FAST_API int rebuild111_capacity_version(){return 111;}
#endif
#ifdef REBUILD110
// Invoke exactly the same check as step(), without installing or advancing.
FAST_API int rebuild110_validate(void* x,const uint8_t* mask,size_t bytes){
 if(!x)return -1;
 try{static_cast<simulation::Environment*>(x)->engine.validate(mask,bytes);return 0;}
 catch(...){return -1;}
}
#endif
#ifdef REBUILD120_EXCEPTION
static thread_local std::string rebuild120_error;
FAST_API const char* rebuild120_exception(){return rebuild120_error.c_str();}
#endif
#ifdef REBUILD130_TAIL
FAST_API int rebuild130_tail(void* x,double* out,size_t n){
 if(!x || !out || n!=6)return -1;
 const auto& env=*static_cast<simulation::Environment*>(x);
 if(env.periods()!=168)return -2;
 const auto& e=env.engine;
 out[0]=double(e.tail_checks130);
 std::copy(e.first_tail130.begin(),e.first_tail130.end(),out+1);
 return 0;
}
#endif
#ifdef REBUILD121_AUDIT
FAST_API int rebuild121_audit(void* x,double* out,size_t size){
 if(!x || !out || size!=32*12)return -1;
 try{
   auto& engine=static_cast<simulation::Environment*>(x)->engine;
   engine.scan121(false);
   for(int n=0;n<32;++n){
     const auto& b=engine.balance121[n];
     if(std::abs(double(b.rounding))>=0x1p53 || std::abs(double(b.cleanup))>=0x1p53)return -3;
     *out++=b.sent;*out++=b.received;*out++=b.carry;*out++=b.peak_count;
     *out++=b.peak;*out++=double(b.exact)*Engine::quantum121;*out++=engine.inflight_cpu_work[n];
     *out++=b.shadow;*out++=double(b.rounding);*out++=double(b.cleanup);
     *out++=b.cleared;*out++=b.worst;
   }
#ifdef REBUILD121_EXACT
   return 1;
#else
   return 0;
#endif
 }catch(...){return -2;}
}
#endif
FAST_API int rebuild03_step(void* x,const uint8_t* mask,size_t bytes){
 if(!x)return -1;
 Layout matrix{};
 try{matrix=static_cast<simulation::Environment*>(x)->engine.validate(mask,bytes);}catch(...){return -1;}
 try{
   auto& env=*static_cast<simulation::Environment*>(x);
   env.step(matrix);
   return env.done()?1:0;
#ifdef REBUILD120_EXCEPTION
 }catch(const std::exception& e){
   rebuild120_error=e.what();
   return -2;
#endif
 }catch(...){return -2;}
}
FAST_API int rebuild03_report(void* x,double* out,size_t length){
 if(!x || !out || length!=7)return -1;
 try{
   const auto& env=*static_cast<simulation::Environment*>(x);
   auto s=env.report();
   out[0]=env.engine.now; out[1]=s.arrived; out[2]=s.completed;
   out[3]=s.pending(); out[4]=s.delay; out[5]=s.age;
   out[6]=(env.done() && s.arrived)?s.delay/s.arrived:numeric_limits<double>::quiet_NaN();
   return env.done()?1:0;
 }catch(...){return -1;}
}
FAST_API int rebuild03_save(void* x,const char* path){
 if(!x || !path)return -1;
 try{static_cast<simulation::Environment*>(x)->save(path);return 0;}
 catch(...){return -1;}
}
FAST_API int rebuild03_restore(void* x,const char* path){
 if(!x || !path)return -1;
 try{static_cast<simulation::Environment*>(x)->restore(path);return 0;}
 catch(...){return -1;}
}
}

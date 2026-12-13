#define FAST_ENGINE_LIBRARY
#include "native_exact.cpp"
#if defined(_WIN32)
#define FAST_API __declspec(dllexport)
#else
#define FAST_API
#endif
extern "C" {
struct InputRow {double t;int32_t id;int64_t user;int32_t access,service;};
struct MacroStats {int arrived,completed,timed_out,pending;double mean_penalized_s;};
FAST_API void* fast_create(int which){try{return new Engine(which==0?"A":"B");}catch(...){return nullptr;}}
FAST_API int fast_set_city(void*x,const double*cpu,const double*work,const double*input,const double*output){
 try{reinterpret_cast<Engine*>(x)->set_city(cpu,work,input,output);return 0;}
 catch(...){return -1;}
}
FAST_API int fast_set_city_links(void*x,const double*mbps){
 try{reinterpret_cast<Engine*>(x)->set_city_links(mbps);return 0;}
 catch(...){return -1;}
}
FAST_API void fast_effective_paths(void*x,double*paths,double*caps){
 const auto&e=*reinterpret_cast<Engine*>(x);
 std::memcpy(paths,e.PATH_TIME,sizeof(e.PATH_TIME));
 for(int i=0;i<104;i++)caps[i]=e.resources[32+i].cap;
}
FAST_API void fast_physical_tables(void*x,double*cpu,double*work,double*input,double*output){
 const auto&e=*reinterpret_cast<Engine*>(x);
 std::copy_n(e.CPU,32,cpu);std::copy_n(e.WORK,28,work);
 std::copy_n(e.INPUT,28,input);std::copy_n(e.OUTPUT,28,output);
}
FAST_API int fast_set_whole_chain(void*x,int enabled){
 auto&e=*reinterpret_cast<Engine*>(x);
 if(enabled&&!Engine::chain_layout(e.eligible))return -1;
 e.whole_chain=enabled!=0;return 0;
}
FAST_API int fast_enable_metrics(void*x){
 auto&e=*reinterpret_cast<Engine*>(x);
 if(!e.metrics_enabled&&e.job_ctr!=0)return -1;
 e.metrics_enabled=true;return 0;
}
FAST_API uint64_t fast_metrics_count(void*x){
 return reinterpret_cast<Engine*>(x)->finished_metrics.size();
}
FAST_API int fast_drain_metrics(void*x,void*dest,uint64_t bytes){
 auto&rows=reinterpret_cast<Engine*>(x)->finished_metrics;
 if(bytes!=rows.size()*sizeof(RequestMetrics))return -1;
 if(bytes)std::memcpy(dest,rows.data(),bytes);
 rows.clear();return 0;
}
FAST_API void fast_resource_totals(void*x,double*out){
 const auto&e=*reinterpret_cast<Engine*>(x);
 for(int i=0;i<168;i++)out[i]=e.resources[i].served;
}
FAST_API void fast_wired_times(void*x,int shared,double*out){
 const auto&e=*reinterpret_cast<Engine*>(x);
 for(int i=0;i<104;i++){
   const auto&r=e.resources[32+i];
   const double tail=std::max(0.,e.now-std::max(e.wired_epoch,r.last));
   out[i]=(shared?e.wired_shared[i]:e.wired_busy[i])
          +(r.jobs.size()>=(shared?2u:1u)?tail:0.);
 }
}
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
FAST_API int fast_set_layout(void*x,const uint8_t*mask){
 try{Engine &a=*reinterpret_cast<Engine*>(x);
    decltype(a.eligible) layout{};
    for(int k=0;k<28;k++){
      int sum=0;
      for(int n=0;n<32;n++){
        uint8_t v=mask[k*32+n];if(v>1)throw runtime_error("invalid matrix entry");
        layout[k][n]=v;sum+=v;
      }
      if(!sum)throw runtime_error("uncovered stage");
    }
    if(a.whole_chain&&!Engine::chain_layout(layout))return -1;
    a.eligible=layout;
    a.rebuild_next();a.trace_layout(a.now);return 0;
 }catch(...){return -1;}
}
FAST_API void fast_set_callbacks(void*x,SchedulerCB choose,TerminalCB done){
 Engine&a=*reinterpret_cast<Engine*>(x);a.scheduler_callback=choose;a.terminal_callback=done;
}
FAST_API int fast_add_arrivals(void*x,const InputRow* rows,int count){
 try{static_assert(sizeof(InputRow)==sizeof(Input));
   auto& a=*reinterpret_cast<Engine*>(x);
   a.add_batch(reinterpret_cast<const Input*>(rows),count);return 0;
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
  out->mean_penalized_s=s.arrived?s.delay_sum/s.arrived:0.;
  return 0;
 }catch(...){return -1;}
}
FAST_API int fast_snapshot_state(void*x,double*cpu_stage,double*inflight_stage,double*wired_work){
 try{
  auto&e=*reinterpret_cast<Engine*>(x);
  std::fill(cpu_stage,cpu_stage+28*32,0.);
  std::fill(inflight_stage,inflight_stage+28*32,0.);
  std::fill(wired_work,wired_work+104,0.);
  for(int n=0;n<32;n++){
   const auto&r=e.resources[n];const double dt=e.now-r.last;
   for(const auto&j:r.jobs){
    auto&req=e.R(j.owner);if(req.state!=1)continue;
    int k=STAGES[START[req.service]+req.stage];
    cpu_stage[k*32+n]+=std::max(0.,j.remaining-j.rate*dt);
   }
  }
  for(int link=0;link<104;link++){
   const auto&r=e.resources[32+link];const double dt=e.now-r.last;
   for(const auto&j:r.jobs)wired_work[link]+=std::max(0.,j.remaining-j.rate*dt);
  }
  const auto&tab=e.compact_requests?e.ring_requests:e.requests;
  for(const auto&req:tab)if(req.state==1&&req.dest>=0&&req.dest<32&&
    req.active_res>=32&&req.active_res<136){
     int k=STAGES[START[req.service]+req.stage];
     inflight_stage[k*32+req.dest]+=e.WORK[k];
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
   for(const auto&j:r.jobs)remaining+=j.remaining;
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
     for(const auto&j:r.jobs)out[3+k]+=max(0.,j.remaining-j.rate*dt);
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
}

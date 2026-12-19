// Independent direct integration: no tags or heap for the oracle.
#define FAST_ENGINE_LIBRARY
#include "../simulation/native/native_exact.cpp"
#include <cassert>
#include <map>

static void close_value(double x,double y){
    if(abs(x-y)>1e-8*max(1.,abs(y)))throw runtime_error("direct integration mismatch");
}

static void exercise(int index,unsigned mode){
    Engine engine;
    engine.comparison=mode;
    auto& r=engine.resources[index];
    struct Entry { double work,weight; };
    map<int,Entry> direct;
    mt19937 random(6021);
    double capacity=r.cap;
    int id=0;
    // Deliberately accumulate a queue, change capacity, drain and repeat.
    for(int cycle=0;cycle<3;++cycle){
        for(int step=0;step<400 || !direct.empty();++step){
            double sum=0,dt=1e100;
            for(auto& item:direct)sum+=item.second.weight;
            for(auto& item:direct){
                auto& e=item.second;
                dt=min(dt,e.work*sum/(capacity*e.weight));
            }
            if(!direct.empty()){
                assert(engine.heap.size()==1);
                close_value(engine.heap.top().at-engine.now,dt);
            }
            bool finish=step>=400 || dt<=.00005;
            double before=engine.now;
            if(finish){
                engine.now=engine.heap.top().at;
                engine.heap.pop();
            }else engine.now+=.00005;
            for(auto& item:direct)
                item.second.work-=(engine.now-before)*capacity*item.second.weight/sum;
            if(finish){
                engine.settle(index);
                vector<Job> done;
                r.take_due(capacity,done);
                vector<int> expected;
                for(auto& [key,e]:direct)
                    if(e.work<=max(1e-8,1e-8*capacity*e.weight/sum))expected.push_back(key);
                assert(!expected.empty() && done.size()==expected.size());
                for(size_t i=0;i<done.size();++i){
                    auto& j=done[i];
                    assert(j.id==expected[i]);
                    direct.erase(expected[i]);
                    r.sum.adjust(-j.weight,-j.weight*(j.tag-r.sum.clock));
                }
                if(direct.empty())r.sum={};
                engine.allocate(index);
            }else if(step%53==52 && index<32){
                engine.settle(index);
                r.cap=capacity=16+random()%14;
                engine.allocate(index);
            }else{
                double size=(1+random()%20)*(index<32?.08:2.);
                double weight=1;
                if(index<32 && !(mode&2))weight=1./(1.+size/.2654208);
                if(index>=32 && index<136 && !(mode&4))weight=pow(size,-.5);
                ++id;
                Job j{id,id,0,size,0};
                direct.emplace(id,Entry{size,weight});
                engine.allocate(index,&j);
            }
            assert(r.jobs.size()==direct.size());
            double total=0;
            for(auto& job:r.jobs){
                auto& e=direct.at(job.id);
                close_value(job.weight,e.weight);
                close_value(r.left(job,0),e.work);
                total+=e.work;
            }
            close_value(r.backlog(0),total);
        }
        assert(engine.heap.empty());
    }
}

int main(){
    for(int i:{0,32,136})for(unsigned flags:{0u,6u})exercise(i,flags);
    // Absolute tolerance can include a later tag while skipping an earlier one.
    gps::Queue q;
    q.join(Job{1,1,0,1.,0},1.);
    q.join(Job{2,2,0,1.+2e-8,0},1.);
    q.join(Job{3,3,0,.1+5e-9,0},.1);
    q.join(Job{4,4,0,1.,0},1.);
    q.sum.advance(q.sum.weights);
    vector<Job> done;
    q.take_due(1.,done);
    assert(done.size()==3 && done[0].id==1 && done[1].id==3 && done[2].id==4);
    assert(q.jobs.size()==1 && q.jobs.front().id==2);
    gps::Calendar c;
    c.push({1.,1,2,-1,-1,0});
    c.push({.5,2,0,1,1,-1});
    c.push({1.,3,0,2,1,-1});
    c.push({1.,4,0,1,2,-1});
    assert(c.size()==3);
    for(unsigned k:{3u,4u,1u}){assert(c.top().serial==k);c.pop();}
    cout<<"independent service, ties, dual tolerance, resize and mutable events passed\n";
}

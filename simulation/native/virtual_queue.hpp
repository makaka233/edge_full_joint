#pragma once
// Included after Job and Event by native_exact.cpp. Heap handles are dense
// storage indices, never request ids. Moving the last job costs O(1) per heap.
#if !defined(REBUILD58) || !defined(REBUILD51_OPEN) || !defined(REBUILD25_ACCEPTANCE)
#error "REBUILD60 requires the open REBUILD58 clock and accounting profile"
#endif

namespace gps {
class Index {
    vector<size_t> heap, pos;
    void put(size_t i, size_t key) { heap[i]=key; pos[key]=i; }

    template<class Less> void fix(size_t i, Less less) {
        const size_t key=heap[i];
        while(i && less(key,heap[(i-1)/2])){
            put(i,heap[(i-1)/2]);
            i=(i-1)/2;
        }
        while(2*i+1<heap.size()){
            size_t child=2*i+1;
            if(child+1<heap.size() && less(heap[child+1],heap[child]))++child;
            if(!less(heap[child],key))break;
            put(i,heap[child]);
            i=child;
        }
        put(i,key);
    }
public:
    size_t top() const { return heap.front(); }
    size_t size() const { return heap.size(); }
    template<class Less> void insert(size_t key, Less less) {
        if(key>=pos.size())pos.resize(key+1);
        heap.push_back(key);
        fix(heap.size()-1,less);
    }
    template<class Less> void erase(size_t key, Less less) {
        const size_t i=pos[key], last=heap.back();
        heap.pop_back();
        if(i<heap.size()){
            put(i,last);
            fix(i,less);
        }
    }
    void rename(size_t from, size_t to) { put(pos[from],to); }
};

// Arrival stream and mutable predictions are separate. At most one scheduled
// completion per resource. A replaced prediction still receives a new serial.
#if defined(AGENTD174) && !defined(AGENTD174_REFERENCE)
// The open source emits nondecreasing timestamps, so consuming arrivals in
// insertion order is equivalent to heap order (including ties by serial).
// Retain exact heap fallback for API clients injecting out-of-order data.
class ArrivalCursor174 {
    vector<Event> rows;
    size_t head=0;
    priority_queue<Event,vector<Event>,Later> unsorted;
public:
    size_t size() const {return rows.size()-head+unsorted.size();}
    bool empty() const {return !size();}
    const Event& top() const {return rows.empty()?unsorted.top():rows[head];}
    void push(const Event& e) {
        if(!unsorted.empty())unsorted.push(e);
        else if(rows.empty() || !Later{}(rows.back(),e))rows.push_back(e);
        else {
            for(size_t i=head;i<rows.size();i++)unsorted.push(rows[i]);
            rows.clear();head=0;
            unsorted.push(e);
        }
    }
    void pop() {
        if(rows.empty())unsorted.pop();
        else if(++head==rows.size()){rows.clear();head=0;}
    }
};
#endif

class Calendar {
#if defined(AGENTD174) && !defined(AGENTD174_REFERENCE)
    ArrivalCursor174 arrivals;
#else
    priority_queue<Event,vector<Event>,Later> arrivals;
#endif
#ifdef EDGE190
    vector<Event> prediction;
public:
    explicit Calendar(size_t resources):prediction(resources) {}
private:
#else
    array<Event,168> prediction{};
#endif
    Index active;
    bool earlier(size_t i,size_t j) const { return Later{}(prediction[j],prediction[i]); }
public:
    size_t size() const { return arrivals.size()+active.size(); }
    bool empty() const { return size()==0; }
    const Event& top() const {
        if(!active.size())return arrivals.top();
        const auto& p=prediction[active.top()];
        return arrivals.empty() || Later{}(arrivals.top(),p) ? p : arrivals.top();
    }
    void cancel(size_t key) {
        if(prediction.at(key).serial){
            active.erase(key,[this](size_t i,size_t j){return earlier(i,j);});
            prediction[key].serial=0;
        }
    }
    void push(const Event& e) {
        if(e.type==2){arrivals.push(e);return;}
        if(e.type || !e.serial)throw runtime_error("invalid resource prediction");
        cancel(e.idx);
        prediction[e.idx]=e;
        active.insert(e.idx,[this](size_t i,size_t j){return earlier(i,j);});
    }
    void pop() {
        if(top().type==2)arrivals.pop();
        else cancel(active.top());
    }
};

struct Totals {
    double clock=0, weights=0, work=0;
    double clock_err=0, weights_err=0, work_err=0;
    static void add(double& sum,double& err,double x){
        const double y=x-err, next=sum+y;
        err=(next-sum)-y;
        sum=next;
    }
    void adjust(double dw,double dl){
        add(weights,weights_err,dw);
        add(work,work_err,dl);
    }
    void advance(double served){
        if(served>0 && weights>0){
            add(clock,clock_err,served/weights);
            add(work,work_err,-served);
        }
    }
};

struct Queue {
    vector<Job> jobs;
    Totals sum;
    Index finish, tolerance;
    static constexpr double eps=1.e-8;
    // At a completion event the legacy threshold is either an absolute
    // residual or a time threshold. These keys need not have the same order.
    static double cutoff(const Job& j){ return j.tag-eps/j.weight; }
    auto by_tag() const {
        return [this](size_t i,size_t j){return jobs[i].tag<jobs[j].tag;};
    }
    auto by_cutoff() const {
        return [this](size_t i,size_t j){return cutoff(jobs[i])<cutoff(jobs[j]);};
    }
    void index(size_t i){
#ifndef REBUILD60_REFERENCE
        finish.insert(i,by_tag());
        tolerance.insert(i,by_cutoff());
#endif
    }
    void rebuild(){
        finish=Index{};
        tolerance=Index{};
        for(size_t i=0;i<jobs.size();++i){
            const Job& j=jobs[i];
            if(!isfinite(j.tag) || !isfinite(j.weight) || j.weight<=0)
                throw runtime_error("bad job in GPS snapshot");
            index(i);
        }
        if(!jobs.empty() && !(sum.weights>0))throw runtime_error("bad weight sum");
    }
    void join(Job j,double weight) {
        j.weight=weight;
        j.tag=sum.clock+j.remaining/weight;
        sum.adjust(weight,j.remaining);
        jobs.push_back(j);
        index(jobs.size()-1);
    }
    void remove(size_t i,vector<Job>& done){
        done.push_back(jobs[i]);
#ifndef REBUILD60_REFERENCE
        finish.erase(i,by_tag());
        tolerance.erase(i,by_cutoff());
        if(i+1!=jobs.size()){
            finish.rename(jobs.size()-1,i);
            tolerance.rename(jobs.size()-1,i);
        }
#endif
        jobs[i]=jobs.back();
        jobs.pop_back();
    }
    void take_due(double capacity,vector<Job>& done){
        const double bound=sum.clock+capacity/sum.weights*eps;
#ifdef REBUILD60_REFERENCE
        for(size_t i=0;i<jobs.size();){
            const Job& j=jobs[i];
            if(j.tag<=bound || cutoff(j)<=sum.clock)remove(i,done);
            else ++i;
        }
#else
        while(!jobs.empty() && jobs[finish.top()].tag<=bound)remove(finish.top(),done);
        while(!jobs.empty() && cutoff(jobs[tolerance.top()])<=sum.clock)
            remove(tolerance.top(),done);
#endif
        if(done.size()>1)
            sort(done.begin(),done.end(),[](const Job& a,const Job& b){return a.id<b.id;});
    }
    double next(double capacity) {
#ifdef REBUILD60_REFERENCE
        // Independent per-job rates and direct service integration. Canonical
        // tags define rounded event times for both builds, not the heap order.
        double tag=numeric_limits<double>::infinity(),direct=tag;
        for(auto& j:jobs){
            j.rate=capacity*j.weight/sum.weights;
            direct=min(direct,j.remaining/j.rate);
            tag=min(tag,j.tag);
        }
        if(abs(direct-(tag-sum.clock)*sum.weights/capacity)>1.e-6*max(1.,direct))
            throw runtime_error("direct service and tag prediction disagree");
#else
        const double tag=jobs[finish.top()].tag;
#endif
        return max(0.,tag-sum.clock)*sum.weights/capacity;
    }
    double residual(const Job& j,double service=0) const {
        return max(0.,j.weight*((j.tag-sum.clock)-service/sum.weights));
    }
    double outstanding(double service) const {
        return jobs.empty()?0.:max(0.,sum.work-service);
    }
};
} // namespace gps

// Included inside namespace demand, after Generator. This is a local checkpoint
// format for the exact compiler and engine recorded in the run manifest.
// Save fields, never the object representations of containers or pointers.
#pragma once
#if !defined(REBUILD29_ACCEPTANCE) || defined(REBUILD27_MODE)
#error "Agent-D requires the spatial open-arrival generator"
#endif

struct DemandSnapshot174 {
    std::istream* input;
    std::ostream* output;

    template<class T> void scalar(T& v) {
        static_assert(std::is_trivially_copyable<T>::value, "scalar required");
        if (input) input->read(reinterpret_cast<char*>(&v),sizeof(v));
        else output->write(reinterpret_cast<const char*>(&v),sizeof(v));
    }
    template<class T> void sequence(std::vector<T>& v) {
        uint64_t n=v.size();
        scalar(n);
        if(n>1000000)throw std::runtime_error("invalid demand checkpoint length");
        if(input)v.resize(n);
        for(auto& x:v)scalar(x);
    }
    void random(Random& r) {
        if(input){
            uint64_t n=0;
            scalar(n);
            if(n<1 || n>20000)throw std::runtime_error("invalid random state length");
            std::string s(n,'\0');
            input->read(s.data(),n);
            std::istringstream engine(s);
            if(!(engine>>r.engine))throw std::runtime_error("invalid random state");
        }else{
            std::ostringstream engine;
            engine<<r.engine;
            const auto s=engine.str();
            uint64_t n=s.size();
            scalar(n);
            output->write(s.data(),n);
        }
    }
    void curve(Curve& c) {
        scalar(c.from);scalar(c.target);scalar(c.start);scalar(c.duration);
        sequence(c.pulses);
    }
    void transfer(Generator& g,double now) {
        auto& d=g.dynamics;
        auto& e=d.events;
        random(e.rng);scalar(e.next_long);scalar(e.next_short);
        for(auto& r:e.regions)for(auto& c:r)curve(c);
        random(d.rng);
        for(auto& c:d.service)curve(c);
        for(auto& row:d.spatial)for(auto& c:row)curve(c);
        curve(d.intensity);
        for(auto& r:d.regions)for(auto& c:r)curve(c);
        for(auto& c:d.frequency)curve(c);
        scalar(d.long_count);scalar(d.short_count);sequence(d.audit);
        for(auto& p:g.people){
            random(p.rng);scalar(p.offset);scalar(p.region);scalar(p.serial);
            scalar(p.counts);sequence(p.active);sequence(p.inactive);
        }
        // The equipment catalog is constant and the constructor recreated it.
        random(g.clock);random(g.marks);
        scalar(g.candidate);scalar(g.last);scalar(g.horizon);scalar(g.request);
        if((input && !*input) || (output && !*output) ||
           g.horizon!=now || !(g.candidate>=now) || !(g.last<=now))
            throw std::runtime_error("inconsistent demand checkpoint");
    }
};

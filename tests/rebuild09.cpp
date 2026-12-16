// Local event checks only. The paired run covers the full-period boundary.
#include "../simulation/native/native_api.cpp"

int main(int argc, char** argv) {
    try {
        if(argc!=2)throw invalid_argument("pass a valid layout");
        simulation::Environment env(41,2);
        auto& engine=env.engine;
        engine.set_layout(read_matrix(argv[1]));
        // S8's first request finishes well before 0.9 s. A second mark for
        // the same source during upload must not be recorded as a request.
        Input rows[]={{.01,0,300,1,7},{.010001,1,300,1,7},{.9,2,300,1,7},
                      {.01,3,460,1,0},{.010001,4,460,1,3}};
        engine.add_batch(rows,5);
        engine.advance(1.);
        auto c=env.metrics();
        auto s=env.report();
        if(c.marks!=5 || c.next_id!=3 || c.peak!=2 || c.arrivals[7]!=2 ||
           c.arrivals[0]!=1 || c.arrivals[3]!=0 || s.pending() || s.completed!=3)
            throw runtime_error("unexpected finite-source events");
        double work,cap;
        if(fast_verify(&engine,&work,&cap))throw runtime_error("resource conservation");
        cout<<"same-second release, cross-service exclusion, conservation OK\n";
    } catch(const exception& e) {
        cerr<<e.what()<<'\n';
        return 1;
    }
}

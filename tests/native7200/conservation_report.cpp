// Arithmetic regression for the read-only D14 report, not a physical workload.
#include "../../comparison/env_acceptance.cpp"
int main(){
    auto*m=review_create(0,1);
    auto&r=m->engine.resources[0];
    m->engine.now=1.;r.last=0.;r.served=1.e8;r.submitted=1.e8+1000.;
    r.jobs.assign(100000,Job{0,0,0,.01,.001});
    double rest=0.;
    for(const auto&j:r.jobs)rest+=max(0.,j.remaining-j.rate);
    double original=abs(r.submitted-envcheck::served(m->engine,0)*r.cap-rest);
    double summary[9],classes[70],metrics[392],load[168];
    review_report(m,summary,classes,metrics,load);
    double corrected=summary[8];
    r.submitted+=.01;
    review_report(m,summary,classes,metrics,load);
    double injected=summary[8];
    std::cout<<std::setprecision(17)<<"{\"old_residual\":"<<original
             <<",\"stable_residual\":"<<corrected
             <<",\"injected_error\":"<<injected<<"}\n";
    review_delete(m);
    return !(original>1.e-6 && corrected<1.e-6 && injected>.009);
}

#pragma once
// Read-only witness in the private stream_close translation unit. Pre-close
// calls must fail. No snapshots or caller-declared RNG addresses are inputs.
EXPORT int e192_close_verify(const e192::World* w, uint64_t* out, double* arrivals, uint64_t rows) {
    if (!w || !w->terminal || !w->ss.closed) return -1;
    if (!out || !arrivals || w->probe.mode!=e192::SProof::scored ||
        w->ss.previous!=w->area.value || w->active || w->arrived!=w->finished ||
        rows!=w->arrived || w->clock_arrivals.size()!=5*rows) return -2;
    const auto& s=w->ss;
    const uint64_t values[]={w->source,w->policy,uint64_t(w->probe.arm),w->arrived,w->finished,
                            s.events,s.free,s.drained,s.drain_free,uint64_t(w->terminal),uint64_t(s.closed)};
    std::copy_n(values,11,out);
    std::copy(w->clock_arrivals.begin(),w->clock_arrivals.end(),arrivals);
    return 0;
}

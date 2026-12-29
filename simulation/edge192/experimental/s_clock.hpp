// Independent numerical probe only. Appended to a private copy of the
// s_proof translation unit. Reads native state, never advances a resource.
EXPORT int e192_clock(const World* w, int width, uint8_t* installed, int* holders,
                      double* state, u64* counts) {
    if (!w || width!=M*w->n || !installed || !holders || !state || !counts
        || w->probe.mode!=SProof::scored || w->now!=w->last) return -1;
    std::fill_n(installed,width,0);
    for(int i=0;i<M;++i) for(int j:w->places[i]) installed[i*w->n+j]=1;
    std::copy(w->refs.begin(),w->refs.end(),holders);
    const auto& score=w->ss;
    state[0]=w->now;
    state[1]=w->area.value;
    state[2]=w->delay.value;
    state[3]=score.logp;
    for(int k=0;k<SScore::WIDTH;++k){
        state[4+k]=score.prefix[k];
        // Query the integral without changing the live accumulator.
        state[4+SScore::WIDTH+k]=score.integral[k]+(w->area.value-score.previous)*score.prefix[k];
    }
    counts[0]=w->frame;
    counts[1]=w->arrived;
    counts[2]=w->finished;
    counts[3]=w->active;
    counts[4]=score.events;
    counts[5]=score.free;
    counts[6]=w->clock_done.size();
    counts[7]=w->clock_live.size();
    return 0;
}
EXPORT int e192_clock_tape(const World* w, double* done, u64 nd, double* live, u64 nl) {
    if(!w || !w->terminal || !done || !live || nd!=w->clock_done.size() || nl!=w->clock_live.size())
        return -1;
    std::copy(w->clock_done.begin(),w->clock_done.end(),done);
    std::copy(w->clock_live.begin(),w->clock_live.end(),live);
    return 0;
}

"""REBUILD176 observables for an unconstrained learned resource predictor.

The input is one *already selected* complete layout and its model prediction.
No measured future assignment, routing or cost is an input. Nothing here ranks
or modifies placements. A mandatory visit is conditional on completing a new
request's chain. It is not a lower bound on work served within the period.

Rows 0:32 correspond to CPUs, rows 32:136 to directed links. The first five
22-stage blocks use exclusive seconds / 7200, without clipping at capacity.
The sixth contains topology fractions. See SUMMARY for scalar channel order.
"""
import torch

S, N, E, R, PERIOD = 22, 32, 104, 136, 7200.
FIRST = (0, 2, 5, 8, 11, 14, 17, 20)
DEPTHS = (FIRST, tuple(i+1 for i in FIRST), (4, 7, 10, 13, 16, 19))
BLOCKS = ('forced', 'nominal', 'model', 'live', 'committed', 'placement')
SUMMARY = (
    'forced', 'nominal', 'model', 'live', 'committed',
    'forced_with_carry', 'nominal_with_carry', 'model_with_carry',
    'previous_busy', 'model_busy', 'model_pending', 'model_inflight',
    'model_mean_population', 'is_cpu', 'log1p_capacity',
    'recent_valid_fraction', 'older_valid_fraction', 'recent_forced_std',
    'older_forced', 'forced_model_volume', 'peak_stage_forced', 'peak_stage_nominal',
    'peak_stage_model', 'peak_service_forced', 'joint_same_service', 'joint_other_service',
    'nominal_model_l1', 'offered_cpu_system',
)
WIDTH = S*len(BLOCKS) + len(SUMMARY)


def _nominal(x, stage, cpu, bw, paths, origins, known, forecast):
    """Static P3 on the current work frame. No simulated time or utilization.

    At a cold reset y supplies stage-one destination rates, not source APs.
    Use those destinations to release the next stage. Leave first-stage wire
    entries missing (zero, recent_valid_fraction=0) rather than invent sources.
    """
    b = x.shape[0]
    transit = (bw.reciprocal()[:,None] @ paths).reshape(b,N,N)
    idle = (stage[:,:,4,None,None]*transit[:,None] +
            stage[:,:,3,None,None]/cpu[:,None,None,:])
    idle.masked_fill_(~x.bool()[:,:,None], torch.inf)
    next_min = idle.amin(-1).roll(-1,1)
    next_min = next_min * (stage[:,:,1]+1 < stage[:,:,2])[:,:,None]
    chosen = (idle + .45*next_min[:,:,None]).argmin(-1)
    origin_rates = torch.zeros_like(x)
    source = origins
    for level, ids in enumerate(DEPTHS):
        if level:
            source = released if level == 1 else released[:,1:7]
        origin_rates[:,ids] = source
        if level < 2:
            released = torch.zeros_like(source).scatter_add(-1,chosen[:,ids],source)
            if level == 0:
                released = torch.where(known, released, forecast[:,FIRST])
    visits = torch.zeros_like(idle).scatter(-1,chosen[...,None],origin_rates[...,None])
    destination = visits.sum(-2)
    destination[:,FIRST] = torch.where(known,destination[:,FIRST],forecast[:,FIRST])
    return destination, visits.flatten(2) @ paths.transpose(1,2)


def features(state, x, y):
    """Return [B,136,WIDTH] from the batched F boundary, layout and [B,6320] y.

    History stores requests/s, newest 900 s bin first. Per-stage demand is
    derived from first-stage arrivals to avoid treating upstream blockage as
    vanished demand. Previous frames' committed work uses its true seconds.
    """
    x = x.to(dtype=y.dtype)
    b = len(x)
    stage = state['stages']
    service = stage[...,0].long()
    cpu = state['nodes'][...,0]
    bw = state['links'][...,2]
    paths = state['routes'].to(dtype=y.dtype)
    seconds = torch.cat((stage[:,:,3,None]/cpu[:,None], stage[:,:,4,None]/bw[:,None]),-1)
    model_cpu = y[:,:S*N].reshape(b,S,N) / PERIOD
    model_wire = y[:,S*N:S*R].reshape(b,S,E) / (PERIOD*bw[:,None])
    model = torch.cat((model_cpu*seconds[:,:,:N],model_wire),-1)
    live = state['carry'][...,1] / PERIOD
    committed = state['carry'][...,3] / PERIOD

    # Exact intersections over distinct eligible hosts, not over nominal
    # destinations. At a first stage condition on each possible access point.
    k = x.sum(-1,keepdim=True)
    unique = x * (k == 1)
    preceding = x.roll(1,1)
    pairs = (preceding[:,:,:,None]*x[:,:,None,:]).flatten(2)
    usage = pairs @ paths.transpose(1,2)
    count = preceding.sum(-1,keepdim=True) * k
    mandatory = usage == count
    exposure = usage / count
    first_usage = x[:,FIRST] @ paths.reshape(b,E*N,N).transpose(1,2)
    first_usage = first_usage.reshape(b,len(FIRST),E,N)
    mandatory_by_origin = (first_usage == k[:,FIRST,:,None]).to(y.dtype)
    exposure[:,FIRST] = first_usage.mean(-1) / k[:,FIRST]
    placement = torch.cat((x,exposure),-1)

    history = state['h'].transpose(1,2)
    valid = state['valid'].to(y.dtype)
    recent, older = valid[:,:8], valid[:,8:]
    n = recent.sum(-1,keepdim=True)
    n_old = older.sum(-1,keepdim=True)
    known = (n > 0)[:,:,None]
    origin = ((history[...,:8]*recent[:,None,None]).sum(-1)
              / n.clamp_min(1)[:,:,None])
    old_origin = ((history[...,8:]*older[:,None,None]).sum(-1)
                  / n_old.clamp_min(1)[:,:,None])
    predicted = model_cpu[:,FIRST].sum(-1)
    arrivals = torch.where(n > 0, origin.sum(-1), predicted)
    volume = arrivals.gather(1,service)

    def forced_by(rate, sources):
        link = mandatory * rate[...,None]
        link[:,FIRST] = (mandatory_by_origin @ sources[...,None]).squeeze(-1)
        return torch.cat((unique * rate[...,None], link), -1) * seconds

    forced = forced_by(volume, origin)
    older_forced = forced_by(old_origin.sum(-1).gather(1,service), old_origin)
    # The model's total arrival estimate supplies no per-AP distribution.
    # Reuse measured proportions only where there is observed service demand.
    freq = origin.sum(-1,keepdim=True)
    mix = origin / torch.where(freq > 0, freq, torch.ones_like(freq))
    model_forced = forced_by(predicted.gather(1,service), mix*predicted[...,None])
    host, wire = _nominal(x,stage,cpu,bw,paths,origin,known,model_cpu)
    nominal = torch.cat((host,wire),-1) * seconds

    # Variability of the offered mandatory load across the latest eight
    # measured bins. Preserve spatial correlations by summing each bin first.
    bin_rates = history[...,:8]
    all_rates = bin_rates.sum(-2).gather(1,service[...,None].expand(-1,-1,8))
    fixed = torch.cat((unique,mandatory),-1) * seconds
    fixed[:,FIRST,N:] = 0
    timeline = fixed.transpose(1,2) @ all_rates
    first_bins = mandatory_by_origin @ bin_rates
    timeline[:,N:] += (first_bins * seconds[:,FIRST,N:,None]).sum(1)
    fluctuations = (timeline-forced.sum(1)[...,None])*recent[:,None]
    # vector_norm has zero derivative at a constant trace. sqrt(mean(square))
    # would propagate 0/0 into the model-volume path at a cold reset.
    variation = torch.linalg.vector_norm(fluctuations,dim=-1)/n.clamp_min(1).sqrt()

    f, p, m, a, c = [v.sum(1) for v in (forced,nominal,model,live,committed)]
    # CPU assignments include all new destinations, even when still in transit.
    # Wire predictions count entries, including committed work that arrived.
    # Add only the carry that is not already in each prediction.
    active = m+a
    active[:,:N] += c[:,:N]
    by_service = f.new_zeros(b,8,R).scatter_add(1,service[...,None].expand(-1,-1,R),forced)
    sq = by_service.square().sum(1)
    same = (sq-forced.square().sum(1)).clamp_min(0)*.5
    other = (f.square()-sq).clamp_min(0)*.5
    resident = torch.cat((y[:,3128:3160],y[:,3192:3296]),1) / PERIOD
    inflight = torch.nn.functional.pad(y[:,3160:3192]/PERIOD,(0,E))
    dwell = (y[:,3296:4000].reshape(b,S,N).sum(1), y[:,4000:6288].reshape(b,S,E).sum(1))
    population = torch.cat(dwell,1) / PERIOD
    is_cpu = (torch.arange(R,device=y.device) < N).to(y.dtype).expand(b,-1)
    overall = (stage[...,3]*volume).sum(1,True)/cpu.sum(1,True)
    summary = torch.stack((
        f,p,m,a,c,f+a+c,p+a+c,active,
        state['feedback'][:,2992:3128]/PERIOD,y[:,2992:3128]/PERIOD,resident,inflight,
        population,is_cpu,torch.cat((cpu,bw),1).log1p(),
        n.expand_as(f)/8,n_old.expand_as(f)/16,variation,
        older_forced.sum(1),model_forced.sum(1),forced.amax(1),nominal.amax(1),
        model.amax(1),by_service.amax(1),same,other,
        (nominal-model).abs().sum(1),overall.expand_as(f),
    ),-1)
    grid = torch.cat((forced,nominal,model,live,committed,placement),1)
    return torch.cat((grid.transpose(1,2),summary),-1)

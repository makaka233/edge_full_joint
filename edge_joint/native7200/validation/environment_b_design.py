"""Static diagnostic references only. Neither a D policy nor an online search."""
import numpy as np


def resources(hw):
    sizes = np.column_stack((hw["stage_ram_GiB"],hw["stage_ssd_GiB"]))
    cap = np.column_stack((hw["ram_GiB"],hw["ssd_GiB"]))
    return sizes,cap


def legal(x, hw):
    sizes,cap = resources(hw)
    return bool(x.shape==(28,32) and x.dtype==bool and x.any(1).all()
                and (x.T@sizes<=cap).all())


def fees(x, old, hw):
    sizes,cap = resources(hw)
    def use(mask):
        return float(2/32*np.sum((mask.T@sizes)/cap))
    return .08*use(x), .04*(use(x & ~old)+.25*use(old & ~x))


def witness(hw):
    for stride in range(1,32,2):
        for gap in range(1,32,2):
            x = np.zeros((28,32),bool)
            for k in range(5):
                x[np.arange(28),(np.arange(28)*stride+gap*k)%32] = True
            if legal(x,hw):
                return x
    raise ValueError("Missing registered five-copy witness")


def designs(hw, delay, periods=12):
    sizes,cap = resources(hw)
    origin = np.full(32,1/32)
    office = np.repeat([1.,3.,1.,1.],8)/48
    # Proxy only: minimum idle-host delay for each synthetic origin.
    idle = (np.array(hw["input_Mbit"])[:,None,None]*delay[None,:,:]
            + np.array(hw["work_CU"])[:,None,None]/np.array(hw["cpu_CU_s"])[None,None,:])

    def improve(weights):
        x = witness(hw)
        for _ in range(3):
            for k in range(28):
                original = x[k].copy()
                best = float(np.min(idle[k][:,original],axis=1)@weights)
                free = cap-x.T@sizes
                for removed in np.flatnonzero(original):
                    rest = original.copy()
                    rest[removed] = False
                    stay = np.min(idle[k][:,rest],axis=1)
                    new = weights @ np.minimum(stay[:,None],idle[k])
                    new[original | (free<sizes[k]).any(1)] = np.inf
                    target = int(new.argmin())
                    if new[target] < best-1e-12:
                        best = new[target]
                        x[k] = rest
                        x[k,target] = True
        return x

    base = improve(origin)
    second = improve(office)
    thin = base.copy()
    for k in range(28):
        hosts = np.flatnonzero(base[k])
        estimates = [np.min(idle[k][:,hosts[hosts!=j]],axis=1)@origin for j in hosts]
        thin[k,hosts[np.argmin(estimates)]] = False
    if np.array_equal(base,second) or not all(legal(x,hw) for x in (base,second,thin)):
        raise ValueError("Static layouts coincident or infeasible")
    result = {key:np.repeat(x[None],periods,axis=0) for key,x in
              [("base",base),("office",second),("thin",thin),("switch",base)]}
    result["switch"][5:] = second
    return result

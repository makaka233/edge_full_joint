"""Paper Algorithm 2 node-group GASS with explicit dual-resource constraints."""
import time
import numpy as np
from .fitness import Fitness


def gass(inputs,constraints,counts,witness,budget,seed):
    rng=np.random.default_rng(seed);fitness=Fitness(inputs,counts);tick=time.perf_counter()
    population=[];fallbacks=0
    for _ in range(budget['population']):
        x,fallback=constraints.initialize(rng,witness,budget['initialization_attempts'])
        population.append(x);fallbacks+=fallback
    initial=[x.astype(int).tolist() for x in population]
    history=[];best=None;best_score=float('inf');best_generation=None
    operations=dict(crossover_attempts=0,crossover_accepted=0,crossover_changed=0,
                    mutation_attempts=0,mutation_changed=0,initialization_milp_fallbacks=fallbacks)
    for generation in range(budget['generations']+1):
        scores=np.array([fitness(x) for x in population]);idx=int(scores.argmin())
        if scores[idx]<best_score:best=population[idx].copy();best_score=float(scores[idx]);best_generation=generation
        history.append(dict(generation=generation,scores=scores.tolist(),current_best=float(scores.min()),
            current_mean=float(scores.mean()),best_observed=best_score,
            feasible_fraction=sum(constraints.legal(x) for x in population)/len(population),
            replicas=[int(x.sum()) for x in population],unique_population=len({np.packbits(x).tobytes() for x in population})))
        if generation==budget['generations']:break
        weights=1/scores;weights/=weights.sum()
        # Follow Algorithm 2: fitness/probabilities are renewed at generation start.
        for p in range(len(population)):
            if rng.random()<budget['crossover_probability']:
                operations['crossover_attempts']+=1
                a,b=map(int,rng.choice(len(population),size=2,p=weights))
                cut=int(rng.integers(constraints.n))
                x,y,ok=constraints.crossover(population[a],population[b],cut)
                operations['crossover_accepted']+=ok
                operations['crossover_changed']+=ok and (not np.array_equal(x,population[a]) or not np.array_equal(y,population[b]))
                population[a],population[b]=x,y
            if rng.random()<budget['mutation_probability']:
                operations['mutation_attempts']+=1
                x=constraints.regenerate_node(population[p],int(rng.integers(constraints.n)),rng)
                operations['mutation_changed']+=not np.array_equal(x,population[p]);population[p]=x
    assert constraints.legal(best)
    return dict(matrix=best.astype(int).tolist(),fitness=best_score,best_generation=best_generation,
                initial_population=initial,final_population=[x.astype(int).tolist() for x in population],
                history=history,operations=operations,unique_fitness_evaluations=fitness.evaluations,
                seconds=time.perf_counter()-tick,seed=seed,rng_state=rng.bit_generator.state)


def saa(inputs,constraints,distribution,witness,budget,seed):
    """One budget-bounded SAA pass. No sample expansion or physical-test selection."""
    tick=time.perf_counter();rng=np.random.default_rng(seed);replications=[]
    probabilities=np.asarray(distribution,float).ravel();probabilities/=probabilities.sum()
    for replication in range(budget['replications']):
        train=rng.multinomial(budget['search_request_samples'],probabilities).reshape(distribution.shape)
        check=rng.multinomial(budget['validation_request_samples'],probabilities).reshape(distribution.shape)
        algorithm_seed=int(rng.integers(0,2**32))
        result=gass(inputs,constraints,train,witness,budget,algorithm_seed)
        result.update(replication=replication,search_counts=train.tolist(),validation_counts=check.tolist(),
                      validation_fitness=Fitness(inputs,check)(np.asarray(result['matrix'],bool)))
        replications.append(result)
    chosen=min(range(len(replications)),key=lambda i:(replications[i]['validation_fitness'],i))
    gap=max(r['validation_fitness'] for r in replications)-np.mean([r['fitness'] for r in replications])
    return dict(replications=replications,selected_replication=chosen,matrix=replications[chosen]['matrix'],
        estimated_gap=float(gap),gap_reference_met=bool(gap<budget['gap_reference_seconds']),
        statistical_optimality_certified=False,automatic_expansion=False,
        seconds=time.perf_counter()-tick,seed=seed,rng_state=rng.bit_generator.state,
        final_audit=constraints.audit(np.asarray(replications[chosen]['matrix'],bool)))

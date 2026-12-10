"""Strict separation of physical-time proof, optimizer smoke and convergence.

The CI job may be green despite individual experimental arms failing; this
report's booleans, original JSON and raw event traces are authoritative.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path

def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return None

def summarize(root):
    root=Path(root)
    micro={str(seed):read(root/f'native_joint_{seed}_24s.json') for seed in (20261113,20261117)}
    exact={str(seed):read(root/f'preflight_{seed}.json') for seed in (20261113,20261117)}
    full_joint={str(seed):read(root/f'native_joint_{seed}_7200s.json') for seed in (20261113,20261117)}
    def smoke_ok(z):
        if not z or not z.get('complete') or z.get('period_seconds')!=24. or z.get('physics',{}).get('no_fluid_reward') is not True:return False
        c=z.get('native_network_counts',{})
        return all(c.get(k,0)>0 for k in ('D','S','T')) and len(z.get('returns',[]))==z.get('periods_requested')
    def real_ok(z):
        return bool(z and z.get('completed') and z.get('actual_macro_seconds')==7200.
               and z.get('physics_seconds_completed',0)>=7208.
               and len(z.get('receipts',[]))==z.get('periods_requested')
               and all(r.get('source')=='original_native_event_engine_exact_cohort' for r in z['receipts']))
    micro_pass={s:smoke_ok(z) for s,z in micro.items()}
    real_pass={s:real_ok(z) for s,z in exact.items()}
    def long_joint_ok(z):
        if not z or not z.get('complete') or z.get('period_seconds')!=7200. or not z.get('physics',{}).get('no_fluid_reward') or len(z.get('returns',[]))!=z.get('periods_requested'):
            return False
        c=z.get('native_network_counts',{})
        return all(c.get(k,0)>0 for k in ('D','S','T')) and all(r.get('source')=='original_native_event_engine_exact_cohort' for r in z['returns'])
    long_pass={s:long_joint_ok(z) for s,z in full_joint.items()}
    return dict(kind='multiscale_stage7_strict_results',
        original_24s_full_three_network_optimizer_smoke=micro_pass,
        exact_native_original_7200s_complete=real_pass,
        micro_only_not_7200s_learning=True,
        actual_7200s_new_DST_training_verified=all(long_pass.values()),
        per_seed_7200s_original_DST_training=long_pass,
        fully_connected_168Gs_7200s_convergence_verified=False,
        independent_frozen_reward_E2E_improvement_verified=False,
        production_promotion_allowed=False,
        one_true_physical_model_in_reference='old_KKT_piecewise_between_events',
        prefixes_7200s={s:None if not z else dict(completed=z.get('completed'),
               physical_seconds=z.get('physics_seconds_completed'),wall_seconds=z.get('wall_seconds'),
               rss_peak_mib=z.get('rss_peak_mib'),error=z.get('error')) for s,z in exact.items()},
        optimizer_logs_24s={s:None if not z else dict(completed=z.get('complete'),
               counters=z.get('native_network_counts'),error=z.get('error')) for s,z in micro.items()},
        unresolved=['Independent heldout convergence and D/T causal gains are not yet established',
                    'Native KKT exact 7200s runtime/cap may exceed training budget',
                    'Independent frozen original-physics learning curves and D/T gains not available',
                    'Fluid reward remains forbidden; continuous-analytic KKT is a different physical model'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();z=summarize(a.root)
    a.root.mkdir(parents=True,exist_ok=True)
    (a.root/'acceptance_stage7.json').write_text(json.dumps(z,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(z,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

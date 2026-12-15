"""D15 descriptive environment results; no policy-learning performance claim."""
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/results/D15'


def read(folder,name='results.json'):
    return json.loads((OUT/folder/name).read_bytes())


def run():
    validation=read('validation01');mix=read('mix01')
    arms={}
    for label in ('whole','staged'):
        rows=[c['arms'][label] for c in validation['cases']]
        assert all(r['settled'] for r in rows)
        count=sum(sum(p[0] for p in r['cohorts']) for r in rows)
        arms[label]=dict(arrivals=int(count),
            mean_ms=1000*sum(sum(p[2] for p in r['cohorts']) for r in rows)/count,
            mean_four_period_return=sum(r['original_return'] for r in rows)/len(rows),
            peak=max(r['peak'] for r in rows),
            small_cpu_work=sum(r['small_cpu_work'] for r in rows),
            small_cpu_fraction=sum(r['small_cpu_work'] for r in rows)/sum(sum(r['cpu_work']) for r in rows))
    modes={str(direction):{} for direction in (1,-1)}
    for direction in (1,-1):
        for label in ('production','metering'):
            cohorts=[];rewards=[]
            for case in mix['cases']:
                arm=case['arms'][label];assert arm['settled']
                for p,c in enumerate(arm['cohorts']):
                    if case['first']*(-1)**(p//2)==direction:
                        cohorts.append(c);rewards.append(arm['periods'][p]['reward'])
            count=sum(c[0] for c in cohorts)
            modes[str(direction)][label]=dict(arrivals=int(count),
                mean_ms=1000*sum(c[2] for c in cohorts)/count,
                mean_period_reward=sum(rewards)/len(rewards))
    result=dict(storage=read('validation01','storage.json'),
        static_environment_references=arms,matched_mix_references=modes,
        unique_scored_requests=sum(sum(sum(row) for row in c['counts']) for d in (validation,mix) for c in d['cases']),
        physical_executions=2*sum(sum(sum(row) for row in c['counts']) for d in (validation,mix) for c in d['cases']),
        learning_diagnosis=read('learning-audit01','diagnosis.json'),
        limitations=['Offline planning references, not learned deployments.',
            'Eligibility CPU is an upper bound; different services share the same CPUs.',
            'Mix ranking reversal is not a measured dynamic switching gain.',
            'Settlement covers target arrivals; ordinary background requests may still be live.'])
    (OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('static_environment_references','matched_mix_references','unique_scored_requests')}))


if __name__=='__main__':run()

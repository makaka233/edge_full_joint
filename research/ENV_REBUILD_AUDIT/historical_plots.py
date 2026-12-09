"""Raw historical trajectories with their genuine physical clock."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.ENV_REBUILD_AUDIT.credit_audit import write

def main():
    root=Path(__file__).parent/'R0_BASELINE';output=Path.cwd().parent/'R0_BASELINE/figures'
    rows=list(csv.DictReader((root/'reward_ledger.csv').open(encoding='utf-8')))
    summaries=[]
    for lo,hi in ((1,32),(33,64),(65,96),(97,176),(177,368),(369,704)):
        part=[r for r in rows if lo<=int(r['training_gs'])<=hi]
        magnitude=-sum(float(r['reward']) for r in part)
        summaries.append(dict(first=lo,last=hi,windows=len(part),requests=sum(int(r['requests']) for r in part),
                raw_reward_mean=np.mean([float(r['reward']) for r in part]),
                mean_period_ms=np.mean([float(r['mean_ms']) for r in part]),
                weighted_ms=sum(int(r['requests'])*float(r['mean_ms']) for r in part)/sum(int(r['requests']) for r in part),
                delay_share=sum(float(r['mean_ms'])/100 for r in part)/magnitude,
                holding_share=sum(float(r['holding']) for r in part)/magnitude,
                switching_share=sum(float(r['switching']) for r in part)/magnitude,
                warning='mixed trajectories/phases; not a fixed-demand learning curve'))
    write(root/'historical_phase_summary.csv',summaries)
    for seed in range(20261113,20261118):
        fig,axes=plt.subplots(2,2,figsize=(13,6),layout='constrained')
        for cycle in (0,1):
            part=[r for r in rows if r['seed']==str(seed) and r['trajectory'].endswith(f'.T.{cycle}')]
            part.sort(key=lambda r:int(r['physical_period']));assert len(part)==168
            for ax,key,label in ((axes[0,cycle],'reward','Raw reward'),(axes[1,cycle],'mean_ms','Penalized E2E (ms)')):
                ax.plot([int(r['physical_period']) for r in part],[float(r[key]) for r in part],lw=.8);ax.set_ylabel(label);ax.grid(alpha=.2)
            axes[0,cycle].set_title(f'T trajectory {cycle}');axes[1,cycle].set_xlabel('Actual continuous period')
        fig.suptitle(str(seed));fig.savefig(output/f'timing_continuous_{seed}.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()

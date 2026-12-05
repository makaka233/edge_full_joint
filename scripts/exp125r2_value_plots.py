"""All raw EXP125R2 historical prediction/update points, no smoothing."""
import json
import numpy as np
from scripts.exp125r2_value_replay import ROOT,JOBS,ARMS,rows_from

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=ROOT/'figures';output.mkdir(parents=True,exist_ok=True)
    colors=dict(A='#b54d48',B='#e29b23',C='#6472b4',D='#16837a')
    aggregate={a:[] for a in ARMS}
    for job in JOBS:
        data={a:list(rows_from(ROOT/f'{a}.{job}'/'predictions.jsonl.gz')) for a in ARMS}
        for a,rows in data.items():aggregate[a].extend(rows)
        for world in sorted({r['world'] for r in data['A']}):
            selected={a:[r for r in rows if r['world']==world] for a,rows in data.items()}
            reference=selected['A'];x=[r['period'] for r in reference]
            truth=[r['factual_return'] for r in reference];base=[r['past_reward_mean_baseline'] for r in reference]
            fig,axes=plt.subplots(4,1,figsize=(13,14),sharex=True,constrained_layout=True)
            for ax in axes[:2]:
                ax.plot(x,truth,color='black',label='Settled full successor return')
                ax.plot(x,base,color='#777777',linestyle='--',label='Causal mean + remaining periods')
            axes[2].plot(x,np.asarray(truth)-np.asarray(base),color='black',label='True return minus causal baseline')
            for a,rows in selected.items():
                axes[0].plot(x,[r['value'] for r in rows],color=colors[a],label=a)
                axes[1].plot(x,[r['selected_q'] for r in rows],color=colors[a],label=a)
                axes[2].plot(x,[r['state_residual'] for r in rows],color=colors[a],label=a)
            axes[3].plot(x,[r['rho'] for r in reference],color='black',label='Already released historical rho')
            titles=['V forecast before current rho release','Selected-action Q forecast before current rho release',
                'State contribution relative to causal baseline','Historical credit; not newly simulated Reward']
            for ax,title in zip(axes,titles):ax.set_title(title);ax.grid(alpha=.2);ax.legend(ncol=3,fontsize=8)
            axes[-1].set_xlabel('Decision period within one 168-period simulation segment')
            fig.suptitle(f'EXP125R2 / {job} / segment {world.split(".")[-1]}; all raw points, zero new physical GS')
            fig.savefig(output/f'{job}.segment{world.split(".")[-1]}.predictions.png',dpi=145);plt.close(fig)
        fig,axes=plt.subplots(3,1,figsize=(13,10),sharex=True,constrained_layout=True)
        for a in ARMS:
            rows=list(rows_from(ROOT/f'{a}.{job}'/'updates.jsonl.gz'));x=[r['gs'] for r in rows]
            gradients=[r['metrics']['gradnorm'] for r in rows]
            axes[0].plot(x,gradients,'.-',color=colors[a],label=a)
            axes[0].scatter([v for v,g in zip(x,gradients) if g>5],[g for g in gradients if g>5],marker='x',color=colors[a])
            axes[1].plot(x,[r['metrics']['parameter_delta'] for r in rows],'.-',color=colors[a],label=a)
            axes[2].plot(x,[r['batch_loss_mass'] for r in rows],'.-',color=colors[a],label=a)
        axes[0].axhline(5,color='black',linestyle='--',label='Clip at 5; x marks clipped updates')
        for ax,title in zip(axes,['Raw gradient norm before clipping','Actual parameter change norm','Sum of nominal loss weights per update']):
            ax.set_title(title);ax.axvline(168,color='gray',linestyle=':');ax.grid(alpha=.2);ax.legend()
        axes[-1].set_xlabel('Historical decision period; simulation-segment boundary marked')
        fig.savefig(output/f'{job}.updates.png',dpi=145);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
        for a in ARMS:
            summary=json.loads((ROOT/f'{a}.{job}'/'summary.json').read_text('utf8'))
            for i,world in enumerate(sorted({r['world'] for r in summary['per_period_weights']})):
                rows=[r for r in summary['per_period_weights'] if r['world']==world];x=[r['period'] for r in rows]
                style='--' if a in ('B','D') else '-'
                axes[0,i].plot(x,[r['weight'] for r in rows],linestyle=style,color=colors[a],label=a)
                axes[1,i].plot(x,[r['accumulated_raw_squared_error_coefficient_per_head'] for r in rows],linestyle=style,color=colors[a],label=a)
                axes[0,i].set_title(f'Segment {i}: cumulative nominal loss weight')
                axes[1,i].set_title(f'Segment {i}: raw squared-error coefficient per head')
        for ax in axes.flat:ax.grid(alpha=.2);ax.legend();ax.set_xlabel('Decision period')
        fig.suptitle('Weights are optimizer loss coefficients, not new independent samples or Adam influence')
        fig.savefig(output/f'{job}.weights.png',dpi=145);plt.close(fig)
    for scope,data in [('paired',aggregate),('external',{a:list(rows_from(ROOT/f'external.{a}'/'predictions.jsonl.gz')) for a in ARMS})]:
        if scope=='external':
            for job in sorted({r['job'] for r in data['A']}):
                selected={a:[r for r in rows if r['job']==job] for a,rows in data.items()}
                reference=selected['A'];x=[r['period'] for r in reference]
                fig,axes=plt.subplots(3,1,figsize=(13,11),sharex=True,constrained_layout=True)
                for ax in axes[:2]:
                    ax.plot(x,[r['factual_return'] for r in reference],color='black',label='Settled full successor return')
                    ax.plot(x,[r['past_reward_mean_baseline'] for r in reference],color='#777777',linestyle='--',label='Causal mean + remaining periods')
                for a,rows in selected.items():
                    axes[0].plot(x,[r['value'] for r in rows],color=colors[a],label=a)
                    axes[1].plot(x,[r['selected_q'] for r in rows],color=colors[a],label=a)
                axes[2].plot(x,[r['rho'] for r in reference],color='black',label='Historical released rho')
                for ax,title in zip(axes,['Frozen V before current rho','Frozen selected Q before current rho','Original historical credit']):
                    ax.set_title(title);ax.grid(alpha=.2);ax.legend(ncol=3,fontsize=8)
                axes[-1].set_xlabel('Decision period within the complete 168-period simulation segment')
                fig.suptitle(f'{job}: frozen external historical confirmation, not new independent data')
                fig.savefig(output/f'external.{job}.predictions.png',dpi=145);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(14,10),constrained_layout=True)
        for a,rows in data.items():
            error=np.asarray([abs(r['value']-r['factual_return']) for r in rows])
            qerror=np.asarray([abs(r['selected_q']-r['factual_return']) for r in rows])
            axes[0,0].scatter([r['remaining'] for r in rows],error,s=7,alpha=.2,color=colors[a],label=a)
            axes[0,1].scatter([r['remaining'] for r in rows],qerror,s=7,alpha=.2,color=colors[a],label=a)
            axes[1,0].scatter([r['ideal_cpu_rho'] for r in rows],error,s=7,alpha=.2,color=colors[a],label=a)
            axes[1,1].scatter([r['cpu_committed_max_seconds'] for r in rows],error,s=7,alpha=.2,color=colors[a],label=a)
        for ax in axes.flat:ax.grid(alpha=.2);ax.legend();ax.set_ylabel('Absolute prediction error, original Reward units')
        axes[0,0].set_xlabel('Remaining decision periods');axes[0,0].set_title('All V errors by actual remaining periods')
        axes[0,1].set_xlabel('Remaining decision periods');axes[0,1].set_title('All selected-Q errors by actual remaining periods')
        axes[1,0].set_xlabel('Ideal arrival CPU load rho');axes[1,0].axvline(1,color='black',linestyle='--')
        axes[1,1].set_xlabel('Maximum known CPU + in-flight clearance seconds');axes[1,1].axvline(24,color='black',linestyle='--')
        fig.suptitle(f'{scope} historical data: every point retained; no smoothing or physical counterfactual')
        fig.savefig(output/f'{scope}.horizon_pressure.png',dpi=150);plt.close(fig)
    diagnostics=ROOT/'diagnostics'
    if (diagnostics/'summary.json').exists():
        fig,axes=plt.subplots(2,2,figsize=(14,10),constrained_layout=True)
        for ax,arm in zip(axes.flat,ARMS):
            rows=list(rows_from(diagnostics/f'{arm}.horizon_sensitivity.jsonl.gz'))
            keys=sorted({(r['job'],r['world'],r['period']) for r in rows})
            for key in keys:
                group=sorted([r for r in rows if (r['job'],r['world'],r['period'])==key],key=lambda r:r['probe_remaining'])
                ax.plot([r['probe_remaining'] for r in group],[r['value'] for r in group],'.-',alpha=.2,color=colors[arm])
            ax.set_title(f'{arm}: all fixed-state horizon probes');ax.set_xlabel('Synthetic remaining decision periods')
            ax.set_ylabel('Frozen V in original Reward units');ax.grid(alpha=.2)
        fig.suptitle('Network input sensitivity only: these lines are NOT physical counterfactual trajectories')
        fig.savefig(output/'diagnostics.horizon_sensitivity.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(14,10),constrained_layout=True)
        for ax,arm in zip(axes.flat,ARMS):
            rows=list(rows_from(diagnostics/f'{arm}.frozen_state_predictions.jsonl.gz'))
            ax.scatter([r['remaining'] for r in rows],[r['matched_history_network_V'] for r in rows],s=8,alpha=.25,color=colors[arm])
            ax.set_title(f'{arm}: different real states, matched H and causal history')
            ax.set_xlabel('Remaining decision periods');ax.set_ylabel('Frozen network V');ax.grid(alpha=.2)
        fig.suptitle('Identical history at each H isolates network state sensitivity; no claim of physical causal value')
        fig.savefig(output/'diagnostics.matched_history_state.png',dpi=150);plt.close(fig)
    print(json.dumps(dict(figures=len(list(output.glob('*.png'))),physical_GS=0)))

if __name__=='__main__':main()

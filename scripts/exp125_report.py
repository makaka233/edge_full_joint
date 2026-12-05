"""Publish EXP125 zero-GS evidence. Never launches or extends an experiment."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from scripts.exp125_guard import sha,write,stamp

ROOT=Path('runs/results/EXP125');DOC=Path('research/EXP125')

def plots():
    folder=ROOT/'figures';folder.mkdir(parents=True,exist_ok=True)
    data=json.loads((ROOT/'deployment_zero_gs.json').read_text('utf8'))
    points=[(p,x) for p in data['panels'] for x in p['samples']]
    index=np.arange(len(points));labels=[f"{p['seed']}\nGS{p['global_gs']}\nz{x['action_seed']}" for p,x in points]
    fig,axes=plt.subplots(3,1,figsize=(15,10),sharex=True)
    axes[0].scatter(index,[x['copies'] for p,x in points]);axes[0].set_ylabel('Actual copies')
    axes[1].scatter(index,[x['cpu_rho'] for p,x in points],label='With committed work')
    axes[1].scatter(index,[x['arrival_only_rho'] for p,x in points],marker='x',label='Arrival-only ideal flow')
    axes[1].axhline(1,color='red',linestyle='--');axes[1].set_ylabel('Ideal CPU load ratio');axes[1].legend()
    axes[2].scatter(index,[x['mean_hamming'] for p,x in points]);axes[2].set_ylabel('Sample / mean Hamming')
    axes[2].set_xticks(index,labels,rotation=90,fontsize=7)
    axes[0].set_title('EXP125 fixed zero-GS action panel: all 24 draws, no outcome filtering')
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(folder/'deployment_panel.png',dpi=150);plt.close(fig)
    replay=json.loads((ROOT/'credit_replay.json').read_text('utf8'))
    # No line joins different physical worlds or treats these as new learning.
    fig,axes=plt.subplots(1,2,figsize=(11,4));rows=replay['results'];x=np.arange(len(rows))
    axes[0].bar(x-.15,[r['stage_decisions'] for r in rows],width=.3,label='Real stage decisions')
    axes[0].bar(x+.15,[r['nonzero_delay_publications'] for r in rows],width=.3,label='Nonzero delay releases')
    axes[0].set_ylabel('Count');axes[0].legend()
    axes[1].bar(x,[abs(r['discounted_error']) for r in rows]);axes[1].set_yscale('log')
    axes[1].set_ylabel('Absolute discounted accounting error')
    for ax in axes:ax.set_xticks(x,[str(r['seed']) for r in rows]);ax.grid(axis='y',alpha=.2)
    fig.suptitle('EXP125 historical request accounting replay: zero new physical GS')
    fig.tight_layout();fig.savefig(folder/'credit_replay.png',dpi=150);plt.close(fig)
    return [p for p in folder.glob('*.png')]

def publish():
    figures=plots();evidence=DOC/'evidence';evidence.mkdir(parents=True,exist_ok=True)
    names=['identity.json','deployment_zero_gs.json','credit_replay.json','stage_a_gate.json',
           'protection_after.json','test_results.json','test_setup_failure_1.json','protocol.json','source_revision.json']
    for name in names:
        p=ROOT/name
        if p.exists():shutil.copy2(p,evidence/name)
    for name in ('S_state_alias.json',):
        p=ROOT/'zero_gs'/name
        if p.exists():shutil.copy2(p,evidence/name)
    source=ROOT/'value_fit'
    for p in source.rglob('*.json'):
        if p.name in ('summary.json','stream_summary.json','target_horizon_audit.json','return_semantics.json',
                      'protocol.json','stream_protocol.json','known_liability_fit_only.json','HANDOFF.json') or p.parent.name=='v2' and p.name=='relative_popart.json':
            dest=evidence/'value_fit'/p.relative_to(source);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    pics=DOC/'figures';pics.mkdir(parents=True,exist_ok=True)
    for p in figures:shutil.copy2(p,pics/p.name)
    # Also preserve the unfiltered value diagnostic charts made by its own script.
    for p in source.rglob('*.png'):
        dest=pics/('_'.join(p.relative_to(source).parts));shutil.copy2(p,dest)
    inventory={p.as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in ROOT.rglob('*')
               if p.is_file() and p.name not in ('artifact_manifest.json',) and 'tmp' not in p.parts}
    write(ROOT/'artifact_manifest.json',dict(at=stamp(),files=inventory,physical_GS=0))
    write(evidence/'local_artifact_index.json',dict(at=stamp(),root=str(ROOT),physical_GS=0,
        artifact_manifest_sha256=sha(ROOT/'artifact_manifest.json'),files=inventory))
    index='# EXP125 原始诊断图\n\n所有图均为零新增物理GS的动作面板或历史经验拟合；没有新训练Reward曲线。\n\n'
    index+='\n'.join(f'- [{p.name}]({p.name})' for p in sorted(pics.glob('*.png')))
    (pics/'INDEX.md').write_text(index+'\n',encoding='utf8')
    print(json.dumps(dict(artifacts=len(inventory),figures=len(list(pics.glob('*.png'))),physical_GS=0)))

if __name__=='__main__':publish()

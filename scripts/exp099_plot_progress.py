"""Plot an immutable snapshot of completed EXP099 training episodes only."""
import json,hashlib
from pathlib import Path
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('runs/results/EXP099');figdir=root/'figures';figdir.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
snapshot=dict(at=datetime.now().astimezone().isoformat(),seeds={})
for folder in sorted(root.glob('seed*')):
    data=[];sources={}
    for path in sorted((folder/'compact').glob('train.*.json')):
        raw=path.read_bytes();data.append(json.loads(raw));sources[str(path)]=hashlib.sha256(raw).hexdigest()
    if not data:continue
    val=[json.loads(p.read_text(encoding='utf8')) for p in sorted((folder/'compact').glob('validation.*.json'))]
    fig,axes=plt.subplots(3,1,figsize=(12,10),sharex=True)
    for i,ep in enumerate(data):
        rows=ep['rows'];x=[r['training_step'] for r in rows]
        for ax,field,color in zip(axes[:2],['reward_train','reward_raw_original'],['tab:blue','tab:orange']):
            ax.plot(x,[r[field] for r in rows],lw=.85,color=color)
        if i:
            for ax in axes:ax.axvline(x[0]-.5,color='gray',ls=':',alpha=.6)
        axes[0].text((x[0]+x[-1])/2,.97,f'回合{i+1}',transform=axes[0].get_xaxis_transform(),ha='center',va='top',fontsize=9)
    x=[ep['training_steps'] for ep in data]
    axes[2].plot(x,[ep['metrics']['reward_train_sum'] for ep in data],'o-',label='实际训练回报累计和')
    axes[2].plot(x,[ep['metrics']['reward_raw_original_sum'] for ep in data],'s--',label='旧环境回报累计和（对照）')
    axes[0].set_ylabel('逐步实际训练奖励\n因果释放口径')
    axes[1].set_ylabel('逐步旧环境Reward\n按到达请求归属评分')
    axes[2].set_ylabel('完整训练回合回报');axes[2].legend()
    for ax in axes:ax.grid(alpha=.2)
    axes[-1].set_xlabel('累计训练环境步（GS）；168步/回合，每步24秒物理窗口代表2小时宏观需求')
    fig.suptitle(f'EXP099 {folder.name} 原始Reward记录｜{len(data)}个完整训练回合、{x[-1]}步\n无平滑、无裁剪；虚线为回合边界；不同回合需求不同，不能单独据此确认收敛')
    fig.tight_layout();output=figdir/f'{folder.name}.progress_reward_raw.png';fig.savefig(output,dpi=160);plt.close(fig)
    summary=[dict(run=ep['run'],steps=ep['training_steps'],updates=ep['updates_after'],**{k:ep['metrics'][k] for k in ['reward_train_sum','reward_raw_original_sum','task_e2e','task_penalized','censored','severe','keep','redeploy','changes','total','requests']}) for ep in data]
    snapshot['seeds'][folder.name]=dict(episodes=summary,source_hashes=sources,validation_steps=[v['training_steps'] for v in val],figure=str(output))
(root/'progress_plot_snapshot.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:dict(episodes=v['episodes'],validation_steps=v['validation_steps'],figure=v['figure']) for k,v in snapshot['seeds'].items()},ensure_ascii=False))

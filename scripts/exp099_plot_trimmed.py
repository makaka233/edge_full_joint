"""Display-only companion to the immutable raw reward snapshot."""
import json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('runs/results/EXP099');snapshot=json.loads((root/'progress_plot_snapshot.json').read_text(encoding='utf8'))
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
threshold=-20.;result={}
for seed,info in snapshot['seeds'].items():
    episodes=[]
    for name,h in info['source_hashes'].items():
        raw=Path(name).read_bytes();assert hashlib.sha256(raw).hexdigest()==h
        episodes.append(json.loads(raw))
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True);removed={}
    for ax,field,label,color in zip(axes,['reward_train','reward_raw_original'],['实际训练奖励（因果释放）','旧环境原始Reward（对照）'],['tab:blue','tab:orange']):
        hidden=[]
        for i,ep in enumerate(episodes):
            rows=ep['rows'];x=np.array([r['training_step'] for r in rows]);y=np.array([r[field] for r in rows])
            mask=y<threshold;hidden.extend([dict(step=int(a),value=float(b)) for a,b in zip(x[mask],y[mask])])
            y[mask]=np.nan;ax.plot(x,y,lw=1,color=color)
            if i:ax.axvline(x[0]-.5,color='gray',ls=':',alpha=.6)
            ax.text((x[0]+x[-1])/2,.97,f'回合{i+1}',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=9)
        removed[field]=hidden;ax.set_ylabel(label);ax.grid(alpha=.2)
        ax.set_title(f'显示阈值 ≥ −20；隐藏{len(hidden)}个点，隐藏位置留空，不连接缺口',fontsize=10)
    axes[-1].set_xlabel('累计训练环境步（GS）；每步24秒物理窗口代表2小时宏观需求')
    fig.suptitle(f'EXP099 {seed} Reward正常范围视图（仅调整显示，无平滑）\n使用原始图相同的{len(episodes)}回合；完整负峰、训练记录及回合总回报未修改')
    fig.tight_layout();out=root/'figures'/f'{seed}.progress_reward_display_filtered.png';fig.savefig(out,dpi=160);plt.close(fig)
    result[seed]=dict(threshold=threshold,total_steps=sum(len(x['rows']) for x in episodes),excluded=removed,figure=str(out),original_snapshot=snapshot['at'])
(root/'display_filter_snapshot.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:{'total_steps':v['total_steps'],'hidden':{f:len(z) for f,z in v['excluded'].items()},'figure':v['figure']} for k,v in result.items()},ensure_ascii=False))

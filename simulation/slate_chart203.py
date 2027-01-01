"""P22 full-system physical comparisons. No training curves or fitted lines."""
import sys,json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from training.physical203 import ROOT,save


def evidence(label):
    d=ROOT/label
    data=json.loads((d/'ledger.json').read_text())
    rows=data['systems']
    out={}
    for base,arm in [('linked','linked192'),('slate48','slate192')]:
        costs=[]
        for row in rows:
            f=d/f"{row['seed']}_{arm}.json"
            raw=json.loads(f.read_text())['open_probe_ms']
            p=np.minimum.accumulate(raw['candidates'])
            assert len(p)==25 and p[6]==row['arms'][base]['probe_score']
            costs.append(p)
        w=np.array([r['n'] for r in rows])
        costs=np.array(costs)
        screen=np.average(costs,axis=0,weights=w)
        before,after=[np.array([r['arms'][k]['ms'] for r in rows]) for k in (base,arm)]
        delta=before-after
        z=costs[:,6]-costs[:,-1]
        out[arm]=dict(min_screen_ms=screen.tolist(),system_screens_ms=costs.tolist(),
            unchanged=int((z==0).sum()),new_best=int((z>0).sum()),
            score_better_result_worse=int(((z>0)&(delta< -1.e-7)).sum()),
            last_block_better=int((costs[:,-1]<costs[:,-2]).sum()),
            actual_difference=delta.tolist())
    # Diagnostic only. Compare the two selected finalists per system at a
    # fixed budget. Even oracle ranking cannot improve their generation.
    out['finalists']={}
    for a,b in [('linked','slate48'),('linked192','slate192')]:
        def vals(k,f):return np.array([r['arms'][k][f] for r in rows])
        base=vals(a,'ms')
        other=vals(b,'ms')
        pick=vals(b,'probe_score')<vals(a,'probe_score')
        mean=lambda x:float(np.average(x,weights=w))
        oracle=np.minimum(base,other)
        by_score=np.where(pick,other,base)
        out['finalists'][a]=dict(original=mean(base),revised=mean(other),
            oracle=mean(oracle),score_choice=mean(by_score),
            ranking_loss=mean(by_score-oracle),correct=int((by_score==oracle).sum()),
            biggest_tail=int(vals(a,'ge1').max()),total_tail=int(vals(a,'ge1').sum()))
    save(d/'checkpoints.json',out)
    return data,out


def draw(data):
    im=Image.new('RGB',(1620,1180),'#F8FAFB')
    p=ImageDraw.Draw(im)
    ink='#183246'
    grey='#47657A'
    green='#006951'
    red='#AA3A15'
    def t(x,y,s,size=23,color=ink,bold=False,anchor='lm'):
        font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
        p.text((x,y),s,font=font,fill=color,anchor=anchor)
    t(50,57,'同一物理环境中，增加搜索预算能省多少时延？',39,bold=True)
    t(50,112,'REBUILD203   /   P22     ·     16 个配对系统     ·     每种方法 74,653,133 个请求     ·     完整四小时并自然结清',24,grey)
    for x,s in zip([206,439,657,897,1116,1342,1560],
        ['系统编号','原方法 48','原方法 192','节省 ms','新方法 48','新方法 192','节省 ms']):
        t(x,188,s,23,ink,True,'rm')
    p.line((53,219,1560,219),fill='#94ACBC',width=2)
    for i,r in enumerate(data['systems']+[data['groups'][k] for k in ['first','second','total']]):
        y=i*42+249
        if i>=16:p.rectangle((40,y-20,1580,y+20),fill=('#DCEEEB' if i==18 else '#E7EFF5'))
        elif i==8:p.line((53,y-21,1560,y-21),fill='#94ACBC')
        name=str(r['seed']) if i<16 else ['第一组','第二组','合计'][i-16]
        t(206,y,name,22,ink,i>=16,'rm')
        for j,(a,b) in enumerate([('linked','linked192'),('slate48','slate192')]):
            x=663*j
            v=r['arms'][a]['ms']
            h=r['arms'][b]['ms']
            t(439+x,y,f'{v:.2f}',22,ink,i>=16,'rm')
            t(657+x,y,f'{h:.2f}',22,ink,i>=16,'rm')
            t(897+x,y,f'{v-h:+.2f}' if abs(v-h)>1.e-6 else '0.00',23,green if v>h else red if h>v else grey,True,'rm')
    t(53,1076,'48 与 192 表示一次部署的规划轮数，分别使用 1,070 和 4,130 次短物理试算。两种方法均无训练。',22,grey)
    t(53,1126,'各行给出全请求平均端到端时延（ms）。绿色为改善，红色为退化。分组与合计按请求数加权。',22,grey)
    return im


if __name__=='__main__':
    label=sys.argv[1]
    data,out=evidence(label)
    draw(data).save(ROOT/label/'budget.png')
    print(out['finalists'])
    for k in ('linked192','slate192'):
        v=out[k]
        print(k,{a:b for a,b in v.items() if type(b)==int},np.round(v['min_screen_ms'][::6],3))

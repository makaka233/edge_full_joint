"""Comparison of the same 16 base systems. Post-run descriptive figure."""
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from training.physical203 import ROOT,save


def make_summary():
    results=[json.loads((ROOT/k/'paired.json').read_text()) for k in ('p19','p20')]
    out=[]
    for u,v in zip(*(r['systems'] for r in results)):
        assert u['seed']==v['seed'] and u['n']==v['n']
        row=dict(seed=u['seed'],n=u['n'])
        for p,x in zip(('p19','p20'),(u,v)):
            for arm in ('family','linked'):
                d=x['cross'][arm]
                row[p+'_'+arm]=d['mean']
                row[p+'_'+arm+'_strict']=d['strict']
            row[p+'_excess']=row[p+'_linked']-row[p+'_family']
        a=v['sides'][1]['arms']
        row['net']=a['family']['ms']-a['linked']['ms']
        row['relative']=100*row['net']/a['family']['ms']
        row['ms_req']=max(.15*a['family']['ms'],30.)
        row['work']=a['family']['cpu']-a['linked']['cpu']
        row['wire']=a['family']['wire']-a['linked']['wire']
        row['middle']=a['family']['middle']-a['linked']['middle']
        assert abs(row['net']-row['work']-row['wire'])<1.e-7
        out.append(row)
    n=np.array([a['n'] for a in out])
    means={k:float(np.average([a[k] for a in out],weights=n)) for k in
           ('p19_linked','p19_family','p20_linked','p20_family','net','work','wire','middle')}
    means['relative']=results[1]['groups']['total']['recomposed']['comparisons']['family']['pct']
    summary={'systems':out,'weighted':means}
    save(ROOT/'p20'/'scopes.json',summary)
    return summary


def chart(data):
    img=Image.new('RGB',(1770,1200),'#fafaf7')
    pen=ImageDraw.Draw(img)
    ink='#142e40'
    def write(x,y,v,size=24,c=ink,bold=False,anchor='lm'):
        font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
        pen.text((x,y),v,font=font,fill=c,anchor=anchor)
    write(60,65,'沿用另一系统的部署会损失多少？重新选优后还差多少？',43,bold=True)
    write(60,132,'16 对开发系统   /   全请求自然结清   /   正值表示节省时延   /   各列按原始请求数加权',26)
    write(60,214,'系统编号',25,bold=True)
    cols=[('p19_linked','P19 联合互换','ms'),('p20_linked','P20 联合互换','ms'),
          ('p20_family','P20 规则互换','ms'),('net','P20 重新选优差','ms'),('relative','相对规则族','%')]
    for j,(k,name,unit) in enumerate(cols):
        x=321+304*j
        write(x,198,name,24,bold=True,anchor='mm')
        write(x,236,unit,21,anchor='mm')
    for i,row in enumerate(data['systems']+[data['weighted']]):
        y=284+45*i
        if i==16:pen.rectangle((39,y-23,1720,y+25),fill='#deebe9')
        write(60,y,str(row.get('seed','加权')),23,bold=i==16)
        for j,(k,name,unit) in enumerate(cols):
            x=321+304*j
            v=row[k]
            factor=6.5 if j==4 else 1.65
            color='#167765' if v>0 else '#b1472e'
            if j<3 and not row.get(k+'_strict',True):color='#697581'
            origin=x-72
            w=factor*v
            pen.rectangle((min(origin,origin+w),y-9,max(origin,origin+w),y+9),fill=color)
            pen.line((origin,y-15,origin,y+15),fill=ink)
            write(origin+w+(8 if v>=0 else -8),y,f'{v:.2f}',21,color,True,'lm' if v>=0 else 'rm')
            if j==4:pen.line((origin+15*factor,y+13,origin+15*factor,y+20),fill='#c8752a',width=4)
        if i==7:pen.line((39,y+22,1720,y+22),fill='#b9c8c8')
    write(60,1072,'互换列取两个方向额外时延的平均。灰色表示至少一个方向没有变差。P19 保持单路性能，P20 重配主机与算子。',22)
    write(60,1123,'最后两列只比较 P20 新系统各自选出的部署。橙色刻度为 15%。重新选优差等于规则族时延减联合时延。',22)
    img.save(ROOT/'p20'/'scopes.png')


if __name__=='__main__':
    chart(make_summary())

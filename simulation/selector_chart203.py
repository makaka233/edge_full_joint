"""Plot only full-horizon costs. Keep short-probe scores off the evaluation axis."""
import json
from PIL import Image,ImageDraw,ImageFont
from training.physical203 import ROOT

NAMES=dict(scalar='原固定规则',direct_port='端口规则',direct_load='负荷规则',
           trial6='三规则试算选优 *',own_cost='按业务分别估价',joint_cost='跨业务合并估价',
           confirm7='合并估价后复核',family='固定提议物理规划',linked='自适应联合物理规划')


def chart(groups):
    g=groups['total']
    img=Image.new('RGB',(1680,1030),'#F6F8FA')
    p=ImageDraw.Draw(img)
    ink,muted,green,red='#133449','#485F72','#006E68','#A24019'
    def label(x,y,s,z=24,c=ink,b=False,anchor='lm'):
        f=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',z)
        p.text((x,y),s,font=f,anchor=anchor,fill=c)
    label(56,60,'固定规则与物理规划之间，还差多少时延？',41,b=True)
    label(56,124,f"REBUILD203   /   P21     ·     16 个开发系统，每种方法 {g['n']:,} 个请求     ·     四小时连续运行并结清     ·     未训练",25,muted)
    label(56,204,'部署选择方式',25,b=True)
    label(418,204,'试算次数',23,b=True,anchor='rm')
    label(606,204,'均时延 ms',23,b=True,anchor='rm')
    label(780,204,'有线占比',23,b=True,anchor='rm')
    label(848,180,'切换到联合物理规划后节省的时延（ms）',23,b=True)
    label(1612,204,'相对降幅',23,b=True,anchor='rm')
    def pos(x):return int(881+5.7*x)
    for x in range(0,101,20):
        u=pos(x)
        label(u,227,str(x),20,muted,anchor='mm')
        p.line((u,248,u,830),fill='#BCCDD5' if x==0 else '#DCE5E9',width=2)
    for i,(k,name) in enumerate(NAMES.items()):
        y=279+i*64
        a=g['arms'][k]
        hue=green if k=='linked' else ink
        label(56,y,name,25,hue,k=='linked')
        for x,s in [(418,f"{a['calls']:,}"),(606,f"{a['ms']:.2f}"),(780,f"{a['share']:.2f}%")]:
            label(x,y,s,24,hue,k=='linked','rm')
        if i in [2,3,5,6]:
            p.line((55,y+32,1612,y+32),fill='#BDC9D0')
        if k=='linked':
            label(880,y,'比较参照',23,hue,True)
            continue
        t=g['deltas'][k+'__linked']
        l,r=map(pos,t['ci'])
        x=pos(t['ms'])
        p.line((l,y,r,y),fill=muted,width=3)
        p.ellipse((x-8,y-8,x+8,y+8),fill=green)
        label(1612,y,f"{t['pct']:.2f}%",24,green if t['pct']>=15 and t['ms']>=30 else ink,True,'rm')
    label(56,882,'点为按请求数加权的差值，线为按系统配对重抽的 95% 描述区间。试算按单次部署计，正式评分及事后核验另计。',22,muted)
    label(56,930,'* 从已有短试算中选择三条固定规则之一，读出对应的四小时真实账本。零次试算的两种解析估价均比较 528 张矩阵。',22,muted)
    label(56,978,'合计降幅不能替代分组验收。图中没有学习曲线，无法据此判断训练何时进入平台。',22,red)
    return img


if __name__=='__main__':
    d=ROOT/'p21'
    chart(json.loads((d/'ledger.json').read_text())['groups']).save(d/'selection.png')

"""Generate the executive chart directly from the machine-readable tables."""
from plots import esc
from archive import *
import csv,math
def chart(out):
    def load(name):return list(csv.DictReader((out/name).open(encoding='utf-8-sig')))
    z=load('savings.csv');pts=load('points.csv')
    Ls=[512,1024,2048,4096,8192,16384]
    a={(int(r['L']),r['arm'],r['tag']):r for r in pts if r['domain']=='book'}
    b={(int(r['L']),r['domain']):r for r in z if r['cost']=='train_total' and r['margin']=='0.05'}
    body=['<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="825" viewBox="0 0 1250 825" role="img">',
     '<title>相同主矩阵计算上限的质量和同质量实测节省</title>',
     '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",Arial,sans-serif;font-variant-numeric:tabular-nums}</style><rect width="1250" height="825" fill="#f5f7f4"/>']
    def text(x,y,s,size=16,col='#19323e',weight=400,align='start'):
        body.append(f'<text x="{x}" y="{y}" fill="{col}" font-weight="{weight}" font-size="{size}" text-anchor="{align}">{esc(s)}</text>')
    def box(x,y,w,h,c,r=12):body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>')
    def line(x,y,u,v,color,width=1):
        body.append(f'<path d="M{x} {y}L{u} {v}" fill="none" stroke="{color}" stroke-width="{width}"/>')
    text(46,49,'长上下文训练 ｜ 同预算质量与同质量成本',29,weight=650)
    text(48,82,'61,920 参数  ·  RTX 4090 单卡  ·  稠密因果注意力  ·  512–8192 每档 24 个配对种子，16384 为 12 个',17,'#566974')
    colors={'fixed':'#087765','joint':'#c34028','thin':'#39669e'}
    for j,tag in enumerate(['F100','T100']):
        x=40+j*595
        box(x,108,576,334,'#ffffff')
        text(x+22,143,['相同主矩阵计算上限','相同有效词元上限'][j],20,weight=650)
        text(x+22,171,'连续原文困惑度，越低越好',15,'#5c7079')
        for i,k in enumerate(['fixed','joint','thin']):
            xc=x+266+i*98
            line(xc,162,xc+14,162,colors[k],3)
            text(xc+20,167,['固定截断','联合校正','缩批'][i],14,colors[k])
        def X(i):return x+62+93*i
        def Y(v):return 386-(v-9.8)*73
        for k in (10,10.5,11,11.5,12):
            line(X(0)-5,Y(k),X(5)+4,Y(k),'#dce4e5')
            text(x+46,Y(k)+5,f'{k:.1f}',13,'#6c8186',align='end')
        for i,L in enumerate(Ls):text(X(i),412,str(L),14,'#52666f',align='middle')
        for k in ('thin','fixed','joint'):
            coords=[(X(i),Y(float(a[L,k,tag]['ppl']))) for i,L in enumerate(Ls)]
            for i,(px,py) in enumerate(coords):
                if i:line(*coords[i-1],px,py,colors[k],3)
            for i,(px,py) in enumerate(coords):
                value=float(a[Ls[i],k,tag]['ppl'])
                body.append(f'<circle cx="{px}" cy="{py}" r="4.6" stroke="white" stroke-width="1.5" fill="{colors[k]}"><title>{k} · {Ls[i]} · {value:.4f}</title></circle>')
    box(40,462,1171,281,'#ffffff')
    text(64,498,'相对最快达标基线的训练时间节省  S(L)',21,weight=650)
    text(65,529,'允许各项相对质量退化至多 5%。下表为点估计，负数表示额外耗时，未达标不填零。',16,'#536772')
    text(68,571,'最大窗口',15,weight=600)
    for i,L in enumerate(Ls):text(298+i*156,571,L,16,weight=600,align='middle')
    for j,d in enumerate(['book','keys']):
        y=586+61*j
        text(68,y+32,['连续原文','合成键值'][j],17,weight=600)
        for i,L in enumerate(Ls):
            q=b[L,d];s=q['S'];xc=298+i*156
            fill=('#f7e1d9' if float(s)<0 else '#d2eee5') if s else '#e9eeed'
            label=f'{float(s):.1%}' if s else '未达标'
            box(xc-73,y,146,49,fill,6)
            text(xc,y+31,label,18,('#a63222' if s else '#526369'),600,'middle')
    text(47,782,'合成远端答案命中率接近随机水平。完整区间、其余约束和不同费用口径见 TABLES.md。',16,'#496169')
    text(47,808,'Context Length Scaling   /   每个窗口含半长与全长两组真实序列，词元单位为字节。',14,'#5b7179')
    body.append('</svg>')
    atom(out/'overview.svg','\n'.join(body).encode())
if __name__=='__main__':chart(SRC/'findings')

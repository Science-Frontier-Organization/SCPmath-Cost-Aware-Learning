"""Standalone SVG plots and an offline index. No browser dependencies."""
from archive import atom
from design import ARMS,DOMAINS,MARGINS
import math,html
import numpy as np
COLORS=['#4462a0','#196c93','#74889b','#009581','#805eba','#c7aa5c','#b96b42','#843b65','#20402f','#559fba','#db3c28']
PAL=dict(zip(ARMS,COLORS))
ZH=dict(zip(ARMS,['完整 4','缩批 1','完整 2','固定截断','长度优化','未校正','逆概率','随机延续','随机效应','残差','联合']))
DOM=dict(book='连续原文',keys='长程键值')
COST=dict(budget='稠密预算上限',flops='实际主矩阵 FLOPs',train_total='单卡实测训练时间',tokens='实际已付词元')
def esc(s):return html.escape(str(s),quote=True)
class Sheet:
    def __init__(self,title,subtitle,n=2):
        self.y=166;self.W=1320;self.H=204+n*352
        self.lines=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 {self.H}" width="1320" height="{self.H}" role="img"><title>{esc(title)}</title>',
            '<style>text{font-family:"Segoe UI","Microsoft YaHei","Noto Sans CJK SC",sans-serif;fill:#172d38;font-variant-numeric:tabular-nums}.s{fill:#556976}.axis{fill:#63727a}.h{font-weight:650}</style>',
            f'<rect width="1320" height="{self.H}" fill="#f6f7f4"/><rect x="38" y="30" height="51" width="6" fill="#197564"/>']
        self.text(58,52,title,26,cls='h')
        self.text(58,81,subtitle,15,cls='s')
    def add(self,s):self.lines.append(s)
    def text(self,x,y,s,size=13,align='start',cls=''):
        self.add(f'<text class="{cls}" font-size="{size}" x="{x}" y="{y}" text-anchor="{align}">{esc(s)}</text>')
    def legend(self,items):
        w=min(220,1236/len(items))
        for i,(label,color) in enumerate(items):
            x=50+w*i
            self.add(f'<path d="M{x} 123h16" stroke="{color}" stroke-width="4"/>')
            self.text(x+22,127,label,13)
    def panel(self,i,title,series,xticks=None,percent=False,baseline=None,xtype='L',markers=False):
        # Each item is (label,color, [(x,y,hover),...],weight)
        x=38+(i%2)*632;y=self.y+(i//2)*352;w=610
        self.add(f'<rect x="{x}" y="{y}" width="610" height="328" rx="11" fill="white"/>')
        self.text(x+20,y+31,title,16,cls='h')
        raw=[pt for _,_,pts,_ in series for pt in pts if pt[1] is not None and math.isfinite(pt[1])]
        xl=x+78;xr=x+w-38;yt=y+58;yb=y+260
        if not raw:
            self.text(x+305,y+168,'未观测到共同达标点',16,'middle','s');return
        if xticks is not None:
            values=[math.log2(a) for a in xticks]
            xlo,xhi=values[0]-.12,values[-1]+.12
            X=lambda v:xl+(math.log2(v)-xlo)/(xhi-xlo)*(xr-xl)
            labs=[(X(v),v) for v in xticks]
        else:
            xs=[p[0] for p in raw];a,b=min(xs),max(xs)
            dx=max((b-a)*.065,.000001)
            X=lambda v:xl+(v-a+dx)/(b-a+dx*2)*(xr-xl)
            labs=[(X(v),f'{v:.3g}') for v in np.linspace(a,b,5)]
        ys=[p[1] for p in raw]
        if baseline is not None:ys.append(baseline)
        lo,hi=min(ys),max(ys)
        dy=max((hi-lo)*.10,.005 if not percent else .0008)
        lo-=dy;hi+=dy
        Y=lambda v:yb-(v-lo)/(hi-lo)*(yb-yt)
        for k in np.linspace(lo,hi,5):
            yy=Y(k)
            self.add(f'<path d="M{xl} {yy}H{xr}" stroke="#e6ebea"/>')
            self.text(xl-8,yy+4,(f'{k:.1%}' if percent else f'{k:.4g}'),12,'end','axis')
        if baseline is not None:
            self.add(f'<path d="M{xl} {Y(baseline)}H{xr}" stroke="#39484f" stroke-dasharray="4 4"/>')
        for pos,name in labs:self.text(pos,yb+21,name,12,'middle','axis')
        self.text((xl+xr)/2,yb+46,'最大窗口 L（字节词元）' if xtype=='L' else xtype,13,'middle','axis')
        for label,color,pts,wt in series:
            line=''
            for u,v,msg in pts:
                if v is None:
                    if line:self.add(f'<path d="{line}" fill="none" stroke="{color}" stroke-width="{wt}"/>')
                    line='';continue
                if not markers or wt>3:line+=('L' if line else 'M')+f'{X(u):.2f} {Y(v):.2f}'
            if line:self.add(f'<path d="{line}" fill="none" stroke="{color}" stroke-width="{wt}" opacity=".92"/>')
            for u,v,msg in pts:
                if v is None:continue
                self.add(f'<circle cx="{X(u):.2f}" cy="{Y(v):.2f}" r="{2.7 if wt<2 else 4.1}" stroke="white" stroke-width=".9" fill="{color}"><title>{esc(label)} · {esc(msg)}</title></circle>')
    def save(self,out,name):
        self.text(44,self.H-16,'Context Length Scaling    /    单卡 FP32    /    点估计，完整区间及适用条件见结果表',13,cls='s')
        self.add('</svg>')
        atom(out/name,'\n'.join(self.lines).encode())
def create(out,points,savings,edges,grads):
    Ls=sorted({r['L'] for r in points})
    base={(a['domain'],a['L'],a['tag'],a['arm']):a for a in points}
    cur={(a['domain'],a['L'],a['cost'],a['margin']):a for a in savings}
    charts=[]
    def save(sheet,name):
        sheet.save(out,name+'.svg');charts.append(name+'.svg')
    margins=['#244d79','#00857f','#d2882e','#c53d58']
    sheet=Sheet('共同质量约束下的净节省 S(L)','更高更好。零线为最强可行对照。缺失表示在观测网格中联合校正未达标，不能当作 0%。',4)
    sheet.legend([(f'容忍 {m:.0%}',c) for m,c in zip(MARGINS,margins)])
    for j,cost in enumerate(['train_total','flops','budget','tokens']):
        for i,d in enumerate(DOMAINS):
            series=[]
            for m,c in zip(MARGINS,margins):
                rows=[cur[d,L,cost,m] for L in Ls]
                series.append((f'{m:.0%}',c,[(r['L'],r['S'],f"L={r['L']} · {r['S']:.2%} · {r['baseline_arm']}" if r['S'] is not None else '') for r in rows],2.5))
            sheet.panel(j*2+i,DOM[d]+'  ·  '+COST[cost],series,Ls,True,0.)
    save(sheet,'savings')
    series_order=[a for a in ARMS if a not in ('fixed','thin','joint')]+['thin','fixed','joint']
    for tag,name in [('F100','quality'),('T100','token_quality'),('Tshared','shared_tokens')]:
        sheet=Sheet('各项质量随窗口变化  /  '+tag,'上下文上限与真实序列长度分开记录。困惑度越低越好，命中率越高越好。两个面板的词元任务不同。',5)
        sheet.legend([(ZH[a],PAL[a]) for a in ARMS])
        for j,(metric,title) in enumerate([('ppl','整体困惑度'),('long_ppl','最长组困惑度'),('tail_ppl','末段困惑度'),('accuracy','整体准确率'),('tail_acc','末段准确率')]):
            for i,d in enumerate(DOMAINS):
                lines=[]
                for a in series_order:
                    vals=[base[d,L,tag,a][metric] if base[d,L,tag,a]['steps']>0 else None for L in Ls]
                    lines.append((ZH[a],PAL[a],[(L,v,f'{L} · {v:.5g}' if v is not None else '') for L,v in zip(Ls,vals)],3 if a=='joint' else 1.5))
                sheet.panel(j*2+i,DOM[d]+'  ·  '+title,lines,Ls,'acc' in metric)
        save(sheet,name)
    sheet=Sheet('成本与质量的离散 Pareto 前沿','横轴越小越省，纵轴越低越好。深色线仅连接实测非支配点，点间不作达标推断。',len(Ls)*2)
    sheet.legend([(ZH[a],PAL[a]) for a in ARMS])
    for j,L in enumerate(Ls):
        for k,cost in enumerate(['train_total','flops']):
            scale=1 if k==0 else 1e9
            for i,d in enumerate(DOMAINS):
                series=[]
                line=[(e['cost']/scale,e['quality'],e['tag']+' '+e['arm']) for e in edges if e['domain']==d and e['L']==L and e['metric']=='ppl' and e['cost_type']==cost]
                series.append(('前沿','#122a34',line,3.2))
                for a in series_order:
                    rr=[p for p in points if p['tag'].startswith('F') and p['L']==L and p['domain']==d and p['arm']==a]
                    series.append((ZH[a],PAL[a],[(p[cost]/scale,p['ppl'],f"{p['tag']} · {p[cost]/scale:.5g}, PPL {p['ppl']:.5g}") for p in rr],2.5 if a=='joint' else 1.))
                sheet.panel(j*4+k*2+i,DOM[d]+f'  ·  L={L}  ·  整体困惑度',series,xtype=('单卡训练秒数' if k==0 else '稠密主矩阵 GFLOPs'),markers=True)
    save(sheet,'pareto')
    sheet=Sheet('同点梯度与真实信息使用','前两组预定种子做梯度核验。最后两图展示去除早期历史的影响，可与质量图分开阅读。',3)
    sheet.legend([(ZH[a],PAL[a]) for a in ARMS])
    for j,(metric,title) in enumerate([('relative_work_mse','工作量 × 单步误差 / 缩批'),('directional_error','单次方向误差 1−cos')]):
        for i,d in enumerate(DOMAINS):
            series=[]
            for a in series_order:
                rows=[np.mean([g[metric] for g in grads if g['domain']==d and g['L']==L and g['kind']=='exact' and g['arm']==a]) for L in Ls]
                series.append((ZH[a],PAL[a],[(L,v,f'{L} · {v:.5g}') for L,v in zip(Ls,rows)],3 if a=='joint' else 1.4))
            sheet.panel(j*2+i,DOM[d]+'  ·  '+title,series,Ls,False,1 if j==0 else None)
    for i,d in enumerate(DOMAINS):
        metric='tail_ablation_delta' if d=='book' else 'query_acc'
        s=[]
        for a in series_order:
            v=[base[d,L,'F100',a][metric] for L in Ls]
            s.append((ZH[a],PAL[a],[(L,b,f'{L} · {b:.5g}') for L,b in zip(Ls,v)],3 if a=='joint' else 1.4))
        sheet.panel(4+i,DOM[d]+('  ·  删除历史后末段交叉熵增量' if i==0 else '  ·  远端值命中率，虚线为随机猜值'),s,Ls,i==1,0 if i==0 else 1/16)
    save(sheet,'diagnostics')
    names=['同质量节省','同计算上限','同词元上限','跨长度同词元','Pareto 前沿','梯度与依赖']
    html_body='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Context Length Scaling</title><style>body{margin:0;background:#f6f7f4;color:#172d38;font:16px system-ui,sans-serif}main,nav{max-width:1250px;margin:auto}nav{display:flex;gap:8px;flex-wrap:wrap;padding:16px;position:sticky;top:0;background:#f6f7f4;border-bottom:1px solid #d8e2e1}button{padding:10px 16px;font:inherit;border:1px solid #cfdbd8;border-radius:6px;background:white;cursor:pointer}button.on{background:#145f55;color:white}object{width:100%;display:block}</style><nav>'''
    for i,(f,n) in enumerate(zip(charts,names)):
        html_body+=f'<button class="{"on" if i==0 else ""}" data-file="{f}">{n}</button>'
    html_body+='''</nav><main><object aria-label="研究图表" type="image/svg+xml" data="savings.svg"></object></main>
<script>const b=document.querySelectorAll('button'),v=document.querySelector('object');b.forEach(t=>t.onclick=()=>{b.forEach(x=>x.classList.toggle('on',x===t));v.data=t.dataset.file;scrollTo(0,0)})</script></html>'''
    atom(out/'index.html',html_body.encode())

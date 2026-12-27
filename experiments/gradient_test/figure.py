"""Static summary of the paired training comparison. Run after summarize.py."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager,ticker

root=Path(__file__).resolve().parent
r=root/'results'
families={f.name for f in font_manager.fontManager.ttflist}
font=next((name for name in ('Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei') if name in families),'DejaVu Sans')
plt.rcParams.update({'font.family':[font,'DejaVu Sans'],
                     'font.size':10,'axes.unicode_minus':False})
curves=list(csv.DictReader((r/'dev_curves.csv').open()))
scores=list(csv.DictReader((r/'comparison.csv').open()))
selected=__import__('json').loads((r/'selected.json').read_text())
colors=dict(full='#162f48',quota='#007b77',thin='#bd550e',short='#9a8594',uncorrected='#647ba5')
names=dict(full='完整训练',quota='截断校正',thin='缩小批量',short='固定短序列',uncorrected='截断未校正')
fig=plt.figure(figsize=(13,6.4),facecolor='white')
fig.text(.044,.92,'在线蒸馏  /  多少计算量才能达到相同质量？',fontsize=19,weight='bold',color='#172938')
fig.text(.044,.854,'TinyStories    ·    5 层教师 → 3 层学生    ·    6 个配对随机种子    ·    512 篇独立测试片段',fontsize=11,color='#526577')
ax=fig.add_axes([.081,.225,.409,.486])
bx=fig.add_axes([.632,.225,.315,.486])
for a in [ax,bx]:
    for sp in a.spines.values(): sp.set_visible(False)
    a.tick_params(axis='both',length=0,pad=7,colors='#3d5365')
    a.set_axisbelow(True)
ax.grid(axis='y',color='#e5e9ed')
bx.grid(axis='x',color='#e5e9ed')
base=next(float(x['flop_proxy']) for x in scores if x['mode']=='full')
for m in ('short','uncorrected','thin','quota','full'):
    rows=[x for x in curves if x['mode']==m]
    x=[float(t['flop_proxy'])/base*100 for t in rows]
    y=[float(t['ce']) for t in rows]
    ax.plot(x,y,color=colors[m],lw=2.2 if m in ('quota','full','thin') else 1.5,
            ls='--' if m in ('short','uncorrected') else '-',label=names[m])
    ax.scatter([x[-1]],[y[-1]],s=22,fc=colors[m],zorder=4)
    if m=='full': ax.axhline(y[-1],color='#617383',lw=1,ls=':',zorder=0)
ax.set_xlim(28,102)
ax.set_ylim(2.49,2.98)
ax.set_xticks([30,45,60,75,90,100])
ax.set_title('开发集损失随累计计算量变化',loc='left',fontsize=13,color='#172938',pad=14)
ax.set_xlabel('主矩阵计算量，占完整训练 96 步的比例（%）',labelpad=10)
ax.set_ylabel('每词元负对数似然（越低越好）',labelpad=6)
ax.legend(loc='upper right',frameon=False,ncol=2,fontsize=9,columnspacing=1,handlelength=2)
show=[('quota',96),('thin',96),('quota',144),('thin',144)]
for m in ('quota','thin','uncorrected'):
    pair=(m,selected[m])
    if selected[m] and pair not in show: show.append(pair)
labels=[]
bx.axvspan(-.01,.01,color='#e6f4f1')
bx.axvline(0,color='#4f687a',lw=1,ls='--')
bx.axvline(.01,color='#80b7aa',lw=1)
for j,(m,k) in enumerate(show):
    row=next(t for t in scores if t['mode']==m and int(t['step'])==k)
    p,lo,hi=[float(row[key]) for key in ['ce_delta','ce_low','ce_high']]
    bx.errorbar([p],[j],xerr=[[p-lo],[hi-p]],fmt='o',capsize=3,color=colors[m],lw=1.8)
    label=names[m]+f'  {k} 步'
    labels.append(label)
bx.set_yticks(range(len(show)),labels)
bx.set_ylim(len(show)-.5,-.5)
bx.set_title('测试集损失差值与 95% 重采样区间',loc='left',fontsize=13,color='#172938',pad=14)
bx.set_xlabel('相对完整训练的损失差值（小于 0 更好）',labelpad=10)
bx.set_xticks(np.arange(-4,6)*.02)
bx.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
fig.text(.044,.052,'浅绿色为 ±0.01 nat 参考范围。区间按种子与篇目配对重抽。左图只展示后段训练，计算量估算不等同于 GPU 时间。',fontsize=10,color='#526577')
fig.savefig(r/'comparison.png',dpi=140)

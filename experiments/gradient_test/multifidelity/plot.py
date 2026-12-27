"""Two comparisons with separate baselines. Generate using matplotlib."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
R=Path(__file__).resolve().parent/'results'
fonts={f.name for f in font_manager.fontManager.ttflist}
chosen=next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei'] if f in fonts),'DejaVu Sans')
plt.rcParams.update({'font.family':[chosen,'DejaVu Sans'],'axes.unicode_minus':False})
def read(path):
    with (R/path).open(encoding='utf8') as f:
        return {(r['method'],int(r['step'])):r for r in csv.DictReader(f)}
strong=read('strong.csv')
with (R/'replication.csv').open(encoding='utf8') as stream:
    repeat={r['method']:r for r in csv.DictReader(stream) if r['ref']=='full16'}
test=read('test.csv')
ink,sub,light,blue,green,amber,red='#122d42','#51677a','#e1e9ee','#2666a5','#007767','#a35c00','#b73538'
fig=plt.figure(figsize=(12.6,8.9),facecolor='white')
ax=fig.add_axes([0,0,1,1])
ax.set(xlim=(0,100),ylim=(0,100))
ax.axis('off')

def text(x,y,s,c=ink,sz=11,b=False,align='left'):
    ax.text(x,y,s,va='center',ha=align,color=c,fontsize=sz,weight='bold' if b else 'normal')
def box(x,y,w,h,c):
    ax.add_patch(Rectangle((x,y),w,h,linewidth=0,facecolor=c))

def section(y,title,note):
    text(4,y,title,ink,14,True)
    text(4,y-3.8,note,sub,10.6)
    box(4,y-9.9,92,4.4,'#eef3f6')
    for x,s in [(5,'训练方案'),(36,'主矩阵运算节省'),(69,'退化上界 U'),(84,'通过门槛')]:
        text(x,y-7.7,s,sub,10.5,True)

def row(y,name,r):
    s=float(r['flop_proxy_saved'])*100
    u=float(r['u95'])*100
    tag,c=('零退化',green) if u<=0 else (('5% 以内',amber) if u<=5 else ('超过 5%',red))
    text(5,y,name,ink,11.2)
    box(36,y-0.66,22,1.32,light)
    box(36,y-0.66,22*s/100,1.32,blue)
    text(65,y,f'{s:.1f}%',ink,11,True,'right')
    text(78,y,f'{u:+.2f}%',c,11.2,True,'right')
    text(84,y,tag,c,10.8,True)

text(4,95.5,'蒸馏省多少计算，取决于和哪条基线比',ink,20,True)
text(4,90.8,'TinyStories    /    5 层教师 → 3 层学生    /    每组 6 个配对种子    /    三批互不重复的测试片段',sub,11.3)
section(84.2,'01    固定较强的训练目标，减少生成量','参照为教师生成、前向蒸馏、每批 16 条、96 步。前四行用 512 篇，复验另用 1,024 篇和新种子。')
for i,(label,m) in enumerate([
    ('随机续跑 8 条，后半段校正','quota'),('直接减到每批 12 条','thin12'),
    ('统一截到 48 个词元','short48'),('随机续跑 8 条，不做校正','flat'),
    ('复验    每批 12 条','thin12'),('复验    随机续跑 12 条并校正','mild'),
    ('复验    每批 14 条','thin14')]):
    row(71.5-3.65*i,label,strong[m,96] if i<4 else repeat[m])
section(44.1,'02    沿用较弱的原基线，允许改变训练方式','参照为学生生成、反向蒸馏、每批 24 条、96 步。以下按开发集预选步数，测试集 1,024 篇。')
for i,(label,m,k) in enumerate([
    ('学生生成，前向蒸馏 · 72 步','online_fwd',72),('学生生成，前向蒸馏 · 56 步','online_fwd',56),
    ('教师生成，前向蒸馏 · 48 步','teacher_fwd',48),('教师生成，前向蒸馏 · 32 步','teacher_fwd',32),
    ('用真实后文训练 · 48 步','labels',48),('用真实后文训练 · 40 步','labels',40)]):
    row(31.3-4.2*i,label,test[m,k])
box(4,7.4,92,.14,light)
text(4,5.2,'U 为三项相对退化中最差值的配对重抽 95% 分位。指标为整体困惑度、后段困惑度及下一词准确率。',sub,10.2)
text(4,2.4,'节省按主要矩阵 FLOPs 估算。两组基线不同，节省比例不能叠加。结果不代表大模型任务分数或 GPU 工时。',sub,10.2)
fig.savefig(R/'quality_cost.png',dpi=155,facecolor='white')

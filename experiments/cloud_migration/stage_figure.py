"""Static chart of two previously completed comparisons, no resampling or evaluation."""
from pathlib import Path
import csv,html
BASE=Path(__file__).resolve().parent
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def figure(src,dest):
    synth=rows(src/'results/stage/static/slice80.csv')
    fixed=rows(BASE/'local_audit/lm_fixed4096.csv')
    vals={(v['cost'],v['noise']):100*float(v['margin']) for v in synth}
    assert len(vals)==20 and len(fixed)==13
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="812" viewBox="0 0 1160 812" role="img" aria-labelledby="title"><title id="title">人工总体的梯度误差和独立训练的困惑度</title>']
    def rect(x,y,w,h,c,rad=6):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{c}"/>')
    def t(x,y,string,size=19,color='#182c3b',bold=400,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" font-size="{size}" font-weight="{bold}">{html.escape(str(string))}</text>')
    rect(0,0,1160,812,'#faf9f6',0)
    t(40,54,'费用长尾能让截断获益，训练质量仍须独立测量',32,bold=700)
    t(40,92,'01    合成总体  ·  同预算梯度均方误差降幅',22,bold=600)
    t(40,124,'基准 40,960，残差份额 0.8，含先导费。绿色表示优于已知方差的连续完整分配。',18,'#435760')
    for j,h in enumerate(['E  正相关','F  负相关','G  相同','H  贵层占 90%','I  贵层占 0.01%']):
        t(275+j*185,167,h,17,anchor='middle')
    for i,h in enumerate(['A  近均匀','B  轻长尾','C  中长尾','D  极长尾']):
        y=178+i*50
        t(40,y+30,h)
        for j,v in enumerate('EFGHI'):
            a=vals['ABCD'[i],v]
            c=('#d6eee5' if a<2 else '#8aceb9' if a<5 else '#186959') if a>=0 else ('#f6e3d9' if a>-.5 else '#f4b097')
            rect(187+j*185,y,176,44,c)
            t(275+j*185,y+30,f'{a:+.3f}%',19,'#ffffff' if a>=5 else '#173544',600,'middle')
    t(40,411,'02    独立训练  ·  4,096 个块的上限，64 位置上下文',22,bold=600)
    t(40,443,'24 个配对种子。困惑度越低越好，横条从零开始。右列是相对开发集选定对手的五项最大退化点估计。',18,'#435760')
    t(40,485,'训练方法',17,bold=600);t(252,485,'总体困惑度',17,bold=600)
    t(857,485,'困难子集',17,bold=600);t(1103,485,'最大退化',17,bold=600,anchor='end')
    by={r['family']:r for r in fixed}
    for i,(key,lbl) in enumerate([('iid','随机访问单块'),('thin','直接缩批'),('auto','自动残差'),('full','完整训练'),('few','减少步数')]):
        z=by[key];y=500+45*i
        v=float(z['ppl'])
        t(40,y+23,lbl)
        rect(252,y,480,28,'#e7ebeb')
        rect(252,y,480*v/11,28,{'iid':'#196d60','auto':'#b25736'}.get(key,'#8199ac'))
        t(752,y+23,f'{v:.3f}');t(857,y+23,f"{float(z['hard_ppl']):.3f}")
        t(1103,y+23,'参照' if i==0 else f"{100*float(z['worst_vs_iid']):+.2f}%",anchor='end')
    t(40,758,'两图的纵向任务、对手和指标不同。下图尚无同时置信上界，不能据此认定非劣效或等质量节省。',17,'#435760')
    t(40,787,'来源   results/stage/static/slice80.csv   ·   local_audit/lm_fixed4096.csv',15,'#526572')
    out.append('</svg>')
    with dest.open('x',encoding='utf-8',newline='\n') as f:f.write('\n'.join(out))
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--src',type=Path,default=BASE/'project/frontier')
    a.add_argument('--out',type=Path,required=True);o=a.parse_args()
    figure(o.src,o.out)

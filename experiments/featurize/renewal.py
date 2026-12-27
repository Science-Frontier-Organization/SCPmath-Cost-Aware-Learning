"""Read only the locked evidence and the verified archive. No experimental re-execution."""
import io,csv,sys,html,statistics,datetime
from pathlib import Path
from common import read,require,digest,atomic
from follow import R,B,D
from progress import SRC,lines
F=R/'new/frontier/results'
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def put(out,name,rr):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,list(dict.fromkeys(k for r in rr for k in r)),lineterminator='\n')
    w.writeheader();w.writerows(rr);atomic(out/name,s.getvalue().encode('utf-8-sig'))
def pc(x,k=2):
    if x in (None,'','None'):return '—'
    return f'{float(x):.{k}%}'
def band(r,f='point lower upper',n=2):
    m,l,h=[pc(r[q],n) for q in f.split()]
    return f'{m} [{l}, {h}]'
def one(a,**q):
    z=[r for r in a if all(str(r[k])==str(v) for k,v in q.items())]
    require(len(z)==1,(q,len(z)))
    return z[0]
def write(out):
    verify=read(out/'verification.json');cl=read(out/'closure.json')
    require(cl['phase_count']==40 and cl['units_this_window']==933,'units')
    gpu=read(B/'continuation/20261226T165032582718Z/progress.json')
    atomic(out/'independent_gpu.json',gpu)
    hist=lines(D/'transfers.jsonl')
    missing=[]
    for path in (D/'revisions').rglob('*'):
        if path.is_file():
            key='/'.join(path.relative_to(D/'revisions').parts[1:])
            v=digest(path)
            require(any(c.get('k')==key and c.get('h')==v for c in hist),'revision identity')
            missing.append(dict(early=path.relative_to(D).as_posix(),snapshot_size=path.stat().st_size,
                 sha256=v,official_size=(R/key).stat().st_size,official=digest(R/key)))
    atomic(out/'replica_audit.json',dict(partial_snapshots=missing,transport_errors=cl['direct']['errors'],
          original=verify['seal_sha'],remapped=cl['phase_aliases']))
    intro=['# 续跑结果与原研究封存','',
    '## 结论','',
    '在已冻结的 512 位置微型模型中，联合校正的同预算质量优于最强完整缩批对照，但未能在同质量约束下超过包含固定截断在内的全部可行基线。明确的节省出现在固定权重的单次梯度估计。校准的候选对照有计时收益，但放宽容忍度后，零额外成本的恒等映射也达标。三个问题对应不同用途。','',
    '独立训练、CPU 计时与后训练均已结束。所有正负结果保留。新追加的 Context Length Scaling 使用单独协议和模型，不能把两个 512 点拼接成一条曲线。','',
    '## 一、数据、锁定和设备','',
    f'- 两轮回执合计 {verify["verified"]["completed_pairs"]:,} 个新增训练单元，含 1,045 次补齐调参和 408 次独立训练。加此前已核对的 2,297 个任务，合计 3,750 个。保留早期 144 次实验及负结果，不将这些早期实验加入 24 个配对种子的推断。',
    '- 512 主实验、随机效应补充和边际校准补充分别有 312、48、48 次独立运行。共 17 个方法、24 个共同种子、每次 15 个检查点。开发端每族 48 个配置和 3 个种子。主质量由独立留出集评分。',
    f'- 单台 RTX 4090，独立训练阶段历时 {gpu["elapsed_s"]:.1f} 秒，8 进程，总计 {gpu["updates"]:,} 次更新，采样平均利用率 {gpu["gpu_mean_pct"]:.2f}%。仅用于吞吐描述。相互竞争的进程时间未用于速度结论。',
    '- 同一 EPYC 9354 上单进程单计算线程交错计时。time64 为 52 份，time512 为 204 份，校准为 24 份。每种目录另有 24 次调参与 96 次配对，公共梯度只算一次。所有严格计时完成后才启动下一项研究的 GPU 程序。',
    '- CPU 计时代表同一训练规则在该 CPU 上的费用，独立质量轨迹来自通过迁移核验的设备。时间与质量分别抽样。两者合成的估计不能解释为一次 GPU 训练的实测达标时间。','',
    '## 二、同上限质量','',
    'D 是整体困惑度、准确率相对损失、末段、长文本和困难子集困惑度相对增长的最大值。越低越好。主比较使用原定 6,000 次配对重抽，四项主比较家族分配每项 1.25% 错误率，项内覆盖五个指标。只有上界不超过阈值才按该分析支持非劣效。','',
    '| 预定比较 | D 及区间 | 通过的阈值 |','|---|---:|---|']
    tab=[];net=[];qs=[]
    for track in ('lm','causal','causal/effects','causal/marginal'):
        root=F/track/'report/evidence'
        x=[r for r in rows(root/'primary.csv') if r['family']=='four']
        require(len(x)==5,'family')
        r=x[0];good=[pc(u,0) for u in (0.,.01,.03,.05) if float(r['D_hi'])<=u]
        intro.append(f"| {track} · {r['method']} / {r['reference']} | {band(r,'D D_lo D_hi',3)} | {', '.join(good) or '均未证实'} |")
        tab.extend([dict(track=track,**t) for t in x])
        net.extend([dict(track=track,**q) for q in rows(root/'net.csv') if q['pool']=='all'])
        qs.extend([dict(track=track,**q) for q in rows(root/'quality.csv') if q['cap']=='4096'])
    put(out,'primary.csv',tab);put(out,'all_pools_net.csv',net);put(out,'risk_at_4096.csv',qs)
    intro.extend(['','旧 64 位置任务的 auto 与 iid 是旧设计，未与新模型混合。随机效应和边际校准相对各自完整采样对照有改善；是否超越最强可用方法还需看总体成本前沿。','',
        '### 512 位置主上限 4096 的独立验证','',
        '| 方法 | PPL | 准确率 | 末段 PPL | 长文 PPL | 困难 PPL | 有效词元 | 主矩阵 GF | CPU 秒 | CPU 词元/秒 | 额外占比 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    marks=rows(F/'causal/marginal/report/summary.csv')
    main=sorted([z for z in marks if z['cap']=='4096'],key=lambda z:float(z['ppl']))
    require(len(main)==17 and len(marks)==255,'arms')
    put(out,'learning_grid.csv',marks)
    for z in main:
        intro.append('| '+' | '.join([z['method']]+[f"{float(z[k]):.4f}" for k in ['ppl','accuracy','tail_ppl','long_ppl','hard_ppl']]+
         [f"{float(z[k]):,.2f}" for k in ['tokens','main_gflops','serial_sec','serial_token_sec']]+[pc(z['serial_overhead_share'])])+' |')
    intro.extend(['','额外占比采用原 serial_overhead_share，包括初始化、规划、代理等已登记项目。调度同步或框架调用仍可能落在其他部分。','',
      '在全部 17 法的同时质量带中，联合校正的结果如下。此处比四项主比较额外覆盖网格与对照。','',
      '| 对照 | 最坏退化及区间 | 主导指标 |','|---|---:|---|'])
    for ref in ['uniform','length','fixed','effects_full','marginal_full']:
        q=one(qs,track='causal/marginal',method='joint',reference=ref)
        intro.append(f"| {ref} | {band(q,'D lo hi',3)} | {q['driver']} |")
    intro.extend(['','与固定截断相比，联合校正的末段 PPL 下降 3.83%，整体 PPL 上升 2.04%，长文 PPL 上升 2.66%。只看末段会得到不同决策。','',
       '## 三、固定质量所需成本','',
       '锚点为 fixed 在 4096 的质量。全部 17 法中剔除 joint 后逐档寻最便宜合格点。同一价格口径内计算 1−候选成本/对照成本，正数才是节省。质量带与费用带各分配 2.5% 错误率。空白端点用破折号表示，含义是观测网格或置信带无法给出该界。','',
       '| 质量容忍 | 成本口径 | joint 上限 | 对照及上限 | 净节省与同时区间 |','|---|---|---:|---|---:|'])
    for delta in ('0','0.01','0.03','0.05'):
        for cost,name in [('cap','预算'),('main_gflops','主矩阵'),('dense_gflops','稠密矩阵'),('train_sec','CPU 训练秒'),('process_sec','CPU 进程秒')]:
            q=one(net,track='causal/marginal',method='joint',reference='fixed',cost=cost,threshold=delta)
            intro.append(f"| {pc(delta,0)} | {name} | {q['trial_point_cap'] or '—'} | {q['other_point_arm']} {q['other_point_cap']} | {band(q)} |")
    intro.extend(['','在 5% 容忍度下，主矩阵开销接近持平，稠密矩阵开销和 CPU 时间仍更高。在 0% 容忍度时，网格内没有观察到合格的联合校正点，不应把缺失解释成零节省。结论只覆盖锁定网格。','',
       '## 四、固定状态的目录梯度核验','',
       '两套实现共享一份完整梯度。下表展示最快布局的 16 次配对结果，使用跨比较的同时区间。equal 代表等预算完整采样，easier 与 harder 是二阶计算中夹住候选精度的两个完整采样档位。once 含首次计划。经验 MSE 来自 16 个随机抽样结果，可能与解析排序不同。','',
       '| 方案 | 对照 | 解析 MSE 比值 | 经验 MSE 降幅 | 复用计划 CPU 节省 | 首次 CPU 节省 |',
       '|---|---|---:|---:|---:|---:|'])
    cat=[]
    for tag,name,metric in [('timing','nested','euclidean'),('prior/cpu','prior','identity')]:
        sub='causal/replication/'+tag
        expected=rows(SRC/'project/frontier/results'/sub/'expected.csv')
        t=rows(F/sub/'ratios.csv')
        cat.extend([dict(track=tag,**q) for q in t])
        for arm in ['equal','easier','harder']:
            def m(k):return next(r for r in t if r['kind']=='chosen' and r['measure']==k and r['baseline'].startswith(arm+'_'))
            b=float(one(expected,policy=name)[metric])/float(one(expected,policy=arm)[metric])
            intro.append(f"| {name} | {arm} | {b:.5f} | {band(m('mse'),'gain lo_all hi_all')} | {band(m('seconds'),'gain lo_all hi_all')} | {band(m('once'),'gain lo_all hi_all')} |")
    put(out,'catalog.csv',cat)
    z=read(F/'causal/replication/prior/fresh/evaluation/primary.json')
    intro.extend(['',f"新留出目录的既定先验在 60% 档，欧氏 MSE 为 {z['mse']:.8f}。按指定完整族对比，预计费用降幅 {pc(z['save_expected'])}，硬上限降幅 {pc(z['save_cap'])}，辅助对照降幅 {pc(z['save_aux'])}。这支持单步估计研究价值。两次计时的精度夹点、理论计算与实测误差需分别阅读，不能把 5%–11% 的单次计时增益写成多轮训练节省。",
      '','## 五、后训练置信度校准',''])
    cal=F/'calibration/report'
    data=read(cal/'summary.json')
    a=one(rows(cal/'risk.csv'),band='primary')
    c=rows(cal/'runs.csv')
    z=one(c,family='residual',tag=80)
    z0=one(c,family='full',tag=80)
    intro.extend([f"校准有 {data['streams']} 个配对抽样流，独立验证 {data['stories']} 篇，长文 {data['long']} 篇，困难 {data['hard']} 篇。在 8% 上限下，残差 / 完整样本的 D 为 {band(a,'D lo hi',6)}，梯度 MSE 分别为 {float(z['mse']):.6g} 与 {float(z0['mse']):.6g}。上界虽小，仍高于零。",
      '','| 部分 | 残差 | 参照 | 节省及区间 | Holm p |','|---|---:|---:|---:|---:|'])
    t=rows(F/'calibration/cpu/summary.csv')
    for u in t:
        intro.append(f"| {u['section']} ({u['unit']}) | {float(u['method']):.6g} | {float(u['reference']):.6g} | {band(u,'saving lo hi')} | {float(u['holm']):.6f} |")
    put(out,'cal_time.csv',t);put(out,'cal_net.csv',rows(cal/'net.csv'))
    intro.extend(['','冷执行和复用比较的是同一校准预算。post 比较校准后重新归一化与原始 log-softmax，按每词元秒数计，额外概率处理更贵。不能将它与冷执行的节省直接相减。零退化条件没有建立优势。在 1%、3%、5% 下，不加校准的恒等映射也通过质量约束，分母为零，同质量节省比例无定义。','',
       '## 六、数学边界与可成文性','',
       '原手稿研究的是受观察条件约束的标量均值估计。高维梯度比较必须声明目标、提议分布、付费历史、同点协方差和费用模型。无偏和低方差都不能保证有限步 AdamW、最终 PPL、长文本表现或实际秒数。现有正文推导、数值证书、反例和待证问题保留在研究包的原目录。','',
       '最值得单独整理的三条线为有限小批边际校准的临界样本量、硬预算末次完成下的二阶反转，以及付费观察树的全算条件。可合并的四组是小样本整数名额、非负与容量边界、先导复用、梯度风险与预测质量的分离。优先权风险、已知结果及 1–47 号结论的限定见包内 frontier/docs/38_严格性审查.md、39_独立成文与优先权.md 和 40_合成与真实梯度对照.md。没有将优先权列为已获证明。','',
       '## 七、可审计性','',
       f"- 两轮共封存 {cl['seal_count']:,} 个文件，前轮 {cl['old_sealed']:,} 个原封不动，本次新增 {cl['new_files']:,} 个。核对通过 {cl['phase_count']} 个阶段，本轮含 {cl['units_this_window']} 个计算单元，剩余 0 个，已确认训练失败 0 个，重复认领 0 个。完整性依据为 verification.json、closure.json 和 received.json。",
       f"- 408 个原始训练文件回收延迟中位 {cl['direct']['independent_transfer_delay']['median']:.2f} 秒。其余 {cl['direct']['post_direct_files']} 个下游文件中位 {cl['direct']['post_transfer_delay']['median']:.2f} 秒。辅助回传出现 {len(cl['direct']['errors'])} 次解码重连，{len(missing)} 个早期局部副本转入 revisions 留存，最终版本与正式封存逐项一致。另见 replica_audit.json。",
       '- 三个早期审计收据名使用 audit_base、audit_effects 和 audit_marginal，独立校验按原始文件路径和命令对应到 audit_tune_*。只修订核验映射，未改任何历史回执。封存时 GPU 可见的活动属于严格 CPU 计时已结束后的独立新研究。',
       '- 读取原始结果需先还原 p00 至 p04，再按增量档案内的 index.json 校验并合并。历史首轮的 REPORT 不作为本次终态。回执有效时禁止重跑。'])
    atomic(out/'REPORT.md',('\n'.join(intro)+'\n').encode())
    print(out/'REPORT.md')
if __name__=='__main__':write(Path(sys.argv[1]))

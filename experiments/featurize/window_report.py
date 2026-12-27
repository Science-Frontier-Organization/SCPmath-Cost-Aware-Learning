"""Generate a dated research note, with fixed inputs and measured compute kept distinct."""
import sys,datetime as dt,statistics,collections,csv,json,math
from pathlib import Path
from progress import B,SRC,get,lines,time_of,sha
from common import atomic,require
def locked_table(out,r,phases):
    """Report only the original selector's choices. No independent outcomes or pooled hardware time."""
    accepted=get(out/'received.json')
    old={a['path']:a['sha256'] for a in get(SRC/'completed_tasks.json')['tasks']}
    source='results/causal/'
    result=[]
    for stage,sub in [('base',''),('effects','effects/'),('marginal','marginal/')]:
        if 'select_'+stage not in phases:continue
        root=r/'new/frontier'/source/sub
        q=get(root/'locked.json')
        assert sha(root/'tuning.csv')==q['summary'] and sha(root/'tuning_by_seed.csv')==q.get('raw_table',q.get('raw'))
        with (root/'tuning_by_seed.csv').open(encoding='utf8') as f:raw=list(csv.DictReader(f))
        with (root/'tuning.csv').open(encoding='utf8') as f:summary=list(csv.DictReader(f))
        for name,idx in q.get('all_choices',q['choices']).items():
            family='uniform' if name in ('thin','few','full') else name
            filt=lambda x: x['family']==family and int(x['cell'])==int(idx)
            selected=[v for v in raw if filt(v)]
            assert sorted(int(v['seed']) for v in selected)==[1801,1802,1803]
            row,=[z for z in summary if filt(z)]
            devices=[]
            for a in sorted(selected,key=lambda x:int(x['seed'])):
                k=source+sub+'tune/'+family+'-%02d-'%int(idx)+a['seed']+'.npz'
                assert (k in old) != (k in accepted) and old.get(k,accepted.get(k))==a['sha256']
                devices.append('CPU' if k in old else 'GPU')
            v=dict(stage=stage,method=name,cell=idx,primary=name==q['primary'],strong=name==q['strong'],
                alias=q.get('aliases',{}).get(name,''),seed1801=devices[0],seed1802=devices[1],seed1803=devices[2],
                full_replay='audit_'+stage in phases)
            v.update({k:row[k] for k in ('batch','lr','schedule','parameter','paid_flops','steps','criterion','ce','acc','tail_ce','long_ce','hard_ce') if k in row})
            result.append(v)
    if result:
        with (out/'development.csv').open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in result for k in row)))
            w.writeheader();w.writerows(result)
    return len(result)
def local(s):
    return dt.datetime.fromisoformat(s).astimezone(dt.timezone(dt.timedelta(hours=8))).strftime('%m-%d %H:%M:%S')
def figure(out,bench,points,load,start,finish):
    sec=max(1,finish-start)
    pct=lambda v:round(100*v,1)
    ink='#132e42';muted='#526b7d';aqua='#007b73';grid='#dbe5eb'
    el=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="530" viewBox="0 0 1060 530">',
      '<title>并发短测与调参回收进度</title><rect width="1060" height="530" rx="12" fill="#f8fbfc"/>',
      '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="'+ink+'">']
    def txt(x,y,text,size=15,col=ink,bold=0,align='start'):
        el.append(f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{650 if bold else 400}" text-anchor="{align}">{text}</text>')
    def line(x,y,x2,y2,col=grid):
        el.append(f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{col}"/>')
    txt(35,44,'RTX 4090 单卡实测',26,ink,1)
    txt(1022,43,'固定精度  ·  单进程单 CPU 线程  ·  仅开发阶段',15,muted,0,'end')
    line(35,64,1025,64)
    txt(35,100,'短测吞吐量',20,ink,1);txt(35,126,'训练工作单位 / 秒',15,muted)
    hi=max(v['units_s'] for v in bench)
    for j,v in enumerate(bench):
        yy=172+65*j;w=225*v['units_s']/hi
        txt(36,yy,str(v['slots'])+' 进程',16)
        el.append(f'<rect x="114" y="{yy-19}" width="{w:.2f}" height="24" rx="4" fill="{aqua if v["units_s"]==hi else "#8bb7c9"}"/>')
        txt(124+w,yy,str(round(v['units_s'])),16,ink,1)
    ratio=hi/bench[0]['units_s']
    txt(36,420,f'8 进程为单进程的 {ratio:.2f} 倍',17,aqua,1)
    line(442,92,442,442)
    txt(475,100,'调参任务累计核验',20,ink,1);txt(1020,100,f'{len(points):,} / 1,045',21,aqua,1,'end')
    txt(475,126,'按云端核验时刻统计，仅计已回传配对结果',15,muted)
    X=lambda t:543+463*(t-start)/sec
    Y=lambda n:371-211*n/1045
    for n in (0,250,500,750,1045):
        y=Y(n);line(544,y,1006,y);txt(532,y+4,f'{n:,}',13,muted,0,'end')
    for q in load:
        t=time_of(q['utc'])
        if start<=t<=finish and float(q['gpu'].split(',')[0])<20:
            el.append(f'<rect x="{X(t):.2f}" y="161" width="{max(1,4*463/sec):.2f}" height="210" fill="#e69760" opacity=".32"/>')
    path='M543 371 '+' '.join(f'L{X(t):.2f} {Y(1+j):.2f}' for j,t in enumerate(points))
    el.append(f'<path d="{path}" stroke="{aqua}" stroke-width="3.2" fill="none"/>')
    for pct in [0,.25,.5,.75,1]:
        t=start+pct*sec;txt(X(t),399,dt.datetime.fromtimestamp(t,dt.timezone(dt.timedelta(hours=8))).strftime('%H:%M'),13,muted,0,'middle')
    txt(544,430,'北京时间  ·  浅橙标记 GPU 利用率低于 20% 的采样',14,muted)
    line(35,457,1025,457)
    txt(35,495,'并发提高了同一张卡的实验吞吐量。模型在相同质量下能节省多少算力，仍需独立训练和配对计时。',16,ink)
    el.append('</g></svg>')
    atomic(out/'window.svg','\n'.join(el).encode('utf8'))
def report(out,tag='r1'):
    r=B/'returns'/tag/'record'
    check=get(out/'verification.json');v=check['verified'];g=get(r/'check1/parity.json')
    end=check['utc'];final=check['mode']=='final'
    picked=get(r/'check1/picked.json');bench=picked['table'];choice=picked['for_whole']
    rs=[x for x in lines(r/'resources.jsonl') if x['utc']<=end and len(x['gpu'].split(','))==3]
    with (out/'gpu_fits.csv').open(encoding='utf-8-sig') as f:records=list(csv.DictReader(f))
    tune=sorted([x for x in records if '/tune/' in x['id']],key=lambda x:x['utc'])
    begin=(r/'run.log').read_text().split()[0]
    first=time_of(begin);last=time_of(tune[-1]['utc']);span=last-first
    figure(out,bench,[time_of(t['utc']) for t in tune],rs,first,last)
    workloads=sum(int(a['paid']) for a in tune)
    c=v['stages'];N=len(tune)
    conf=v['unverified_confirm'];rem=v['unverified_tune']
    assert N==1045-rem
    phases=check['phases'];held='initial_exact' in phases
    sealed='testinit' not in phases and not (r/'new/frontier/results/causal/initial_test2.npy').exists()
    stats=g['checks']
    ms={k:max(x['max_abs'] for x in stats if x['metric']==k) for k in {q['metric'] for q in stats}}
    gate_count=len(stats)
    D=check['ssd_channel']
    io_note=''
    if (r/'io.log').exists():
        markers=[t.split() for t in (r/'io.log').read_text().splitlines() if ' open ' in t and ' attempt 0' in t]
        if markers:
            t=time_of(markers[0][0]);older=1045-int(markers[0][2])
            follow=[q for q in rs if t<=time_of(q['utc'])<=last and q['workers']==8]
            if follow:
                util=statistics.mean(float(q['gpu'].split(',')[0]) for q in follow)
                io_note=(f'共享盘出现长时间写等待后，最初 8 个进程在第 {older} 组完成时全部正常退出。此后沿用原训练函数，先将轨迹和回执写入临时盘，再异步复制到共享盘。'
                         f'切换后至本快照最后一组核验时共新增 {N-older} 组，8 进程同时存活的 {len(follow)} 次显卡采样均值为 {util:.1f}%。'
                         '这些采样不覆盖两次轮询之间的空档。剩余时间少于 105 秒即停止领取新调参任务。')
    launch='本次租期结束时的核验结果' if final else '运行中快照'
    root='../../returns/'+tag+'/record/'
    ref='../../../cloud_migration/'
    docs='../../../frontier/docs/'
    elapsed=span/3600
    hp=((rem*4096+conf*5120)/choice['units_s']+(rem*512+conf*15*2048)/choice['eval_s'])/3600
    hlow=1.10*hp+3;hhigh=1.30*hp+7.5
    if any(k in phases for k in ('time64','time512','timecal')):raise ValueError('replace planning estimates with measured timing')
    low=rem+conf+463-sum(k in phases for k in ('testinit','initial_exact','cal_holdout'))-3*int('scatter' in phases)
    high=low+64
    obs='共同收到的 '+str(D['copied'])+' 份原始文件逐字节摘要一致' if not D['unmatched'] else f"有 {len(D['unmatched'])} 个直传文件等待回执"
    lines_out=[f'# Featurize 单卡研究记录 · {launch}', '',
        f'北京时间 2026-{local(end)}。本次新增 **{N:,} / 1,045 组调参**，独立训练新增 **{408-conf} / 408**。主结果累计 {v["total_formal_old_plus_new"]:,} 份。调参仅用于选择配置，当前没有新的独立非劣效结论。','',
        '![并发短测和研究结果回收曲线](window.svg)','',
        '## 本次实际完成的工作','',
        '| 冻结任务 | 既有结果 | 本次新增并核验 | 仍需完成 |',
        '|---|---:|---:|---:|']
    for name,k,old,target in [('512 位置主开发','causal/tune',681,1584),('随机效应开发','effects/tune',250,288),('边际校准开发','marginal/tune',184,288)]:
        new=c.get(k,0);lines_out.append(f'| {name} | {old} | {new} | {target-old-new} |')
    lines_out += [f'| 512 位置独立确认 | 0 | {408-conf} | {conf} |',
        '| 64 位置开发及独立训练 | 1,014 | 0 | 0 |','| 置信度校准拟合 | 168 | 0 | 0 |','',
        f'本次台账含 {check["claims"]} 次领取，{check["verified_events"]} 次完成事件，{len(check["multiple_claims"])} 个多次领取的任务编号，训练日志中有 {v["attempt_errors"]} 次异常堆栈。' + ('窗口已收束。' if final else f'快照时还有 {len(check["open"])} 个领取事件未在本地配对。'),
        '更早的 144 次蒸馏、30 次训练、既有权重及全部负结果单独保留，未重复编入本表。','',
        '## 独立验证和证据边界','',
        ('当前留出集仍封存。' if sealed else ('已按锁定配置完成初始分数等价检查。' if held else '已进入留出集初始化，需完成初始分数等价检查。'))+
        '原方案先固定三套开发选择并核查既有校准锁，再初始化独立留出集。独立训练为 24 个配对随机种子，每个种子 17 个去重配置。'+
        ('已收到的阶段回执包括 '+ '、'.join(phases)+'。' if phases else '本快照未收到选参和审计阶段完成回执。'),'']
    if held:
        test=get(r/'new/frontier/results/causal/eval_bench/equivalence/initial_exact.json')
        require(test['size']==[2048,4] and test['unequal']==0 and test['max_diff']==0,'initial equivalence')
        lines_out+=['两种初始评分实现在 2,048 篇留出故事、每篇 4 项分数上逐项相同，8,192 个数的最大绝对差为 0。这里只验证了评分实现。锁定的[独立训练清单]('+root+'confirm_jobs.json)含主比较 312 组、随机效应 48 组和边际校准 48 组。最后一道核验通过时，本次租期只余约 125 秒，未再派发独立训练。','']
    for name,fold in [('主方案',''),('随机效应','effects/'),('边际校准','marginal/')]:
        p=r/'new/frontier/results/causal'/fold/'locked.json'
        if p.exists() and get(p).get('choices'):
            q=get(p);lines_out.append(f'- {name}开发锁定 {len(q["choices"])} 个配置，主方法为 {q["primary"]}，配对参照为 {q["strong"]}。见[选参记录]({root}new/frontier/results/causal/{fold}locked.json)。')
    if locked_table(out,r,phases):
        lines_out+=['','[开发集锁定配置及分种子硬件来源](development.csv)仅列出原程序选出的单元格、开发指标与回放状态。全长策略的不同批量子类可能指向同一单元格，确认训练按原协议去重。选参结果使用开发集，存在选择偏差，不能用来判定独立样本上的 5% 非劣效。']
        with (out/'development.csv').open(encoding='utf-8-sig') as src:
            dev={q['method']:q for q in csv.DictReader(src)}
        if {'joint','fixed','length','uniform','residual'}.issubset(dev) and dev['fixed']['strong']=='True':
            lines_out+=['','### 同一开发预算下的质量信号','',
                '最强实用基线是固定截断。按原定综合分，联合残差优于直接缩批以及按长度抽样的完整方案，落后于固定截断。联合残差的末段交叉熵较低，整体、长文和困难样本交叉熵均较高。固定截断只训练所见前缀，属于有偏的实用比较。评估覆盖同一批完整故事。','',
                '| 方法 | 批量 | 综合分 ↓ | 整体交叉熵 ↓ | 准确率 ↑ | 末段交叉熵 ↓ | 长文交叉熵 ↓ | 困难交叉熵 ↓ |',
                '|---|---:|---:|---:|---:|---:|---:|---:|']
            for code,label in [('fixed','固定截断'),('joint','联合残差'),('residual','残差校正'),('length','按长度抽取完整样本'),('uniform','均匀完整样本，允许缩批')]:
                q=dev[code]
                measures=' | '.join(f'{float(q[k]):.5f}' for k in ('criterion','ce','acc','tail_ce','long_ce','hard_ce'))
                lines_out.append(f'| {label} | {q["batch"]} | {measures} |')
            lines_out+=['','表中是 3 个开发种子的均值，综合分由冻结代码计算。固定截断保留前 4 块，每块 64 个位置，短样本按原长度处理。主协议把联合残差与开发选出的强基线对比。即使综合分差很小，也不能据此推导等质量算力节省率。']
    lines_out+=['',
        '当前能回答的是估计误差与开销的条件。对既有长度目录和二阶模型，双方固定四条时截断至少改善 2.18%。完整方案可以自由选择批量时，截断四条及以下至少差 0.00811%，五条已有至少改善 0.45717% 的可行解。详见[有限预算证书与假设]('+docs+'38_严格性审查.md)和[成文价值及文献归属]('+docs+'39_独立成文与优先权.md)。','',
        '已有 64 位置独立训练在 4,096 块预算下，自动残差相对直接缩批的五项最大相对退化点估计为 8.99%，相对开发选出的独立单块基线为 26.80%。均超过 5%。置信度校准的初始梯度均方误差低 6.58%、训练超额负对数似然低 4.42%，还不能证明留出集质量不劣。详见[既有训练对比]('+ref+'local_audit/lm_fixed4096.csv)及[校准确认]('+ref+'project/frontier/results/calibration/verification-confirm.csv)。','',
        '最终需依照原方案比较相同预算的质量、首次满足质量门槛的总成本、长文和困难样本结果，以配对置信上界和多重比较校正分别判断 0%、1%、3%、5% 的非劣效。没有发现显著退化不足以证明非劣。暂不能给出同质量下的端到端算力节省率。','',
        '## 计算环境及速度','',
        '复用 Ubuntu 22.04.4、Python 3.11.8、PyTorch 2.2.2+cu121、CUDA 12.1、驱动 610.57.04 和 NumPy 1.26.4。AMD EPYC 9354，进程可见 16 个逻辑 CPU，按 14 核配额安排 8 个单线程训练进程。RTX 4090 显存 24,564 MiB。实际系统盘可见空间与套餐标称不同，工作目录为单独的 50 GiB 网络挂载。未创建额外实例。','',
        f'原精度，禁用 TF32 和自动混合精度。训练集固定种子核对 {gate_count}/{gate_count} 项通过。离散输入最大差 {ms["inputs"]:.0f}，采样设计最大差 {ms["design"]:.0f}。梯度与参数最大绝对差分别为 {ms["gradient"]:.5g}、{ms["weights"]:.5g}。这覆盖 15 类策略的短轨迹、冻结检查点和评分探针。完整训练轨迹仍可能随浮点误差分化。Windows CPU 和远端 GPU 的开发结果保留来源，耗时分别记录。','',
        '| 同卡进程 | 训练工作单位 / 秒 | 评分篇次 / 秒 | PyTorch 合计峰值预留 MiB |','|---:|---:|---:|---:|']
    for b in bench:lines_out.append(f'| {b["slots"]} | {b["units_s"]:.2f} | {b["eval_s"]:.2f} | {b["reserved_MiB"]:.0f} |')
    lines_out+=['',
        f'短测选择 {choice["slots"]} 个进程。训练流量为单进程的 {choice["units_s"]/bench[0]["units_s"]:.2f} 倍。正式调参从 {local(begin)} 开始到最后一份已配对的云端核验，用时 {span/60:.2f} 分钟，平均每分钟 {N/(span/60):.2f} 组。该区间按 1.87 元/小时折算约 {elapsed*1.87:.2f} 元，仅为持续占用时间折算，未含开机准备及其他时段。租满一小时为 1.87 元，以平台账单为准。','',
        f'训练日志累计计费主矩阵 {workloads/1e12:,.2f} TFLOPs，含 {sum(int(a["steps"]) for a in tune):,} 次更新。实际开销另含预处理、控制策略、评分、校验和同步。GPU 利用率采样平均 {v["gpu_utilization"]["mean"]:.1f}%，中位数 {v["gpu_utilization"]["median"]:.1f}%，整卡峰值采样显存 {v["gpu_MiB"]["max"]:.0f} MiB。系统 CPU 采样均值 {v["host_cpu"]["mean"]:.1f}%，按可见 CPU 计。并发吞吐变化不能作为算法节省。正式 CPU 计时按原串行方案另做。','',
        '## 回传与审计','',
        io_note,'',
        f'已核验 2,855 个冻结文件，共 1,013,137,643 字节。主通道每轮约 1.5 秒扫描，结果与回执配对后核对编号、配置、种子、大小、SHA-256 和压缩文件校验码。云端每组另用冻结验证器检查策略、计费及记录。共享盘曾短暂停顿，保留原始资源曲线。主通道回执与本地到达时间差的中位数为 {v["arrival_delay_s_vs_receipt"]["median"]:.2f} 秒，95 分位为 {check["seconds_to_local_p95"]:.2f} 秒，最大为 {v["arrival_delay_s_vs_receipt"]["max"]:.2f} 秒。两台机器时钟会影响该差值。','',
        f'增设临时盘直传后，{obs}。该通道按文件修改时间推算回传中位数约 {D["median_s"]:.2f} 秒，最大约 {D["max_s"]:.2f} 秒。另有 {check["direct_receipts"]["copied"]} 份实验回执或阶段材料经临时盘单独回传，保留原有主通道收发台账。多份副本仅计一次。'+(f'停算后已对云端封存清单的全部 {check["sealed_files"]:,} 个文件逐项核对，共 {check["sealed_bytes"]:,} 字节。' if final else '快照不代表最终封存。'),'',
        '## 剩余工作和费用情景','',
        f'按原计数还剩 {low:,}–{high:,} 个计算单元，含 {rem} 组开发和 {conf} 组独立训练。还需完成尚未出具回执的留出评分、梯度统计及独立串行计时，后者包括 52 + 204 组训练、24 组校准以及两套目录计时。选参、统计推断和报告另计。','',
        f'按短测训练与评分吞吐量，后续并行训练和评估约 {hp:.2f} 小时。沿用原有 10%–30% 额外开销和其他任务 3–7.5 小时的粗估，合计约 {hlow:.1f}–{hhigh:.1f} 小时，按同一费率为 {1.87*hlow:.2f}–{1.87*hhigh:.2f} 元。串行项尚未在本机型完整实测，这不是报价或耗时保证。未自动续费。','',
        '[核验摘要](verification.json) · [剩余工作](remaining.json) · [逐次硬件和开销记录](gpu_fits.csv) · [原始数据]('+root+'new/frontier/) · [一致性明细]('+root+'check1/parity.json) · [并发短测]('+root+'check1/picked.json) · [资源曲线数据]('+root+'resources.jsonl) · [收发台账](../../returns/'+tag+'/mirror.jsonl)','']
    atomic(out/'REPORT.md','\n'.join(lines_out).encode('utf8'))
    print('Report',out/'REPORT.md')
if __name__=='__main__':report(Path(sys.argv[1]).resolve())

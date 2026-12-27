"""The numerical report is regenerated without changing any raw record or model."""
from archive import *
from evidence import *
from summary_tables import aggregates
from plots import ZH,DOM,COST
from statistics import mean,median
def pct(x,n=2):
    return '—' if x is None else f'{x:.{n}%}'
def row(*v):return '| '+' | '.join(map(str,v))+' |'
def head(*v):return [row(*v),row(*['---']+['---:']*(len(v)-1))]
def write(out,result):
    audit,pts,net,edges,grads,tests,diag=result
    Ls=sorted(audit['levels'])
    details,tab,trials,corpus,perf,rate=aggregates(out,Ls,pts,net,grads,diag)
    point={(p['domain'],p['L'],p['tag'],p['arm']):p for p in pts}
    scores={(q['domain'],q['L'],q['cost'],q['margin']):q for q in net}
    def at(d,L,a='joint',tag='F100'):return point[d,L,tag,a]
    def gt(d,L,kind,field):
        return mean(q[field] for q in grads if q['L']==L and q['domain']==d and q['arm']=='joint' and q['kind']==kind)
    def cls(x):
        return next((pct(u,0) for u in MARGINS if x<=u),'未证实')
    def interval(r,mid,low,high):
        return f'{pct(r[mid])} [{pct(r[low])}, {pct(r[high])}]'
    p=[ '# Context Length Scaling · 结果表','',
        '配合 [研究报告](../REPORT.md)、[图表](index.html)、[预冻结方案](../PROTOCOL.md) 与 [数学推导](../THEORY.md) 阅读。原始数值见同目录 CSV，绝对路径不参与复现。','',
        '## 一、样本和设备','',
        f"共 {audit['jobs']:,} 个已核验单元。单模型 61,920 个参数。两组真实长度各占目标的一半。每个面板都有 2,048 条训练候选、16 条开发序列、32 条固定留出序列和 8 条诊断序列。自然文本按书留出，合成任务按独立随机流留出。每次训练从头开始。峰值按设备报告分配量计，不把预留显存当成活动张量。",'',
        *head('最大窗口','每法种子','调参','独立训练','梯度','调参进程','计时进程','确认耗时 / 分','训练峰值 GiB','预留峰值 GiB')]
    for L in Ls:
        z=audit['levels'][L]
        workers=parse(OUT/'design'/f'{L}.json')['workers']
        v=[r for r in perf if r['L']==L]
        p.append(row(L,z['seeds'],z['dev'],z['test'],z['grad'],workers,1,
            f"{(z['last']-z['first'])/60:.2f}",f"{max(a['peak_MiB'] for a in v)/1024:.2f}",f"{max(a['reserve_MiB'] for a in v)/1024:.2f}"))
    p+=['','### 小规模性能探测','',
        '吞吐单位为每秒完成的短探测任务数，包含短训练和仅用训练输入的评分。每种并发只有一个配对探测块，用于调度，不支持跨档推理加速倍数。破折号表示资源预检未通过。数值误差为相对二范数，CPU 和 GPU 使用同一种子。','',
        *head('窗口','单进程','2 进程','4 进程','8 进程','梯度误差','校正梯度误差','首次更新误差')]
    for L in Ls:
        z={r['count']:r for r in tab if r['L']==L}
        p.append(row(L,*[f"{z[j]['trial_per_sec']:.3f}" if not z[j]['skipped'] else '—' for j in [1,2,4,8]],
                      *[f"{z[1]['error_'+k]:.3g}" for k in ['gradient','rr_gradient','update']]))
    p+=['','## 二、同上限质量和付费长度','',
        'F100 的比较对象由开发集提前确定。D 是最差相对退化。PPL 均使用平均交叉熵的指数。准确率表内为算术均值，D 内为配对几何比值。最窄通过阈值要求同步上界也达标。误差带与固定留出面板、调参选择、设备及随机种子设计有关。','']
    for dom in DOMAINS:
        p+=['### '+DOM[dom],'',*head('L','锚点','联合 PPL','锚点 PPL','最长 PPL','末段 PPL','联合准确率','锚点准确率','联合 D [下, 上]','最窄通过阈值')]
        for L in Ls:
            a=at(dom,L);ref=a['reference'];b=at(dom,L,ref)
            p.append(row(L,ZH[ref],*[f'{v:.3f}' for v in [a['ppl'],b['ppl'],a['long_ppl'],a['tail_ppl']]],
                         pct(a['accuracy']),pct(b['accuracy']),interval(a,'D','D_lo','D_hi'),cls(a['D_hi'])))
        p+=['','读入长度和成本均为联合校正的种子均值。平均抽取长度受根提议改变，原始目标不变。整条完成率包含短组。长组完整率的分母为全部抽取。','',
            *head('L','目标平均长度','平均抽取长度','平均实际读入','整条完成率','长组完整率','已付词元','实际/上限','稠密 GF','有效三角 GF')]
        for L in Ls:
            a=at(dom,L)
            p.append(row(L,3*L//4,round(a['mean_true']),round(a['mean_paid']),pct(a['p_full']),pct(a['long_complete']),
                    f"{a['tokens']:,.0f}",pct(a['charged_fraction']),f"{a['flops']/1e9:.2f}",f"{a['causal_flops']/1e9:.2f}"))
        p+=['','下表取共同词元上限 T100，按完整更新停止，未对实际支出作线性换算。跨长度的 Tshared 为共同 73,728 个字节词元上限。','',
             *head('L','联合 PPL','缩批 PPL','固定 PPL','长度优化 PPL','联合实际词元','Tshared 联合 PPL','Tshared 固定 PPL')]
        for L in Ls:
            p.append(row(L,*[f"{at(dom,L,a,'T100')['ppl']:.3f}" for a in ('joint','thin','fixed','length')],
                            f"{at(dom,L,'joint','T100')['tokens']:,.0f}",
                            *[f"{at(dom,L,a,'Tshared')['ppl']:.3f}" for a in ('joint','fixed')]))
        p+=['','联合方案实测训练时间包括建立模型、调度、数据输入与优化器。额外占比为历史校准、代理计算和抽样用时占训练时间的比例，输入提交另列。CUDA 事件记录同一步的跨度，含部分主机间隙，不能与墙钟相加。','',
            *head('L','训练秒','CUDA 事件秒','已付词元/秒','拟合毫秒','代理毫秒','抽样毫秒','输入提交毫秒','额外占比')]
        for L in Ls:
            r=at(dom,L)
            p.append(row(L,f"{r['train_total']:.3f}",f"{r['cuda_span']:.3f}",f"{r['tokens_sec']:,.0f}",
                      *[f'{1000*r[k]:.1f}' for k in ['calibration','proxy_seconds','sampling','input_cpu_submit']],pct(r['extra_share'])))
        p+=['']
    p+=['### 真实历史使用','',
        '删除历史后的交叉熵减完整上下文交叉熵。正值表示提供前文有帮助。合成查询与写入相隔至少 t/2。合成序列中位置及格式也能预测，只有查询值命中率能直接反映本任务的精确回忆。猜值基准为 6.25%。','',
        *head('L','原文末段 ΔCE','长组线索距离范围','查询 PPL','查询命中率','去历史命中率','查询 ΔCE')]
    for L in Ls:
        a=at('book',L);b=at('keys',L)
        c=next(r for r in corpus if r['domain']=='keys' and r['effective']==L and r['L']==L and r['split']=='test')
        p.append(row(L,f"{a['tail_ablation_delta']:+.5f}",f"{c['min_delay']}–{c['max_delay']}",
            f"{b['query_ppl']:.3f}",pct(b['query_acc'],3),pct(b['dropped_query_acc'],3),f"{b['query_ablation_delta']:+.5f}"))
    p+=['','## 三、同质量成本','',
        '每档以开发集选定的非联合方案在 F100 的测试质量为锚点。每个候选使用锁定的配置，分母再从所有非联合方法、八个预算快照的合格点中取最低费用。S 为 1 减去联合与对照费用之比。负值表示联合方案更贵。未达标表示观测网格没有合格的联合点。区间缺口表示无法给出该界，不能据此解释为零。费用带和质量带覆盖所有选择。','']
    for dom in DOMAINS:
        p+=['### '+DOM[dom],'',*head('L','容忍度','联合秒','最低对照秒','对照','时间 S [下, 上]','主矩阵 S','词元 S','预算上限 S')]
        for L in Ls:
            for m in MARGINS:
                s=scores[dom,L,'train_total',m]
                p.append(row(L,pct(m,0),f"{s['joint']:.3f}" if s['joint'] is not None else '未达标',f"{s['baseline']:.3f}",
                    ZH[s['baseline_arm']]+' '+s['baseline_tag'],interval(s,'S','S_lo','S_hi'),
                    *[pct(scores[dom,L,k,m]['S']) for k in ('flops','tokens','budget')]))
        p+=['']
    p+=['详见 [全部费用与区间](savings.csv)、[离散 Pareto 表](pareto.csv) 和 [所有方法、所有快照](points.csv)。主矩阵和时间可能取到不同对照。','',
       '## 四、交互与反转','',
       '核心长度 512–4096。以联合减去对照的平均交叉熵差为响应，回归到 log₂ L。负斜率表示相对质量改善。每对照另有三个相邻差，共 32 个检验，Holm 调整后与 0.01 比较。其余长度不参与这一组检验。选择锚点跨档可能改变。','',
       *head('面板','对照','每加倍 ΔCE 差','标准误','原始 p','Holm p','通过')]
    for q in tests:
        if q['contrast']!='slope':continue
        p.append(row(DOM[q['domain']],ZH.get(q['other'],'开发锚点'),
            *[f"{q[k]:.6g}" for k in ['effect','se','p','holm']],'是' if q['reject'] else '否'))
    p+=['','### 梯度层面的可预测性','',
       '两个预先指定种子在同一点枚举，表中取均值，未做总体显著性检验。前两项为联合相对缩批的费用乘更新 MSE，小于 1 较好。方向误差为单次抽取的 1−cos。阈值与 R/V 针对最长组单独检验假设的半程延续决策，不等同于八块联合实际策略。','',
       *head('面板','L','真梯度比','代理比','偏差范数','方差迹','方向误差','半程阈值','历史 R/V','诊断最小 R/V')]
    for dom in DOMAINS:
        for L in Ls:
            v=[z for z in diag if z['L']==L and z['t']==L and z['domain']==dom and z['kind']=='exact']
            p.append(row(DOM[dom],L,*[f"{gt(dom,L,k,'relative_work_mse'):.4f}" for k in ('exact','proxy')],
                *[f"{gt(dom,L,'exact',k):.4g}" for k in ('bias_norm','variance','directional_error')],
                f"{v[0]['threshold']:.4f}",*[f"{mean(r['R_over_V'] for r in v if r['prediction']==m):.4f}" for m in ['history','diagnostic_oracle']]))
    p+=['','## 五、资源、交付与边界','',
       f"从本阶段首次资源门放行至最后一次计算完成，经过 {rate['elapsed_hours']:.3f} 小时，按 1.87 元/时折算约 {rate['price_cny']:.2f} 元。此为实例运行区间估算，包含调度、调参与验证，不含此前项目的计时、随后归档或控制台释放前的等待。未查询账户账单。",
       f"本地收到 {rate['npz']:,} 个结果文件，传输延迟中位 {rate['median']:.2f} 秒，P95 为 {rate['p95']:.2f} 秒，最长 {rate['max']:.2f} 秒。传输日志异常条数 {len(rate['errors'])}。失败文件 {audit['failures']} 个。已完成任务以散列锁定，不把同一候选的多个快照计为不同训练。",
       '分析以固定语料和训练种子为条件。小样本 t 带依赖近似，端点选择按预先方案作保守校正。有限预算网格可能漏掉方法在网格之间的局部优势。单卡 wall time 受设备、驱动、内核、主机调度、同步和计时边界影响，不能线性换算到多卡、生产训练或经济回报。','',
       '## 数据入口','',
       '- [逐种子原始指标](seeds.csv)、[逐方法汇总](points.csv)、[联合相对各法的同上限变化](joint_vs.csv)、[交互检验](interaction.csv)',
       '- [同点梯度](gradient_checks.csv)、[两段边界](reversal.csv)、[用时分解](overhead.csv)、[数据与真实距离](data.csv)',
       '- [性能和误差](performance.csv)、[开发全部配置](development.csv)、[哈希与配对审核](checks.json)、[传输时间](transport.json)']
    atom(out/'TABLES.md',('\n'.join(p)+'\n').encode())
    return rate

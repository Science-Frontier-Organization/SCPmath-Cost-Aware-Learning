# 资源依赖与计时边界

本文件只约束新任务的准入。旧项目的阶段顺序、亲和性、单线程参数、种子、运行条件和数据均保留。依据为本地 cloud_migration/project/frontier 冻结副本、featurize/pipeline.py、fpost.py、postkeeper.py、pending_tasks.json、实际阶段回执和进程表。旧目录名只标识输入来源。执行环境为现有 Featurize 单实例。

## 2026-12-27 北京时间首轮核对

已回传 408 份独立训练、校准前向、校准统计量、scatter、52 份 time64。01:35:32 时 time512 已见 49 份，进程表显示 mm26post 的单个计时子进程约占一核。每个实验以文件散列和回执为准，运行中计数不是最终验收。记录的处理器为 EPYC 9354，PyTorch 2.2.2+cu121，NumPy 1.26.4，单计算线程，旧任务原亲和性为 0 至 15，申请配额按 14 核上限。截止线来自原 deadline，2026-12-28 07:44 +08，按用户报告的余额时长已扣除至少 1 小时。无余额查询接口，不能视为实时余额。

| 任务 | 类别 | 对代码与协议的核对 |
|---|---|---|
| time64 | A，完成 | engine.py 61–87、111–170 直接把调度、代理和优化器计入时间并打乱顺序。净收益与计时约定第 5 条规定串行分析。 |
| time512 | A | marginal_train.py 60–72、98–127 在每个计时种子内混合 17 组并预热。causal_train.py 45–95 计真实长度分组、规划、代理梯度及优化器。effects_train.py 18–22 另计调整。12×17，禁止在方法之间插入新工作。 |
| timecal | A | cal_time.py 27–72、90–139 真实冷执行、重放和额外概率变换都有时钟。置信度校准计时细则 5–6 要求无其他数值作业，12 次成对顺序固定。 |
| catalog_tune | A | catalog_execute.py 87–126、185–216 用实测秒数独立挑选两类实现，各 2 种子 × 6 布局。目录计时约定 5–8 要求无其他本研究数值作业。 |
| catalog_census | A，内嵌 | catalog_execute.py 230–235 在 runs 内使用同一 execute(...,validate=True) 计时，生成 census.npz。它为两个目录的误差比较提供同一全量梯度。只计一次，禁止拆出、复算或并跑。 |
| catalog_pairs | A | 同文件 217–249 先检查开发锁再按种子随机交错。完整梯度结果与计时均进入报告，按去重后的布局确定实际数目。 |
| prior_tune / prior_pairs | A | prior_execute.py 2–3、105–156、168 复用上述计时器，按秒选布局，读取已有 census。先验目录计时约定 6 规定独立单进程单线程。 |
| lm/base/effects/marginal_report、4 项 net、cal_report、quota_report、两个目录 report、cal_timing_report | B | summary、net_evidence.run、cal_report.report、quota_report.run、catalog_times.report、prior_times.report 与 cal_time.report 消费原始读数做数值复核、重抽和同时区间。进度秒表不作为比较费用。仅允许与不作正式计时的新 GPU 数值作业交叠。 |
| audit_lm_time 及 6 项 confirm/time 文件审计、清点、封存、回传 | C | 读取锁、数组、回执和已记录时间。审计不会再调用训练入口，time 参数选择已有文件。封存时需要旧项目四把锁，新项目单独存储。 |
| 已完成的 tune512、confirm512、校准前向、scatter，新增长上下文训练和验证 | D | 已完成任务绝不投递。新研究独立建档，GPU 首先做 CPU 对照，再仅在训练分区探测吞吐。涉及正式墙钟的阶段升级为 A。 |

## 调度决策

1. 七项计时回执必须都已提交，核对同机同线程、验证门与共有 census，再确认计时子进程已退出。等待时不导入 GPU 框架、不计量 GPU、不跑探针。只维持既有回传与低频状态读取。即便绑核，缓存、共享带宽、主频、PCIe 和系统调度仍可能改变选择与推断。
2. B/C 窗口允许独立的新研究数据准备、CPU 对照、CUDA 一致性及非正式性能探测。新工作使用限定亲和性、单线程、零 DataLoader 子进程，按可用内存、设备空闲和截止线准入。旧程序已固定的亲和性不改。若资源条件存疑则等待。正式单卡时钟需旧项目结束、封存成功，且无其他研究计算进程。
3. 不将并发训练、计时训练、CPU 和 CUDA 混在同一速度样本中。GPU 时间比较记录控制器端启动、初始化、训练、研究性验证及落盘边界。任何断点重启记录新段，跨段不拼成单次严格计时。
4. 同步采用只读通道、临时文件、哈希核验后原子提交，出现冲突保留证据并停止。启动前按最新回执核对，禁止复投已核验单元。所有新输出仅属于 Context Length Scaling。

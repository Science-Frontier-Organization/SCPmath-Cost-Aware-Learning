# Context Length Scaling

请先看 [研究报告](REPORT.md)、[一页图](findings/overview.svg)、[交互图表](findings/index.html)和[全部区间](findings/TABLES.md)。主表覆盖六档。core_512_4096 是前四档先行分析的只读留档。最后一档按探测选择 12 个种子，重现实验时单独传入 --n 12。

完整包解压后，在本目录运行 `python -B release.py verify 压缩包路径` 可只读核对 ZIP 和全部索引。正式结果以 results/sealed.json 为准。analysis/receipt_audit.json 为双端回传核对资料。findings 的静态图可直接打开，离线交互入口需保留同目录 SVG。

此目录独立于先前的 408 次微型 Transformer 确认。先读 [比较方案](PROTOCOL.md)、[调度审查](SCHEDULING.md)、[数据来源](SOURCES.md) 和 [数学推导](THEORY.md)。结果以本目录 results 的封存版本为准。其他窗口的首轮与续跑包不需要放在此目录内。

## 已有结果的复核

Python 3.11 或 3.12 与 NumPy 即可在本地做只读审计。数据分析使用 Python 3.12.16、NumPy 2.3.5。原训练机使用官方 PyTorch 2 镜像中的 Python 3.11.8、PyTorch 2.2.2+cu121、NumPy 1.26.4、RTX 4090。模型与运行时不用第三方下载的权重。

- 在解开的目录运行 `python -B reproduce.py verify`。核对封存散列、输入、种子顺序、所选配置、完整轨迹、实际消费、原始指标、严格计时无重叠及端点法与方差公式的一致性。此入口不使用 GPU。
- 用 `python -B reproduce.py analyze 独立输出目录` 从已保存的原始数组重建所有统计表和图。目的目录须为新路径。HTML、SVG 和 CSV 离线可读，不需要服务器。程序不会调用训练，不下载语料，不更新封存记录。
- 每个 npz 使用 allow_pickle=False。meta 是 UTF-8 JSON 字节，params 是 F100 时按 named_parameters 顺序展平的完整 FP32 权重。rows_步号 是两组 × 样本数 × 指标。基础列依次为整体 CE、命中率、末段 CE、末段命中率。合成面板再加两列远端回答。主快照附去历史的末段结果及合成面板的远端结果。grad 中保存完整分块参数梯度和偏移梯度。
- trace 按更新记录墙钟、抽样、校准、偏移代理、输入提交、CUDA 事件跨度以及各次抽取的组、保留块数、候选编号。policy 快照用 rule 表示。每个输出均有独立 json 收据，完整性链由 frozen、design、selection、complete、sealed 各级索引连接。transfers.jsonl 记录每次下载完成、定期复核与连接状态。
- 原始电子书和全部生成算法已包含。使用 NumPy 1.26.4 的 design.build 可从固定种子重建任一数据面板，逐组字节散列和自然端点见每个结果的 train_meta、eval_meta。分析无需重建候选。Python 中的词元是字节，不能同其他分词器换算。

## 独立重复实验

当前实例已执行的任务不再投递。下面的入口仅供将来在明确授权的独立机器上复现。Linux 上使用与原机相同的 CUDA 栈，单卡可见，设定 CTX_STANDALONE=yes、带时区的 CTX_LIMIT、安全余量、全新的 CTX_OUT 与 CTX_BACKUP 绝对目录。保留目录中的冻结输入。离线复核时取消这些环境变量。独立运行需要完整 GPU，不要与其他计时任务重叠。可用 python -B driver.py probe 后跟所需长度探测性能，再运行 python -B driver.py run 后跟已验证的长度和 --K 192 --n 24。按从小到大次序进入，先前档位须完成。实际配置以 results/design/*.json 为准。命令 seal 后跟已完成的所有长度生成最终索引。已有封存拒绝调度。若在一次运行中断开，保留两份目录，重启相同的 run 参数，已验证的任务会跳过。最小恢复单元是一次独立训练，未完成的单元不能复用部分秒表。

原机上 cloud.sh、admit.py 和 relay.py 只负责放行、串并行转换和回收。relay.py 引用原项目 SSH 控制器，已归档在原项目包，独立数据复现不依赖登录和任何外部服务。admit.py 在旧项目非计时汇总期间仅调用冻结的 512 开发入口。主控制器等待旧项目封存后才允许独立计时。精度和对照计划均由 frozen.json 按字节锁定。失败记录、未达标、无收益和不可判定条目同样保留。控制器不会开关实例或修改计费设置。

# 实验结果完整性校验清单

**原则**　原始文件只读。清单只记已有字节，空目录和预留位置不算任务。训练质量、时间和理论证书的证据等级分别判断。任何核验失败都应保留现场。以下勾选状态只对应本次本地交付。

## 一、迁移前证据

- [x] [停排清单](local_audit/drain.json)与[退出凭据](local_audit/exit.json)相符。10 个作业返回 0，清理的 253 个临时空目录全部没有作为结果计数。
- [x] [前序档案指纹](../frontier/audit/prior_sha256.json)核对 2,352 项。完整包的 history/legacy 对应其中 2,351 项。论文原件留本机，大小 617,980 字节，SHA-256 为 78efa80874b0ac3f5cef1622c54b4ab25b7e71c63250a8e1de3b64539be66236。
- [x] [主结果清单](completed_tasks.json)覆盖 2,297 个文件，保存实验编号、相对路径、字节数、摘要、任务类型、原设置或引用、种子及核验范围。64 位置开发及确认有冻结回放记录，512 的完成项是迁移前结构核验，校准按充分统计及解析矩复核。后续仍须执行原 512 全轨迹审计。
- [x] [待办清单](pending_tasks.json)有 1,045 个待调参明确任务和 72 组按种子/轨道分配的 408 个待解确认位。开发总数 2,160 = 1,115 + 1,045。没有把同一方法别名重复计入独立确认。
- [x] 训练的种子、超参数、费用、每次更新及各评估点的原始数据保留在 NPZ 中。只对原代码实际保存的模型状态提供恢复。没有杜撰每个测量点的模型检查点。
- [x] [失败诊断](local_audit/diagnostic_tracebacks.csv)保留 15 份有异常的旧日志及其散列。冻结规则不因正负结果或旧版本错误而修改。第一次和复核后的数学证书均保留。
- [x] [运行目录清单](project_manifest.json)覆盖 2,855 个文件、1,013,137,643 字节。每项按相对于 project 的路径给出字节数和 SHA-256。原数据划分、协议、已完成模型与校准结果均逐项核对。处理未见分区只做复制和文件散列，不做评分、采样或据其调整任何规则。
- [x] [13 项离线检查](local_audit/validation.json)、[六份 Shell 语法检查](local_audit/shell_check.json)和[原始代码清点](local_audit/code_audit.csv)通过。首轮文件测试保留在 [validation_prelock.json](local_audit/validation_prelock.json)。Windows 沙箱内 Git Bash 初始化曾被阻止，后续获准仅执行 bash -n。生成本地学习率证据时，Windows 不允许以硬链接提交临时文件，改为同卷不覆盖重命名并再次核验。以上未改写研究结果。
- [x] [原有证书第二次核验](../frontier/audit/second-verification/match.json)覆盖五个原检查器、23 个输出。除计时字段外一致。推导范围以[数学勘误](../frontier/docs/38_严格性审查.md)为准。

| 可独立复核的清单 | SHA-256 |
|---|---|
| project_manifest.json | 0e28e3a34b770a52846fca0e150d64b58b956e27d969558e3c1cfd6383163934 |
| completed_tasks.json | 4fe05d53cbac9df6b68a5a6dfb92fed5911e894bb79f45094340988b150b26d2 |
| pending_tasks.json | 7a23fb99ac3cc3884fb7307b80db5f9dfbf8424ab8260181ad9c8a4d4a728136 |
| local_audit/cpu_first_steps.json | cee6a8694e9e60cc2ed628ac15c8092ae7907449fa4ae9a31d422046446f6117 |
| local_audit/windows_rates.json | 810ccc903d1f75db432d769443207675fd4fabbf742f837b7f7484378881d77e |

## 二、压缩包验收

本地两份 ZIP 的外部摘要位于同目录下与之同名的 .sha256 文件。最终验收表为 release_verification.json。每份 ZIP 内另有 SHA256SUMS.json。文件摘要能发现传输损坏，来源真实性需要受信任的交付渠道。

在安装依赖之前可执行下列命令。完整包很大，只对需要的包做鉴别。不要把两个包先后解压至同一目录。

~~~bash
python3.12 -B archive.py cloud_migration_runtime.zip --release
python3.12 -B archive.py cloud_migration_full.zip --release
~~~

解压后从包根目录核对运行树。第二条需要安装完成的依赖。第三条只检查文件及控制路径。第四条还会验证绑定、原始协议、校准锁、解释器可见硬件和历史表头，不运行模型。

~~~bash
python3.12 -B verify.py
.venv/bin/python -B verify.py --protocols
python3.12 -B selftest_offline.py
.venv/bin/python -B validate_delivery.py
~~~

完整包附加 4,447 个冷存成员。包括 project/frontier/results 内的其他 2,092 个结果文件、7,507,642,368 字节的原始 causal_blocks.f32 缓存、history/legacy 原项目以及三个旧系统工具文本副本。运行包不含这些额外文件。重作清单时应把输出写到新目录。创建运行快照和全量档案的维护工具依赖本地原工程及其历史清单，云端续算无需执行它们。外部 PDF、第三方临时安装缓存及原 Windows 依赖不属于可迁移运行环境。

## 三、必须在授权后的目标机器完成

- [ ] 确认区域支持目标 GPU，驱动和 CUDA 轮子支持该卡的计算能力。以实际显存、CPU 配额、磁盘和系统内存决定进程数。预留输出、归档和临时文件空间。
- [ ] 在独立环境安装固定直接依赖，保存 pip freeze --all、驱动、GPU 型号、设备编号、算力架构、系统、数学库和解释器信息。不得把本机 CPU 包当作 CUDA 验证。
- [ ] 使用原始种子核对 15 个配置类别的抽样、系数、收费、学习率、logits、梯度、AdamW 及冻结模型的离散判定。检查每卡 probes/ 中的所有误差记录、峰值显存和并发短测。阈值见 [parity.py](parity.py)。所有卡通过且输入未漂移才可签发 parity.json。短测不能证明完整轨迹恒等。
- [ ] 同一份部署只允许一个运行标记接管正式清单。在 runs 下持久保存 formal-assignment.json 及各阶段回执。不得重新解压并启动另一份未同步进度的正式队列。
- [ ] 核对 1,045 个新增开发文件及其历史对应，全部 512 选择锁与原校准锁一致后才能打开 test2。未通过时禁止删除锁、修改留出、重挑参考，或使用现有结果推断新种子的结果。
- [ ] 原始 CPU 初始评分与首最大值实现逐元素一致，复核 17 个去重配置 × 24 个确认种子 × 15 个检查点。校准和目录复核共享 test2，不能将三项视作三个独立留出集。
- [ ] 正式计时同型号、同机、无并行研究计算。原跨阶段工作时长仅作投入记录。用 platforms.csv 及原 stage=time 结果分开报告，不直接计算 CPU/GPU 的训练方法优劣。
- [ ] 左右两端的链式证据包括输入清单、任务回执、审计、结果归档、成员散列和完整的远端回读。任何一步失败均禁止自动停机。收到 stop 请求成功回执后，仍需核实实例已经停止及剩余计费资源。

## 四、恢复和审计路径

每个 run 都有独立 workspace。原输入复制后按摘要重新计算，正式文件写入原协议相对位置。每个训练在原始 NPZ 完整落盘、冻结校验器通过后才写 fits/ 下的收据。每个阶段保存新增文件列表和散列。重启时重新核对所有已提交文件。已存在的完整训练不重复执行，异常中断留下的 .part 文件和未提交的聚合记录移到 quarantine。已完成文件破损、身份漂移、留出记录不完整等异常必须先调查。

归档在 exports/<tag>/results.zip。它包含新增实验数据、输入指纹、程序、版本、设备和错误记录，原始项目输入由原运行包提供。回收至 received/<tag>/，只允许写入不存在的目标，不影响原研究目录。授权前不存在真实的云端回执或训练结果。

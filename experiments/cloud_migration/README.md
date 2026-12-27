# 随机截断与残差校正 · Google Cloud 迁移交接

**封存于 2026-12-26。默认暂停。** 本目录不包含凭证，没有创建实例、配置项目、上传数据或消耗云端额度。离线检查和实际运行严格分开。现有结果路径与 SHA-256 逐项固定，正式执行只能在显式授权且身份一致的 Linux Compute Engine 客体上进行。

[迁移报告、成本与风险](MIGRATION_REPORT.md) · [完整性清单](INTEGRITY.md) · [数学阶段报告](../frontier/README.md) · [待办](pending_tasks.json) · [完成](completed_tasks.json) · [离线检查结果](local_audit/validation.json)

## 怎么选包

| 文件 | 用途 |
|---|---|
| cloud_migration_runtime.zip | 续算首选。包含原协议、续算数据、2,297 份已完成主结果、选型锁、校准充分统计、参考模型与历史摘要。部分研究章节链接到冷存档中的大表 |
| cloud_migration_full.zip | 完整本地备份。另含 2,092 份本阶段结果、历史工程的 2,351 份文件、246 份历史模型状态、大型中间缓存及三个旧系统工具的文本副本。默认上传脚本不接收这个包 |
| 同名 .sha256、release_verification.json | ZIP 的外部摘要与生成后核验记录。ZIP 内有包含大小与摘要的 SHA256SUMS.json |

只解压其中一个到空目录。两个包均含同名顶层目录。完整包包含原研究材料和本地路径痕迹，应按私有数据保管。原论文 PDF、参考文献下载缓存、系统二进制依赖和任何账号资料均不随包传输。论文指纹随原清单保留。

## 离线检查

在解压前核验下载的摘要。解压后所有命令从 cloud_migration 运行。Python 3.12 下的默认计划和文件校验只使用标准库。

~~~bash
sha256sum -c cloud_migration_runtime.zip.sha256
unzip -q cloud_migration_runtime.zip
cd cloud_migration
python3.12 -B verify.py
python3.12 -B selftest_offline.py
bash run_pending.sh
bash sync.sh
bash stop_instance.sh
~~~

这些命令不会开始正式任务。原代码用断言审计，禁止 Python -O。不要在 Windows 检出工具中为冻结脚本转换换行。不要运行 project/frontier 内的实验入口来代替调度器。默认入口不会调用 Google API。

## 以下操作只供获得授权后使用

下列命令是将来操作参考，没有在本机执行。须先确认允许上传的语料、权重与研究记录，确认云项目、可用区、已有专用存储前缀、实例、付费上限和是否允许停止实例。独立机器应使用专用持久磁盘。建议保留 100 GiB，避免选用随实例消失的临时目录。依赖 Python 3.12、venv、Bash、unzip 和支持所选 GPU 的 NVIDIA 驱动。仅同步及停机需要已有登录权限的 Google Cloud CLI。脚本不管理项目、IAM、配额、驱动或服务账号。

### 一、可选的数据同步

若使用受控离线拷贝，可跳过 GCS 传输。上传会对云端对象再次下载校验。使用已有的私有存储桶和全新前缀。请勿提交私钥、令牌或个人凭证。只在授权的传输环境中设置以下变量，文字占位符须先替换。

~~~bash
export GCE_PROJECT='<project-id>'
export GCS_PREFIX='gs://<private-bucket>/<new-prefix>'
export ALLOW_GCS_UPLOAD=YES ALLOW_GCS_READ=YES
bash sync.sh upload-package --execute
~~~

上传入口只接受当前目录中的运行包和对应摘要。对象放在前缀下 input/。使用 gcloud storage cp --no-clobber，已存在而摘要不符就停止。云端可由已授权的管理员将这两个对象下载至空目录，先验摘要再解压。已有传输工具副本时也可用 bash sync.sh download-package --execute，结果在 received/package/。脚本无删除、镜像覆盖或公开分享操作。

### 二、在已授权的 VM 配置环境

~~~bash
bash setup.sh --install cuda
source ./environment.sh
"$PY" -B hardware.py
"$PY" -B verify.py --protocols
export GCE_PROJECT='<project-id>'
export GCE_ZONE='<zone>'
export GCE_INSTANCE='<instance-name>'
export ALLOW_GCE_EXECUTION=YES
~~~

setup.sh 使用虚拟环境，安装固定版本的 [PyTorch CUDA 13.2](https://download.pytorch.org/whl/cu132/torch/)、[NumPy](https://pypi.org/project/numpy/2.3.5/) 和 [SentencePiece](https://pypi.org/project/sentencepiece/0.2.3/)，保存传递依赖的实际版本。Linux x86_64、glibc ≥ 2.28、CPython 3.12。建议使用已验证支持 CUDA 13.2 的驱动，可参考 [NVIDIA 的 CUDA 13.2 GA 驱动表](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)。裸运行 bash setup.sh 只显示说明。若获准仅在云端 CPU 续算，须另用干净目录、安装参数 cpu 和后续 --backend cpu。任何 GPU 失败都不会自动改走 CPU。

### 三、先校验后续算

~~~bash
source ./environment.sh
"$PY" -B benchmark_gpu.py
"$PY" -B benchmark_gpu.py --execute --tag l4s2 --slots 2 --backend cuda
"$PY" -B estimate.py --gate runs/l4s2/parity.json --usd-hour 0.853624312
~~~

第一条 Python 命令只读取硬件。第二条仅在获准的 Linux GCE 客体执行 TRAIN 分区上的迁移算术核验和短吞吐测量。支持限定 CUDA_VISIBLE_DEVICES，必须在所有入口保持一致。每个可见 GPU 由一个进程执行全套核验，随后每个槽位启动一个进程对齐短测。若需比较 1、2、4 个槽位，用不同 tag 保留结果。不要用开发或留出成绩选择硬件。短测不产生正式成绩。检查每次运行 hardware.json、probes/、parity.json、软件版本和显存峰值。失败时检查日志，保持原阈值和精度，勿改通过标记。

### 四、只接续待办

下列占位必须换成批准的实例每小时总价和本次调度的费用软上限。每个 tag 与一组硬件、程序、配置和原始文件绑定。

~~~bash
export RATE_USD='<hourly-rate>'
export LIMIT_USD='<approved-budget>'
bash run_pending.sh --execute --tag l4s2 --usd-hour "$RATE_USD" --max-usd "$LIMIT_USD" --until audit_tune_marginal
~~~

该指令只补开发记录、锁定三个选择并审计。若未传 --allow-holdout，调度器会在 testinit 前暂停。需要完成事先冻结的独立验证且得到授权时，使用相同 tag 接续。

~~~bash
bash run_pending.sh --execute --tag l4s2 --usd-hour "$RATE_USD" --max-usd "$LIMIT_USD" --allow-holdout
~~~

- 并发数为可见卡数乘单卡槽位数。每个槽一个进程，一个训练从头到尾使用同一设备，无跨卡梯度平均。全部 408 个确认任务由三个选型锁解出，校准锁也必须通过。独立确认不读取测试结果决定参数。
- 52、204、24 次正式配对计时及两套目录计时串行执行，保留单工作进程、单线程与原有配对顺序。请在独占 VM 上执行。不要从另一终端同时跑训练。新训练的 GPU 墙钟不能与旧 Windows 时间相加当作同平台加速比。
- 默认失败另试一次，可设 --retries 0 至 3。已验收单次结果不重训。中断后的完整训练文件先执行原始审计。损坏的完整记录、已开封而缺回执的关键留出步骤、协议漂移或硬件变更均阻断自动继续。检查 runs/对应标记/attempts、events、quarantine。不能用新 tag 重跑已完成的正式任务。 
- 用户要求暂停时，在包根目录执行 touch runs/l4s2/STOP。工作进程在领取下一个实验前检查此文件。CPU 聚合与正在运行的单次试验允许完成。恢复时检查停止原因，明确加 --resume-stopped，再使用同一个 tag。未完成的训练按单次实验粒度恢复。原代码没有逐步保存 AdamW 状态。
- 收费计量只近似覆盖调度器活跃期间。--max-usd 触发停排，无法作为硬账单上限，也不会在工作未完成时自动停机。安装、测速、暂停、云盘、网络、停机延迟及意外退出期间另计。请在账单与实例控制台独立监控。GCE Spot 抢占可能来不及收尾，整台 VM 被替换时必须重新检查身份和一致性。不要在不同 VM 间直接拼接正式计时。
- 需要全量结算时运行到最后阶段 cal_timing_report，脚本自动建立 exports/l4s2/results.zip 及摘要。本地输入不重复归档，须保留原迁移包。若仅做阶段性停排，VM 可能继续计费。

### 五、结果回收和停机

全量完成后，以下变量仍须分别获得授权。若已授权并且希望无人值守，在正式启动前设置 AUTO_SYNC_RESULTS=YES 及 STOP_ON_SUCCESS=YES。两项默认关闭。自动停机还要设置 ALLOW_GCE_STOP=YES 以及读写 GCS 权限。手动方式如下。

~~~bash
export GCS_PREFIX='gs://<private-bucket>/<new-prefix>'
export ALLOW_GCS_UPLOAD=YES ALLOW_GCS_READ=YES
bash sync.sh push-results --tag l4s2 --execute
export ALLOW_GCE_STOP=YES
bash stop_instance.sh --tag l4s2 --execute
~~~

停机只针对元数据核对一致的当前 VM。需满足全部阶段、1,453 个续算回执、结果归档、上传记录和远端回读的校验。发起异步 stop 请求后，须在云端独立确认实例已停止。没有删除实例、丢弃本地 SSD 或删除数据的步骤。停机后可能仍有[持久磁盘和其他资源费用](https://docs.cloud.google.com/compute/docs/instances/stop-start-instance)。失败时保持现场并检查收费情况。

在获准接收数据的本机，从包根目录执行以下操作，先核验后解压到独立目录。回收入口仅需读权限。

~~~bash
export GCE_PROJECT='<project-id>'
export GCS_PREFIX='gs://<private-bucket>/<new-prefix>'
export ALLOW_GCS_READ=YES
bash collect.sh --tag l4s2 --execute
python3.12 -B archive.py received/l4s2/results.zip --results-tag l4s2
~~~

不向原始 results/ 覆盖解压。结果归档内的 platforms.csv 按平台和用途区分时间。workspace/frontier/results 下仅含新增输出。配合输入包、parity.json、stages/、fits/ 和 attempts/ 才能完整复核。

### 相关官方接口

- [GCE 元数据查询](https://docs.cloud.google.com/compute/docs/metadata/querying-metadata)及[身份字段](https://docs.cloud.google.com/compute/docs/metadata/predefined-metadata-keys)用于核对项目、区域、实例 ID 和机型。没有读取服务账号令牌。
- [gcloud storage cp](https://docs.cloud.google.com/sdk/gcloud/reference/storage/cp) 与 [storage cat](https://docs.cloud.google.com/sdk/gcloud/reference/storage/cat)用于指定对象的写入和流式校验。
- [gcloud compute instances stop](https://docs.cloud.google.com/sdk/gcloud/reference/compute/instances/stop)用于有条件停机。

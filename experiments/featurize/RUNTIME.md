# 运行、回收与续跑说明

## 终态优先

原项目已于北京时间 2026 年 12 月 27 日 05:05 完成全部确认和计时。先核对封存包 SHA256.json、增量包 index.json 和审计目录 closure.json。正式结果只取增量包 record 的封存版本。滚动回传期间辅助通道对正在生成的大文件有过短暂重连，原始中间版本与最终版本的摘要见 replica_audit.json。原始调参审计的三个回执按 fnext.STAGES 名称存储，审核时核对对应文件和方法。

续跑终态从 bundle.build('r1', True)、integrity2.finish、renewal.write、bundle.pack 和 portable.archive 依次生成。首次窗口的 window_report 与旧的 --final --zip 入口只描述第一窗口。封存包保留正式文件和回传日志，不重复装入各路相同副本。若需在新目录逐项查验，请用下面的只读校验入口。旧恢复步骤只为解释过往部署过程，不再向旧队列提交任务。

只读执行 `python -B featurize/check_release.py 终态压缩包路径`，校验外层、内层索引和正式记录。使用 Python 3.11 或更高版本，不能禁用断言。验收不需要 SSH 和 GPU。

## 实际环境

首台 Featurize 机器使用官方 PyTorch 2 镜像。实测 Ubuntu 22.04.4、Python 3.11.8、PyTorch 2.2.2+cu121、NumPy 1.26.4、驱动 610.57.04、CUDA 12.1。原始数值环境与迁移环境各自保留。Linux 的运行入口显式设置单线程、禁用 TF32、禁用自动混合精度、使用确定性算法和数学注意力实现。已冻结分词数组，不重新分词。未改动预估费用函数、梯度更新、优化器设置、数据、种子、选参和评估标准。

本地只需 Python 3.11 以上和可用的 Paramiko。主通道与直传通道使用系统已经信任的 SSH 主机指纹，不自动接受未知身份。口令只接受交互式隐藏输入。端口按当次控制台提供的值传入。不得把口令写入命令行、配置、研究文件或日志。

## 目录及边界

- 工作根目录为 `~/work/mm26f4`。项目只使用这台授权实例和所属工作目录。临时存储为 `~/mm26scratch`，随虚拟机丢失的风险高。以本机校验通过的回传文件为依据。
- `incoming` 存放带摘要的五份输入。输入中的 `project` 是只读参照。经验证的运行副本放在临时盘的 `project`。输出和锁文件另存到 `record`。跨机器时不依赖任一台机器的盘符。协议表保留原始文字，核验器按相对路径定位源码。
- `record/check1` 保存一致性和并发测试，`record/fits` 与 `record/new` 分别保存核验回执及成果。`record/fast` 是为隔离共享盘等待而切换的工作进程日志。试验文件按名称和摘要去重。训练恢复粒度为单次完整拟合，冻结协议没有逐优化步恢复用的权重。中途断开时，未经核验的文件单独保留，不自动计为完成。
- 历史 Windows 学习率使用原先逐行核实的 binary64 证书。Linux 重算在仅有末位舍入差并满足原审计限制时，使用对应记录的已核参考值。仅用于历史轨迹回放，不影响新训练或评价。
- 原始标量理论、向量估计、训练收敛、质量门槛与实际计费互相区分。未把微型模型的 GPU 吞吐外推为大模型的节省。

## 续时和恢复顺序

只有得到新的实例使用时段和明确到期时间后，才设置新的调度截止时间。切换实例须确认新端口的主机身份。每条任务链只允许一个调度入口。以下指令说明已有研究的恢复方法，不会自动续费或关机。

1. 本地用 `python featurize/connect.py 端口`。开头为感叹号的控制命令在云端工作根执行。先看 `!tmux ls`、`!ls -l record`、`!tail -5 record/io.log`，确认是否还在计算。已有工作根时用 `watch r1` 立即恢复增量拉取，核对新旧摘要。另开本地终端运行 `python featurize/ssd_pull.py 端口` 接收临时盘上的新轨迹。
2. **原目录完整时不要重新上传恢复包**。全新且无记录的工作目录才使用 `pack p00 p01 p02 p03 p04`。待五份均通过校验，逐个使用 `helper 模块名` 发送本目录中的 common、sender、fdevice、fparity、fprobe、frun、stage_inputs、pipeline、fquick、fnext、fpost、compatibility、fseal、recover、recheck。原控制软件用同名文件时会拒绝覆盖不一致的版本。按 `archive.json` 指向的完成版增量包名去掉 .zip 后使用 `pack 增量编号`，再运行 `!python -B recover.py 增量编号`。若没有完整封存，先逐一核对临时盘直传文件、回执与原队列，不直接执行恢复。收齐已验证的结果之后再决定待做清单。
3. 截止时间文件 `deadline` 内容为带时区的 ISO 8601 日期时间。使用新的已授权时间原子更新。控制器不会从上一次到期时间推断已续费。正在运行的 `fquick` 使用本次领取的固定期限，延长时先等它安全交接。需要提前停排时在工作根建立 `record/STOP`，正在运行的单组任务会自然返回。恢复时保留该标记到单独记录目录以备审计。
4. 仍是原机且工作副本完好时沿用已通过的一致性记录。在新虚拟机上先进入工作根，载入 `source ./environment.sh`，执行 `python -B stage_inputs.py` 与 `python -B recheck.py`。可执行文件、数值环境及固定种子检查需要匹配。任何差异单独调查并隔离结果，不能将正式计时跨机合并。
5. 如仍有调参，先用 `tmux new-session -d -s mm26train 'source ./environment.sh; python -B -u frun.py >> record/run.log 2>&1'`。该队列按完整回执逐组跳过已做任务。调参全齐或正在排队时，在独立会话启动 `tmux new-session -d -s mm26next 'source ./environment.sh; python -B -u fnext.py >> record/next.log 2>&1'`。后者只在全部调参结束并核验后启动原选参、严格回放、留出初始化及 408 组独立确认。已有 `tune.done` 时只运行后者，不能重复调参。首次窗口已使用的一次性 I/O 切换 `fquick.py` 无需重做。
6. 确认 `confirm.done` 存在，所有训练会话结束后，才能运行 `tmux new-session -d -s mm26post 'source ./environment.sh; python -B -u fpost.py >> record/post.log 2>&1'`。保留原 40 阶段顺序和串行计时隔离。未运行的后续阶段仅完成程序准备，不宣称实测可通过。收集新的失败报告，先查明原因再续跑。正式计时的机器标识发生变化时禁止直接汇总。
7. 全部在跑进程自然退出后，执行 `!python -B fseal.py`，等待主通道回收最新封存清单。本地先运行 `python featurize/progress.py --verify`，结束只读直传可输入 `quit`。主通道收齐后也可输入 `quit`。若主通道已回收后来移动的临时停排标记，先将该标记与 `fast/drain.json` 核对一致，再保留到 `versions`。本地用 `python featurize/bundle.py --final --zip` 逐项复核、生成报告和增量包，`python featurize/portable.py 审计目录` 组成可迁移封存包。正式封存要求没有未配对结果、未结领取、冲突或遗漏的临时文件，封存清单与回传文件逐一一致。
8. 在使用临时盘隔离共享盘等待的本窗口，还用 `python featurize/aux_pull.py 端口` 直接回收 `io_stage` 中的回执和新生成的开发锁文件。收齐后同样用 `quit` 结束。该通道的核验依据在 `returns/aux/evidence.jsonl`。
9. 确认安全回传后，提醒账户持有人在 Featurize 控制台核对关机与实例释放。程序不代替账户持有人购买、变更或释放资源。

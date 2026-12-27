# SCPmath 成本感知学习

[English](README.md) · [英文摘要](reports/EXECUTIVE_SUMMARY.md) · [技术简报](reports/TECHNICAL_BRIEF.pdf) · [实验数据](https://huggingface.co/datasets/FishelKET/SCPmath-Cost-Aware-Learning-Artifacts/tree/v1.0.0) · [独立审计指南](AUDIT_GUIDE.md)

这个项目研究一个具体的取舍。如果已经付费得到一段前缀，接下来是继续计算同一样本，还是把预算留给其他样本？起点是 [Xiao–Huang 标量均值估计手稿](theory/Xiao_Huang_2026_Minimax_Mean_Estimation_Manuscript.pdf)。训练中可以提前看长度、购买部分信息，需要另外论证高维估计、优化轨迹、最终质量和耗时。

**目前没有证据表明联合残差校正在相同质量要求下能稳定降低相对最强可行基线的端到端训练成本。** 这一结论保留了固定梯度条件下的局部收益，也没有排除网格之外的小幅收益。

| 研究层次 | 可核对的结果 | 边界 |
|---|---|---|
| 估计效率 | [两阶段判据](context_scaling/THEORY.md)为 `R/V < 1-a`。半长前缀在本费用模型下的阈值趋近 0.75。 | 0.75 是残差比阈值，不能读成 75% 的节省。|
| 单步梯度 | [固定状态目录](experiments/featurize/audits/final-20261226T210556184535Z/catalog.csv)中，两种策略相对等预算完整抽样的 MSE 分别降低 7.86% 和 16.33%。复用方案时，CPU 耗时分别降低 2.24% 和 5.96%。 | 比较对象、是否计入先导和方案构造成本都会改变结论。 |
| 独立训练 | [主研究](experiments/featurize/audits/final-20261226T210556184535Z/REPORT.md)在 5% 容忍度下，联合方案相对固定方案的等质量 CPU 节省为 −14.46%。 | GPU 做质量验证，串行 CPU 做计时，两组耗时不可互换。 |
| 长上下文 | [最终报告](context_scaling/REPORT.md)覆盖 512 到 16,384。48 项质量约束比较均未建立统计可信正节省。25 项双方均有合格点，联合方案耗时与矩阵计算量均较高。其余 23 项没有合格联合点。 | 同一主矩阵预算下，联合方案在自然文本上优于批量一，仍逊于固定截断。远程检索命中率接近随机水平。 |

## 三个待独立评审的数学方向

1. [有限批量边际校准与临界批量](theory/finite-batch.md)讨论允许对手自由选择批量时，停点和噪声怎样移动首次获胜的批量。
2. [硬预算下任意多次效率反转](theory/reversals.md)展示整数余量造成的非单调性。任给有限次数，可选择足够大的有限预算。
3. [付费序贯观测下的局部极小极大预测](theory/local-minimax.md)讨论不能复制前缀时的信息约束。请将[原第 32 节](experiments/frontier/docs/32_从付费观测到预测损失的局部极小极大界.md)、[第 38 节的限定](experiments/frontier/docs/38_严格性审查.md)和[零计数勘误](proofs/ERRATUM-32.md)一起阅读。算法仍用安全值，真实概率仅用于证明中的辅助过程。

[命题总表](theory/README.md)保留原 1–47 号及其证据等级。[优先权审查](experiments/frontier/docs/39_独立成文与优先权.md)与[反例](counterexamples/README.md)记录需要继续核查的边界。

## 最小复核

在未改动的仓库中，用 Python 3.11 或 3.12 执行以下命令。无需下载数据分卷或训练模型。

```sh
python -B reproducibility/verify.py
```

按需查阅[数据与证据链](ARTIFACTS.md)、[恢复和复算步骤](REPRODUCIBILITY.md)、[结论限制](LIMITATIONS.md)、[研究状态](RESEARCH_STATUS.md)和[修订记录](CHANGELOG.md)。[贡献和 AI 协助声明](reports/DISCLOSURE.md)保留原始署名。项目可授权部分采用 [Apache-2.0](LICENSE)，手稿及外部材料另见[版权说明](THIRD_PARTY_NOTICES.md)。

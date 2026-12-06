---
title: "GLM-5 中文技术解读"
vendor: "智谱 GLM"
model: "GLM-5"
source: "https://arxiv.org/abs/2602.15763"
source_version: "arXiv:2602.15763v2"
language: "zh-CN"
status: "maintained"
last_updated: "2026-09-03"
---

# GLM-5 中文技术解读

> **一句话判断**：GLM-5 的真正主题是把“会生成代码”升级为“能在真实仓库和环境中持续行动”；模型架构、200K 中训、可验证环境、异步 Agent RL 和上下文管理都是为这个目标服务。

**原始报告**：[查看一手来源](https://arxiv.org/abs/2602.15763)（arXiv:2602.15763v2）
**文档性质**：模型方法、Agent 训练系统与综合评测报告。
**阅读约定**：自拟案例只用于解释 benchmark 任务形态；“作者报告”不等于独立复现；公式旁会说明它是论文原式还是通用解释。

| 关键数字 | GLM-5 |
| --- | --- |
| 总参数 / 每 token 激活参数 | 744B / 40B |
| 层数 / 路由专家数 | 80 / 256 |
| Base 训练 token | 28.5T |
| SFT 最大序列长度 | 202,752 |
| Agent 环境 | 10K+ SWE，另有 terminal 与高难多跳搜索 |

## 阅读地图与核心结论

GLM-5 可沿四条链路阅读：

1. **注意力效率**：MLA 压低 KV cache，Muon Split 修复 MLA 配 Muon 的优化问题，DSA 再把长序列 attention 变为内容稀疏。
2. **数据与长度**：27T 主预训练后，按 32K -> 128K -> 200K 做 1.55T mid-training，并显著增加 issue/PR、仓库和长文数据。
3. **后训练能力闭环**：多任务 SFT 后分别做 Reasoning RL、异步 Agentic RL 和 General RL，最后用跨阶段在策略蒸馏修复能力遗忘。
4. **环境和测量**：软件工程、终端、浏览、幻灯片不是几道提示词，而是带沙箱、测试器、judge 和上下文策略的完整实验系统。

> **先建立正确预期**
>
> GLM-5 的 SWE-bench 或 BrowseComp 分数不是“裸模型能力”。它们共同测量模型、提示、工具、环境镜像、上下文压缩、步数预算和判分器。报告的价值恰恰在于披露这些系统变量，而不是把它们隐藏成一个模型名。

## 1. 从输入到 Agent 行动：整体流程

一次普通语言模型前向计算，大致经过：

1. token 经 embedding 进入 80 层 MoE Transformer。
2. 每层的 MLA 将历史 K/V 压进低维 latent cache；训练和 prefill 时仍表现为多头读取。
3. 转换为 DSA 后，indexer 为每个 query 从历史位置中选 top-2048，只在选中位置上做核心注意力。
4. MoE router 从 256 个专家中选择少量专家，保持 744B 总容量、约 40B 激活参数。
5. 三层共享参数的 MTP 辅助预测未来 token，并可在推理时提供 speculative draft。
6. 自回归语言模型头输出下一 token 分布。

在 Agent 场景中，这个 token 生成过程嵌入更长的闭环：

```text
用户任务 -> 模型思考/行动 -> 工具调用 -> 环境执行
        -> 测试或搜索结果 -> 模型修正 -> ... -> 最终状态判分
```

训练的难点由此从“一个答案是否正确”变成“上百步轨迹中，哪些 token 导致了最终成功，并且怎样把环境失败与模型失败分开”。

## 2. MoE 与 MLA：先把容量和 KV cache 控制住

### 2.1 744B/40B 的含义

744B 是模型所有参数的总量，40B 是处理一个 token 时实际激活的参数量级。MoE 通过条件路由让不同 token 进入不同专家：总参数决定可容纳的知识和模式，激活参数更接近单 token 前向计算成本。

GLM-5 有 80 层和 256 个专家。减少层数可以减少跨设备 expert parallel 的通信轮次；增加专家数则扩大总容量。这是宽度、深度和通信之间的工程权衡，不是“层越少越先进”。【原文 PDF p.4】

### 2.2 MLA 压缩的是什么

普通 MHA 为每个历史 token、每个 KV head 保存 key 和 value。MLA 先把 hidden state 下投影成一个较小的 KV latent `c_t`，缓存这个 latent；需要注意力时再上投影为各 head 的 K/V。

<!-- formula-latex
c_t=W_{DKV}h_t,\qquad k_{t,i}=W_{UK,i}c_t,\qquad v_{t,i}=W_{UV,i}c_t
-->

![MLA 将历史 K/V 压缩为共享 latent cache](assets/formulas/formula-001.png)

若 64 个 query heads 各自保存完整 K/V，cache 很大；MLA 只保存共享 latent，decode 时用计算换显存。它不是把历史 token 数量变少，而是把**每个 token 的 KV 表示维度**压低。

### 2.3 为什么普通 MLA + Muon 反而变差

Muon 对二维权重矩阵的更新做近似正交化。若把所有 attention heads 的 Q/K/V up-projection 拼成一整个大矩阵统一正交化，不同 head 的更新尺度会互相耦合。GLM-5 的 Muon Split 先按 head 切开，再独立正交化，让每个 head 自己决定更新尺度。【原文 PDF p.4-5，Table 1】

小模型消融中，普通 MLA + Muon 弱于 GQA-8；Muon Split 后追平。报告还观察到 attention logits 在预训练中保持稳定，无需额外 clipping。这个负结果很重要：一个在普通 Transformer 上有效的优化器配方，迁移到压缩注意力后不一定仍正确。

### 2.4 MLA-256 为什么增大 head dim 反而更省 decode

GLM-5 将 head dimension 从 192 增至 256，同时把 head 数减少约三分之一，使总投影参数和训练计算近似不变。decode 阶段需要对每个 head 做注意力点积，head 更少意味着 kernel 启动、索引和点积工作量下降。

这里不是“维度越大越便宜”，而是用 `更少 heads x 更宽 head` 重排相同容量，使形状更适合目标硬件。原文明确指出 DeepSeek-V3 的 head 配置按 H800 roofline 选择，不能直接当作所有硬件的最优值。【原文 PDF p.4-5】

## 3. DSA：怎样从稠密 MLA 转成内容稀疏注意力

### 3.1 两级读取

DSA 在 MLA 前增加轻量 indexer。对当前 query `q_t`，indexer 先给所有历史位置打分，取 top-2048；核心 attention 只计算这些位置。

<!-- formula-latex
\mathcal{I}_t=\operatorname{TopK}_{j<t}\,s(q_t,k_j),\qquad y_t=\sum_{j\in\mathcal{I}_t}\operatorname{softmax}_j(q_t^Tk_j)v_j
-->

![DSA 先索引 top-k 历史位置再做注意力](assets/formulas/formula-002.png)

这像“先用便宜搜索召回候选，再用强模型重排/读取”。核心风险也是召回：正确证据若没进 top-k，后面的 attention 无法恢复。

### 3.2 为什么不从第一天就稀疏训练

GLM-5 先训练稠密 MLA，再分两步转换：

| 阶段 | 主体参数 | indexer | 数据量 / 配置 | 目标 |
| --- | --- | --- | --- | --- |
| 稠密基座 | 正常训练 | 不使用 | 主预训练与大部分中训 | 先建立语言、知识、长文能力 |
| indexer warmup | 冻结 | 单独训练 | 1000 步；每步 14 x 202,752 token；峰值 LR 5e-3 | 学会召回稠密注意力认为重要的位置 |
| 联合稀疏适配 | 解冻并联合训练 | top-k=2048 | 20B token | 让 backbone 适应缺失的非 top-k 边 |
| RL | 更新策略主体 | 默认冻结 | deterministic top-k | 避免采样与训练路由不一致 |

报告称 DSA 将长序列 attention 计算降低约 1.5-2 倍，20B 联合适配后长上下文结果接近稠密模型。【原文 PDF p.5-8】

### 3.3 用什么证明 DSA 没有牺牲长上下文能力

要判断 DSA 是不是「无损替换」，得先看三组实验证据，再看作者怎么用 lossless 这个词概括它们。

**证据一：GLM-5 基座上，DSA 与 MLA 的长上下文表现互有高低**（Table 3）。两者用同样的 mid-training 数据，DSA 只多做 1000 步 indexer warmup + 20B token 联合适配：

| 模型 | MQ-NIAH-128k | MV-NIAH-128k | SQuAD-128k | HotpotQA-128k |
| --- | --- | --- | --- | --- |
| MLA（稠密） | 100.0 | 95.5 | 79.7 | 66.3 |
| DSA（稀疏） | 100.0 | **97.0** | **86.0** | 63.0 |

有升有降，不是逐项严格相等；用相同 SFT 数据微调后，两者 training loss 与评测分数持平。【原文 PDF Table 3】

**证据二：其他高效注意力替代方案都有可测的损失**（Table 4-5）。这不是在 GLM-5 本体上训了一堆模型，而是作者在 **GLM-9B** 上探索「能否用更便宜的注意力替代全注意力」：基线是 40 层全用 GQA、已按 128K 上下文微调。每个变体回答一个具体问题，结果形成递进：

| 变体 | 它回答的问题 | RULER@128K（继续训练后） | 说明 |
| --- | --- | --- | --- |
| 全注意力基线 | 不压缩注意力的上限是多少？ | 75.28 | 参照 |
| SWA 固定交错 | 最简单的固定局部窗口行不行？ | 44.93（↓30.35） | 固定窗口严重破坏长程检索 |
| 搜索得到的 SWA 布局 | 若由搜索决定哪些层保留全注意力，能救回来吗？ | 69.59（↓5.69） | 大幅改善，但仍低于全注意力 |
| GDN | 用线性 recurrence 替代平方 softmax 行不行？ | 64.00（↓11.28） | 线性化损失细粒度检索 |
| SimpleGDN | 极简线性化、尽量复用预训练权重呢？ | 67.03（↓8.25） | 比 GDN 好，但仍未追平 |

这组数字来自 Table 5：所有变体都从 GLM-9B 全注意力基线出发，在 64K 上下文上继续训练 190B token，高效注意力层与全注意力层保持 **1:1**。另有 Table 4 是**未经任何额外训练**的直接对比，RULER@128K 为全注意力 75.28、SWA 固定交错 6.51、搜索布局 53.95——这也解释了为什么作者强调必须做 continued training 适配。注意别把 6.51 / 53.95 当成训练后的成绩。【原文 PDF Table 4-5】

**证据三：DSA 单独在小模型上验证，基本追平**（Table 6）。用的是 GLM-4.7-Flash + MLA，两阶段配方：先冻结主干只训 indexer 1000 步（warmup），再联合训练 150B token（full DSA）：

| 模型 | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | --- | --- | --- | --- | --- | --- |
| GLM-4.7-Flash（基线） | 97.44 | 96.72 | 95.83 | 92.96 | 85.34 | 79.21 |
| + DSA warmup（只训 indexer） | 97.51 | 96.54 | 95.40 | 90.09 | 84.05 | 71.35 |
| + DSA（150B 联合训练） | 96.77 | 96.25 | **96.69** | **93.45** | **87.06** | 78.86 |

只看 warmup 阶段，128K 掉了近 8 分（79.21 → 71.35）；联合训练后 16K/32K/64K 反超基线，128K 只差 0.35 分（79.21 → 78.86）。【原文 PDF Table 6】

**那么 "lossless" 该怎么理解？** 这个词在论文正文里只出现一次，就在上面第二组实验（§2.1.2 消融）的收尾段落——作者刚对比完 SWA 和 GDN，用一句话收束，再引出 DSA：

> "In contrast, DSA is lossless by construction: its lightning indexer achieves token-level sparsity without discarding any long-range dependencies, enabling application to all layers with no quality degradation."

它是**对比语境下的主张**，有两层意思：

- **结构上（by construction）**：SWA 的窗口大小、哪些层保留全注意力的布局都是预先定死的，等于事先排除了某些位置/层的长程访问；DSA 的 indexer 按内容给**所有**历史位置打分再取 top-k，任何历史位置原则上都可能被选中，所以作者说它「不丢弃任何长程依赖」。这是**机制论证**，不等于每个具体输入都真的选对了位置。
- **经验上（no quality degradation）**：对应上面的证据一和证据三——机制上的「不预先排除」经过训练配方后，确实在作者所测任务上追平了稠密基线。

**不能解释成数学等价。** DSA 只在选出的 top-2048 子集上算 attention，参与位置和 softmax 分母都与 dense 不同，论文没有给出「对任意输入输出严格相等」的证明。作者的原话是上述方法即使一半层保留全注意力仍有「不可避免的信息损失」（RULER@128K 最多差 5.69 分、RepoQA@128K 最多差 7.33 分），而 DSA 可应用到**所有层**而不出现这种落差——这里的 lossless 是「相对那些替代方案没有结构性信息损失 + 训练后性能持平」，不是数学恒等。【论文事实 + 合理解释】

**这组负结果整体说明**：长上下文不只是「信息能传播到很远」，还要求在大量相似片段中精确选中某一个 token。固定窗口和单一递归状态足以做主题汇总，却不适合细粒度 needle retrieval；只有按内容动态选位置，才可能在压缩注意力的同时保住检索能力。

### 3.4 RL 中 deterministic top-k 为什么关键

**这段经验的出处与边界。** 它来自论文 §3.2 Reasoning RL 的 “DSA RL insights”，是全文对工程实践最有价值的一段。但原文只有定性描述——没有曲线、没有具体步数、没有性能下降幅度，只说 “after only a few steps” 和 “a sharp drop in entropy”。下面先把所需概念补齐，再给出完整因果链；标「机理解释」的部分是为读懂原文补的通用背景，不是论文的实验结论。

#### 3.4.1 先补齐三个概念：推理引擎、训练引擎、计算图

- **推理引擎（rollout engine）**：GLM-5 用 SGLang。它加载一份模型权重，逐个 token 采样出完整轨迹，并记录每个 token 的 log-prob。为压低延迟，KV cache 常驻显存、算子为特定 shape 深度优化、batch 动态变化。
- **训练引擎（learner）**：拿到轨迹后，用同一份旧权重 `θ_old` 重跑一遍前向，重算每个 token 的 log-prob，再反向传播更新参数。它必须保留 autograd 的**计算图**。
- **计算图（computation graph）**：PyTorch 在 forward 时记录「每个张量由哪些算子、哪些输入算出来」的有向无环图，反向时按图求导。**关键在于：图不只是一串算子名，它包含「这一步 attention 读了哪些 KV 位置」这个数据依赖。** DSA 的 top-k 恰好决定读哪些位置——所以它决定图的连线，进而决定 logits。

GRPO 的策略比 `r_t = π_θ / π_θ_old` 要求 `π_θ_old` 就是生成这条轨迹的那个分布；只有当两个引擎跑的是**同一张计算图**，各自算出的概率才可互换。这是理解下面所有内容的前提。【机理解释】

#### 3.4.2 分叉是怎么发生的

回顾 §3.1 的两级读取：indexer 给全部历史位置打分，取 top-2048，核心注意力只读这 2048 个位置。在长序列里，第 2048 名和第 2049 名的分数可能极其接近。

非确定 top-k 的实现（CUDA 或 TileLang 手写 kernel）为求速度，通常用并行归约和分块：把候选切给多个线程各算局部最大，再合并。**归约完成顺序不固定**，分数接近的边界处就可能这次选中位置 `s`、下次选中 `s'`。注意这不是「算错了」，而是「同一份输入两次调用给出不同的合法 top-k 集合」——普通推理里无所谓，RL 里致命。

于是 rollout 时 attention 读集合 A → `logits_A` → 采样出 token `a_t`；训练引擎重算时读集合 B → `logits_B` → 得到 `π_train_old(a_t)`。两者不是同一个函数的输出。更麻烦的是**自回归累积**：第 t 步选位不同 → 采样分布不同 → 后续 hidden states 全变 → 越往后分叉越大。所以它不是单 token 的数值噪声，而是整条轨迹的计算图换了一张。【机理解释】

![非确定 top-k 导致训练与推理的计算图分叉](assets/dsa-rl-topk-consistency.png)

**这和 §7.3 IcePop 处理的偏差不是一类。** 量化、kernel 数值精度造成的偏差是连续且小的，ρ 通常接近 1，IcePop 的 `[1/β, β]` 截断能兜住；top-k 分叉是离散的结构性差异，ρ 可能大幅越界，大量 token 被置零、有效信号被抽空。这就是「治本」和「兜底」的分工。【机理解释】

#### 3.4.3 为什么不能照搬 MoE 的 routing replay

论文明确做了这个类比：MoE 用 **routing replay** 保存被激活的 top-k 专家，以保证训练与推理一致。DSA 的对应做法叫 **indexer replay**——把每个 token 选中的 2048 个索引存下来，训练时直接复用。

论文判定它 “clearly impractical”，理由有二：

1. **量级差 2~3 个数量级**：MoE 常见 top-2 / top-8，DSA 是 `k=2048`。按 int32 算约 `2048 × 4 B = 8 KiB/token`（量级估算，非论文数字）：一条 8K 轨迹约 64 MiB，千条并发约 64 GiB。
2. **跨引擎通信**：推理引擎与训练引擎常在不同进程甚至不同节点，每步同步这些索引是显著的通信开销。

原文措辞：*"storing all these indices would incur enormous storage costs as well as significant communication overhead between the training engine and the inference engine."*【论文事实 + 量级估算】

#### 3.4.4 torch.topk vs CUDA / TileLang top-k

论文对比了三类实现：

| 实现 | 确定性 | 论文描述 |
| --- | --- | --- |
| SGLang DSA Indexer 的 CUDA-based top-k | 非确定 | 作为对照的现有实现 |
| TileLang 实现 | 非确定 | 与 CUDA 同类，同样出问题 |
| `naive torch.topk` | **确定** | “slightly slower but deterministic” |

为什么慢：`torch.topk` 是通用算子，没有为这个 shape 做极致 kernel 优化。但论文强调 **“slightly”**——top-k 只是 indexer 里的一步，后面在 2048 个位置上算核心注意力才是大头，慢一点摊薄到整层很有限。

换来的是什么？原文：*"It produces more consistent outputs and yields substantial RL gains."* 反过来，非确定实现 *"caused drastic performance degradation during RL after only a few steps, accompanied by a sharp drop in entropy."*

**entropy 骤降为什么危险**（机理解释）：策略熵反映采样分布的尖锐程度。熵快速归零意味着模型变得几乎确定、探索消失；而 GRPO 靠组内 32 个回答的相对好坏构造 advantage——若回答趋同，advantage 的区分度也随之消失，训练失去信号。这正好呼应 §7.1「太容易或太难都没有排序信号」的难度筛选逻辑。

**论文没有给的东西**：collapse 的具体步数、entropy 数值曲线、性能下降多少分、专门展示该现象的图或表——都没有。只有定性描述和明确的算子选择结论，不要脑补数字。【论文事实 + 机理解释】

#### 3.4.5 冻结 indexer

论文的第二条做法：*"We also freeze the indexer parameters by default during RL to accelerate training and prevent unstable learning in the indexer."*

即 RL 期间默认冻结 indexer 参数。论文给的理由是加速训练 + 防止 indexer 本身不稳定学习。补一层机理：indexer 决定「哪些位置进 attention」，这是离散、非光滑的选择，其监督只能通过最终 reward 间接获得，在 RL 里更新容易震荡；冻结后选位策略全程固定，rollout 与重算连 indexer 权重都完全一致，又少一个不一致源。【论文事实 + 机理解释】

#### 3.4.6 小结

> **理解重点**
>
> 这是「训练-推理一致性」比单次 kernel 速度更重要的典型案例：一个快 10% 的算子若改变 rollout 对应的概率分布，可能让整段 RL 信号失效。两道防线分工明确——**deterministic top-k 从源头消除离散的结构偏差，IcePop（§7.3）兜底处理连续的小数值偏差**。论文用「稍慢但确定」的 `torch.topk` 加冻结 indexer，换来 RL 全程稳定。【论文事实 + 合理解释】

## 4. MTP：预测未来多个 token，服务训练与投机解码

**先划清事实边界**：GLM-5 论文对 MTP 只有一段定性描述（§2.1 Architecture），**没有给出 MTP loss 公式**，也没有逐层写出下标映射。下面把通用 MTP 机制补齐，再讲 GLM-5 的共享参数设计；公式和逐层下标来自 DeepSeek-V3 的 MTP 设计，会明确标注来源。

### 4.1 标准语言建模只监督一个位置

标准 next-token prediction 里，位置 `t` 的 hidden state 只用来预测 `t+1` 一个 token——**一个位置只有一个监督信号**。MTP（Multi-Token Prediction）让同一个位置还要预测 `t+2, t+3, …`，带来两个收益：

- **训练信号更密**：每个位置不再只贴合下一个 token，而是被迫表征未来几步；MTP 能提高 base model 性能。
- **推理时能当 draft model**：这些额外预测头天然可用于投机解码——先快速猜出几个 token，再由主模型一次并行验证。

### 4.2 “3 层”是三个预测深度，不是主干多叠三层

这是最容易误解的地方。原文说 “sharing the parameters of 3 MTP layers”，这里的**层（layer）指三个额外的预测步（depth）**，不是把主干 Transformer 再加三层，也不是三个独立模型。按 DeepSeek-V3 的通用 MTP 约定：

- 主模型的 next-token head 预测 `t+1`（这是主损失，不算 MTP）；
- 第 `k` 个 MTP 深度预测 `t+k+1`——深度 1 预测 `t+2`，深度 2 预测 `t+3`，深度 3 预测 `t+4`。

**回答你的问题：是的，按通用 MTP 设计，每个深度的输出都带一个辅助 cross-entropy loss，再加权求和进总目标。** 但要标明两处边界：GLM-5 论文既没写出这个 loss 公式，也没逐层写出下标映射；`t+2 / t+3 / t+4` 的对应关系是按 DeepSeek-V3 约定推的，不是 GLM-5 原文明确写的。

![MTP 三层共享参数的结构](assets/mtp-shared-layers.png)

**公式的正确写法与来源**（非 GLM-5 原文，来自 DeepSeek-V3 §2.2 Eq.24–25）：

```text
L_MTP^k = -(1/T) Σ_{i=2+k}^{T+1} log P_i^k[t_i]   ← 第 k 个深度对未来第 k+1 个 token 的交叉熵
L_MTP   = (λ/D) Σ_{k=1}^{D} L_MTP^k              ← 各深度取平均，乘权重 λ
总目标   = L_next + L_MTP
```

下面这张图是**通用 MTP 目标的示意写法**（`d=2,3,4` 对应三个额外预测位置），保留它是因为它直观展示「主损失 + 三个辅助损失」的结构——**不要当成 GLM-5 论文原式**：

<!-- formula-latex
\mathcal{L}=\mathcal{L}_{\rm next}+\lambda\sum_{d=2}^{4}\mathcal{L}_{t+d}
-->

![GLM-5 主语言建模与三步 MTP 辅助目标（通用 MTP 目标示意，非论文原式）](assets/formulas/formula-003.png)

### 4.3 共享参数：3 层复用同一套权重

**问题背景**（论文原文逻辑）：通用 MTP 里，要预测接下来 `n` 个 token 就需要 `n` 个 MTP 层，MTP 参数和 KV cache 的内存随 speculative steps **线性增长**。DeepSeek-V3 的做法是训练时只用 **1 个** MTP 层、推理时却预测 2 个 token；训练与推理步数不一致 → training-inference discrepancy → 第二个 token 的接受率被拉低。

**GLM-5 的做法**：训练时让 **3 个 MTP 层共享同一套参数**。这样 draft model 的内存成本与 DeepSeek-V3 持平，但推理时能支持更深的预测步、接受率更高。原话：*“This keeps the memory cost of the draft model consistent with DeepSeek-V3 while increasing the acceptance rate.”*

共享范围：论文 §2.4.1 说 MTP module 横跨 embedding、transformer、output 三类组件；在 interleaved pipeline parallelism 下，把 MTP output layer 与主模型 output layer 放在最后一个 stage 以启用参数共享，embedding 和 transformer 组件放前一个 stage——缓解最后一级 stage 的内存压力。注意论文**没有**说 KV cache 被共享，只把「参数和 KV cache 随步数线性增长」列为要解决的问题。【论文事实】

### 4.4 推理时怎么用：投机解码

MTP 的额外预测头在推理时充当 draft model：连续提出多个候选 token，主模型一次并行验证；接受得越多，平均每个 decode 步产出的 token 越多。GLM-5 在内部 prompt 集、4 speculative steps 下平均接受长度 **2.76**，DeepSeek-V3.2 为 **2.55**（Table 2）。这是内部 prompt 集的接受率，不等价于端到端跨系统吞吐提升。

论文另外提到两个工程场景：RL rollout 常见的小 batch decoding 下 MTP 收益尤其明显（slime 的支持），能压低长尾 straggler 的完成时间；在国产 NPU 上，一次生成多个 token 显著提高了计算密度、缩短总生成时间。【原文 §2.1、§2.4.1、§3.6.2、§5】

### 4.5 小结

> **理解重点**
>
> “3 层 MTP” = 同一套参数被调用三次，分别预测 `t+2 / t+3 / t+4`，每个深度各带一个辅助 loss；共享参数是为了让 draft 内存不随预测深度线性增长，同时修掉 DeepSeek-V3「训练 1 层、推理 2 步」的不一致。GLM-5 原文没给 loss 公式，公式与下标映射都是通用 MTP 约定的补充解释。【论文事实 + 通用机制解释】

## 5. 预训练数据：为何 Agent 能力在 RL 前就开始形成

### 5.1 总体阶段

| 阶段 | token | 最大长度 | 数据重点 |
| --- | --- | --- | --- |
| 主预训练 | 27T | 主要为短/中上下文 | Web、代码、数学、科学、多语种；较早提高代码与推理权重 |
| 32K mid-training | 1T | 32K | 长文、工程上下文、仓库数据 |
| 128K mid-training | 500B | 128K | 长文与 Agent 轨迹上采样 |
| 200K mid-training | 50B | 200K | 更长文档和少量 MRCR 类合成任务 |

合计 28.5T token。长度课程不仅改变 position range，也逐步改变样本结构和任务密度。【原文 PDF p.8-10】

### 5.2 Web：质量分类不应消灭长尾知识

GLM-5 在原分类器外增加基于 sentence embedding 的 DCLM classifier，召回常规规则遗漏的高质量网页。另训练 World Knowledge classifier：用 Wikipedia 条目和 LLM 标签识别“页面整体不够精致但包含稀有事实”的内容。【原文 PDF p.8-9】

这处理了一个常见矛盾：只保留写作整齐、结构完整的网页，会把论坛、档案和专业小站中的长尾知识一起删掉。分类器需要同时预测“文本质量”和“知识价值”，而不是单一美观分。

### 5.3 Code：从代码文件转向工程关系

- 更新主要代码托管平台快照和含代码网页，模糊去重后的 unique tokens 增长 28%。
- 修正 Software Heritage 文件元数据对齐和语言分类。
- mid-training 引入约 10M issue-PR 对，经过过滤得到约 160B unique token。

issue-PR 比单文件代码更接近软件工程监督：输入含 bug 描述、讨论和仓库状态，输出含跨文件 patch、测试与解释。它把“需求 -> 定位 -> 修改 -> 验证”的因果链提前放进预训练/中训，而不是完全等到 RL 再学。【原文 PDF p.8-9】

### 5.4 数学、科学与长文数据

数学/科学数据来自网页、书籍、论文，并用 LLM 教育价值评分和 chunk 聚合决定整篇保留。长上下文同时包含自然长文和合成任务；MRCR 类数据只占较小比例，避免模型只学会固定 needle 模式。

报告明确说主预训练严格排除 synthetic、AI-generated 和 template-generated 数据；但中训与后训练会使用合成数据。这一边界很重要：不能概括成“GLM-5 完全不用合成数据”。【原文 PDF p.8-10】

### 5.5 损失函数与 packing

预训练仍是自回归 next-token 交叉熵：

<!-- formula-latex
\mathcal{L}_{\rm NTP}=-\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t})
-->

![GLM-5 预训练主体的 next-token 交叉熵](assets/formulas/formula-004.png)

不同文档可被 packing 到同一长序列，但需要样本级 attention mask，防止模型把不相关文档当成自然连续上下文。报告公开了数据方向和总量，没有给每一域比例、全部数据源、许可证分布和完整去污染清单，因此无法从论文复现数据配方。

## 6. SFT：先教会格式、思考方式与工具轨迹

### 6.1 三大数据类

SFT 覆盖 general chat、reasoning、coding/agent，最大序列长 202,752。其目标不是直接把模型训练成最高分策略，而是建立可进入 RL 的初始行为分布：会遵循指令、输出可解析工具调用、在环境反馈后继续、并生成可被 verifier 判定的答案。【原文 PDF p.10-11】

### 6.2 三种 thinking 语义

| 模式 | 历史思考如何处理 | 适用场景 |
| --- | --- | --- |
| Interleaved thinking | 思考与工具调用交替出现 | 搜索、编码、终端等需要多次观察-行动 |
| Preserved thinking | 先前 thinking block 在后续上下文保留 | 长 Agent 任务，减少重复恢复计划 |
| Turn-level thinking | 新用户轮次重新思考，旧思考不持续 | 普通聊天，降低旧推理污染 |

若 SFT assistant 输出中的 thinking token 未被 mask，它们会像最终答案一样接受交叉熵监督。GLM-5 报告披露了模式和数据类别，但没有给出每个 batch 中三种模式的精确混合比例。

### 6.3 错误轨迹为什么“保留但不监督”

Coding/Agent 数据从执行环境和 rejection sampling 得到。有些轨迹先做错、看到错误信息后修正。若整条删掉，模型学不到纠错；若对错误 action 也计算 SFT loss，又会强化错误。

GLM-5 保留错误片段作为上下文，让后续 token 能看到“做错 -> 报错 -> 修正”的因果过程，但对错误片段做 loss mask，只监督被认可的后续行动。【原文 PDF p.10-11】

## 7. Reasoning RL：标准 GRPO 加了什么

### 7.1 数据与奖励

Reasoning RL 混合四域，并大致保持均衡：

- 数学、科学：开源数据 + 外部标注合作；选择 GLM-4.7 很少做对、但更强教师能解的题。
- 代码：Codeforces、TACO、SYNTHETIC-2-RL，以及内部科学计算问题。
- TIR：更难的数学/科学题，加上明确需要外部工具的 STEM 题。
- 奖励：按域使用 judge 或执行系统，主体为 binary outcome reward。

难度筛选很关键：太容易时一组回答几乎全为 1，组内 advantage 接近 0；太难时全为 0，也没有排序信号。最有效的题通常位于当前策略的能力边界附近。【原文 PDF p.11-12】

### 7.2 GRPO 基本信号

同一问题采样 32 个回答，以组内 reward 均值和标准差构造优势：

<!-- formula-latex
\hat A_i=\frac{R_i-\operatorname{mean}(R_1,\ldots,R_G)}{\operatorname{std}(R_1,\ldots,R_G)+\epsilon}
-->

![GRPO 的组内标准化优势](assets/formulas/formula-005.png)

高于组平均的轨迹被提高概率，低于组平均的轨迹被降低概率。GLM-5 group size=32、batch size=32，全程 on-policy；PPO clipping 下界/上界分别为 0.2/0.28，未加入 KL 正则。【原文 PDF p.11-12，Equation 1】

### 7.3 IcePop 处理哪种不一致

GLM-5 区分：

- `pi_infer_old`：推理引擎实际采样轨迹的分布。
- `pi_train_old`：训练引擎重算旧策略概率时得到的分布。
- `pi_train_theta`：当前待更新策略。

量化、kernel、attention 模式或数值实现会让前两者略有不同。IcePop 先计算训练-推理 mismatch ratio `rho`；若偏离 `[1/beta, beta]` 太多，就把该 token 梯度置零，否则乘以 `rho` 修正。GLM-5 设 beta=2。【原文 PDF p.11-12】

<!-- formula-latex
\rho_{i,t}=\frac{\pi^{\rm train}_{\theta_{old}}(y_{i,t})}{\pi^{\rm infer}_{\theta_{old}}(y_{i,t})},\qquad \operatorname{pop}(\rho)=\rho\,\mathbf{1}\{1/\beta\leq\rho\leq\beta\}
-->

![IcePop 的训练-推理概率比与越界过滤](assets/formulas/formula-006.png)

因此答案是：它以 GRPO 为 backbone，但不是“未改动的标准 GRPO”。重要变化包括 IcePop、去掉 KL、非对称 PPO clipping、确定性 DSA top-k，以及论文公开的具体 group/batch 配置。

## 8. Agentic RL：为什么必须异步

### 8.1 同步 RL 的空等问题

一个数学回答可能数秒结束，一个 SWE 任务可能执行测试、安装依赖并重试几十分钟。同步 batch 必须等最慢轨迹，训练 GPU 大量空闲。GLM-5 将 rollout inference 与 learner 解耦，由 Multi-Task Rollout Orchestrator 持续派发任务，支持 1000+ concurrent rollouts；learner 收到足够片段就更新。【原文 PDF p.12、p.15-17】

异步提高利用率，却引入 off-policy：轨迹开始时的模型可能比 learner 当前权重旧多个版本。

### 8.2 TITO：为什么不能把文本重新 tokenize

Text-in-text-out 只保存最终字符串，训练时再 tokenize。流式截断、特殊工具 token、空格归一化或 tokenizer 边界可能导致重编码 token 与实际采样 token 不同，原 rollout log-prob 无法逐 token 对齐。

TITO gateway 直接保存推理引擎产生的 token IDs、边界、log-prob 和元数据。learner 优化的 action 与环境真正执行的 action 完全对应。【原文 PDF p.16-17】

### 8.3 Direct Double-sided Importance Sampling

当前策略与 rollout 策略的 token 概率比为：

<!-- formula-latex
r_t=\exp\!\left(\log\pi_\theta(a_t\mid s_t)-\log\pi_{\rm rollout}(a_t\mid s_t)\right)
-->

![异步 Agent RL 的直接重要性比](assets/formulas/formula-007.png)

若 `r_t` 位于 `[1-epsilon_l, 1+epsilon_h]`，保留修正；超出区间则该 token 不产生梯度。称 double-sided 是因为过小和过大都过滤。它直接复用 rollout log-prob，不必保存每个历史 checkpoint。【原文 PDF p.16-17，Equation 3-5】

这种方法接受一定 off-policy 偏差以换取可部署性，不是严格无偏估计。GLM-5 还记录每条轨迹经历的模型版本；最旧版本落后当前超过阈值时整条丢弃。

### 8.4 环境故障怎样不污染 reward

沙箱崩溃、依赖源超时、网页失效不应算模型失败。系统记录失败原因并排除环境崩溃样本。GRPO 组被删掉一部分后：若有效样本超过一半，用有效样本补齐；否则丢弃整组。【原文 PDF p.17】

### 8.5 三类 Agent 环境

| 环境 | 规模 / 构建 | verifier | 学到的能力 |
| --- | --- | --- | --- |
| SWE | 10K+ 真实环境，9 种语言；RepoLaunch 自动构建 | F2P/P2P 测试、隐藏测试 | 仓库探索、跨文件修改、回归修复 |
| Terminal | 数千任务，Docker 构建成功率 >90% | 最终文件/进程/命令状态 | 系统操作、依赖安装、诊断 |
| Web knowledge graph | 2M+ 高信息页面，三阶段难度构造 | 答案与证据 judge | 多跳检索、来源整合、上下文管理 |

环境数量不是最终质量保证。真正重要的是镜像可复现、测试覆盖、失败归因和难度分布。【原文 PDF p.17-20】

## 9. General RL 与跨阶段蒸馏

### 9.1 General RL 不只优化“更像人”

目标分为三层：基础正确性（事实、逻辑、指令）、情商/体验（自然、同理、洞察）和任务专属质量（写作、翻译、角色等）。奖励混合规则、ORM 与 GRM：

| 奖励 | 长处 | 弱点 |
| --- | --- | --- |
| 规则 | 精确、低成本、可解释 | 只能覆盖可形式化属性 |
| ORM | 快、方差低 | 易学到表面模式并 reward hack |
| GRM | 能按 rubric 生成多维判断 | 成本高、方差和 judge 偏见更大 |

人类专家回答被作为风格锚点，避免模型只从模型生成文本中自循环，变得冗长、公式化。【原文 PDF p.12-13】

### 9.2 为什么最后还要跨阶段蒸馏

顺序做 Reasoning RL、Agent RL、General RL 时，后一个阶段可能覆盖前一阶段能力。GLM-5 把此前 SFT、Reasoning RL、General RL 的最终 checkpoint 当教师；prompt 从各教师原 RL 数据集按比例混合，让当前学生在自己的轨迹上恢复早期能力。

教师优势由教师与学生在已采样 token 上的 log-prob 差给出，并 stop-gradient：

<!-- formula-latex
\hat A_{i,t}=\operatorname{sg}\!\left[\log\pi_{\rm teacher}(y_{i,t})-\log\pi_\theta(y_{i,t})\right]
-->

![跨阶段在策略蒸馏的教师优势](assets/formulas/formula-008.png)

此时无需同题多采样估计组内优势，所以 group size=1、batch size=1024。与完整词表 KL 不同，它使用采样 token 上的稠密 log-ratio 信号；教师 logits 由 inference engine 获取。【原文 PDF p.13-14，Equation 2】

## 10. 模型评测：从能力面到实验协议

### 10.1 评测矩阵

| 能力面 | 代表 benchmark | 任务性质 | 关键控制变量 |
| --- | --- | --- | --- |
| 知识/科学 | HLE、GPQA | 高难事实与科学推理 | 是否允许工具、输出预算、judge |
| 数学 | AIME、HMMT | 可验证竞赛题 | pass@k、采样温度、答案解析 |
| 长上下文 | LongBench、RULER | 长文理解与精确检索 | 长度分桶、位置分布、是否压缩 |
| 软件工程 | SWE-bench、SWE-rebench、Multi-SWE | 真实仓库 issue 修复 | harness、镜像、步数、测试 |
| 终端 | TerminalBench | 系统环境操作 | 环境版本、超时、权限 |
| 浏览 | BrowseComp | 多跳开放网页研究 | 搜索源、上下文管理、网页时间 |
| 前后端工程 | CC-Bench-V2 | 从需求构建应用 | Playwright/judge、隐藏测试 |

GLM-5 主表报告 HLE 30.5、HLE with tools 50.4，AIME 2026 92.7，HMMT Feb/Nov 97.9/96.9，LongBench v2 64.5，SWE-bench Verified 77.8，Multi-SWE 73.3，TerminalBench 2.0 为 56.2（verified 60.7），BrowseComp 62.0；不能脱离各栏 harness 注释横比。【原文 PDF p.22-24，Table 7】

### 10.2 数学与科学案例

自拟 AIME 类案例：“正整数 n 满足某同余与范围条件，求所有 n 之和。”输入只有题目，输出短数值，verifier 可精确判定。它主要测长推导能否落到正确答案，但最终答案对不代表每一步都可靠。

自拟 HLE 类案例：“根据一段前沿材料科学实验描述，判断异常谱峰最可能来自哪种机制并说明证据。”这类题可能需要跨域知识、解释和工具，judge 口径比数学答案更复杂。

### 10.3 SWE 与 Terminal 案例

自拟 SWE 任务：给定一个 Python 仓库和 issue“分页 API 在空结果时返回 500”，模型要搜索调用链、写 patch、补测试并执行；只有隐藏测试全过才成功。它同时测代码理解、计划、工具使用和错误恢复。

自拟 Terminal 任务：在 Docker 内修复因 OpenSSL 版本不兼容导致的构建失败，并保留最小变更。最终状态可验证，但网络超时或镜像损坏必须从模型错误中剥离。

### 10.4 BrowseComp 与上下文管理消融

浏览任务的难点不仅是搜索，还在于几百页结果怎样进入有限上下文。GLM-5 报告：只保留最近 5 次工具结果，分数由 55.3 升到 62.0；采用层级化管理、在 32K 阈值后丢弃/压缩旧内容，升至 75.9。【原文 PDF p.19-20】

这不是模型权重变化，而是 Agent memory policy 的变化。它证明产品成绩可以主要来自 harness，所以技术报告必须把 context management 写进评测配置。

### 10.5 CC-Bench-V2 如何设计

- 前端：根据自然语言构建页面，再由 Playwright 与视觉/功能 judge 检查。
- 后端：85 个任务、6 种语言；每题有 5-10 个人工编写测试，要求全部通过。
- Repo exploration：目标信息至少位于 3 层目录深处，需求用业务语言表达，避免直接提示文件名。
- Chained PR：连续完成多个相关改动，测长期状态维护。

作者对 130 个样本做人类复核，judge agreement 为 94%；8 个模型上的 Spearman 相关为 85.7%。这比只声明“LLM-as-a-judge”更有说服力，但数据仍为内部构造，需要外部复现。【原文 PDF p.24-27，Table 8，Figure 10】

### 10.6 新鲜度与污染：SWE-rebench

SWE-rebench 使用 2026 年 1 月的新 issue，降低被预训练见过的概率。GLM-5 报告得分 42.1。新鲜 benchmark 更能测泛化，但难度、仓库语言、issue 类型与旧 SWE-bench 不同，不能只用绝对分数判断退步。【原文 PDF p.27】

## 11. 证据边界与最终判断

### 11.1 披露较强的部分

- 模型规模、MLA/DSA/MTP 设计和 DSA 转换阶段有明确配置。
- Reasoning RL 给出 group、batch、clipping、IcePop 和无 KL 等关键超参数。
- Agent RL 披露 TITO、importance ratio、过旧轨迹与环境失败处理。
- CC-Bench-V2 给出部分人类一致性验证。

### 11.2 仍无法复现的部分

- 28.5T 数据的完整来源、比例、许可证与去污染清单。
- 各 SFT/RL 阶段的样本量、训练 token、总算力和完整 reward prompt。
- 内部环境、隐藏测试、Browse 上下文策略与 CC-Bench 全量数据。
- 架构、数据、环境、RL 各自对最终 Agent 提升的完整大模型消融。

### 11.3 最值得继续追问的问题

- DSA indexer 的 recall@2048 随长度、语言和仓库任务怎样变化？
- deterministic top-k 的速度损失能否通过确定性 fused kernel 消除？
- 异步 RL 的 stale threshold、有效样本率和 off-policy 偏差有多大？
- 10K+ 环境中有多少能长期重建，测试覆盖和难度怎样分布？
- 跨阶段蒸馏恢复旧能力时，是否压制了最新阶段的探索策略？

> **最终判断**
>
> GLM-5 最值得学习的不是某个注意力缩写，而是“Agent 能力怎样形成闭环”：预训练数据含工程关系，SFT 教格式和纠错，Reasoning RL 建立可验证推理，异步 Agent RL 把模型放进真实环境，General RL 修正使用体验，最后蒸馏修复顺序训练的遗忘。它是一份模型报告，也是一份关于环境、系统与测量如何共同决定 Agent 上限的报告。

---

如发现原文页码、指标口径或机制解释存在问题，请按仓库贡献指南提交 Issue 或 Pull Request。

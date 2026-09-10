---
title: "DeepSeek-V4 中文技术解读"
vendor: "DeepSeek"
model: "DeepSeek-V4"
source: "https://arxiv.org/abs/2606.19348"
source_version: "arXiv:2606.19348"
language: "zh-CN"
status: "maintained"
last_updated: "2026-09-04"
---

# DeepSeek-V4 中文技术解读

> **一句话判断**：DeepSeek-V4 的主问题不是“怎样把窗口标成 1M”，而是怎样让百万 token 的注意力、KV cache、残差传播、稀疏专家训练和长轨迹后训练在同一个成本预算内共同工作。

**原始报告**：[查看一手来源](https://arxiv.org/abs/2606.19348)（arXiv:2606.19348）
**文档性质**：模型方法、训练系统与综合评测报告；原文标注为 preview。
**阅读约定**：文中明确区分原文事实、通用机制、本文解释和报告未披露内容；示意案例均为自拟，不是 benchmark 原题。

| 关键数字 | V4-Flash | V4-Pro |
| --- | --- | --- |
| 总参数 / 每 token 激活参数 | 284B / 13B | 1.6T / 49B |
| 层数 / hidden size | 43 / 4096 | 61 / 7168 |
| 路由专家 / 每 token 激活专家 | 256 / 6 | 384 / 6 |
| 预训练 token | 32T | 33T |
| 最大上下文 | 1M | 1M |

## 阅读地图与核心结论

要理解 V4，先把它看成五个相互约束的子系统：

1. **DeepSeekMoE** 在“模型总容量”与“单 token 计算量”之间解耦。
2. **mHC** 让残差流不再只有一条，并用双随机约束控制深层传播的尺度。
3. **CSA/HCA** 把百万 token 记忆压缩成少量候选，再保留一个未压缩局部窗口。
4. **分阶段预训练** 先学一般能力，再逐步增加长度和稀疏性，避免一开始同时解决所有难题。
5. **领域专家 + 在策略蒸馏** 先分别训练数学、代码、Agent 等能力，再把教师分布迁移到一个统一学生。

> **先建立正确预期**
>
> 1M context 表示模型与系统允许输入约一百万 token，不表示模型能在任意位置、任意任务上无损利用一百万 token。原文自己的 MRCR 曲线在 128K 后也逐渐下降。长窗口是容量上限，长上下文能力要由任务曲线来判断。

## 1. 一次前向计算到底经过什么

下面先把单个 token 在一个 V4 block 中的路径串起来。注意，CSA 和 HCA 是交错放在不同的注意力层中；它们不是同一层里的三条独立注意力分支。

1. token ID 经 embedding 变成隐藏向量。
2. mHC 把单一残差流扩展成 4 路，并为当前子层生成输入混合。
3. RMSNorm 控制进入注意力的尺度。
4. 若当前是 CSA 层，对历史 token 做 4:1 压缩并稀疏检索；若当前是 HCA 层，做 128:1 强压缩并稠密读取。两种层都额外读取最近 128 个未压缩 token。
5. 注意力输出经 mHC 写回 4 路残差流。
6. 下一子层再次从 4 路残差流取输入，经 RMSNorm 后进入 DeepSeekMoE。
7. router 为该 token 选择 6 个细粒度专家；共享专家始终参与。前 3 个 MoE 层使用哈希路由，后续 MoE 层才使用表示驱动的学习式路由。
8. 专家输出聚合后再由 mHC 写回残差流。
9. 最后若处于训练阶段，还可能接入 MTP 辅助头，预测未来多个 token；主语言模型头仍预测下一个 token。

可以把 block 的抽象形式写成：

<!-- formula-latex
X_{\ell+1}=B_\ell X_\ell+C_\ell F_\ell(A_\ell X_\ell)
-->

![mHC 包裹子层后的整体更新式](assets/formulas/formula-001.png)

其中，`X_ell` 不是一个普通向量，而是 4 路残差状态；`A` 决定怎样读出本层输入，`F` 是注意力或 MoE，`C` 决定怎样写回，`B` 决定旧状态怎样直接传到下一层。【原文 PDF p.6-8，Figure 2，Equation 1】

这一章的意义是：后面每个机制都不是孤立插件。稀疏注意力改变了“沿序列读什么”，mHC 改变了“沿深度保留什么”，MoE 改变了“每个 token 用哪部分参数处理”。

## 2. DeepSeekMoE：容量很大，但每个 token 只计算一小部分

### 2.1 从普通 FFN 到 MoE：先回答“FFN 到底几层”

Transformer 的注意力负责 token 之间交换信息，FFN 则对每个 token 单独做非线性变换。这里的“FFN 两层”通常指 MLP 的计算深度：先投影到中间空间，再投影回 hidden size；并不意味着只有两个参数矩阵。SwiGLU 在第一步把输入并行投影成 gate 和 value 两路，因此有三张矩阵：`W_g`、`W_u` 和回投影 `W_d`。

<!-- formula-latex
\operatorname{FFN}(x)=W_d\left(\operatorname{SiLU}(W_gx)\odot W_ux\right)
-->

![普通 SwiGLU FFN](assets/formulas/formula-002.png)

如果模型有 384 个专家，但每个 token 只选择 6 个，MoE 输出可抽象为：

<!-- formula-latex
y=E_{\rm shared}(x)+\sum_{e\in\operatorname{TopK}(x,6)}g_e(x)E_e(x)
-->

![DeepSeekMoE 的共享专家与路由专家聚合](assets/formulas/formula-003.png)

- `E_e` 是第 `e` 个路由专家，本质上仍是一个 SwiGLU FFN。
- `g_e(x)` 是 router 给入选专家的混合权重；它不是一个“专家主题标签”。
- `TopK(x,6)` 表示每个 token 只执行得分最高的 6 个路由专家。
- `E_shared` 是每个 MoE 层固定存在的 1 个共享专家，对所有 token 都执行；它承接跨主题的通用变换，不参加路由专家之间的竞争。

V4-Flash/Pro 分别有 256/384 个路由专家，每个 token 激活 6 个，另有 1 个共享专家。配置表明确写的是**前 3 个 MoE 层**采用哈希路由；这与“前两层注意力”的说法不是一回事：Flash 的前两层注意力是纯滑窗，Pro 的前两层注意力是 HCA。【原文 PDF p.7、p.24-25】

### 2.2 “细粒度专家”不是只把专家数改大

专家的核心尺寸是 FFN 的 `intermediate width`，即从 hidden size 投影出去后，中间激活向量的宽度。以 V4-Pro 为例，token 的 hidden size 是 7168，而每个路由专家的中间宽度是 3072：`W_g`、`W_u` 把 7168 维变成 3072 维，逐元素门控后再由 `W_d` 投回 7168 维。这个宽度决定单个专家的参数量、矩阵乘规模和单 token 计算量。

因此，`fine-grained expert segmentation` 不是简单增加专家编号，而是把原本一个很宽的 FFN 的 intermediate width 切成多个更窄的独立 FFN，再相应提高 top-k。假设原来每 token 选 2 个宽度 12,288 的专家，激活总宽约为 24,576；切成每个宽度 3,072、每 token 选 8 个，激活总宽仍约为 24,576，但组合粒度更细。V4-Pro 的实际配置是 384 个路由专家、每 token 选 6 个、每专家宽度 3072；论文说明该设计沿用 DeepSeekMoE 的细粒度分割路线。【原文 PDF p.7、p.25】

### 2.3 router 如何选择专家：`sqrt(softplus)` 不是两次串联变换

router 先用当前 token 表示 `x_t` 与每个专家的路由向量 `u_e` 做点积，得到原始亲和度 logit `z_{t,e}`。V4 的关键改动是：**把 V3 的 Sigmoid 激活替换为 `sqrt(softplus)`，不是先 sigmoid 再做一次 sqrt(softplus)**。

<!-- formula-latex
z_{t,e}=x_t^T u_e,\qquad s_{t,e}=\sqrt{\operatorname{softplus}(z_{t,e})}=\sqrt{\log(1+e^{z_{t,e}})}
-->

![DeepSeek-V4 router 的亲和度变换](assets/formulas/formula-011.png)

随后，路由选择可概括为对 `s_{t,e}` 加上负载均衡 bias 后取 top-k；V4 继承 V3 的无辅助损失路由机制，bias 主要影响“选谁”，不直接作为专家输出的混合权重。论文没有公开足以独立复现的完整 router 伪代码，因此下面的选择式是机制示意，不把未披露的归一化细节伪装成 V4 新公式。

<!-- formula-latex
\mathcal{S}_t=\operatorname{TopK}_{e}(s_{t,e}+b_e),\qquad y_t=E_{\rm shared}(x_t)+\sum_{e\in\mathcal{S}_t}g_{t,e}E_e(x_t)
-->

![V4 先加负载 bias 再取 top-k 的路由流程](assets/formulas/formula-012.png)

为什么换成这个函数？这是对形状的理解，而不是论文给出的单独定理：Sigmoid 把得分限制在 0 到 1，强正、强负 logit 都容易饱和；`softplus` 保持单调且为正，再开平方会压低增长速度，同时不像 Sigmoid 那样有上界。这样既保留强匹配的排序差异，又避免分数随 logit 线性变大。V4 原文只明确了替换关系，没有给出完整消融来证明某个单独性质。

自拟例子：某个 token 是 `证明`，router 对“数学符号”“形式推理”“中文表达”“代码”四类专家的得分分别为 0.92、0.88、0.61、0.10。若 top-k=2，只执行前两个；下一个 token 是逗号时，路由组合可能改成“中文表达 + 通用结构”。专家并不是固定对应人类命名的主题，这些名称只是帮助理解。

### 2.4 哈希路由：前 3 个 MoE 层为什么不看上下文

哈希路由与后续学习式 router 的区别是：它不从上下文表示计算专家亲和度，而是根据输入 token ID 经过预先定义的 hash 函数，直接得到目标专家。相同词元 ID 在这几层通常会落到相同的专家位置；例如 `the` 的 token ID 映射到专家 17，`函数` 的 token ID 映射到专家 92。这里的数字只是示意，论文没有公开具体 hash 函数。

它的作用更像一个确定性的早期分片：训练刚开始时，表示尚未形成稳定语义，直接用学习式 router 可能产生热点；hash 能先把词元流分散到专家。代价是早期路由不能根据句子上下文改变，因此 V4 只在前 3 个 MoE 层使用，后续层再交给表示驱动的 router。必须区分“前 3 个 MoE 层的 hash routing”和“前两层注意力的 HCA/纯滑窗配置”。【原文 PDF p.7、p.24-25】

### 2.5 MoE 真正难在哪里：把 V4 的处理放回一次完整前向

一个 token 在普通 V4 MoE 层中大致经历下面的顺序：

1. 计算所有路由专家的 `z` 和 `s`。
2. 在选择分数中加入每个专家的动态 bias，取 top-6；共享专家不需要竞争，始终执行。
3. 按 expert parallelism 把 token dispatch 到持有目标专家的 GPU。
4. 每个选中专家执行自己的 SwiGLU FFN，得到 6 份结果；共享专家也得到 1 份结果。
5. 用不含负载 bias 的路由权重聚合路由结果，并与共享专家结果相加，再 combine 回原 GPU。

困难不在某一个公式，而在这条链上的耦合：热点专家会造成容量溢出和 all-to-all 等待；专家过窄会让小矩阵低效；每个专家看到的 token 子集不同，训练信号又天然稀疏。V4 的针对性处理如下：

| 难点 | 会发生什么 | V4 的处理 |
| --- | --- | --- |
| 负载不均 | 热门专家塞满，其他专家闲置；慢卡决定整步耗时 | auxiliary-loss-free 的动态 bias 进行全局均衡，另加很小的序列级平衡损失 |
| 能力塌缩 | router 总选少数专家，专家分工退化 | 路由偏置持续修正负载；前 3 个 MoE 层的哈希路由提供确定分散 |
| 通信开销 | token 要跨 GPU 发给专家，all-to-all 成为瓶颈 | 细粒度专家、并行布局和大规模系统协同；论文没有把硬件拓扑完整公开 |
| 小矩阵效率 | 单专家变窄后矩阵乘更小，GPU 利用率可能下降 | 用更大 batch、融合 kernel 和专家并行摊薄开销 |
| 训练信号稀疏 | 每个专家只看到被路由来的 token，数据不足会欠训练 | 超大 token 规模和全局负载均衡增加覆盖 |

“无辅助损失”需要精确说：V4 的**全局**负载均衡主要是 auxiliary-loss-free 的动态 bias，而不是把一个很大的均衡项加到主语言建模损失里；但 V4 并非完全没有 balance loss。训练时每个专家有一个只用于选择的 `b_e`：全局 batch 统计专家负载，过载专家的 bias 下调，欠载专家的 bias 上调，V4 给出的更新速度是 0.001。由于它不直接进入最终输出权重，语言建模梯度不必被强均衡目标牵着走。与此同时，V4 仍加了权重 0.0001 的 sequence-wise balance loss，防止某一条序列内部极端集中。因此准确表述是：**全局均衡无辅助损失，局部序列均衡保留极小辅助损失**。【原文 PDF p.7、p.25-26】

> **理解重点**
>
> MoE 的目标从来不是“平均使用专家”本身，而是在不伤害 token-专家匹配质量的前提下，让每台设备的工作量接近。若为了均衡强迫不相关 token 进入错误专家，统计很漂亮，模型却会变差。

## 3. mHC：为什么要把一条残差流扩展成四条

### 3.1 先把 A、B、C 放回普通残差连接

普通 Transformer 子层只有一条残差流，写作 `x_{l+1}=x_l+F_l(x_l)`。mHC（Manifold-Constrained Hyper-Connections）把这条流扩展成 4 条，但**并没有把注意力或 FFN 的 hidden size 变成 4 倍**。令 `d` 为层的 hidden size，`X_l` 为某个 token 在第 `l` 层之前的四路状态：

<!-- formula-latex
X_l\in\mathbb{R}^{4\times d},\qquad A_l\in\mathbb{R}^{1\times4},\quad B_l\in\mathbb{R}^{4\times4},\quad C_l\in\mathbb{R}^{4\times1}
-->

![mHC 四路状态与三个映射的形状](assets/formulas/formula-013.png)

三者可以这样理解：

- `A_l` 是**读入映射**：把四路各自的 d 维状态按权重混成一个 d 维向量，送给本层 `F_l`（注意力或 MoE）。
- `F_l` 是普通子层，输入和输出仍然都是 d 维；它并不知道外面有四路残差。
- `C_l` 是**写回映射**：把 `F_l` 的一个 d 维输出按四个权重分发回四路。
- `B_l` 是**旧状态混合映射**：即使本层没有产生新内容，也让四路旧状态彼此交换后继续向下一层传播。

所以完整更新式是：

<!-- formula-latex
X_{l+1}=B_lX_l+C_lF_l(A_lX_l)
-->

![mHC 的四路残差更新](assets/formulas/formula-014.png)

把 `A=[1,0,0,0]`、`B=I`、`C=[1,0,0,0]^T` 代入，就退化成普通残差连接。四路不应被理解为四个固定语义槽；“词法/局部/全局/任务”只是帮助建立直觉，论文没有给它们贴这种标签。

### 3.2 为什么自由的 HC 会不稳定

如果 `B` 是完全自由的 4×4 矩阵，连续多层相乘后，某些方向可能被反复放大，另一些方向被压扁，导致激活或梯度爆炸/消失。mHC 的核心不是“四路”本身，而是把 `B` 限制在双随机矩阵集合（Birkhoff polytope）：

<!-- formula-latex
B_l\mathbf{1}=\mathbf{1},\qquad B_l^T\mathbf{1}=\mathbf{1},\qquad (B_l)_{ij}\geq0
-->

![mHC 残差混合矩阵的双随机约束](assets/formulas/formula-015.png)

每一行和每一列都为 1，意味着每条新流收到的总混合量、每条旧流送出的总混合量都受控；该矩阵的谱范数不超过 1，深层堆叠时不容易产生整体放大。`A`、`C` 也不是任意实数：原始参数分别经过 `A=sigmoid(Ã)`、`C=2sigmoid(Ĉ)`，保证非负且有界。

实现上，`B` 的原始矩阵先取指数保证为正，再交替做行归一化和列归一化（Sinkhorn-Knopp）；V4 使用 20 次迭代。三组映射的原始参数由归一化后的四路状态和静态参数共同生成，因此它们既能随 token 改变，又保留可学习的静态基线。【原文 PDF p.7-8，Equation 2-8】

### 3.3 一个四路数字例子

若旧状态的某个标量近似为 `[1,0,0,0]`，普通残差只能把它原样带到下一层。一个合法的 `B` 可以把它按 `[0.4,0.3,0.2,0.1]` 的比例分散到四路；但由于每一列也必须求和为 1，其他旧流同样要以受控方式分配。这个例子只说明“混合但不任意放大”，不代表真实网络中四路具有固定含义。

### 3.4 mHC 的收益与代价

- **收益**：跨层信息有多条显式通路，子层可以选择从哪些路读取、向哪些路写回。
- **稳定性**：双随机 `B`、有界 `A/C` 与 Sinkhorn 投影共同限制信号尺度。
- **代价**：需要保存四路状态，并额外生成/约束映射；它不是“四倍免费记忆”，也会增加实现复杂度。
- **证据边界**：原文给出大规模训练结果，但没有把 mHC 与所有注意力、MoE、Muon 组合做成可完全复现的正交消融。

## 4. CSA 与 HCA：百万 token 到底怎样被读取

### 4.1 先区分“交错的层”与“同层的分支”

普通自注意力对长度 `L` 的 prefill 计算和注意力矩阵都近似随 `L²` 增长；decode 时每个新 token 还要读取过去的 KV cache。V4 的配置是**在不同 Transformer 层交错使用 CSA 和 HCA**，而不是当前 query 同时跑 CSA、HCA、局部滑窗三次再把三个结果相加：

| 位置 | DeepSeek-V4-Flash | DeepSeek-V4-Pro |
| --- | --- | --- |
| 前 2 个注意力层 | 纯 sliding-window attention | HCA |
| 后续注意力层 | CSA 与 HCA 交错 | CSA 与 HCA 交错 |
| 每个 CSA/HCA 层的额外局部分支 | 最近 128 个未压缩 KV | 最近 128 个未压缩 KV |

因此，一层 CSA 的“远程部分”是压缩 + 稀疏 top-k，一层 HCA 的“远程部分”是强压缩 + 全量读取；两者各自都带一个局部滑窗分支。局部 KV 与该层选出的压缩 KV 条目在进入核心 MQA 前**拼接成同一个候选集合，使用一次 softmax**，不是三个独立输出简单相加。【原文 PDF p.9-13、p.24-25】

### 4.2 压缩到底压的是什么：先投影，再聚合

设输入隐藏状态为 `H∈R^{n×d}`，`c` 为压缩条目的维度。V4 不是直接把 raw hidden state 做平均，而是先得到一组已经投影过的 KV 候选 `C` 和一组压缩权重 logits `Z`：

<!-- formula-latex
C=HW^{KV},\qquad Z=HW^{Z},\qquad s_{i,j}=\operatorname{softmax}_{j\in\mathcal{W}_i}(Z_{i,j}+B_{i,j}),\qquad C_i^{Comp}=\sum_{j\in\mathcal{W}_i}s_{i,j}\odot C_j
-->

![CSA 与 HCA 的 token-level KV 压缩](assets/formulas/formula-016.png)

`W^{KV}` 和 `W^Z` 是训练参数，`B` 是可学习的位置偏置，`⊙` 是逐通道乘法。压缩条目 `C_i^{Comp}` 已经是 c 维 latent，不再拆成一份 K 和一份 V；在核心注意力里它被刻意复用为**同一个 key 和 value**。这就是“压缩条目既参与位置匹配，又作为内容读取”的准确含义：同一向量先与 query 做点积决定权重，再按该权重被加回输出。

CSA 的细节是：`m=4`，每个条目由两个相邻的 m-token 片段（共 2m=8 个位置）做重叠压缩；相邻条目共享一侧片段，减少块边界丢信息。HCA 使用 `m'=128`，每 128 个 token 压成一个条目且不重叠。【原文 PDF p.9-12，Equation 9-12、20-23】

### 4.3 CSA 的 Lightning Indexer：先检索，再精读

CSA 不直接对所有压缩条目运行昂贵的核心 attention。它另外生成压缩后的 indexer keys，用低秩 indexer query 计算轻量分数，再取 top-k：

<!-- formula-latex
\mathcal{S}_t=\operatorname{TopK}_{s}\ I_{t,s},\qquad I_{t,s}=\sum_{h=1}^{n_h^I}w_{t,h}^I\operatorname{ReLU}\left(q_{t,h}^I\cdot K_{s}^{I,Comp}\right)
-->

![CSA 的 Lightning Indexer 选择远程压缩条目](assets/formulas/formula-017.png)

V4-Flash 选择 top-512，V4-Pro 选择 top-1024；真正的核心 MQA 只对这些远程候选和最近 128 个局部 KV 进行计算。自拟例子：100 万 token 先被压成约 25 万个 `m=4` 条目，indexer 选出 512/1024 个候选，核心 attention 再精读；如果 indexer 漏掉证据，后面的 core 无法补救。论文没有按语言、位置和任务类型完整公开 recall@k 曲线。【原文 PDF p.9-13、p.25】

### 4.4 HCA：全局覆盖，但不做 top-k

HCA 同样先把 `H=1M` 的隐藏状态压成约 `1M/128≈7813` 个条目，然后对这些条目做稠密 MQA，不经过 Lightning Indexer。可以把 CSA 理解为“候选精细的远程搜索”，把 HCA 理解为“覆盖完整但更粗的全局目录”；交错使用是为了同时拥有召回能力和全局可达性。

### 4.5 最近 128 个 token 的滑窗怎样融合

对当前 query `t`，一层 CSA/HCA 先构造两类候选：

1. **远程候选**：CSA 是前面完成压缩且满足因果条件的 top-k 条目；HCA 是全部已完成压缩条目。
2. **局部候选**：当前 token 之前最近 `n_win=128` 个 token 的未压缩 KV。

因果条件意味着 query 不能读取包含自己的压缩块，所以滑窗负责补上当前块内和最近局部的精确信息。它不应简单理解成“CSA 只负责第 129 个 token 以前”：论文明确了“只取先前的压缩块 + 额外 128 滑窗”，但没有说一定把两者重叠位置去重。因此局部窗口是精确的近邻通路，压缩分支是远程/全局通路，二者在实现上组成一个联合候选序列。

### 4.6 Shared-KV MQA、Partial RoPE 与输出逆旋转

每个压缩条目同时充当 key 和 value，是为了把 KV cache 存储从两份 latent 降为一份；query 仍可通过低秩 down/up projection 生成多个 query heads。核心 attention 对“远程压缩条目 + 局部 KV”这个拼接集合做一次 MQA，随后把多个 head 分组投影回 hidden size。

V4 的 partial RoPE 确实与教科书式注意力不同：原文明确写的是对 query、KV entries **以及 core attention outputs** 的最后 64 维施加 RoPE。标准 Transformer 通常不旋转 V；V4 由于同一压缩向量必须同时做 K 和 V，选择了“共享向量也旋转，再在输出端补偿”的设计。

<!-- formula-latex
q_i^{R}=R(i\omega)q_i,\qquad c_j^{R}=R(j\omega)c_j,\qquad (q_i^{R})^Tc_j^{R}=q_i^TR((j-i)\omega)c_j
-->

![Partial RoPE 让 query-key 点积感知相对位置](assets/formulas/formula-018.png)

如果把旋转后的 KV 同时当 value，核心输出中的一项近似是 `α_{ij}R(jω)c_j`；V4 再对输出最后 64 维施加位置 `-i` 的 RoPE：

<!-- formula-latex
R(-i\omega)\sum_j\alpha_{ij}R(j\omega)c_j=\sum_j\alpha_{ij}R((j-i)\omega)c_j
-->

![输出端逆旋转把绝对相位变成相对相位](assets/formulas/formula-019.png)

所以这里的“inverse RoPE”不是把整个 value 还原成完全无位置的内容，而是把输出中的绝对源位置相位改写成相对于 query 的相位。之所以只对最后 64 维做逆旋转，是因为 V4 只在这 64 维施加了 partial RoPE；其余维度从未旋转，不能也无需逆旋转。论文给出了这一选择，但没有公开“64 维优于其他比例”的完整消融。【原文 PDF p.12-13】

attention sink 是额外的可学习 sink logit：它加入 softmax 分母，却不对应真实 token，使一个 head 在没有相关内容时可以把总注意力质量降到接近 0，而不是被迫平均读取某些历史条目。

### 4.7 成本数字怎样读

在 1M context 下，报告给出两组相对基线：

- 相比常见 BF16 GQA-8，V4 的压缩注意力 KV cache 约为 2%。【原文 PDF p.13】
- 相比 DeepSeek-V3.2，Pro 的单 token FLOPs / KV cache 为 27% / 10%，Flash 为 10% / 7%。【原文 PDF p.1，Figure 1】

这些数字不是跨厂商的统一速度比。真实吞吐还受 prefill/decode 比例、batch、显存、通信、kernel、top-k 访问随机性和硬件影响。

## 5. 其他架构与优化组件

### 5.1 MTP：训练时预测多个未来 token

主语言建模只预测下一个 token。MTP（Multi-Token Prediction）再让辅助模块预测更远的位置，使隐藏状态更早编码后续信息。它仍然是自回归 next-token 目标的辅助项，不是把主模型改成一次输出整段文本。

<!-- formula-latex
\mathcal{L}=\mathcal{L}_{\rm next}+\lambda_{\rm MTP}\sum_{d=2}^{D}\mathcal{L}_{t+d}
-->

![主 next-token loss 与 MTP 辅助目标](assets/formulas/formula-007.png)

V4 的 MTP loss weight 在主要训练阶段为 0.3，进入 learning-rate decay 时降到 0.1。这里的 0.3/0.1 是**损失项系数**，不是学习率；Flash 的主学习率约为 `2.7×10^-4→2.7×10^-5`，Pro 约为 `2.0×10^-4→2.0×10^-5`。V4 报告只说明沿用 V3 的 MTP 配置，并没有把它描述为官方必须开启的 speculative decoding 部署策略。MTP 在一般系统中确实可以被复用为 draft，再由主模型验证，但这是通用工程用法，不应写成 V4 报告已经测量或正式推荐的结论。【原文 PDF p.6-7、p.25-26】

### 5.2 先理解 AdamW：逐元素的自适应步长

AdamW 为每个参数元素维护梯度的一阶矩 `m` 和二阶矩 `v`，再用 `m/√v` 调整每个元素的步长；weight decay 则与梯度更新解耦。它对向量、标量和稀疏/不规则参数很方便，但它主要在“每一个元素”上做缩放，不会直接看一个矩阵的整体方向。

<!-- formula-latex
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\qquad W_t=(1-\eta\lambda)W_{t-1}-\eta\,\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}
-->

![AdamW 的逐元素自适应更新](assets/formulas/formula-020.png)

### 5.3 Muon：先看矩阵方向，再更新

Muon 主要用于 V4 的二维权重矩阵。它先累积动量，再把动量矩阵做近似正交化：若矩阵的 SVD 是 `M=UΣV^T`，理想的极分解方向是 `UV^T`，相当于把不同奇异方向的尺度拉到更均衡，而不是让某个奇异值特别大的方向独占更新。这样做对大矩阵的整体几何更有针对性；embedding、LM head、RMSNorm 权重、mHC 的静态 bias/gating factor 并不适合强行当作普通大矩阵处理，因此 V4 保留 AdamW。

<!-- formula-latex
M=U\Sigma V^T\quad\Longrightarrow\quad\operatorname{polar}(M)\approx UV^T
-->

![Muon 近似矩阵梯度的极分解方向](assets/formulas/formula-021.png)

Muon 不通过昂贵的 SVD，而用 Newton-Schulz 迭代近似这一方向。对已经归一化的 `M_0`，V4 使用：

<!-- formula-latex
M_k=aM_{k-1}+b(M_{k-1}M_{k-1}^T)M_{k-1}+c(M_{k-1}M_{k-1}^T)^2M_{k-1}
-->

![Muon 的 Newton-Schulz 矩阵迭代](assets/formulas/formula-022.png)

具体是前 8 次使用 `(a,b,c)=(3.4445,-4.7750,2.0315)`，把奇异值快速推近 1；最后 2 次切换为 `(2,-1.5,0.5)`，让其稳定在 1 附近。算法随后还做 Nesterov 动量、更新 RMS 重标定和 weight decay。论文没有声称 Muon 在所有模块或所有模型规模上都优于 AdamW；它只是把“矩阵方向均衡”作为大规模二维权重的优化偏置。【原文 PDF p.14，Algorithm 1】

### 5.4 V4 的实际分工

| 参数类别 | 优化器 | 原因 |
| --- | --- | --- |
| 注意力、MoE、投影等主要二维矩阵 | Muon | 适合对整体矩阵方向做正交化更新 |
| embedding 与 prediction/LM head | AdamW | 词表维度大、结构特殊，未强行做矩阵极分解 |
| RMSNorm 权重 | AdamW | 逐通道缩放向量，不是典型大矩阵 |
| mHC 静态 bias 与 gating factor | AdamW | 标量/小向量门控，保留逐元素自适应性 |

因此，Muon/AdamW 是按参数几何形状分工，而不是一个简单的“新优化器全面替代旧优化器”。【原文 PDF p.14、p.25-26】

## 6. 预训练数据：公开的是管线，不是完整配方

### 6.1 数据域与构建原则

| 数据域 | 报告披露的处理 | 主要作用 | 未披露部分 |
| --- | --- | --- | --- |
| 网页 | 延续 V3 管线，减少自动生成、模板化与低信息网页 | 通用知识、语言覆盖 | 域名清单、许可证比例、各过滤阈值 |
| 数学 / 科学 | 强化高质量数学、技术材料 | 推理与可验证训练基础 | 精确 token 数与混合比例 |
| 代码 | 源级组织、FIM、跨源打包、样本级 mask | 代码补全、仓库理解 | 仓库许可分布、去污染细节 |
| 多语种 | 扩大语言覆盖并做质量控制 | 非英语通用能力 | 每种语言占比 |
| 长文档 | 论文、报告、书籍等长材料 | 真实长距离依赖 | 自然长文与合成长任务比例 |
| Agent 数据 | mid-training 增加工具和环境交互内容 | 后续 Agent RL 的先验 | 轨迹来源、成功率、清洗规则 |

### 6.2 数据构造的真正关键

训练数据的核心不是“把所有高分网页混起来”，而是同时处理四个矛盾：

1. **质量与覆盖**：过滤越严，噪声越少，但冷门知识和低资源语言也会被删掉。
2. **难度与可学性**：全是容易样本浪费算力，全是极难样本又没有稳定梯度。
3. **域比例与迁移**：代码/数学能强化推理，但过量会损伤自然语言和知识覆盖。
4. **长文真实性与任务密度**：简单把短文拼到 1M，只教会“能装下”；需要证据分散、跨段关联和工具轨迹，才能教会“怎样使用”。

报告没有公开像 Qwen3 那样的 proxy model 数据混合消融细节，因此不能断言 V4 用何种小模型搜索得到各域配比。可以确认的是：V4 把长文、agentic 数据、代码/数学、跨源 packing 和样本级 attention mask 作为整套管线的一部分。【原文 PDF p.24】

### 6.3 仍然是自回归“无人工标签”训练吗

基础预训练的主体仍是 next-token prediction：给定前缀预测下一个真实 token。标签来自文本自身的右移，因此通常叫 self-supervised，而不是严格意义的“无监督”；其交叉熵为：

<!-- formula-latex
\mathcal{L}_{\rm NTP}=-\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t})
-->

![自回归 next-token 交叉熵](assets/formulas/formula-008.png)

数据筛选、重写、合成长任务和工具轨迹可能使用模型或规则，但这不改变主体损失的形式。MTP 只是增加未来位置的辅助预测。

## 7. 百万上下文是怎样训练出来的

### 7.1 长度与稀疏性的双课程

V4 不是从第一步就用 1M 和完整 CSA：

| 阶段 | 序列长度 | 注意力/训练动作 | 为什么这样安排 |
| --- | --- | --- | --- |
| 早期 | 4K | 以稠密训练建立语言和知识能力 | 成本低、优化稳定、吞吐高 |
| 中期 | 16K | 增加中长依赖 | 平滑扩大位置分布 |
| 长序列 | 64K | Flash 先预热 indexer，再联合稀疏注意力 | 先让检索器学会找到候选，减少突然漏检 |
| 最后 | 1M | 长文与合成长程任务，完整混合注意力 | 对齐最终窗口与系统路径 |

Flash 前 1T token 使用稠密注意力；Pro 的稠密阶段更长。Flash 总训练 32T，Pro 33T。batch 分别逐步增至 75.5M 和 94.4M token；峰值学习率分别约 2.7e-4 和 2.0e-4，结尾降至十分之一。【原文 PDF p.25-26】

### 7.2 为什么不能只在最后把位置上限改成 1M

窗口扩大带来三种分布变化：

- 位置跨度改变：模型要学会跨很远的证据关联。
- 注意力候选改变：CSA indexer 要在更多条目中维持召回。
- 优化统计改变：同一 batch 的序列条数变少，token 相关性和显存压力上升。

因此 1M 训练既是位置适配，也是检索器、压缩器和数据任务的联合适配。只改配置允许输入更长，不会自动得到稳定的 1M 检索能力。

### 7.3 训练稳定性保护

- **anticipatory routing**：发生损失尖峰时，用历史参数估计路由并临时保护专家分配；触发期约增加 20% wall-clock 成本，不是全程开启。
- **SwiGLU clamp**：线性分支裁剪到 [-10, 10]，gate 上界设为 10，抑制少数激活爆炸。
- **mHC 约束**：限制跨层混合的谱尺度。
- **负载 bias 与序列平衡损失**：全局均衡更新速度 0.001，序列平衡权重 0.0001。

这些机制说明大规模稀疏模型的稳定性来自多层保险。报告仍未给出所有尖峰的根因分布，也没有证明这些保护对任意规模都最优。【原文 PDF p.25-26】

## 8. 后训练：先专精，再汇总

### 8.1 三种推理强度不是三个独立基座

V4 训练 non-thinking、high、max 三种推理模式。它们共享模型能力，但使用不同的输出预算、长度约束和训练分布：non-thinking 重视直接回答；high 允许长推理；max 面向最难题和更长工具轨迹。

### 8.2 领域专家怎样得到

后训练先按数学、代码、Agent、通用指令等域建立专家模型：

1. 从预训练 checkpoint 出发，用领域 SFT 数据学习回答格式、思考与工具协议。
2. 对可验证任务，用规则、单元测试、答案检查器等给出结果奖励。
3. 对难验证任务，用 rubric 和生成式奖励模型判断质量。
4. 使用 GRPO 类组内相对策略优化，提高能得到高奖励的轨迹概率。

原文说专家经过 sequential fine-tuning 和 GRPO，但没有完整公开每个域的 SFT 条数、采样温度、组大小、所有超参数与数据来源比例。【原文 PDF p.28-31】

一个常见的 GRPO 形式是：对同一问题采样一组回答，以组内均值和方差标准化 reward，再对 token 概率做 clipped policy update。下面是通用机制解释，不是论文逐字给出的 V4 完整目标：

<!-- formula-latex
A_i=\frac{r_i-\operatorname{mean}(r)}{\operatorname{std}(r)+\epsilon},\qquad \rho_{i,t}=\frac{\pi_\theta(y_{i,t})}{\pi_{\rm old}(y_{i,t})}
-->

![GRPO 的组内相对优势与策略比率](assets/formulas/formula-009.png)

### 8.3 冷启动、SFT 与 thinking 内容

“长思维链冷启动”通常是先用带推理过程的高质量示范做 SFT，使模型学会在最终答案前生成推理轨迹，然后再进入 RL。若训练样本的 assistant 输出中包含 `<think>...</think>`，且这些 token 没有被 loss mask，它们和最终答案一样受到 token-level 交叉熵监督。

V4 报告说明了不同推理模式、领域 SFT 与 RL 的整体框架，但没有逐条公开冷启动样本格式，也没有明确回答每个 batch 是否同时混有 `/think` 和 `/no_think` 两类样本。因此本文不能把某种业界常见格式写成 V4 的论文事实。

### 8.4 工具轨迹中的 interleaved thinking

V4 使用 DSML/XML 统一工具调用。工具任务中，模型可能按下列序列交替输出：

```text
<think>确定需要搜索的证据</think>
<tool_call>search(...)</tool_call>
<tool_result>...</tool_result>
<think>根据结果修改计划</think>
<tool_call>read_url(...)</tool_call>
<final>...</final>
```

在连续工具任务里，历史 thinking 可被保留，避免每轮从零恢复计划；一般聊天在新用户消息到来时会丢弃旧 thinking，减少上下文污染。【原文 PDF p.30-31】

Quick Instruction tokens 则让模型并行预测“是否搜索、查询词、标题、来源权威性、域名、是否 read_url”等控制字段。多个小预测共享已经计算的 KV cache，降低串行工具决策延迟。【原文 PDF p.31-32】

### 8.5 可验证奖励与生成式奖励模型

| 任务 | 典型奖励 | 优点 | 风险 |
| --- | --- | --- | --- |
| 数学答案 | 解析最终答案后精确匹配 | 客观、便宜 | 正确答案可能来自错误/投机过程 |
| 代码 | 编译、单元测试、隐藏测试 | 与可执行结果一致 | 测试覆盖不足会被钻空子 |
| 工具任务 | 环境最终状态、步骤约束 | 可训练长行动链 | 环境故障可能被误当模型失败 |
| 写作/研究 | rubric + 生成式 reward model | 可覆盖开放任务 | judge 偏好、长度偏差、可被 reward hacking |

V4 还让生成式奖励模型本身通过 RL 提升判断能力。这比单一标量 reward model 更能输出理由与多维评价，但不会自动消除 judge 偏差。【原文 PDF p.29-30】

### 8.6 多教师在策略蒸馏（OPD）

训练完十余位领域教师后，V4 不做参数平均，而是在**学生自己采样的轨迹**上询问相关教师。这样蒸馏面对的是学生真正会访问的状态分布，减少只在教师轨迹上学习造成的 exposure mismatch。

论文使用全词表 reverse KL，并按教师权重聚合：

<!-- formula-latex
\mathcal{L}_{\rm OPD}=\sum_i w_i\,D_{\rm KL}\!\left(\pi_\theta(\cdot\mid s)\,\Vert\,\pi_i(\cdot\mid s)\right)
-->

![V4 多教师在策略 reverse-KL 蒸馏](assets/formulas/formula-010.png)

reverse KL 更强调学生不要把概率放到教师认为不合理的 token 上，倾向于模式集中。V4 计算完整词表分布，而不是只看采样 token；系统先缓存教师 hidden state，再重建 logits，并按需装载教师，降低十余模型同时驻留的成本。【原文 PDF p.32-35】

### 8.7 QAT 与 rollout 系统为什么属于训练方法

- MoE 专家权重和 CSA indexer 的 Q/K 做 FP4 QAT，使模型在训练时适应部署量化误差。
- indexer 打分先用 FP32 累积、再转 BF16；FP4 top-k 实现约 2 倍速度且报告召回率 99.7%。
- WAL 记录 token-level rollout 和 KV 状态；若长轨迹中断，可从检查点继续。若每次中断都整条重生成，会系统性偏向短回答。
- DSec 提供函数、容器、microVM 与完整 VM 等隔离级别，支撑数十万并发环境。

这些系统不是附录杂项：没有可恢复长 rollout、低成本教师推理和稳定沙箱，长上下文 RL 的目标函数无法以合理成本落地。【原文 PDF p.33-35】

## 9. 模型评测：实验在测什么，而不只是得了多少分

### 9.1 统一实验协议

报告把能力分为知识/推理、代码、长上下文和 Agent。主要模型结果使用 temperature=1；non-thinking/high/max 的输出上限约为 8K/128K/384K。Agent 任务最多 500 步、总上下文通常上限 512K，并按任务提供终端、浏览或工具环境。【原文 PDF p.36-38】

不同推理预算会改变结果，因此比较时必须同时看“模型名 + 模式 + 最大输出 + 工具 + harness”，不能只看一个分数。

### 9.2 知识与推理

| 数据集 | 测什么 | 输入 / 输出 | 指标与限制 | 自拟同类小案例 |
| --- | --- | --- | --- | --- |
| MMLU-Pro | 多领域知识与较难选择推理 | 专业问题 -> 选项 | 准确率；可能受训练污染影响 | 给一段经济学条件，选择利率变化后的最可能结果 |
| GPQA Diamond | 研究生级科学推理 | 高难科学选择题 -> 选项 | 准确率；题量有限 | 根据反应路径判断限速步骤 |
| HLE | 跨学科前沿难题 | 混合题型 -> 答案 | judge/答案匹配；工具设置影响大 | 结合一段论文描述推导实验结论 |
| SimpleQA Verified | 事实准确性 | 简短事实问答 -> 短答案 | 需兼顾正确与不乱答 | “某标准首次发布于哪一年？” |

V4-Pro-Max 报告 MMLU-Pro 87.5、SimpleQA Verified 57.9、GPQA 90.1、HLE 37.7。它说明 hard reasoning 强，但 SimpleQA 仍显示事实覆盖与校准并未解决。【原文 PDF p.38，Table 6】

### 9.3 代码：算法题与真实仓库要分开

| 数据集 | 任务单位 | 判分 | 自拟同类小案例 |
| --- | --- | --- | --- |
| LiveCodeBench | 新近竞赛编程题 | 隐藏测试通过率 | 实现带时间限制的区间查询 |
| Codeforces | 竞赛题集合 | 估计 rating / 通过情况 | 从题面推导算法并提交完整程序 |
| SWE-bench Verified | GitHub issue + 代码仓库 | patch 通过测试 | 修复日期解析器在闰秒输入下崩溃 |

Pro-Max 报告 LiveCodeBench 93.5、Codeforces 3206、SWE-bench Verified 80.6。前两者偏独立算法生成，SWE-bench 还要求定位文件、读依赖、修改 patch 和运行测试。SWE 结果强烈依赖 Agent harness，不能把它当纯模型 logits 的直接测量。【原文 PDF p.38】

### 9.4 长上下文：从“能放”到“能找、能合并”

| 数据集 | 能力 | 典型失败 | 自拟同类小案例 |
| --- | --- | --- | --- |
| MRCR | 在极长多轮上下文中找出特定先前回答/证据 | 干扰项变多后选错相似片段 | 在 300 份会议记录中找出唯一一次预算修改并复述理由 |
| CorpusQA | 跨整套文档检索和综合 | 找到局部但无法合并多处证据 | 综合五份合同回答责任如何转移 |

Pro-Max 报告 MRCR 1M 为 83.5、CorpusQA 1M 为 62.0。Figure 9 更重要：MRCR 在 128K 前较稳定，之后随长度下降；1M、8 needles 平均约 0.59（Pro）和 0.49（Flash）。因此“支持 1M”与“1M 无损”是两件事。【原文 PDF p.38-40，Figure 9】

### 9.5 Agent：测的是模型、工具与环境的乘积

| 数据集 | 场景 | 成功条件 | 自拟同类小案例 |
| --- | --- | --- | --- |
| TerminalBench | 终端操作与系统任务 | 最终环境状态通过检查 | 在容器中定位依赖冲突并修复构建 |
| BrowseComp | 多步网页研究 | 最终答案与证据正确 | 查找三份公司公告，核对同一数字的变化 |
| Toolathlon | 多工具组合 | 正确选择、调用并整合工具 | 查天气、日历和交通后安排会议 |

Pro-Max 报告 TerminalBench 67.9、BrowseComp 83.4、Toolathlon 51.8。失败可能来自计划、工具参数、网页变化、沙箱、上下文压缩或最终回答；一个总分不能定位是哪一层出了问题。【原文 PDF p.38】

### 9.6 内部真实任务与证据折扣

报告另测中文写作、搜索、白领任务和内部编码。白领集包含 30 个任务、13 个行业；代码集由 50 余位工程师从约 200 个候选中留下 30 个。它们更贴近产品，但题目、harness 与 judge 没有完全开放，复核性弱于公开 benchmark。【原文 PDF p.41-44】

内部评测适合回答“作者优化的产品场景是否改善”，不适合单独支撑“普遍优于所有模型”。较好的开源实践应附任务样例、judge prompt、人类复核一致率、置信区间和失败样本。

## 10. 证据审计与最终判断

### 10.1 哪些是论文事实，哪些只是解释

| 结论 | 证据等级 | 说明 |
| --- | --- | --- |
| Pro 为 1.6T/49B、33T token、1M context | 强 | 配置表与训练章节明确披露 |
| CSA/HCA 显著降低 KV 与注意力成本 | 较强 | 有公式、配置和相对系统数字；缺少跨硬件完整测量 |
| mHC 的双随机约束限制谱范数 | 强机制证据 | 数学约束明确；端到端增益仍受组合因素影响 |
| 专家有可命名的人类技能 | 弱 / 仅直觉 | 论文没有给每个专家贴主题标签 |
| 1M 上下文等价于无损记忆 | 错误 | 原文曲线在 128K 后下降 |
| 数据混合可被完整复现 | 不成立 | 细粒度比例、来源和污染控制未公开 |

### 10.2 最值得继续追问的问题

- CSA indexer 在不同语言、证据位置、查询改写和任务类型上的 recall@k 是多少？
- mHC、CSA/HCA、Muon、数据升级分别贡献多少，是否有大模型尺度正交消融？
- 1M 下的 prefill 延迟、decode tok/s、并发、KV 驻留、能耗和硬件配置是什么？
- 十余教师之间如何分配状态、冲突时如何定权，OPD 是否牺牲能力多样性？
- 内部 Agent 与白领评测能否公开任务、judge 和环境快照？

> **最终判断**
>
> DeepSeek-V4 最值得学习的是“百万上下文的协同设计”：序列方向用压缩和检索，深度方向用受约束残差，宽度方向用 MoE，训练方向用长度/稀疏课程，后训练方向用领域专家和在策略蒸馏。它也最能提醒读者：一项旗舰能力通常不是某个名词带来的，而是数据、目标函数、数值稳定性和系统共同决定的。

---

如发现原文页码、指标口径或机制解释存在问题，请按仓库贡献指南提交 Issue 或 Pull Request。

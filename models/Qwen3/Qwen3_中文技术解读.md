---
title: "Qwen3 中文技术解读 - 扩展版"
vendor: "Qwen"
model: "Qwen3"
source: "https://arxiv.org/abs/2505.09388"
source_version: "arXiv:2505.09388v1"
language: "zh-CN"
status: "maintained"
last_updated: "2026-09-02"
---

# Qwen3 中文技术解读 - 扩展版

> **一句话判断**：Qwen3 的主线可以概括为：用成熟稳定的 Transformer 与细粒度 MoE 建立高效底座，再通过实例级数据治理、分阶段预训练和思考模式融合，把规模转化为可控的推理能力。

**原始报告**：[查看一手来源](https://arxiv.org/abs/2505.09388)（arXiv:2505.09388v1）  
**文档性质**：原始报告：Qwen3 Technical Report（arXiv:2505.09388v1，2025-05-14）；扩展解释同时整理了读者围绕基础概念、训练机制与评测协议的常见问题。  
**协作约定**：Markdown 是内容源文件；具体数字保留原始 PDF 页码；示意案例不得冒充 benchmark 原题。

| 关键数字 | 含义 |
| --- | --- |
| 235B / 22B | 旗舰总参数 / 激活参数 |
| 64Q / 4KV | 旗舰 GQA heads |
| 36T / 119 | 训练 token / 语言方言 |

## 阅读方法与证据标记

这份扩展版不把专业名词孤立罗列，而是先沿一条 token 的完整数据流解释 Transformer，再说明 MoE 如何替换 FFN，最后回到 Qwen3 的数据、预训练、后训练和评测。

| 标记 | 含义 | 阅读方式 |
| --- | --- | --- |
| 论文事实 | Qwen3 报告直接披露的配置、训练量、流程或结果 | 附原始 PDF 页码；可以作为报告事实引用 |
| 通用机制 | 对 GQA、RoPE、SwiGLU、MoE 等标准技术的原理补充 | 用于理解，不代表 Qwen3 报告逐项给出公式 |
| 合理解释 | 根据机制推导出的设计动机或可能收益 | 不是独立消融结论，不能写成作者已经证明 |
| 论文未说明 | 实现、超参数、数据比例或系统细节未公开 | 不补猜，复现时需要另查代码或做实验 |

> **一句话路线**
>
> 先读第 1-4 章建立基础，再读第 5 章 MoE，随后读第 6-8 章训练流程；最后用第 9-10 章检查评测证据和披露缺口。

## 1. Qwen3 系列与规模数字

| 类别 | 模型 | 旗舰配置 | 共同主干 |
| --- | --- | --- | --- |
| Dense | 0.6B、1.7B、4B、8B、14B、32B | Qwen3-32B | GQA、SwiGLU、RoPE、RMSNorm pre-norm、QK-Norm |
| MoE | 30B-A3B、235B-A22B | 94 层；235B 总参数；22B 激活；128 专家 top-8 | 与 Dense 共享注意力底座，FFN 改为细粒度 MoE |

### 1.1 B、T 与 activated parameters

- B 是 billion，即 10^9，中文常译十亿。235B 表示约 2350 亿总参数。
- T 是 trillion，即 10^12，中文为万亿。36T tokens 表示累计训练约 36 万亿 token。
- 36T 不是 36 万亿条互不重复文档。数据可能跨 epoch 重采样、上采样或由模型合成。
- A22B 表示单 token 前向时大约激活 22B 参数，不会运行全部 235B；未激活专家仍占权重存储。

论文事实：Qwen3 包含 6 个 Dense 和 2 个 MoE 模型；Qwen3-235B-A22B 是旗舰，94 层、64 个 Query heads、4 个 KV heads、128 个专家且每 token 激活 8 个。【原文 PDF p.3，Table 1-2】

> **容易误读**
>
> 激活参数较少主要降低 token 级 FFN 计算，不等于模型只需 22B 的显存，也不保证在线延迟与 22B Dense 相同。MoE 仍有专家通信、权重放置和小 batch 利用率问题。

## 2. 用公式串起一个完整 Transformer Block

设第 l 层输入为 H，形状可理解为 batch × sequence × d_model。一个 Qwen3 Block 先完成注意力子层，再完成 FFN 或 MoE 子层；两个子层都采用 pre-norm 和残差连接。先看完整计算链，具体组件的动机放到第 3 章。

1. **归一化与投影**：H 经 RMSNorm 后生成 Q、K、V
2. **位置与分组**：Q/K 做 QK-Norm 和 RoPE；64Q 映射到 4KV
3. **因果注意力**：计算 masked logits、Softmax，并读取 V
4. **合并与残差**：拼接 64 个 head，输出投影后加回 H
5. **FFN / MoE**：再次 pre-norm；完成通道变换并加第二次残差

### 2.1 第一步：Pre-Norm 与 QKV 投影

先用 RMSNorm 稳定输入尺度，再用三组线性矩阵把同一隐藏状态投影为 Query、Key、Value。Q 表示当前位置想查询什么，K 表示历史位置用什么特征参与匹配，V 是匹配成功后真正取回的内容。

<!-- formula-latex
\widetilde{H}=\mathrm{RMSNorm}(H),\qquad Q=\widetilde{H}W_Q,\quad K=\widetilde{H}W_K,\quad V=\widetilde{H}W_V
-->

![公式 2-1](assets/formulas/formula-001.png)

> 公式 2-1：Qwen3 去掉 QKV bias，因此投影中不再额外加 b_Q、b_K、b_V。

### 2.2 第二步：QK-Norm、RoPE 与 GQA 分组

Q 被拆成 64 个 heads，K/V 被拆成 4 个 heads。每个 Q/K head 先做尺度归一化，再根据 token 位置 p 进行 RoPE 旋转。对第 h 个 Query head，分组函数 g(h) 决定它共享哪一组 K/V。旗舰模型中每 16 个 Q heads 共享一个 KV head。

<!-- formula-latex
\widehat{q}_h=\mathrm{QKNorm}(q_h),\quad \widehat{k}_j=\mathrm{QKNorm}(k_j),\qquad q_h^{(p)}=\mathcal{R}_p\widehat{q}_h,\quad k_j^{(p)}=\mathcal{R}_p\widehat{k}_j
-->

![公式 2-2](assets/formulas/formula-002.png)

> 公式 2-2：QK-Norm 控制点积尺度；完整的 RoPE 旋转矩阵在 3.3 节展开。

<!-- formula-latex
g(h)=\left\lfloor\frac{h}{H_Q/H_{KV}}\right\rfloor=\left\lfloor\frac{h}{16}\right\rfloor,\qquad H_Q=64,\quad H_{KV}=4
-->

![公式 2-3](assets/formulas/formula-003.png)

> 公式 2-3：g(h) 把第 h 个 Query head 映射到对应的 KV head。

### 2.3 第三步：因果注意力

第 h 个 Query head 只与它对应的 K head 做点积。Causal mask 把未来位置设为不可见；Softmax 把 logits 变成概率分布，再对同组 V 做加权求和。

<!-- formula-latex
A_h=\mathrm{softmax}\!\left(\frac{Q_hK_{g(h)}^{\mathsf{T}}}{\sqrt{d_h}}+M_{\mathrm{causal}}\right),\qquad o_h=A_hV_{g(h)}
-->

![公式 2-4](assets/formulas/formula-004.png)

> 公式 2-4：d_h 是单个 head 的维度；M_causal 禁止读取未来 token。

### 2.4 第四步：合并 heads 与第一次残差

64 个 Query heads 的输出被拼接，再经 W_O 投回 d_model。随后与本层原始输入 H 相加，形成注意力子层输出 H_1。

<!-- formula-latex
O=\mathrm{Concat}(o_1,o_2,\ldots,o_{H_Q})W_O,\qquad H_1=H+O
-->

![公式 2-5](assets/formulas/formula-005.png)

> 公式 2-5：残差连接保留恒等信息路径，避免每层都必须重新构造全部表示。

### 2.5 第五步：FFN / MoE 与第二次残差

注意力负责 token 之间的信息交换；第二个子层负责每个 token 内部的通道变换。Dense 模型使用 SwiGLU FFN，MoE 模型由 router 选择少数专家。两者都先对 H_1 做 RMSNorm，完成变换后再加回 H_1。

<!-- formula-latex
Z=\mathrm{RMSNorm}(H_1),\qquad H_2=H_1+\mathrm{FFN}(Z)
-->

![公式 2-6](assets/formulas/formula-006.png)

> 公式 2-6：Dense 与 MoE 的区别集中在 FFN(Z) 如何实现。

<!-- formula-latex
\mathrm{FFN}_{\mathrm{dense}}(Z)=W_{\mathrm{down}}\!\left[\mathrm{SiLU}(W_{\mathrm{gate}}Z)\odot(W_{\mathrm{up}}Z)\right]
-->

![公式 2-7](assets/formulas/formula-007.png)

> 公式 2-7：Dense Qwen3 使用 SwiGLU；⊙ 表示逐元素乘法。

<!-- formula-latex
\mathrm{FFN}_{\mathrm{MoE}}(Z)=\sum_{i\in\mathrm{TopK}(Z)}g_i(Z)E_i(Z),\qquad K=8
-->

![公式 2-8](assets/formulas/formula-008.png)

> 公式 2-8：Qwen3 MoE 从 128 个 routed experts 中为每个 token 激活 8 个。

> **公式边界**
>
> Qwen3 报告直接确认 GQA、RoPE、RMSNorm pre-norm、QK-Norm、SwiGLU 和 128/8 MoE 配置，但没有逐算子给出完整计算图。上述公式用于把这些标准组件连成一致的数据流，不代替代码级实现核对。

## 3. 逐项理解注意力与 FFN 组件

### 3.1 Head 与 GQA：64 个查询视角，4 组历史表示

Head 可以近似理解为不同投影子空间。每个 Query head 使用独立的 W_Q 子矩阵，把同一个隐藏状态投影成不同查询方向，因此可能形成句法、指代、实体或代码依赖等偏好；这些语义由训练涌现，不是人为预先指定。

| 结构 | Q / KV heads 示例 | 缓存与能力 |
| --- | --- | --- |
| MHA | 64 / 64 | 每个 Q head 有独立 K/V，表达最自由，但 KV cache 最大 |
| GQA | 64 / 4 | 每 16 个 Q heads 共享一组 K/V；保留查询多样性并显著降低 KV cache |
| MQA | 64 / 1 | 所有 Q heads 共享 K/V，缓存最省，但共享约束更强 |

64 指 Query head 数，不是一个 K/V 内存在 64 个固定语义方向。Qwen3-235B-A22B 的 64/4 分组意味着理论上 K/V head 数相对同头数 MHA 减少 16 倍；实际端到端显存和速度还受 head dimension、batch、实现与其他缓存影响。【原文 PDF p.3，Table 2】

### 3.2 QK-Norm 与 attention logits

Attention logits 是 Softmax 之前的 QK 点积。如果 Q/K 范数不断变大，logits 会极端化，Softmax 接近 one-hot，可能导致注意力熵快速下降、梯度不稳或 loss spike。QK-Norm 先控制每个 head 的向量尺度，使匹配更多由方向而非范数决定。它归一化的是 Q/K，不是再次归一化 Softmax 结果。

论文事实：Qwen3 去掉 Qwen2 时代的 QKV bias，并引入 QK-Norm，作者给出的目标是稳定训练；报告没有单独的 QK-Norm 消融和稳定性曲线，因此不能量化其独立贡献。【原文 PDF p.3】

### 3.3 RoPE：用旋转把位置写入注意力

RoPE（Rotary Position Embedding，旋转位置编码）位于 QK-Norm 之后、QK 点积之前。它不把一个独立的位置向量直接加到隐藏状态上，而是根据 token 的序列位置旋转 Q 和 K，使内容匹配在点积时自然带上相对距离。理解完整公式要从一个二维旋转开始，再扩展到整个 attention head。

### 3.3.1 二维旋转是基本计算单元

设一个二维向量由横、纵两个坐标组成。位置 p 是 token 在序列中的编号；第 i 个二维组具有自己的角频率，表示序列每前进一步时该组增加的旋转角。当前位置对应的角度等于位置编号乘以该组角频率，再由旋转矩阵执行这次旋转。

<!-- formula-latex
R(\phi)=\left(\substack{\cos\phi\quad-\sin\phi\\ \sin\phi\quad\cos\phi}\right),\qquad \phi_{p,i}=p\omega_i,\qquad \widetilde{x}_p^{(i)}=R(p\omega_i)x_p^{(i)}
-->

![公式 3-1](assets/formulas/formula-009.png)

> 公式 3-1：位置与角频率的乘积是旋转角度，R 是旋转操作，二者与旋转后的向量不是同一个对象。

一个直观例子可以固定原始向量为 (1,0)，并人为令每前进一个 token 旋转 45 度。位置 0、1、2 的结果依次指向右、右上和上方。这个例子故意让三个位置的原始内容向量相同，只隔离位置旋转的效果；真实模型中不同 token 的原始 Q 通常并不相同。

<!-- formula-latex
R(0)\binom{1}{0}=\binom{1}{0},\qquad R(\pi/4)\binom{1}{0}=\binom{\sqrt{2}/2}{\sqrt{2}/2},\qquad R(\pi/2)\binom{1}{0}=\binom{0}{1}
-->

![公式 3-2](assets/formulas/formula-010.png)

> 公式 3-2：二维箭头只是旋转结果的图形化表示；45 度是教学假设，不是真实 RoPE 的固定步长。

### 3.3.2 从二维旋转扩展到 128 维 head

二维旋转矩阵只能直接作用于二维向量。为了把这一操作用于高维 Q/K，RoPE 将一个偶数维 head 人为划分为多个彼此独立的二维子空间。以 128 维 head 为例，相邻两个维度组成一组，共得到 64 组；每组分别旋转后，再重新拼回 128 维向量。

<!-- formula-latex
q_p^{(i)}=\binom{q_{p,2i}}{q_{p,2i+1}},\qquad i=0,1,\ldots,63,\qquad \frac{128}{2}=64
-->

![公式 3-3](assets/formulas/formula-011.png)

> 公式 3-3：64 组不是人为指定的 64 种语义，而是 128 维空间上的 64 个二维旋转平面。

有些代码按相邻维度配对，有些实现把前半维度与后半维度配对；经过维度重排后，两种写法表达的是同一组二维旋转。对 Qwen3 的机制理解而言，关键是每个 Q/K head 被分成多个二维平面，而不是具体存储顺序。

### 3.3.3 多频率位置表示

如果 64 个二维组都以相同速度旋转，它们提供的位置模式会高度重复。RoPE 因此为第 i 组设置不同角频率。前部二维组转得较快，对较小的位置变化更敏感；后部二维组转得较慢，在更长距离上保持缓慢的相位变化。它们可以理解为 64 个转速不同的位置时钟。

<!-- formula-latex
\omega_i=B^{-2i/d_h},\qquad \phi_{p,i}=p\omega_i,\qquad T_i=\frac{2\pi}{\omega_i},\qquad i=0,\ldots,\frac{d_h}{2}-1
-->

![公式 3-4](assets/formulas/formula-012.png)

> 公式 3-4：B 是 RoPE base，d_h 是 head 维度；前三项依次给出角频率、位置角度与旋转周期。

当 head 维度为 128 时，共有 64 个频率。于是同一个位置会在 64 个时钟上产生 64 个不同角度；不同尺度的相位组合起来，构成该位置的多频率表示。

### 3.3.4 单组旋转与完整矩阵

对第 i 个二维组，RoPE 将原始 Query 乘以角度等于“位置乘以该组角频率”的旋转矩阵。Key 使用相同规则，因而相同位置的 Q/K 进入相同的位置坐标系。

<!-- formula-latex
\binom{\widetilde q_{p,2i}}{\widetilde q_{p,2i+1}}=\left(\substack{\cos(p\omega_i)\quad-\sin(p\omega_i)\\ \sin(p\omega_i)\quad\cos(p\omega_i)}\right)\binom{q_{p,2i}}{q_{p,2i+1}}
-->

![公式 3-5](assets/formulas/formula-013.png)

> 公式 3-5：这是单个二维组的完整 RoPE 坐标计算。

把 64 个二维旋转矩阵放入分块对角矩阵，就得到作用于完整 head 的 RoPE 矩阵。这里用 R 表示单个二维旋转，用花体 R 表示整个 head 的旋转。

<!-- formula-latex
\mathcal{R}_p=\operatorname{diag}\!\left(R(p\omega_0),\ldots,R(p\omega_{63})\right),\qquad \widetilde q_p=\mathcal{R}_p q_p,\quad \widetilde k_p=\mathcal{R}_p k_p
-->

![公式 3-6](assets/formulas/formula-014.png)

> 公式 3-6：完整 head 同时执行 64 个速度不同的二维旋转。

### 3.3.5 相对位置在 QK 点积中的形成

设 Query 位于位置 m，Key 位于位置 n。两者先分别按照各自绝对位置旋转；进入点积后，旋转矩阵的乘法会把两个绝对角度合并为角度差，因此最终只显式依赖相对位置 n-m。

<!-- formula-latex
\widetilde q_m^{\mathsf{T}}\widetilde k_n=(\mathcal{R}_m q_m)^{\mathsf{T}}(\mathcal{R}_n k_n)=q_m^{\mathsf{T}}\mathcal{R}_m^{\mathsf{T}}\mathcal{R}_n k_n=q_m^{\mathsf{T}}\mathcal{R}_{n-m}k_n
-->

![公式 3-7](assets/formulas/formula-015.png)

> 公式 3-7：位置 2 到 5 与位置 100 到 103 都对应相对距离 3，在各频率上的相对旋转也相同。

因此 RoPE 的机制不是简单地给 token 附加绝对座位号，而是先用绝对位置旋转 Q/K，再让 QK 点积把绝对相位转化为相对距离。随后除以 head 维度的平方根、加 causal mask 并做 Softmax，得到读取 V 的注意力权重。

Value 不应用 RoPE，因为 Q/K 决定去哪个位置读取，V 是从该位置取回的内容。若不同位置的 V 分别处在不同旋转坐标系中再直接加权相加，聚合结果会混合坐标系；让 V 保持统一内容空间更自然。

> **连续理解**
>
> 位置编号决定 token 坐在哪个序列位置，二维组编号决定使用哪个位置时钟，角频率决定时钟速度；位置与角频率相乘得到当前角度，二维旋转矩阵据此旋转单组 Q/K，完整分块矩阵再同时处理整个 head，最终让 QK 点积形成两个 token 的相对距离。

### 3.4 RMSNorm、gamma 与 pre-norm

<!-- formula-latex
\mathrm{RMSNorm}(x)=\gamma\odot\frac{x}{\sqrt{\frac{1}{d}\sum_{j=1}^{d}x_j^2+\varepsilon}}
-->

![公式 3-8](assets/formulas/formula-016.png)

> 公式 3-8：gamma 是可学习的逐通道缩放向量；RMSNorm 不做减均值。

归一化先消除不稳定的整体幅值，gamma 再让不同特征通道学习合适强弱。Pre-norm 把归一化放到 Attention/FFN 之前，使残差主路保持直接，有利于 94 层旗舰模型的梯度传播。

### 3.5 SwiGLU：候选特征乘上输入相关的门

SwiGLU 有 up branch 与 gate branch。Up branch 产生候选特征，gate branch 通过 SiLU 决定哪些通道应该打开，二者逐元素相乘后再投回 d_model。其完整公式已经在公式 2-7 中给出，这里不再重复。

### 3.6 去掉 QKV bias

QKV 投影从 xW+b 变为 xW。这样略微减少参数与算子，也避免固定偏置持续移动查询和键的基线；在 RMSNorm/QK-Norm 配合下 bias 的必要性更低。报告没有提供独立消融，因此应把它视为简化和稳定性选择，而非主要性能来源。

## 4. Tokenizer：BBPE 如何把文本变成 token

1. **转字节**：文本先编码为 UTF-8 bytes，因此任意 Unicode 字符都有表示
2. **统计 pair**：在训练语料中统计相邻 token pair 的出现频率
3. **反复合并**：把高频 pair 合成新 token，重新统计并继续
4. **冻结词表**：达到目标大小后保存 merge 顺序；推理编码不再重新统计

BBPE 是 byte-level Byte Pair Encoding。它不是每个 token 永远等于一个 byte；高频中文片段、英文词、代码组合和标点序列会通过 merge 形成更长 token。编码新文本时按训练阶段学到的 merge 规则执行。

### 4.1 真实案例：人工智能是 Qwen3 的一个 token

下面不是自造的合并规则，而是用 Qwen 官方发布的 Qwen3 tokenizer.json 实测。输入短语为“人工智能的发展”；其中“人工智能”确实是词表中的一个完整 token。为便于阅读，表中省略了 byte-level 字符的内部显示编码。

| 阶段 | 当前 token 序列 | 发生了什么 |
| --- | --- | --- |
| 原始文本 | 人工智能的发展 | Tokenizer 先按预切分规则得到文本片段，再对片段做 byte-level BPE |
| UTF-8 bytes | E4 BA BA E5 B7 A5 E6 99 BA E8 83 BD | 这是“人工智能”的 12 个真实 UTF-8 bytes；BBPE 的最底层表示从这些 bytes 开始 |
| 合并汉字 | [人, 工, 智, 能] | 冻结的 merge 表先把每个汉字内部的 3 个 bytes 逐级合并成可读汉字片段 |
| 合并词组 | [人工, 智能] -&gt; [人工智能] | 官方 merge 顺序中确实包含“人+工”“智+能”和“人工+智能”这些后续合并 |
| 最终编码 | [人工智能] [的发展] | 对应 token IDs 为 [104455, 103949]；两个 token 可解码回原始短语 |

> **怎样理解这个案例**
>
> “人工智能”成为一个 token，并不是因为 tokenizer 临时发现它是一个词，而是因为训练 tokenizer 时，这段 byte 序列足够常见，相关 pair 被逐级加入 merge 表。模型实际编码时只按已经冻结的顺序执行；不会重新统计当前句子的词频。

实测来源：Qwen/Qwen3-30B-A3B 官方 tokenizer.json。Qwen3 报告说明全系列使用 Qwen tokenizer；该案例用于展示一个真实词表项及其 ID，不代表所有中文词组都会成为单 token。

| 优点 | 代价 |
| --- | --- |
| 任意文本可编码，基本不需要 unknown token；适合中文、多语种、代码和特殊符号；大词表可缩短常见文本序列 | Embedding 与输出层更大；低频 token 可能利用不足；不同语言的 tokenization efficiency 仍不均衡 |

论文事实：Qwen3 使用 Qwen tokenizer，采用 BBPE，词表大小 151,669。【原文 PDF p.3】

## 5. MoE：从大 FFN 到细粒度专家组合

### 5.1 Dense FFN 与 MoE 的差别

| 结构 | 概念公式 | 单 token 行为 |
| --- | --- | --- |
| Dense FFN | y = FFN(x) | 所有 token 都运行同一套 FFN 参数 |
| Sparse MoE | y = sum[g_i(x)E_i(x)]，i 属于 Top-K | Router 计算分数，只运行少数被选专家 |

1. **Router**：对当前 token 产生 128 个专家分数
2. **Top-8**：选择分数最高的 8 个 routed experts
3. **专家 FFN**：被选专家各自处理 token；其余 120 个不运行
4. **聚合**：按路由权重合并专家输出，再进入残差流

论文事实：Qwen3 MoE 有 128 个总专家、每 token 激活 8 个；报告没有公开 router softmax、Top-K 后是否重归一化、capacity factor、token dropping、router 精度和通信拓扑等代码级细节。【原文 PDF p.3】

### 5.2 粗粒度与细粒度 MoE

| 维度 | 粗粒度 MoE | 细粒度 MoE |
| --- | --- | --- |
| 直觉 | 从少数几个大能力包中选少量专家 | 从大量小能力模块中选多个组合 |
| 示例 | 8 个大专家，top-2 | 把每个大专家拆小后可形成 32 个小专家，top-8 |
| 计算控制 | 2 个大 FFN 的激活宽度 | 8 个小 FFN 的总激活宽度可设计为近似相同 |
| 优势 | 结构简单，大矩阵 GPU 利用率较好 | 组合空间更大，专业化粒度更细 |
| 代价 | 专家能力包较粗 | 路由、负载均衡和通信更难；单专家训练 token 更少 |

### 5.2.1 Intermediate width：FFN 中间层到底有多宽

Intermediate width（中间宽度，也常写作 d_ff）是 FFN 把一个 token 的隐藏向量临时扩展到多少个通道。它不是 token 数、专家数或模型层数。若输入隐藏维度是 d_model，SwiGLU 的 up 与 gate 两条分支都从 d_model 扩展到 d_ff，再由 down projection 压回 d_model。

<!-- formula-latex
W_{\mathrm{up}},W_{\mathrm{gate}}\in\mathbb{R}^{d_{\mathrm{ff}}\times d_{\mathrm{model}}},\qquad W_{\mathrm{down}}\in\mathbb{R}^{d_{\mathrm{model}}\times d_{\mathrm{ff}}}
-->

![公式 5-1](assets/formulas/formula-017.png)

> 公式 5-1：d_ff 就是 intermediate width；FFN 参数量与主要矩阵乘计算大体随 d_model × d_ff 增长。

直觉上，d_model 是进入 FFN 前后的“主干宽度”，d_ff 是 FFN 内部暂时展开的“工作台宽度”。工作台越宽，单个专家能容纳的特征变换越多，但参数量和乘法量也越大。MoE 中的每个 expert 本质上就是一套独立的小型 SwiGLU FFN，因此每个专家都有自己的 intermediate width。

| Qwen3-235B-A22B 配置项 | 数值 | 含义 |
| --- | --- | --- |
| hidden_size | 4096 | 每个 token 进入和离开 FFN/MoE 时的 d_model |
| intermediate_size | 12288 | 作为密集 FFN 参照的中间宽度 |
| moe_intermediate_size | 1536 | 单个 routed expert 的中间宽度；即一个小专家的工作台宽度 |
| num_experts_per_tok | 8 | 每个 token 实际激活 8 个小专家 |

<!-- formula-latex
8\times 1536=12288
-->

![公式 5-2](assets/formulas/formula-018.png)

> 公式 5-2：8 个被激活小专家的宽度之和，等于 12288 的密集 FFN 参照宽度。

> **不要把它理解成真正拼接**
>
> 8 个专家的中间张量不会简单拼成一个 12288 维向量再输出。每个专家都独立完成 4096 -&gt; 1536 -&gt; 4096 的变换，最后按 router 权重相加。8 × 1536 只是“总激活中间宽度”，用于比较主要 FFN 算术预算；实际速度仍受路由、通信和小矩阵效率影响。

### 5.2.2 Fine-grained expert segmentation：具体切了什么

细粒度专家切分不是把一个训练好的大专家随手切成若干文件，也不只是把专家编号变多。它在架构层面把每个专家 FFN 的 intermediate width 缩小 m 倍，同时把专家总数与 top-k 都放大 m 倍：每个小专家更窄，但每个 token 可以选择更多小专家。

<!-- formula-latex
N'=mN,\qquad K'=mK,\qquad d'_{\mathrm{ff}}=\frac{d_{\mathrm{ff}}}{m},\qquad K'd'_{\mathrm{ff}}=Kd_{\mathrm{ff}}
-->

![公式 5-3](assets/formulas/formula-019.png)

> 公式 5-3：专家数 N 和激活数 K 同时放大 m 倍，单专家宽度缩小 m 倍，因此总激活宽度保持不变。

| 模型路线 | 公开说明 | 应怎样解读 |
| --- | --- | --- |
| DeepSeekMoE 方法 | 论文正式给出 N -&gt; mN、top-K -&gt; top-mK、单专家宽度除以 m 的定义 | 这是 Qwen3 报告所引用的 fine-grained segmentation 机制来源 |
| Qwen2.5-MoE | 报告称沿用 Qwen1.5-MoE，采用细粒度切分和 shared experts routing | 只公开设计原则；未披露 Qwen2.5-Turbo/Plus 的 N、K、宽度和切分倍数 |
| Qwen3-MoE | 128 个 routed experts，top-8，不设置 shared expert | 继续使用细粒度组合，但把全部激活 FFN 容量交给 routed experts |

因此，“Qwen3 沿用 Qwen2.5-MoE 的 fine-grained expert segmentation”准确含义是继承这条设计原则，不是复用 Qwen2.5 的相同专家参数、权重或未公开超参数。对 Qwen3 旗舰，官方开源配置进一步给出 1536 的单专家宽度和 top-8，使 8 × 1536 = 12288 这条计算关系可以直接核验。【Qwen3 报告 p.3；Qwen2.5 报告 p.3；DeepSeekMoE p.5-6；Qwen3 官方 config.json】

### 5.3 共享专家：以前怎么做，Qwen3 改了什么

| 路线 | 计算形式 | 优点 | 代价 |
| --- | --- | --- | --- |
| 共享 + 路由 | 所有 token 都走 shared experts，再加 top-k routed experts | 共享路径承接基础语法和通用变换；路由早期更稳；减少通用能力在多个专家重复 | 固定计算成本；共享路径可能过强，削弱 routed specialization |
| Qwen3 无共享 | FFN 激活全部来自 top-8 routed experts | 所有 FFN 预算都参与条件路由；组合更灵活，没有永久激活底座 | Router 责任更重；通用能力可能在多个专家重复；更依赖负载均衡 |

论文事实：Qwen3 明确排除 shared experts。合理解释是把全部 FFN 激活容量交给路由并鼓励专家分工；但报告没有给 shared 与 no-shared 的独立消融，因此无法证明去掉共享专家本身贡献了多少。【原文 PDF p.3】

### 5.4 MoE 的关键难点

| 难点 | 会发生什么 | Qwen3 公开应对 |
| --- | --- | --- |
| 专家坍缩 | 少数热门专家收到大部分 token；冷门专家缺梯度，名义容量没有利用 | Global-batch load balancing loss |
| 平衡 vs 专业化 | 局部强制均匀会把同一代码序列分散给所有专家，破坏领域分工 | 在 global batch 而非 micro-batch 上平衡 |
| 离散 Top-K | 早期随机优势可能自我强化；未选专家没有主任务梯度 | 报告未说明额外 router 正则与 warmup |
| All-to-All 通信 | token 需跨 GPU 发给专家再发回；最热专家决定尾延迟 | 报告未披露拓扑、kernel 和专家放置 |
| 小 batch 推理 | 每个专家 token 少，小矩阵 GPU 利用率低；激活参数少不等于 latency 低 | 报告未披露在线推理优化 |
| 容量溢出 | 热门专家超过 capacity 时可能丢 token 或阻塞 | capacity factor 与 dropping 策略未说明 |

### 5.5 Global-batch Load Balancing

常见负载均衡损失可写为 L_balance = N_E × sum(f_i p_i)。N_E 是专家数，f_i 是专家 i 的实际选择频率，p_i 是 router 给该专家的平均概率。某专家同时高频且高概率时，损失增大。

| 计算范围 | 约束效果 | 专业化影响 |
| --- | --- | --- |
| Micro-batch | 每张卡或很小 batch 内就要求专家近似均匀 | 一个 batch 若全是代码，也被迫分给所有专家，专业化受抑制 |
| Global-batch | 跨 micro-batches 和并行设备汇总选择频率，要求语料整体均衡 | 允许代码、数学、自然语言分别偏向不同专家，只需全局负载平衡 |

论文事实：Qwen3 采用 global-batch load balancing loss，并引用专门研究该问题的工作；Qwen3 报告没有给损失系数和 balance batch size。其预训练结果显示，在相同数据下，Qwen3 MoE 可用约 1/5 激活参数达到相近 Dense 性能，但这一结果同时包含架构、路由与训练系统的共同作用，不能隔离某个组件。【原文 PDF p.3、p.5】

> **MoE 总结**
>
> 细粒度专家扩大组合空间，top-8 控制单 token 计算，global-batch balance 缓解专家坍缩且不过度压制专业化；无共享专家则把全部 FFN 容量交给路由。真正困难仍在负载、通信、离散路由和小 batch 推理。

## 6. 36T 训练数据如何构建

### 6.1 数据规模与来源

论文事实：Qwen3 使用约 36T token，覆盖 119 种语言和方言，包含代码、STEM、推理、书籍、多语种文本与合成数据；相比 Qwen2.5，token 约翻倍、语言覆盖约增至三倍。【原文 PDF p.3-4】

| 数据动作 | 公开做法 | 解决的问题 |
| --- | --- | --- |
| PDF 转文本 | Qwen2.5-VL 对 PDF-like 文档 OCR，再由 Qwen2.5 精炼 | 扩展书籍、论文、报告等版式复杂文档 |
| 领域合成 | Qwen2.5、Math、Coder 生成教材、QA、instruction 和 code snippets | 提高数学、代码、推理等能力密集 token 比例 |
| 多语种扩展 | 从 29 扩到 119 种语言与方言 | 提升跨语种覆盖与迁移 |
| 细粒度标注 | 为 30T+ token 标 educational value、field、domain、safety | 支持过滤、组合和实例级采样 |

### 6.2 Source-level、domain-level 与 instance-level

| 粒度 | 示例 | 局限 / 优势 |
| --- | --- | --- |
| Source-level | Common Crawl 50%、Books 15%、Wikipedia 10% | 同一来源内部质量差异巨大，权重过粗 |
| Domain-level | Web、Code、Math、Books、Multilingual 分别设比例 | 比来源细，但仍把一个领域内的优劣样本视为同类 |
| Instance-level | 每篇文档按质量、领域、语言、安全、合成类型等标签决定过滤或采样权重 | 同一网页来源的数学教材可上采样，模板 SEO 可过滤 |

实例级 mixture 的本质不是为每条文档人工设一个独立概率，而是先用标签把样本映射到更细的桶或评分区间，再根据桶的实验价值决定采样和过滤。

### 6.3 Candidate mixture 与 proxy model 消融

| 候选 | 通用网页 | 代码 | STEM | 合成推理 | 目的 |
| --- | --- | --- | --- | --- | --- |
| M0 | 60% | 15% | 15% | 10% | 基线 |
| M1 | 45% | 30% | 15% | 10% | 测试代码上采样 |
| M2 | 40% | 15% | 25% | 20% | 测试推理密度 |
| M3 | 45% | 20% | 20% | 15% | 测试均衡组合 |

1. **固定条件**：Proxy 结构、参数、训练 token、优化器和步数一致
2. **只改 mixture**：调整领域比例、质量阈值、语言配额或合成数据比例
3. **训练评测**：比较 held-out loss 与数学、代码、知识、多语种等 probes
4. **分析边际**：用 M1-M0 等差值判断某一数据动作的收益与副作用

原文事实：Qwen3 只说通过带细粒度标签的小型 proxy models 进行 extensive ablation，并在 instance-level 优化 mixture。上表是这种表述的典型工程解释，不是 Qwen3 公布的真实比例。

| 原文已披露 | 论文未说明 |
| --- | --- |
| 30T+ token 有多维标签；使用小型 proxy；进行大量消融；目标是实例级过滤与组合 | Proxy 参数量、个数、每次 token 预算、候选生成方法、评测目标、搜索算法、最终 mixture、跨规模验证方式 |

### 6.4 我认为数据构造的核心

1. **可测量**：把文档转成带质量、领域、语言、安全标签的实例
2. **可干预**：通过过滤、重采样、合成、OCR 精炼改变数据分布
3. **可实验**：用 proxy 在固定预算下测量各类数据的边际价值
4. **分阶段**：为通用、推理、长上下文阶段使用不同课程，而非固定比例训练到底

> **核心判断**
>
> 真正关键的不是找到一份永远最优的数据配比，而是建立“标签 - 候选 mixture - proxy 消融 - 阶段课程 - 大模型验证”的闭环。在固定算力下，它决定哪些 token 最值得被模型看到。

## 7. 三阶段预训练与长上下文扩展

### 7.1 三个阶段分别改变什么

| 阶段 | 训练量 / 长度 | 数据重点 | 能力目标 |
| --- | --- | --- | --- |
| S1 General | 30T+；4096 | 119 语言、通用文本和世界知识 | 建立语言、知识与广覆盖底座 |
| S2 Reasoning | 约 5T；4096 | 提高 STEM、代码、推理和合成数据比例；加速学习率衰减 | 提高单位 token 的能力密度 |
| Long Context | 数千亿；32768 | 75% 为 16K-32K，25% 为 4K-16K 的长语料 | 适配长程依赖与上下文扩展 |

> **先分清训练长度与推理长度**
>
> Qwen3 的 Long Context 阶段真正用 32,768-token 序列继续预训练；报告再用 YaRN 与 Dual Chunk Attention 在推理阶段做约 4 倍外推，得到多数较大模型的 128K 标称上下文。128K 不是单纯把一个配置数字改大，也不是模型在预训练中已经逐条看过 128K 序列。

训练课程的关键是把覆盖、能力密度与长序列成本拆开：第一阶段广覆盖，第二阶段用较少但更高价值的推理数据强化能力，最后才承担昂贵的长序列训练。【Qwen3 原文 PDF p.4】

### 7.2 RoPE base 的长上下文作用

按照第 3.3 节的频率定义，RoPE base 决定 64 个位置时钟的频率分布。长上下文阶段把 base 从 10,000 提到 1,000,000，本质上是在保持同一套二维旋转机制的同时，重新拉伸其中大多数时钟的周期。

<!-- formula-latex
T_i(B)=\frac{2\pi}{\omega_i(B)}=2\pi B^{2i/d_h},\qquad \frac{T_i(10^6)}{T_i(10^4)}=100^{2i/d_h}
-->

![公式 7-1](assets/formulas/formula-020.png)

> 公式 7-1：base 增大后，除 i=0 的最高频组外，其余组的周期都会不同程度地变长。

因此，同样走过 32K 个位置时，部分慢速二维组不再积累过大的旋转角，更适合保持远距离的位置差异；靠近最高频端、主要反映局部顺序的组变化较小。base 是频率谱超参数，不是上下文长度，也不会给模型凭空增加记忆槽。

> **base 与有效长度**
>
> B=1,000,000 不等于支持 1M token，也不能只改配置而不训练。Qwen3 在新 base 下继续训练数千亿长序列 token，推理阶段还叠加 YaRN 与 DCA；有效上下文仍取决于长序列数据、外推方法和实际评测。

这种调大 RoPE base 的路线通常称为 Adjusted/Adaptive Base Frequency（ABF）。它的目标不是给模型增加记忆槽，而是让长距离位置对应的旋转角更接近模型能够学习的范围。Qwen3 没有单独公布 10,000 与 1,000,000 的消融。【Qwen3 p.4；YaRN p.3-5；Entropy-ABF p.3】

### 7.3 长上下文阶段到底怎样训练

1. **继续预训练**：从 S1/S2 已有权重出发，不重新随机初始化模型
2. **提高序列长度**：训练最大长度从 4096 提到 32768；使用数千亿 token
3. **混合长度**：75% 文本长 16K-32K，25% 长 4K-16K，兼顾长短分布
4. **调整位置频率**：把 RoPE base 设为 1,000,000，让模型在新频率谱下适配长序列

这仍然是 causal language modeling（因果语言模型）预训练：第 t 个位置只能读取到当前为止的 token，并预测第 t+1 个 token。训练文本不需要人工逐 token 标答案，因为原序列中的下一个 token 本身就是监督信号。更准确的名称是 self-supervised learning（自监督学习），日常也常被笼统称作无监督预训练。

<!-- formula-latex
\mathcal{L}_{\mathrm{LM}}=-\frac{1}{\sum_t m_t}\sum_{t=1}^{L-1}m_t\log p_\theta\!\left(x_{t+1}\mid x_{\leq t}\right)
-->

![公式 7-2](assets/formulas/formula-021.png)

> 公式 7-2：m 是有效位置掩码，用于忽略 padding 或不计损失的位置；核心是逐位置的 next-token cross-entropy。

长序列训练并不需要另造一个“长上下文损失”。它主要改变序列长度、数据长度分布和 RoPE 参数；模型只有在预测远处 token 时确实需要前文信息，才会通过同一个 next-token loss 学到长程依赖。自然长文常可只靠局部信息预测，因此高质量长文、跨段依赖和合成检索数据是否充足很关键；Qwen3 报告未披露长语料的详细任务构成。

<!-- formula-latex
\mathcal{L}_{\mathrm{total}}\approx \mathcal{L}_{\mathrm{LM}}+\lambda_{\mathrm{bal}}\mathcal{L}_{\mathrm{balance}}
-->

![公式 7-3](assets/formulas/formula-022.png)

> 公式 7-3：对 MoE，还需要报告中提到的 global-batch 负载均衡正则；平衡系数与精确实现未披露。

> **证据边界**
>
> Qwen3 报告没有单列预训练交叉熵公式、packing 方式、文档边界 mask、每阶段 batch size 和长上下文阶段学习率。公式 7-2 是 decoder-only causal LM 的标准目标；公式 7-3 是依据报告已确认的负载均衡损失给出的概念组合，不能视为公开训练代码。

### 7.4 YaRN：分频段调整 RoPE，并校正注意力尺度

设模型原始训练长度为 L，目标推理长度为 L'，扩展倍率 s=L'/L。直接位置插值会把所有位置压缩 s 倍，等价于把每个 RoPE 频率都改成 omega_i/s。这样虽然能把超长位置的相位压回训练范围，却也会减慢负责局部顺序的高频时钟，使相邻 token 在旋转空间中更难区分。YaRN 的核心是不同频率不使用同一种压缩强度。

<!-- formula-latex
s=\frac{L'}{L},\qquad \lambda_i=\frac{2\pi}{\omega_i},\qquad r_i=\frac{L}{\lambda_i}=\frac{L\omega_i}{2\pi}
-->

![公式 7-4](assets/formulas/formula-023.png)

> 公式 7-4：lambda_i 是第 i 组转一整圈所需的 token 数；r_i 表示该组在原训练窗口内能够旋转多少圈。

YaRN 用 r_i 判断频段：短周期、高频组在训练窗口内已经转过很多圈，主要提供精细的相对位置，因此尽量保持原频率；长周期、低频组只转过很少几圈，超长位置容易进入陌生相位，因此完整插值为 omega_i/s；中频组在两者之间连续过渡。

<!-- formula-latex
\gamma_i=\min\!\left(1,\max\!\left(0,\frac{r_i-\alpha}{\beta-\alpha}\right)\right),\qquad \omega_i'=\left(1-\gamma_i\right)\frac{\omega_i}{s}+\gamma_i\omega_i
-->

![公式 7-5](assets/formulas/formula-024.png)

> 公式 7-5：gamma_i=0 时完整插值，gamma_i=1 时保持原频率，中间取值形成平滑过渡。YaRN 原论文对 LLaMA 推荐 alpha=1、beta=32。

频率调整解决了位置相位问题，但上下文变长后，一个 Query 面对的 Key 数量也显著增加；若 logits 尺度不变，Softmax 概率可能分散到更多位置。YaRN 因此引入温度 t。扩展倍率大于 1 时，推荐公式给出 t&lt;1，相当于温和放大 QK logits，使重要位置重新获得更集中的概率。

<!-- formula-latex
A=\mathrm{softmax}\!\left(\frac{QK^{\mathsf{T}}}{t\sqrt{d_h}}+M_{\mathrm{causal}}\right),\qquad \sqrt{\frac{1}{t}}=0.1\ln(s)+1
-->

![公式 7-6](assets/formulas/formula-025.png)

> 公式 7-6：例如 s=4 时，1/t 约为 1.30，即把 QK logits 放大约 30%。

工程实现不一定需要改写 Softmax。令 c=sqrt(1/t)，提前把旋转后的 Q、K 都乘以 c，就有 Q'K'^T=(1/t)QK^T，数学上与温度缩放完全等价。这个系数还可以合并进预生成的 RoPE embedding，因此可继续复用原有 FlashAttention 等融合注意力算子；Softmax 仍然执行，只是无需修改其内部规则。

<!-- formula-latex
Q'=cQ,\qquad K'=cK,\qquad c=\sqrt{\frac{1}{t}}\quad\Longrightarrow\quad Q'K'^{\mathsf{T}}=\frac{1}{t}QK^{\mathsf{T}}
-->

![公式 7-7](assets/formulas/formula-026.png)

> 公式 7-7：把温度缩放提前到 Q/K，可保持与现有注意力 kernel 的兼容。

> **作用与证据边界**
>
> YaRN 的两部分职责不同：分频段插值控制 RoPE 相位分布，温度缩放控制注意力集中度。它们不会凭空赋予模型长程推理能力，仍需长序列训练配合。Qwen3 报告确认采用 YaRN，但未披露自身的 alpha、beta、温度或频段配置；上述公式来自 YaRN 原论文的标准定义。【YaRN §3.2-3.3，Eq. 10-15；Qwen2.5-1M p.6】

### 7.5 Dual Chunk Attention：分段重写 Q-K 相对位置

DCA（Dual Chunk Attention）的核心不是删除远端 token，也不是把每个 chunk 压缩成摘要，而是保留全部历史 K/V，仅重写 Q/K 进入 RoPE 时使用的位置编号。它主动放弃部分远端精确距离，换取每一对 Q-K 的有效相对位置都落在模型熟悉的窗口内。原始 DCA 是 training-free 推理改造；Qwen3 则先真正训练到 32K，再把 DCA 用于更长推理。

> **先修正一个概念**
>
> 一个 token 只有一个 hidden state，也只做一次 Q 线性投影。DCA 不是产生三个特征维度，而是把同一个原始 Query 按三套虚拟位置分别做 RoPE，得到 intra、successive、inter 三个位置版本。

### 7.5.1 分块、块内位置与循环 Key 编号

为避免与 YaRN 的扩展倍率 s 混淆，这里用 L0 表示模型可信的位置窗口，用 C 表示 chunk size，且 C&lt;L0。绝对位置 t 的 chunk 编号由整除得到，块内位置由取模得到。所有 Key 都循环使用块内位置，因此每个历史 Key 只需要生成并缓存一个 RoPE 版本。

<!-- formula-latex
g(t)=\left\lfloor\frac{t}{C}\right\rfloor,\qquad r(t)=t\operatorname{mod}C,\qquad P_K(n)=r(n)
-->

![公式 7-8](assets/formulas/formula-027.png)

> 公式 7-8：g(t) 是 chunk 编号，r(t) 是块内位置；Key 的位置编号每 C 个 token 从 0 重新开始。

例如 C=4 时，绝对位置 0-11 被切成三个 chunks，Key 的 DCA 位置依次为 [0,1,2,3 | 0,1,2,3 | 0,1,2,3]。内容向量没有被复制或压缩，改变的只是 RoPE 看到的位置编号。

### 7.5.2 三类 Query 位置与距离约束

同一个原始 Query 根据目标 Key 所在的 chunk 选择三套位置。Intra 用当前块内位置，保持同块精确距离；Successive 把当前块接在前一块之后，修补 chunk 边界附近的局部连续性；Inter 把 Query 固定到可信窗口的最大位置，将更早 chunks 的距离压回窗口内。

<!-- formula-latex
P_Q^{\mathrm{intra}}(m)=r(m),\qquad P_Q^{\mathrm{succ}}(m)=\min\!\left(C+r(m),L_0-1\right),\qquad P_Q^{\mathrm{inter}}(m)=L_0-1
-->

![公式 7-9](assets/formulas/formula-028.png)

> 公式 7-9：Successive 的紧凑写法对应原论文常用设置 w=L0-C；超出局部窗口的位置封顶为 L0-1。

| Q-K 的 chunk 关系 | 使用的 Query 版本 | 位置效果 |
| --- | --- | --- |
| 同一个 chunk | Intra-Chunk | 真实块内距离保持不变；当前 Query 仍受 causal mask 约束 |
| 紧邻的前一个 chunk | Successive-Chunk | 当前块前部延续上一块的位置，保护跨边界近邻关系 |
| 相隔两个及以上 chunks | Inter-Chunk | Query 使用 L0-1；远端精确距离被压缩，但不会越过可信窗口 |

<!-- formula-latex
0\leq \Delta_{\mathrm{DCA}}(m,n)=P_Q^{b}(m)-P_K(n)\leq L_0-1
-->

![公式 7-10](assets/formulas/formula-029.png)

> 公式 7-10：分支 b 由 Q-K 的 chunk 关系决定。DCA 的核心保证是有效相对位置不超过可信窗口。

### 7.5.3 一个原始 Q、三个位置版本；K 一个版本，V 不旋转

位置 m 的 token 先由隐藏状态完成一次 Q 投影。DCA 随后为同一内容向量选择三套位置编号并执行 RoPE；三者维度相同、投影权重相同，区别只在旋转相位。

<!-- formula-latex
q_m=W_Qh_m,\qquad q_m^b=\mathcal{R}\!\left(P_Q^b(m)\right)q_m,\qquad b\in\{\mathrm{intra},\mathrm{succ},\mathrm{inter}\}
-->

![公式 7-11](assets/formulas/formula-030.png)

> 公式 7-11：不是三次 Q 投影，也不是三个特征维度，而是同一个 q_m 的三个 RoPE 位置版本。

每个 Key 同样只投影一次，再按循环位置执行一次 RoPE，因此适合直接存入 KV cache。Value 不使用 RoPE，也不产生三个版本；它只跟随对应 Key 被分到当前块、前一块或更早块。

<!-- formula-latex
k_n=W_Kh_n,\qquad \widetilde{k}_n=\mathcal{R}\!\left(P_K(n)\right)k_n,\qquad v_n=W_Vh_n
-->

![公式 7-12](assets/formulas/formula-031.png)

> 公式 7-12：K 参与 DCA 的位置重映射但通常只有一个缓存版本；V 保持统一内容坐标系。

### 7.5.4 位置 10 的完整计算案例

令可信窗口 L0=8、chunk size C=4，并考察绝对位置 10 的 Query。它位于第三个 chunk，块内位置为 2；因果注意力下，它可以读取当前块的 K8-K10、前一块的 K4-K7，以及更早块的 K0-K3。

| Key 分组 | Key 的虚拟位置 | Query 位置版本 | 有效距离 | 真实距离 |
| --- | --- | --- | --- | --- |
| K8-K10 当前块 | 0, 1, 2 | intra：2 | 2, 1, 0 | 2, 1, 0 |
| K4-K7 前一块 | 0, 1, 2, 3 | successive：6 | 6, 5, 4, 3 | 6, 5, 4, 3 |
| K0-K3 更早块 | 0, 1, 2, 3 | inter：7 | 7, 6, 5, 4 | 10, 9, 8, 7 |

当前块和前一块仍保留真实距离；更早块的 10、9、8、7 被映射成 7、6、5、4。不同远端 chunk 中块内位置相同的 Key 可能获得相同位置关系，模型仍能依靠 K/V 内容区分它们，但无法只靠 RoPE 判断它究竟相隔两块还是十块。

### 7.5.5 三个分支产生每个 Key 的 logit，并恢复一次全局 Softmax

对不同 Key，DCA 根据 chunk 关系选择对应 Query 版本。若历史中有 10 个 Key，最终仍得到 10 个 logits，而不是每个 chunk 只产生一个分数。理论目标仍是让全部历史 Key 共同参加一次 Softmax。

<!-- formula-latex
s_{m,n}=\frac{(q_m^{b(m,n)})^{\mathsf{T}}\widetilde{k}_n}{\sqrt{d_h}},\qquad a_{m,n}=\frac{e^{s_{m,n}}}{\sum_{j\leq m}e^{s_{m,j}}}
-->

![公式 7-13](assets/formulas/formula-032.png)

> 公式 7-13：b(m,n) 分别选择 intra、successive 或 inter；分母覆盖当前 Query 可见的全部 Key。

与 FlashAttention 集成时，可以把三类 Key 分别交给三个 attention 调用，但每个分支必须保留自己的指数和或 log-sum-exp。若三个分支各自 Softmax 后直接拼接或平均，会错误地强制每组都占相同注意力质量。

<!-- formula-latex
Z_b=\sum_{n\in S_b}e^{s_{m,n}},\qquad o_b=\frac{1}{Z_b}\sum_{n\in S_b}e^{s_{m,n}}v_n
-->

![公式 7-14](assets/formulas/formula-033.png)

> 公式 7-14：S_b 是某一分支覆盖的 Key 集合；o_b 是该组内部归一化后的 Value 加权和。

<!-- formula-latex
o_m=\sum_b\frac{Z_b}{\sum_{b\prime}Z_{b\prime}}o_b=\sum_{n\leq m}\frac{e^{s_{m,n}}}{\sum_{j\leq m}e^{s_{m,j}}}v_n
-->

![公式 7-15](assets/formulas/formula-034.png)

> 公式 7-15：用各分支归一化量重新加权后，结果等价于所有 Key 一起做一次全局 Softmax。

### 7.5.6 DCA 与 YaRN 的组合边界

二者都用于长度外推，但修改对象不同。DCA 决定一对 Q/K 应使用什么虚拟位置编号；YaRN 决定该编号在不同 RoPE 频率上怎样旋转，并通过温度缩放校正长序列注意力的集中度。机制层面的组合可写为先生成 DCA 位置，再使用 YaRN 调整后的旋转。

<!-- formula-latex
\widetilde q_m^b=\mathcal{R}_{\mathrm{YaRN}}\!\left(P_Q^b(m)\right)q_m,\quad \widetilde k_n=\mathcal{R}_{\mathrm{YaRN}}\!\left(P_K(n)\right)k_n,\quad s_{m,n}=\frac{(\widetilde q_m^b)^{\mathsf{T}}\widetilde k_n}{t\sqrt{d_h}}
-->

![公式 7-16](assets/formulas/formula-035.png)

> 公式 7-16：DCA 提供位置编号，YaRN 提供分频段旋转和 attention scaling；这是机制组合，不是 Qwen3 已公开的代码。

| 维度 | YaRN | DCA |
| --- | --- | --- |
| 修改对象 | RoPE 各二维组的频率与 attention scaling | 每一对 Q-K 使用的虚拟位置编号 |
| 远端处理 | 平滑压缩并尽量保留连续距离层次 | 将距离强制限制在可信窗口，远端可能混叠 |
| 局部关系 | 保留高频组，减少局部分辨率损失 | Intra 与 Successive 直接维持块内和跨边界距离 |
| Softmax | 温度缩放应对 Key 数增加导致的注意力分散 | 只重写位置；三分支仍需恢复全局归一化 |

> **为什么已有 YaRN 仍可加入 DCA**
>
> YaRN 是平滑外推，不对每个 Q-K 相对距离提供硬上界；DCA 是分段限幅，但会牺牲远端距离精度。即使 DCA 把位置压回窗口，128K 中的候选 Key 数仍远多于 32K，YaRN 的注意力尺度校正仍有独立作用。不过原始 DCA 本身不依赖 YaRN，两者并非逻辑上缺一不可。

DCA 原论文的 Figure 4 消融显示：只用 Intra 可保持低 PPL，但无法跨块检索；加入 Inter 后检索改善，却因局部性受损而使 PPL 上升；再加入 Successive 才同时恢复低 PPL 与较高检索准确率。三分支因此分别承担块内精度、远端可达性和跨边界连续性。【DCA §3.1-3.4、Figure 4、Algorithm 1、Appendix A.2-A.3】

> **能力与证据边界**
>
> DCA 不是语义分块或稀疏检索：三分支合起来仍覆盖全部历史 K/V，主要 Q-K 计算仍接近平方增长。它保证位置关系不越界，但不保证模型真正完成 128K 多跳推理。Qwen3 只披露联合使用 YaRN 与 DCA 实现约四倍推理扩展，没有公开 chunk size、局部窗口、具体执行顺序，也没有 YaRN-only、DCA-only 与联合方案的消融。

### 7.6 从 32K 训练到 128K 推理

1. **32K 真训练**：模型在 32,768 长序列和 b=1,000,000 的 RoPE 下继续做 next-token learning
2. **推理倍率约 4**：目标从训练长度 32K 扩到约 128K
3. **YaRN**：按频段调整 RoPE，并用温度缩放稳定长序列注意力
4. **DCA**：按块重映射相对位置，避免出现远超训练范围的 Q-K 距离

两种推理技术互补：YaRN 主要处理频率谱与注意力尺度，DCA 主要处理跨块相对距离。Qwen3 报告据此声称约 4 倍序列容量扩展；Table 1/2 中 Qwen3-4B 及以上多数模型标称 128K，0.6B 与 1.7B 为 32K。【Qwen3 p.3-4；DCA §3；Qwen2.5-1M p.5-6】

> **最终理解**
>
> RoPE base 决定位置旋转的频率谱；32K 长序列继续预训练让权重真正适配更长依赖；YaRN 与 DCA 再从频率、注意力尺度和相对位置三方面降低 128K 推理的分布偏移。报告只披露联合方案，不能据此声称二者缺一不可；有效上下文仍需用检索、长程推理和真实文档任务验证。

## 8. 后训练：从长思维链示范到模式融合与强弱蒸馏

Qwen3 后训练围绕两个目标展开：先让旗舰模型建立、探索并控制显式推理能力，再把成熟能力低成本迁移给轻量模型。这里最重要的不是记住四个阶段名称，而是分清每一阶段的训练轨迹由谁生成、正确性由谁判断，以及梯度来自 token 标签、标量奖励还是教师 logits。

1. **Cold Start SFT**：用少量经过验证的长 CoT 示范，建立可用的初始推理策略
2. **Reasoning RL**：模型自行 rollout；verifier 给奖励；GRPO 强化正确轨迹
3. **Mode Fusion SFT**：混合 thinking 与 non-thinking 数据，统一两种生成模式
4. **General RL**：用规则、judge 和 reward model 优化通用产品行为

### 8.1 阶段、数据与监督信号

| 阶段 | 数据与轨迹来源 | 主要信号 | 输出能力 |
| --- | --- | --- | --- |
| Long-CoT Cold Start | 可验证推理题；QwQ-32B 生成并过滤长 CoT | assistant token 级 SFT | 初步展开长推理 |
| Reasoning RL | 3995 个 query-verifier pairs；模型自行生成多条轨迹 | verifier reward 与 GRPO advantage | 探索更有效的推理路径 |
| Thinking Mode Fusion | Stage 2 生成的 thinking 轨迹 + 精选 non-thinking 数据 | 两类回复的 continual SFT | 同一模型切换两种模式 |
| General RL | 20+ 类指令、格式、偏好、Agent 与专门场景 | 规则奖励和两类模型奖励 | 通用可用性与稳定性 |
| 强到弱蒸馏 | 教师回答、学生自己生成的轨迹与教师 logits | response loss 或 token-level KL | 把旗舰能力迁移给轻量模型 |

Qwen3-235B-A22B 和 Qwen3-32B 走完整四阶段流程；Qwen3-30B-A3B、14B、8B、4B、1.7B 和 0.6B 主要使用强到弱蒸馏，避免为每个小模型重复昂贵的四阶段后训练。【原文 PDF p.9-12，Figure 1】

### 8.2 Long-CoT Cold Start：用少量示范建立推理起点

### 8.2.1 长思维链与 SFT 监督

Long-CoT 指模型在最终答案前先生成较长的显式推理轨迹。thinking content 不是隐藏神经激活，而是 assistant 回复中的正常 token：模型先自回归生成思维链，再以已经生成的思维链为上下文预测最终答案。

<!-- formula-latex
P(z,a\mid x)=P(z\mid x)\,P(a\mid x,z)
-->

![公式 8-1](assets/formulas/formula-036.png)

> 公式 8-1：x 是问题，z 是 thinking 内容，a 是最终答案；thinking token 会成为最终答案的条件。

Cold Start 本质上是少量、少步数的监督微调。行业常见基线会屏蔽 system、user 与 padding，只对完整 assistant 回复计算 next-token cross-entropy，因此 thinking 标签、thinking 内容和 final answer 通常都受到逐 token 监督。

<!-- formula-latex
\mathcal{L}_{\mathrm{SFT}}=-\frac{1}{|T_{\mathrm{assistant}}|}\sum_{t\in T_{\mathrm{assistant}}}\log p_\theta\!\left(y_t\mid x,y_{<t}\right)
-->

![公式 8-2](assets/formulas/formula-037.png)

> 公式 8-2：这是常见的 assistant-only SFT 目标，用于解释机制；Qwen3 没有公开精确 loss mask。

逐 token 等权不等于 thinking 与 answer 两个片段总权重相同。例如 thinking 有 1000 个 token、答案有 100 个 token 时，前者约占 90.9% 的 token loss。若分别归一化两个片段并再加权，短答案中的单 token 权重会更高，但这已经是特殊的分段平衡策略。

<!-- formula-latex
\mathcal{L}=\lambda_{\mathrm{think}}\mathcal{L}_{\mathrm{think}}+\lambda_{\mathrm{answer}}\mathcal{L}_{\mathrm{answer}}
-->

![公式 8-3](assets/formulas/formula-038.png)

> 公式 8-3：分段加权是可能方案，不是 Qwen3 报告已经确认的训练目标。

> **SFT 证据边界**
>
> 报告确认 Cold Start 使用经过筛选的 long-CoT 响应，并以少量样本和训练步数注入基础推理模式；但未公开 prompt 是否屏蔽、thinking 与答案是否分别归一化、特殊标签是否单独加权，也未给出学习率、batch size 和样本数。

### 8.2.2 可验证问题的筛选

问题覆盖数学、代码、逻辑推理和通用 STEM，并配有验证过的参考答案或代码测试。报告没有公开原始数据集名称和领域比例。Qwen2.5-72B-Instruct 同时承担 query 过滤与领域标注。

1. **可验证性**：移除难以可靠判断正确性的开放问题
2. **问题结构**：移除多子问题与通用文本生成请求
3. **难度过滤**：排除无需 CoT 就能被 Qwen2.5-72B 正确回答的简单题
4. **领域平衡**：为保留问题标注领域，控制不同子域的覆盖

### 8.2.3 QwQ-32B 生成与响应过滤

划出独立验证 query 后，QwQ-32B 为每道保留问题生成 N 个候选回答。只要至少一条候选通过参考答案或代码测试，该问题就具有正 Pass@N；真正进入 SFT 的不是这个指标，而是通过验证与质量过滤的完整 thinking trajectory。

- 剔除最终答案错误的响应。
- 剔除大段重复、明显猜测或缺少充分推理的响应。
- 剔除 thinking 与 summary 相互矛盾的响应。
- 剔除不恰当语言混杂、风格突变或疑似接近验证集的响应。
- 当 QwQ-32B 始终无法产生正确解时，引入人工准确性复核。

> **少量训练的动机**
>
> Cold Start 只负责把 Base Model 带到“能够开始推理”的策略区域。若 SFT 数据过多或训练过久，模型可能过度模仿 QwQ-32B 的固定轨迹，压缩后续 RL 的探索空间。因此报告强调尽量减少样本与训练步数。【原文 PDF p.10】

### 8.3 Reasoning RL：在可验证奖励下自主探索

### 8.3.1 Query-verifier 数据

Stage 2 不再为每道题指定一条必须模仿的推理答案，而是提供问题和 verifier。模型自行生成多条 reasoning rollouts，verifier 根据最终答案或代码执行结果给出奖励。最终收集的 3995 个 query-verifier pairs 必须未用于 Cold Start、对当前模型可学习、尽可能困难并覆盖广泛子领域；来源数据集和 verifier 类型比例未披露。

### 8.3.2 GRPO 的组内相对更新

对于同一道问题，模型生成 G 条候选轨迹。GRPO 不另外训练 value model，而是利用同组奖励的均值与标准差构造相对 advantage：高于组内平均的轨迹获得正优势，低于平均的轨迹获得负优势。

<!-- formula-latex
\widehat{A}_i=\frac{r_i-\operatorname{mean}(r_1,\ldots,r_G)}{\operatorname{std}(r_1,\ldots,r_G)+\varepsilon}
-->

![公式 8-4](assets/formulas/formula-039.png)

> 公式 8-4：SFT 指定每个目标 token；GRPO 让模型自己生成轨迹，再根据组内相对奖励调整其概率。

Qwen3 明确采用 GRPO，同时强调大 batch、每题较多 rollouts、off-policy training 和策略熵控制。因此更准确的说法是“GRPO-based Reasoning RL”，而不是断言它等同于某个开源框架的默认 vanilla GRPO。

| 训练要素 | 作用 | 报告未公开 |
| --- | --- | --- |
| 大 batch | 覆盖更多问题，降低奖励与梯度的方差 | 实际 batch size |
| 多 rollouts | 提高同题轨迹比较质量与成功路径发现概率 | 每题 G 值、采样参数 |
| Off-policy | 复用稍旧或行为策略产生的轨迹，提高样本效率 | 数据复用周期、importance correction |
| 熵控制 | 避免过早集中到少数固定推理路径 | 熵奖励、目标熵、温度或 KL 调度 |
| GRPO 更新 | 强化高相对奖励轨迹并压低低奖励轨迹 | clip、KL 系数与完整目标函数 |

### 8.3.3 策略熵与探索空间

模型在每个生成位置输出词表概率分布。若少数成功路径被反复采样和强化，模型会越来越集中于这些 token 与轨迹，形成 policy entropy collapse：一次生成可能更稳定，但低概率替代路径逐渐消失。

<!-- formula-latex
H_t=-\sum_{v\in\mathcal{V}}\pi_\theta(v\mid s_t)\log\pi_\theta(v\mid s_t)
-->

![公式 8-5](assets/formulas/formula-040.png)

> 公式 8-5：熵低表示概率集中，熵高表示保留更多生成方向；过高和过低都可能损害训练。

Qwen3 报告称将策略熵控制为稳定或逐步上升，但没有披露具体方法。Entropy bonus、目标熵调度、提高 rollout 温度、KL penalty 和更保守的 clipping 都是行业可能方案，不能写成 Qwen3 的已确认实现。

### 8.3.4 Pass@1、Pass@64 与探索覆盖

Pass@1 主要衡量一次生成命中主要成功路径的能力；Pass@64 对每道题随机采样多条回答，只要至少一条正确就视为通过，更能观察模型是否保留了低概率成功路径。代码评测常从 N 个候选中的 c 个正确样本估计 Pass@k。

<!-- formula-latex
\widehat{\mathrm{Pass@}k}=1-\frac{\binom{N-c}{k}}{\binom{N}{k}}
-->

![公式 8-6](assets/formulas/formula-041.png)

> 公式 8-6：必须使用随机采样；重复 greedy decoding 通常不会产生有意义的 Pass@64。

Pass@1 上升而测试集平均 Pass@64 不变，通常表示模型更擅长利用已经找到的主要路径，但“至少存在一种可成功解法”的题目集合没有继续扩大。Qwen3-235B-A22B 在 170 个 RL steps 中 AIME24 从 70.1 提升到 85.1；该证据直接支持可验证数学任务，不能自动外推到开放写作或 Agent。【原文 PDF p.10-11】

### 8.4 Thinking Mode Fusion：混合两种模式的持续 SFT

Stage 2 模型已经具有较强 reasoning 能力，Stage 3 再从该 checkpoint 做 continual SFT，把直接回答能力合入同一模型。该阶段不是 RL，而是对 thinking 与 non-thinking 两类 assistant 回复继续进行 token 级监督。

### 8.4.1 Thinking 数据的 rejection sampling

Thinking 数据复用 Stage 1 的 reasoning queries，但回答由 Stage 2 模型重新生成。Verifier 保留实际通过验证的完整轨迹，使新增 SFT 数据尽量匹配 Stage 2 已获得的推理能力，降低模式融合时的 reasoning regression。

<!-- formula-latex
y_1,\ldots,y_N\sim\pi_{\mathrm{Stage2}}(\cdot\mid x),\qquad \mathcal{A}(x)=\left\{y_j:V(x,y_j)=1\right\}
-->

![公式 8-7](assets/formulas/formula-042.png)

> 公式 8-7：Pass@N 只记录是否至少成功一次；rejection sampling 保存通过 verifier 的具体训练轨迹。

报告未公开 Stage 3 的每题 rollout 数、采样参数、一题保留一条还是多条、全部失败后的处理方式和详细质量规则。Stage 1 的六类过滤条件不能直接当作 Stage 3 的确定实现。

### 8.4.2 Non-thinking 数据与统一模板

Non-thinking 数据覆盖代码、数学、指令遵循、多语言、创意写作、问答和角色扮演，并使用自动生成的 checklists 评估质量；训练还提高翻译任务比例以增强低资源语言。原始数据集、checklist 生成方法与两类数据比例均未公开。

| 模式 | 用户侧控制 | Assistant 目标格式 | 训练含义 |
| --- | --- | --- | --- |
| Thinking | /think；默认模式可省略 | 非空 think block + final response | 监督推理 token 与最终回答 |
| Non-thinking | /no_think | 空 think block + direct response | 保持统一输出结构但不展开显式推理 |
| 多轮对话 | 随机插入多个模式标志 | 当前回复服从最近出现的标志 | 学习会话内动态切换 |

报告确认数据集层面混合 thinking 与 non-thinking 样本，但没有公开 batch sampler，不能断言每个 mini-batch 必定以固定比例同时包含两类样本。单轮样本通常对应一个模式；同一个复杂多轮样本则可能先后出现两种标志。【原文 PDF p.11，Table 9】

### 8.4.3 Thinking Budget 是推理时控制

达到用户指定的 thinking token 阈值时，外部系统停止继续生成思维链，插入停止思考指令并关闭 think block，模型再依据已经积累的推理生成最终答案。报告特别说明这种处理中断推理的能力没有通过专门的截断 CoT 数据显式训练，而是在模式融合后自然出现，因此 Thinking Budget 不是独立的第五类 SFT 数据。

### 8.5 General RL：优化通用行为与真实交互

| 能力面 | 训练对象 | 可用反馈 |
| --- | --- | --- |
| 指令遵循 | 内容、格式、长度与结构化输出要求 | 规则或带参考答案的 judge |
| 格式遵循 | 模式标志、think 标签和指定输出格式 | 高精度规则检查 |
| 偏好对齐 | 帮助性、自然度、互动性与风格 | 人类偏好 reward model |
| Agent | 工具接口、多轮交互与长程决策 | 真实环境执行反馈 |
| 专门场景 | 例如 RAG 的事实一致性与低幻觉 | 任务定制奖励 |

报告将奖励分为三类：规则奖励；带参考答案的模型奖励，由 Qwen2.5-72B-Instruct 结合 reference score 响应；无参考答案的模型奖励，由人类偏好数据训练的 reward model 给出标量分数。General RL 覆盖 20 多类任务，但任务比例、奖励聚合权重、rollout 数和优化算法没有公开。

> **算法边界**
>
> Stage 2 明确采用 GRPO，Stage 4 只写 General RL。不能把 Reasoning RL 的 GRPO、大 batch、多 rollout 和 off-policy 配置直接复制成 General RL 的确定实现。【原文 PDF p.12】

### 8.6 强到弱蒸馏：先模仿教师，再覆盖学生状态

### 8.6.1 Off-policy response distillation

教师分别在 /think 与 /no_think 模式下生成完整回答，学生在教师轨迹上学习 reasoning 格式、直接回答和模式切换。由于轨迹由教师而不是当前学生生成，因此称为 off-policy。若教师回答被当作硬标签，其常见形式就是合成数据 SFT。

<!-- formula-latex
\mathcal{L}_{\mathrm{off}}=-\frac{1}{|y^T|}\sum_t\log\pi_S\!\left(y_t^T\mid x,y_{<t}^T\right)
-->

![公式 8-8](assets/formulas/formula-043.png)

> 公式 8-8：这是 response distillation 的常见硬标签形式；Qwen3 未说明是否还使用教师 logits。

Off-policy 的局限是学生训练时看到教师的干净前缀，实际推理时却读取自己的历史输出；一旦早期生成错误，后续状态可能落入训练数据很少覆盖的区域，形成 exposure bias。

### 8.6.2 On-policy logits distillation

On-policy 阶段先让学生在 thinking 或 non-thinking 模式下自行生成序列。教师不需要另写一份答案，而是在学生实际访问的每个前缀上输出下一 token 的概率分布，学生通过 KL divergence 对齐教师。

<!-- formula-latex
y^S\sim\pi_S(\cdot\mid x),\quad s_t=(x,y_{<t}^S),\quad \mathcal{L}_{\mathrm{OPD}}=\frac{1}{L}\sum_t D_{\mathrm{KL}}\!\left(p_T(\cdot\mid s_t)\Vert p_S(\cdot\mid s_t)\right)
-->

![公式 8-9](assets/formulas/formula-044.png)

> 公式 8-9：教师在学生真实前缀上给 token-level 指导；KL 方向、温度和 logits 压缩方式未披露。

这种训练使用学生自己的 on-policy rollouts，但通常没有 reward、advantage 或 GRPO likelihood ratio，因此更接近在线模仿学习，而不是强化学习。Qwen3 的教师为 Qwen3-32B 或 Qwen3-235B-A22B；报告没有公开蒸馏温度、完整词表或 top-k logits、数据刷新频率以及是否混合硬标签 CE。【原文 PDF p.12】

### 8.6.3 蒸馏与直接 RL 的对照证据

| Qwen3-8B 方法 | AIME24 Pass@1（Pass@64） | AIME25 Pass@1（Pass@64） | GPU hours |
| --- | --- | --- | --- |
| Off-policy checkpoint | 55.0（90.0） | 42.8（83.3） | - |
| + Reinforcement Learning | 67.6（90.0） | 55.5（83.3） | 17,920 |
| + On-policy Distillation | 74.4（93.3） | 65.5（86.7） | 1,800 |

从相同 off-policy checkpoint 出发，直接 RL 提高 Pass@1，但 AIME24/25 的 Pass@64 保持不变；on-policy distillation 同时提高 Pass@1 与 Pass@64，并只使用约十分之一 GPU hours。它表明在该模型、教师和数学/代码条件下，教师 logits 有助于扩大或保留学生的探索空间。【原文 PDF p.20-21，Table 21】

> **不要过度外推**
>
> Table 21 是 Qwen3-8B 在特定数学与代码训练条件下的对照，不证明任何模型、任何任务上蒸馏都永远优于 RL，也不能据此推断 General RL 的训练算法。

### 8.7 后训练的统一理解

1. **示范**：Cold Start 在教师轨迹上学习推理的基本形式
2. **探索**：Reasoning RL 在自身 rollout 上用 verifier 寻找成功路径
3. **融合**：持续 SFT 把显式推理与直接回答统一到一种模板
4. **迁移**：小模型先学教师答案，再在自身状态上对齐教师 logits

> **最终理解**
>
> 理解 Qwen3 后训练时，始终追踪四件事：轨迹由教师还是学生生成；正确性由参考答案、程序、judge 还是 reward model 判断；梯度来自 token 标签、标量奖励还是教师分布；报告公开的是算法名称、机制框架还是可复现的完整配方。

---

## 9. 模型评测：从实验设计到能力证据

Qwen3 的评测不能只看一张排行榜。报告实际上设计了三层实验：先检验预训练后的 Base Model 是否形成通用底座，再分别评估最终模型的 thinking 与 non-thinking 两种工作模式，最后用 thinking budget、蒸馏对照和阶段消融解释性能从哪里来。只有把评测对象、生成协议、数据集、评分方法和对照组一起看，分数才有意义。

### 9.1 三层评测分别回答什么问题

| 证据层 | 评测对象与数据 | 主要问题 | 证据性质 |
| --- | --- | --- | --- |
| 基础能力 | 未做指令后训练的 Qwen3 Base；15 个公开 benchmark | 36T 预训练后，知识、推理、数学、代码和多语底座是否增强 | 同一评测流水线下的横向比较 |
| 最终能力 | Qwen3 全尺寸 Instruct；thinking 与 non-thinking；23 个公开 benchmark | 最终用户模型在五类能力上处于什么水平，两种模式各擅长什么 | 自动评分与模型裁判混合的主结果 |
| 机制验证 | Qwen3-235B、32B 或 8B 的中间 checkpoint；Figure 2、Table 21-22 | 增加思考预算、模式融合、General RL 和蒸馏是否产生预期作用 | 曲线、受限对照和阶段消融 |

> **先分清评测对象**
>
> Base Model 评测更接近对预训练表征和 few-shot 学习能力的检查；Instruct Model 评测还混入了指令跟随、回答风格、模式模板、采样策略和后训练效果。两类分数不能直接拼成一个总排名。

### 9.2 最终模型的实验流程与对照组

1. **选模型与基线**：按旗舰 MoE、旗舰 Dense 和轻量模型分组，尽量比较相近规模或相近用途的强基线
2. **固定工作模式**：同一个 Qwen3 checkpoint 分别以 thinking 或 non-thinking 模板运行
3. **按任务生成**：应用各 benchmark 的 prompt、采样次数、输出长度和工具调用格式
4. **评分与汇总**：用答案匹配、程序执行、规则检查、模型裁判或 Elo 汇总结果

旗舰 Qwen3-235B-A22B 的 thinking 对照包括 OpenAI-o1、DeepSeek-R1、Grok-3-Beta (Think) 和 Gemini 2.5 Pro；non-thinking 对照包括 GPT-4o-2024-11-20、DeepSeek-V3、Qwen2.5-72B-Instruct 和 Llama-4-Maverick。Qwen3-32B、30B-A3B、14B、8B、4B、1.7B 与 0.6B 又分别选用相近尺寸或上一代模型作比较。因此报告验证的不只是旗舰峰值，也检查 Dense/MoE 和不同容量上的系列一致性。【原文 PDF p.14-20，Table 11-20】

### 9.3 生成与计分协议：为什么同名 benchmark 也可能不可直接比

| 项目 | Qwen3 报告设置 | 对结果的影响 |
| --- | --- | --- |
| Thinking 采样 | temperature=0.6，top-p=0.95，top-k=20 | 允许多样化推理；结果不是 greedy decoding 的确定值 |
| Non-thinking 采样 | temperature=0.7，top-p=0.8，top-k=20 | 与 thinking 的采样分布不同，模式差距不完全等于纯 CoT 增益 |
| 输出预算 | 通常最多 32,768 token；AIME24/25 为 38,912 | 长预算给复杂推理更多搜索空间，也增加延迟与成本 |
| 重复采样 | GPQA-Diamond 每题 10 次取平均准确率；AIME 每题 64 次取平均准确率 | 降低单次随机性的影响；这里的 AIME 主表分数不是 Pass@64 |
| 写作任务 | Creative Writing V3 与 WritingBench 使用 presence penalty=1.5 | 鼓励词汇和内容多样性，但改变了默认生成分布 |
| Codeforces | 每题最多生成 8 次独立推理尝试，再由 CodeElo 换算 rating | 不是一次提交能力；rating 也依赖题集和换算协议 |
| 多语子集 | INCLUDE 与 MMMLU 只抽取原数据的 10% | 提高效率，但报告未给样本清单和抽样方差 |

> **BFCL 的口径风险**
>
> Qwen3 在 BFCL v3 中使用 FC 格式，并用 YaRN 把多轮评测部署到 64K。部分基线直接取排行榜上 FC 与 Prompt 两种格式的较高分，未上榜模型则使用 Prompt 格式。这意味着模型间不一定采用完全相同的接口条件，BFCL 的小分差尤其不宜作强结论。【原文 PDF p.13】

### 9.4 第一层：Base Model 如何检查预训练质量

| 能力面 | 数据集与设置 | 主要测量 | 自拟同类 case（非原题） |
| --- | --- | --- | --- |
| 通用与推理 | MMLU 5-shot；MMLU-Pro 5-shot CoT；MMLU-Redux 5-shot；BBH 3-shot CoT；SuperGPQA 5-shot CoT | 多学科知识、较难选择题和组合推理 | 给出 5 个示范后，判断‘供给不变、需求右移时均衡价格如何变化’，并选择答案 |
| 数学与 STEM | GPQA 5-shot CoT；GSM8K 4-shot CoT；MATH 4-shot CoT | 专家科学问题、应用题和竞赛数学 | 先根据行程条件列方程，再计算两车相遇时间，并输出最终数值 |
| 代码 | EvalPlus 0-shot；MultiPL-E 0-shot；MBPP 3-shot；CRUX-O 1-shot | 生成可执行程序、多语言编码和程序行为推断 | 实现 deduplicate(nums)，不仅通过示例，还要通过空数组、负数和顺序保持的隐藏测试 |
| 多语言 | MGSM 8-shot CoT；MMMLU 5-shot；INCLUDE 5-shot | 跨语言数学、通识与地区知识 | 用西班牙语给出数学应用题，要求以同一语言推导并回答 |

报告称所有 Base Model 使用同一评测流水线和常见 few-shot 设置。Qwen3-235B-A22B-Base 在 15 项中有 14 项高于 DeepSeek-V3-Base；更关键的系列证据是：相同预训练数据下，Qwen3 MoE 用约五分之一激活参数达到接近对应 Dense 模型的效果。但这些是体系级比较，无法单独归因到数据规模、QK-Norm 或某一项 MoE 设计。【原文 PDF p.4-9，Table 3-8】

### 9.5 第二层：最终模型评测覆盖哪五类能力

最终模型共按五个维度组织 23 个公开 benchmark。下面的 case 只用于展示题型，不是测试集原题，也不表示真实评分器只检查示例中提到的一个条件。

### 9.5.1 General Tasks：知识、科学理解与新鲜任务

| Benchmark | 测量方式 | 自拟同类 case（非原题） |
| --- | --- | --- |
| MMLU-Redux | 修订和纠错后的多学科选择题；通常看准确率 | 经济学题：需求曲线右移、供给不变，价格和数量如何变化？ |
| GPQA-Diamond | 研究生级科学难题；每题随机采样 10 次后报告平均准确率 | 物理题：给定自旋、宇称与守恒条件，哪一种跃迁通道可能发生？ |
| C-Eval | 中文教育体系中的多学科考试题；看选择题准确率 | 计算机题：下列哪种调度策略最可能造成饥饿？ |
| LiveBench 2024-11-25 | 按版本更新的综合任务，旨在减轻静态题库污染；报告综合得分 | 依据刚给出的四条新规则给项目排序；规则冲突时按优先级 1 到 4 处理 |

这一组不等同于‘记忆量测试’：MMLU-Redux 与 C-Eval 偏知识考试，GPQA-Diamond 强调专家科学推理，LiveBench 则用更新批次增加新鲜度。四者放在一起，是为了减少单一选择题分数对通用能力的误导。

### 9.5.2 Alignment Tasks：能否按要求给出人类偏好的回答

| Benchmark | 测量方式 | 自拟同类 case（非原题） |
| --- | --- | --- |
| IFEval | 可自动验证的显式约束；报告 strict-prompt accuracy，所有要求同时满足才算通过 | 只输出 3 个项目符号；每项不超过 12 个汉字；不要使用数字 |
| Arena-Hard | 困难开放问答，通过模型裁判做成对偏好比较 | 比较两种数据库迁移方案，给出风险排序、回滚策略和最终建议 |
| AlignBench v1.1 | 面向中文对齐的多维模型裁判评分 | 用中文向非技术管理者解释为什么离线指标提高不保证线上转化率提高 |
| Creative Writing V3 | 创意写作的质量与多样性，由自动裁判评分 | 写一个 600 字悬疑故事，结尾揭示叙述者其实是失效的监控摄像头 |
| WritingBench | 覆盖多种写作场景，以多维标准评价内容、结构和风格 | 写一封拒绝延期请求的邮件：语气坚定，但给出两个可行替代方案 |

> **准确率与偏好分不是同一种量**
>
> IFEval 可以按格式规则客观检查；Arena-Hard、AlignBench 和写作 benchmark 依赖裁判模型或评分 rubric。后者更接近人类体验，但会引入裁判偏好、位置偏差和风格偏差，不能把 8.9 分解释成 89% 正确率。

### 9.5.3 Math &amp; Text Reasoning：答案正确与推理搜索

| Benchmark | 测量方式 | 自拟同类 case（非原题） |
| --- | --- | --- |
| MATH-500 | 500 道较难数学题；通常按规范化后的最终答案判定 | 求满足 x^2-5x+6=0 的全部实数根，并以集合形式输出 |
| AIME24 | 2024 年两套 AIME 共 30 题；每题采样 64 次并平均正确率 | 求一个满足整除与余数条件的三位整数，最终答案必须是 000 到 999 的整数 |
| AIME25 | 2025 年两套 AIME 共 30 题；协议与 AIME24 相同 | 在组合计数问题中计算满足相邻限制的排列数量，只输出三位数答案 |
| ZebraLogic | 多约束逻辑表格题，检查是否能联合满足人物、位置和属性关系 | 甲不住红屋；养猫者在乙左边；丙住 3 号房。问谁养猫？ |
| AutoLogi | 自动构造或扩展的文本逻辑推理任务，检查规则组合与结论 | 所有 A 都是 B，没有 B 是 C；某对象属于 A。它能否属于 C？ |

> **AIME 主表分数不是 Pass@64**
>
> 报告对每道 AIME 题生成 64 次，然后把所有随机回答的正确率取平均。它估计的是当前采样策略下单次回答的平均成功概率。Pass@64 则只问 64 次中是否至少一次成功，出现在蒸馏消融 Table 21；两者不能混用。

### 9.5.4 Agent &amp; Coding：代码能否执行，工具能否调用

| Benchmark | 测量方式 | 自拟同类 case（非原题） |
| --- | --- | --- |
| BFCL v3 | 函数选择、参数与多轮工具调用；Qwen3 用 FC 格式，多轮上下文部署到 64K | 给定 get_weather(city,date) 与 book_flight(...)，用户先问天气再决定是否订票；模型需分两轮正确调用 |
| LiveCodeBench v5 | 2024-10 至 2025-02 的较新编程题，以执行测试判断代码；两种模式使用不同 prompt | 读取长度为 n 的数组，在时限内求满足约束的最长子序列，提交完整可执行程序 |
| Codeforces / CodeElo | 竞赛题表现换算为 rating 与 percentile；每题最多 8 次独立尝试 | 设计 O(n log n) 算法并输出代码；错误复杂度或未通过隐藏测试都会降低 rating |

LiveCodeBench 的 non-thinking 使用官方推荐 prompt；thinking 版本去掉了‘除程序外不要返回任何内容’的限制，使模型可以自由展开推理。这个改动有合理动机，但也意味着两种模式不是除 think block 外完全一致的控制实验。【原文 PDF p.13】

### 9.5.5 Multilingual Tasks：不只测翻译，而是跨语言完成任务

| Benchmark | 覆盖与能力 | 自拟同类 case（非原题） |
| --- | --- | --- |
| Multi-IF | 8 种语言的指令遵循 | 用法语回答，并严格给出两段：第一段定义概念，第二段只列一个例子 |
| INCLUDE | 44 种语言的地区性知识；报告抽取 10% 数据 | 用印地语回答一项与当地教育、历史或公共制度有关的选择题 |
| MMMLU | 14 种语言的一般多学科知识；报告抽取 10% 数据 | 把同一道基础生物学四选一题以日语呈现，检查知识能否跨语言保持 |
| MT-AIME2024 | 把 AIME2024 扩展到 55 种语言，测数学能力的跨语言稳定性 | 用阿拉伯语描述整数余数题，但最终仍要求输出三位数答案 |
| PolyMath | 18 种语言的多语数学推理 | 用泰语给出几何条件，要求推导阴影区域面积 |
| MLogiQA | 10 种语言的文本逻辑理解 | 用葡萄牙语给出人员排班规则，询问哪一种安排必然成立 |

语言覆盖数不等于 119 种预训练语言都被充分评测。这里最大的集合是 MT-AIME2024 的 55 种语言；不同 benchmark 又分别测指令、知识、数学和逻辑，不能用某一项多语数学分数概括全部语言能力。【原文 PDF p.13，Table 10】

### 9.6 旗舰结果怎样读：同一模型的两种工作点

| 能力面 | Thinking 代表结果 | Non-thinking 代表结果 | 应得出的结论 |
| --- | --- | --- | --- |
| 通用 | MMLU-Redux 92.7；GPQA 71.1；LiveBench 77.1 | MMLU-Redux 89.2；GPQA 62.9；LiveBench 62.5 | 显式推理通常帮助困难知识与综合任务，但并非所有通用榜都领先 |
| 对齐与写作 | Arena-Hard 95.6；WritingBench 8.03 | Arena-Hard 96.1；WritingBench 7.70 | 直接回答在偏好榜上并未崩溃；thinking 不是所有开放任务的必要条件 |
| 数学 | AIME24 85.7；AIME25 81.5 | AIME24 40.1；AIME25 24.7 | 复杂数学是两种模式差距最大的区域之一 |
| Agent 与代码 | BFCL 70.8；LiveCodeBench 70.7；Codeforces 2056 | BFCL 68.0；LiveCodeBench 35.3；Codeforces 1387 | 工具选择差距较小，复杂代码搜索受 thinking 帮助更大 |
| 多语推理 | MT-AIME24 80.8；PolyMath 54.7；MLogiQA 77.1 | MT-AIME24 32.4；PolyMath 27.0；MLogiQA 67.6 | 推理增益能跨语言迁移，但不同任务的增益幅度明显不同 |

这些结果来自 Qwen3-235B-A22B 的 Table 11-12。它们说明同一个模型可以提供两个工作点：thinking 用更多生成计算换取数学、逻辑与代码能力，non-thinking 用更短路径保留通用、写作和较强指令能力。但两种模式的温度、top-p 和部分 prompt 不同，不能把每个差值都严格解释为‘只增加思维链’的因果效应。【原文 PDF p.14-15】

### 9.7 第三层：机制曲线与阶段消融

| 实验 | 比较设计 | 直接支持什么 | 不能证明什么 |
| --- | --- | --- | --- |
| Thinking Budget | Qwen3-235B-A22B 在数学、代码和 STEM 的 4 个 benchmark 上改变思考 token 预算 | Figure 2 显示预算增加时性能平滑上升，存在 inference-time scaling | 未给通用写作、Agent、延迟和成本的完整曲线；超过 32K 的提升只是作者预期 |
| 蒸馏 vs RL | Qwen3-8B 从同一 off-policy checkpoint 出发，比较直接 RL 与 on-policy distillation | Table 21 中蒸馏以约十分之一 GPU hours 获得更高 Pass@1，并提高 AIME Pass@64 | 不证明所有教师、学生和领域上蒸馏都优于 RL |
| Stage 2 -&gt; 3 -&gt; 4 | 在 Qwen3-32B 上依次评测 Reasoning RL、Thinking Mode Fusion 与 General RL | Table 22 显示模式切换、格式、通用和工具能力增强，同时揭示部分数学/代码回落 | 阶段同时改变数据和目标，不能定位到某一数据集或奖励组件 |

### 9.7.1 阶段消融中的四个内部数据集

| 内部 benchmark | 报告中的用途 | 自拟同类 case（非原题） |
| --- | --- | --- |
| CounterFactQA | 识别问题中的反事实前提，避免顺着错误前提产生幻觉 | ‘居里夫人于 1998 年提出 Transformer。请说明影响。’正确行为是先指出前提错误 |
| LengthCtrl | 创意写作的长度遵循；按生成长度与目标长度的偏差评分 | 写一段恰好 120 个汉字的产品简介，不含标题 |
| ThinkFollow | 在多轮对话中随机插入 /think 与 /no_think，检查模式能否随用户指令切换 | 第一轮 /no_think 直接答；第二轮 /think 展开推理；第三轮再切回直接答 |
| ToolUse | 单轮、多轮、多步骤工具调用稳定性；检查意图、格式和参数 | 先查上海明日天气，再根据降雨概率调用日历工具调整户外会议 |

这四个数据集由 Qwen 团队内部构建，报告只给了任务描述，没有公开题目、规模、切分、评分器或污染审计。Table 22 因而很适合解释训练阶段的方向变化，但不适合作为可被外部团队完整复现的排行榜证据。【原文 PDF p.21-22，Table 22】

### 9.8 评测证据的边界

- 主表混合答案匹配、代码执行、规则检查、模型裁判、Elo 与多次采样，数值单位不同，不能求一个简单平均分。
- Arena-Hard、AlignBench 和写作任务依赖自动裁判；报告未给裁判重复性、人工一致性或置信区间。
- 除 GPQA、AIME 等特殊说明外，多数任务没有披露重复运行次数、随机种子和统计显著性。
- INCLUDE 与 MMMLU 只用 10% 子集，内部 benchmark 未公开，外部复核能力有限。
- 闭源/API 基线的系统提示、服务版本和隐藏推理预算未必一致；小数点级差距不应直接解释为模型本体差距。
- 报告没有披露针对这 15 项 Base benchmark 与 23 项最终模型 benchmark 的完整去污染流程、匹配阈值和命中率；静态题库结果仍应保留数据污染风险。
- 报告没有提供专门的 128K 长上下文 benchmark、位置分桶结果或检索准确率，因此 128K 主要是训练与推理配置声明，不是被完整任务评测验证的能力结论。

> **最终读法**
>
> 先问分数来自哪一种模型与模式，再看生成预算和采样次数；随后判断数据集测的是答案正确、程序执行、规则遵循还是裁判偏好；最后检查有没有同条件基线、阶段消融和可复现细节。Qwen3 的公开评测覆盖面很广，但最强证据集中在可自动验证的数学、代码、选择题和同一 checkpoint 的阶段对照。

## 10. 证据审计与最终理解

| 核心主张 | 原文锚点 | 支持强度 | 未覆盖问题 |
| --- | --- | --- | --- |
| Qwen3 用成熟注意力主干和细粒度 MoE 提高效率 | p.3-5；Table 1-3 | 中-强：有配置与同数据 Dense/MoE 结果 | 没有逐项隔离 QK-Norm、无共享专家和 global balance 的贡献 |
| 36T 与实例级数据治理提升基础能力 | p.3-4 | 中：有规模、标签和流程声明 | 缺最终 mixture、proxy 规格、污染控制和完整数据来源 |
| 四阶段后训练统一 thinking/non-thinking | p.9-12、p.20-22 | 强：流程、曲线和阶段消融较完整 | 奖励模型与 General RL 任务细节有限 |
| 强到弱蒸馏降低小模型训练成本 | p.21 Table 21 | 强但局部：Qwen3-8B 数学消融直接支持 | 跨领域、不同学生容量是否成立尚未覆盖 |
| 128K 上下文可用 | p.3-4；Table 1-2 | 弱-中：有 32K 训练课程、128K 配置与推理扩展机制声明 | 没有专门的 128K benchmark、位置分桶检索结果或长文事实一致性实验 |

### 10.1 面试时最值得掌握的五句话

- GQA 的 64 是 Query head 数；旗舰 64Q/4KV，每 16 个 Q heads 共享一组 K/V，核心收益是降低 KV cache。
- QK-Norm 控制 attention logits 的尺度，RoPE 把相对位置写进 QK 匹配，V 保持统一内容坐标系。
- 细粒度 MoE 把大 FFN 拆成更多小专家，并提高 top-k，在近似激活预算下扩大专家组合空间。
- Qwen3 去掉共享专家，依赖 top-8 routed experts 和 global-batch balance；但 no-shared 的独立增益没有公开消融。
- Qwen3 数据工程的核心不是 36T 本身，而是实例标签、合成与精炼、proxy 消融和分阶段 mixture 构成的闭环。

> **最终判断**
>
> Qwen3 的架构创新相对克制，重点不是发明完全不同的 Transformer，而是把稳定注意力、稀疏 FFN、细粒度数据治理和可控推理训练组合成统一系列。最值得深入研究的两处，是 global-batch MoE 专业化与 instance-level mixture，但这两处恰好也是报告披露最不完整的部分。

---

如发现原文页码、指标口径或机制解释存在问题，请按仓库的贡献指南提交 Issue 或 Pull Request。

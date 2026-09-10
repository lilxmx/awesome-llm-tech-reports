---
title: "Kimi-K3 中文技术解读"
vendor: "Moonshot AI / Kimi"
model: "Kimi-K3"
source: "https://arxiv.org/abs/2607.24653"
source_version: "arXiv:2607.24653v2"
language: "zh-CN"
status: "maintained"
last_updated: "2026-09-03"
---

# Kimi-K3 中文技术解读

> **一句话判断**：Kimi-K3 不是在标准 Transformer 上只放大参数，而是同时重做序列记忆、跨层残差、稀疏专家、原生视觉和百万 token Agent RL；它的长处是协同设计，代价是理解和复现门槛都很高。

**原始报告**：[查看一手来源](https://arxiv.org/abs/2607.24653)（arXiv:2607.24653v2）
**文档性质**：模型方法、原生多模态、训练系统与综合评测报告。
**阅读约定**：示意专家名称和案例只用于建立直觉；公式旁标明原文机制；作者内部任务与公开 benchmark 分开解读。

| 关键数字 | Kimi-K3 |
| --- | --- |
| 总参数 / 每 token 激活参数 | 2.78T / 104.2B |
| 层数 / hidden size | 93 / 7168 |
| 注意力层 | 69 KDA + 24 Gated MLA |
| 路由专家 / 每 token 激活 | 896 / 16，另有 2 个共享专家 |
| 视觉塔 | MoonViT-V2，401M，27 层 |
| 最大上下文 | 1M |

## 阅读地图与核心结论

K3 把信息流沿四个方向扩大：

1. **沿序列**：KDA 用固定大小状态连续更新，Gated MLA 每隔三层做一次全局 token-to-token 读取。
2. **沿深度**：AttnRes 让当前层选择性读取此前 block 表示，不必把全部历史层压在一条残差流里。
3. **沿宽度**：Stable LatentMoE 在半宽 latent 空间中从 896 个路由专家激活 16 个，另保留 2 个全宽共享专家。
4. **沿模态**：MoonViT-V2 从头与语言模型联合做 next-token prediction，代码、渲染图、图像和视频进入同一 token 流。

训练方面，K3 先在 8K/64K 预训练，再在 cooldown 进入 256K/1M；后训练由 SFT 冷启动、3 个领域 x 3 种 effort 的 9 个 RL 专家、MOPD 汇总、全程 QAT 组成。

> **最重要的披露缺口**
>
> 报告没有公布预训练总 token 数、各数据域比例和完整训练算力。因此可以深入理解它“怎样算、怎样训”，却不能根据报告复现完整数据配方，也不能把 2.5x scaling efficiency 拆成每个组件各贡献多少。

## 1. 一次前向计算的整体路径

K3 的 backbone 不是 93 个完全相同的标准 Transformer 层。每个大 block 含 3 个 KDA 层和 1 个 Gated MLA 层，每个注意力层后都接 Stable LatentMoE；末尾再保证有一层 MLA 做全局读取。【原文 PDF p.3-5，Figure 2】

单个 token 的路径可以串成：

1. 文本 token 直接查 embedding；图像/视频先经 MoonViT-V2，再由 MLP projector 映射到同一 hidden space。
2. AttnRes 用当前层的 pseudo-query，在 embedding 和先前 block 表示之间选择本层输入。
3. 若本层是 KDA，更新每个 head 的 recurrent matrix state 并读出；若是 MLA，读取压缩的全局 KV latent。
4. attention output 先 RMSNorm，再经输入依赖的 full-rank gate 决定哪些通道写出。
5. Stable LatentMoE 同时计算 2 个全宽共享专家，以及 latent 空间中的 top-16 路由专家。
6. routed expert 结果聚合、RMSNorm、上投影回 7168 维，再与共享专家相加。
7. 最后一层输出到 160K 词表，进行自回归 next-token prediction。

从这个流程可见：KDA/MLA 决定“从哪些历史 token 取信息”，AttnRes 决定“从哪些历史深度取信息”，MoE 决定“用哪些参数变换当前 token”。

## 2. Hybrid Attention：KDA 与 MLA 为什么要交替

### 2.1 标准注意力的长上下文瓶颈

普通 causal attention 在 prefill 时需要近似 `L²` 个 query-key 点积；decode 时 KV cache 随 `L` 增长。到 1M token，哪怕采用 MLA 压低每 token cache，逐 token 全局读取仍很昂贵。

K3 的策略不是完全放弃全局 attention，而是 3 层 KDA + 1 层 MLA：KDA 以固定状态承担大多数长序列混合，MLA 定期恢复高容量全局交互。总计 69 KDA 和 24 MLA，最后一层一定是 MLA。【原文 PDF p.3-5、p.11，Table 1】

### 2.2 KDA 的状态是什么

对一个 attention head：

- query/key 维度为 `d_k`，value 维度为 `d_v`。
- recurrent state `S_t` 是 `d_k x d_v` 矩阵。
- 它不为每个历史 token 保存一份 KV，而是把历史逐步写进这个固定矩阵。

KDA 的更新与读取为：

<!-- formula-latex
S_t=(I-\beta_tk_tk_t^T)\operatorname{Diag}(\alpha_t)S_{t-1}+\beta_tk_tv_t^T,\qquad \tilde o_t=S_t^Tq_t
-->

![KDA 的 recurrent state 更新与读取](assets/formulas/formula-001.png)

【原文 PDF p.4，Equation 1】

把它拆成三步更容易理解：

1. `Diag(alpha_t) S_{t-1}`：不同 key 通道以不同保留率衰减旧记忆。
2. `(I - beta_t k_t k_t^T)`：沿当前 key 方向删除/修正旧内容，避免同一 key 不断叠加冲突值。
3. `beta_t k_t v_t^T`：把当前 key-value 外积写入状态。

最后用 `S_t^T q_t` 读取：query 与 state 的 key 方向匹配，输出对应 value 混合。

### 2.3 一个极简数字直觉

假设 state 只有两个 key 方向。此前“订单号”方向存了旧状态，“金额”方向存了 100。新 token 表示同一个订单金额改为 120：

- `alpha` 先让久远记忆衰减。
- 当前 key 指向“金额”，delta-rule 沿这个方向擦除旧的 100。
- 再写入新的 120。
- 后续 query 问金额时，通过相同 key 方向读出接近 120。

真实 state 是矩阵、多 head 且经过学习投影；“订单号/金额”只是说明 delta update 的覆盖直觉。

### 2.4 alpha、beta、短卷积各做什么

- `q/k`：由线性投影、short convolution、Swish 和 L2Norm 得到。短卷积先混合附近 token，让 key/query 带局部顺序信息。
- `beta_t`：0 到 1 的写入强度；越大，当前 token 对 state 的改写越强。
- `alpha_t`：逐 key 通道保留率；接近 1 表示慢忘，较小表示快忘。
- 多 head：不同 head 可学习不同时间尺度与内容子空间。

与普通 attention 的最大区别是：KDA 不能回到每个历史 token 逐一打分，因为历史已被折叠进 state；它换来的是状态大小不随序列长度增长。

### 2.5 为什么要限制 log-decay

K3 不是直接预测任意 `alpha`，而是先把 log-decay 限制到 `(g_min, 0)`，其中 `g_min=-5`，再取指数：

<!-- formula-latex
g_t=g_{\min}\operatorname{Sigmoid}(u_t),\qquad \alpha_t=\exp(g_t),\qquad g_{\min}=-5
-->

![KDA 有下界的 log-decay 参数化](assets/formulas/formula-002.png)

`g` 越接近 0，`alpha` 越接近 1，记忆越慢衰减；`g=-5` 时保留率很小。限制下界不是为了记得更久，而是为了数值范围可控。KDA 用 16-token chunk 做并行扫描时会累计 log-decay，范围限制在大约 `(-80,0)`；对应的逆尺度仍落在 BF16 可表示范围，使对角和非对角 tile 都能走 Tensor Core。【原文 PDF p.4-5】

### 2.6 KDA 仍然有信息瓶颈

固定 state 把任意长历史压进有限矩阵。相似 key 的多个事件可能互相覆盖，精确复述某个历史 token 比全 attention 更困难。因此 K3 每三层插一层 Gated MLA，让 token 可以重新对全历史压缩 KV 做内容检索。

## 3. Gated MLA 与 NoPE

### 3.1 MLA 压缩每个 token 的 KV

MLA 与 KDA 压缩的维度不同：

- KDA 把**整段历史 token 数量**折叠到固定 state。
- MLA 仍为每个历史 token 留一条 cache，但把每条 K/V 的**通道维度**压到共享 latent。

<!-- formula-latex
c_t=W_{DKV}h_t,\qquad k_{t,i}=W_{UK,i}c_t,\qquad v_{t,i}=W_{UV,i}c_t
-->

![MLA 缓存低维 KV latent 并按 head 上投影](assets/formulas/formula-003.png)

周期性 MLA 因而是全局 token-to-token 交互，成本仍随长度增长，但只占约四分之一注意力层，并且 cache 已压缩。

### 3.2 NoPE 不等于模型不知道顺序

K3 的 MLA query/key 不使用 RoPE 或其他显式位置编码。顺序与近远信息由夹在中间的 KDA 短卷积、递归更新和衰减传入 hidden state；MLA 更像只按全局内容相关性读取。

这避免 8K 扩到 1M 时调整 RoPE base 或做 YaRN 插值。但 NoPE 只消除了“显式位置频率外推”问题，不会自动赋予 1M 能力。K3 仍需要 256K/1M cooldown 和专门长程数据训练。【原文 PDF p.5、p.12】

### 3.3 full-rank output gate

KDA 和 MLA 都在输出端使用输入依赖的逐通道 gate：

<!-- formula-latex
y_t=W_o\left[\operatorname{Sigmoid}(W_gx_t)\odot\operatorname{RMSNorm}(\tilde o_t)\right]
-->

![KDA 与 MLA 的输入依赖 full-rank 输出门](assets/formulas/formula-004.png)

`W_g x_t` 为每个输出通道产生不同门值，因此称 full-rank，而不是一个 head 只有一个标量门。模型可根据当前 token 决定全局/递归读出的哪些通道应该写回。

MLA 训练还把 attention output 保留为 FP32，以修正 flash attention 中被识别的偏置舍入误差；kernel 重新安排 shared memory，抵消 FP32 tile 的额外占用。【原文 PDF p.5】

## 4. AttnRes：把“沿深度的信息流”也变成注意力

### 4.1 普通残差为什么像深度方向的 RNN

普通残差逐层累加，当前层只能看到一个已经混合好的 `h_l`。早期词法信息、某一中层的视觉结构和后期语义都压在同一状态中；如果某种细节已被后层覆盖，当前层不能显式回到那一层读取。

Full AttnRes 保存 embedding 与每个此前层输出。第 l 层有一个可学习 pseudo-query `q_l`，对历史层表示的 RMSNorm 后 key 做 softmax：

<!-- formula-latex
\alpha_{i\to\ell}=\frac{\exp(q_\ell^T\operatorname{RMSNorm}(k_i))}{\sum_{j<\ell}\exp(q_\ell^T\operatorname{RMSNorm}(k_j))},\qquad h_\ell=\sum_{i<\ell}\alpha_{i\to\ell}v_i
-->

![AttnRes 在历史层表示之间进行选择](assets/formulas/formula-005.png)

【原文 PDF p.6，Equation 8-9】

这里的 query 是“第几层”对应的学习参数，不依赖当前 token 内容；key/value 则是每个 token 在历史层的表示。RMSNorm 避免激活尺度大的层仅凭幅度垄断权重。

### 4.2 Block AttnRes 为什么更实用

保存 93 层全部输出需要 `O(Ld)` activation memory 和 pipeline communication。K3 把层分成约 8 个 12-layer block：block 内用部分和，跨 block 只保存一个聚合表示，最后共有含 embedding 在内的约 9 个来源。

这把内存/通信从 `O(Ld)` 降到 `O(Nd)`。当前层仍能选择“更早哪个 block”最有用，但不能逐层精确寻址，是粒度与成本的折中。【原文 PDF p.6】

### 4.3 它和 KDA/MLA 不重复

- KDA/MLA 在同一层内沿 token 序列混合信息。
- AttnRes 在同一 token 位置沿网络深度混合表示。

一个解决“很早的 token 怎样影响现在”，另一个解决“很早的层表示怎样影响现在”。序列长和网络深都可能形成信息瓶颈，因此 K3 分别处理。

## 5. Stable LatentMoE：896 个专家怎样不失控

### 5.1 LatentMoE 的数据路径

K3 hidden size 为 7168。共享专家直接在全宽路径工作；路由路径先下投影到 3584 维 latent，从 896 个路由专家中选 16 个，每个专家 intermediate width 3072，聚合后 RMSNorm，再上投影回 7168。

<!-- formula-latex
u=\sum_{i\in\mathcal{T}_{16}(x)}p_iE_i^{\rm routed}(W_\downarrow x),\qquad y=\sum_{j=1}^{2}E_j^{\rm shared}(x)+W_\uparrow\operatorname{RMSNorm}(u)
-->

![Stable LatentMoE 的共享与半宽路由路径](assets/formulas/formula-006.png)

【原文 PDF p.6-7，Equation 11】

为什么先降到半宽？top-16 意味着同一 token 要被发送到更多专家；若每份都是 7168 维，通信和专家权重流量过高。latent 路径把专门能力放在 3584 维空间，2 个共享专家则保留全宽通用变换。

### 5.2 intermediate width 再解释一次

每个专家本质是 GLU FFN：输入先扩到一个中间维度，做 gate x up 的逐元素乘，再投回。K3 路由专家接收 3584 维 latent，中间宽度 3072；这个 `3072` 就是单专家的 intermediate width。它与模型 hidden size、latent width 都不是同一个概念。

### 5.3 为什么聚合后加 RMSNorm

不同 token 选中的 16 个专家和权重不同，聚合向量 `u` 的尺度会波动。若直接送入 `W_up`，尺度可能被连续矩阵乘放大。RMSNorm 先把均方根控制到稳定范围，再由可学习缩放恢复各通道所需强度。

### 5.4 SiTU-GLU 如何限制激活爆炸

SwiGLU 的 gate 分支和 up 分支都可无界增大，乘积会产生极端 outlier。SiTU-GLU 对两个分支分别做平滑 tanh soft-cap，K3 取 `beta_1=4`、`beta_2=25`：

<!-- formula-latex
\operatorname{SiTU}(x)=\left[\beta_1\tanh\!\left(\frac{W_gx}{\beta_1}\right)\odot\operatorname{Sigmoid}(W_gx)\right]\odot\left[\beta_2\tanh\!\left(\frac{W_ux}{\beta_2}\right)\right]
-->

![SiTU-GLU 对 gate 与 up 分支分别平滑限幅](assets/formulas/formula-007.png)

小输入时 tanh 近似线性，保留 SwiGLU 附近形状；大输入时两支有界，乘积绝对值上限约 100。与 hard clamp 相比，tanh 在边界处平滑，仍有连续梯度。【原文 PDF p.7-8，Figure 4，Equation 12】

## 6. Quantile Balancing：全局 batch 怎样平衡 896 个专家

### 6.1 bias 只决定“选谁”，不决定“混多少”

router 先算 sigmoid score `s_i`，选择时加每专家 bias `b`；最终混合权重仍只由原始 `s` 归一化，bias 不进入输出。

<!-- formula-latex
\mathcal{T}_i=\operatorname{TopK}(s_i+b,k),\qquad p_{i,j}=\frac{s_{i,j}}{\sum_{r\in\mathcal{T}_i}s_{i,r}}
-->

![Quantile Balancing 中 bias 只影响专家选择](assets/formulas/formula-008.png)

这样负载控制不会直接篡改 router 的梯度混合权重。推理时固定最终 bias。【原文 PDF p.8，Equation 13】

### 6.2 固定步长 bias 的问题

传统 auxiliary-loss-free balancing 按过载/欠载给 bias 加减固定步长。专家只有几十个时可工作；896 个专家、全局 batch 数百万 margin 时，一个步长很难兼顾快速纠偏和不振荡。

QB 直接问：“要让每个专家收到目标 token 数，它的门槛应该处在 margin 分布的哪个分位点？”若 batch 有 `m` 个 token、`n` 个专家、每 token 选 `k` 个，目标负载为：

<!-- formula-latex
q=\frac{mk}{n}
-->

![每个专家的目标 token 负载](assets/formulas/formula-009.png)

### 6.3 8 token、4 专家的原文示意

原文 Figure 5 使用 `m=8, n=4, k=1`，所以每专家目标 `q=2`。原始 top-1 负载可能为 `(4,3,1,0)`。QB 对每个 token 额外取得第 `k+1` 名作为进入 top-k 的 cutoff，统计每个专家相对这些 cutoff 的 margin；将 bias 设到恰有 2 个 margin 越过门槛的位置，下一 batch 可接近 `(2,2,2,2)`。

实际全局 batch 无法收集全部 margin 精确排序。系统为每个专家构建数百个 bins 的直方图，在所有 rank 上 all-reduce 计数，再从合并直方图估计分位数；通信量与 token 数解耦。【原文 PDF p.8-9，Equation 14】

### 6.4 QB 解决与未解决的难点

- 解决：大专家池负载响应慢、固定步长振荡、全局 exact quantile 通信太大。
- 保留一批延迟：本 batch 算出的 bias 只用于下一 batch，避免用自己的统计反过来路由自己。
- 未解决：负载均匀不保证专家语义分工优质；直方图分箱有近似误差；分布突变时仍有滞后。

## 7. 原生视觉：不是预训练完语言模型再接一个塔

MoonViT-V2 约 401M 参数、27 层、patch size 14、12 heads；图像与视频共享权重，空间注意力与时间注意力分解，2x2 pixel shuffle 将视觉 token 数降 4 倍，支持最高约 3584 x 3584 输入。【原文 PDF p.9-11】

与常见“SigLIP 预训练视觉塔 + 后续对齐”不同，K3 从随机初始化开始，让视觉塔和 LLM 一起优化 next-token loss。作者观察到 SigLIP 初始化版本 gradient norm 更高且尖峰更多；from-scratch MoonViT-V2 更稳定，同时视觉评测接近基线。【原文 PDF p.9-10，Figure 6】

为什么可能成立：对比学习偏全局图文语义，而 OCR、坐标、UI 结构和代码渲染需要细粒度 token 预测；超大规模联合数据可直接把视觉表示塑造成语言模型需要的形状。但这不证明小数据/小模型也不需要视觉预训练。

## 8. 预训练数据与训练阶段

### 8.1 数据域

| 数据域 | 构建方法 | 主要能力 | 披露缺口 |
| --- | --- | --- | --- |
| Web Text | 规则、分类器、去重 | 通用语言与网页知识 | 来源/比例未给 |
| Code | 延续 K2/K2.5 管线 | 编程与 Agent 基础 | 许可证和 token 数未给 |
| Mathematics | 过滤、重述、保真校验 | 推理与公式 | 原始/合成比例未给 |
| Knowledge | 多风格、多视角 chunk-wise 重述，核对原文 | 降低格式单一、增强知识表达 | 具体模型和接受率未给 |
| Vision | caption、交错图文、OCR、感知、视频、visual coding | 原生多模态与视觉工具 | 总规模/配比未给 |

视觉代码数据把 SVG、网页、游戏、CAD、3D 代码与渲染结果配对；坐标同时用绝对值和 `[0,1]` 归一化监督，使模型既能精确定位又能跨分辨率泛化。【原文 PDF p.10】

### 8.2 小模型数据配比消融到底做什么

报告说各域 sampling rate 由 smaller-model ablations 决定。其合理工作流是：固定小模型架构、token 预算和训练 recipe，只改变 Web/Code/Math/Knowledge/Visual 的候选比例；训练多个 proxy model，在一组目标验证集上比较收益与能力副作用，再把较优混合规律用于大模型。

这段流程是对“smaller-model ablations”的机制解释。K3 原文没有公开候选 mixture 数量、每次 token 预算、目标函数和最终比例，所以不能反推出确切搜索过程。

### 8.3 2.5x scaling efficiency 不能拆成单项提升

K3 为 KDA、AttnRes、Stable LatentMoE、数据和训练 recipe **组合后**重新拟合 scaling law，并搜索 batch、LR、tokens-per-parameter 和模型形状。作者报告相对 K2 约 2.5x overall scaling efficiency。【原文 PDF p.10-11，Figure 7】

这个数字不表示 KDA 单独快 2.5 倍，也不表示训练 wall-clock 降为 40%。它来自 held-out OOD validation loss 的拟合曲线，且多个变化同时发生；缺少完整正交消融时只能归因于整体方案。

### 8.4 基础目标和学习率

文本与视觉 token 从第一天起共同做自回归 next-token prediction：

<!-- formula-latex
\mathcal{L}_{\rm NTP}=-\sum_{t=1}^{T}\log p_\theta(z_t\mid z_{<t})
-->

![文本与视觉统一 token 流的 next-token 目标](assets/formulas/formula-010.png)

其中 `z_t` 可是文本 token，也可是投影后的视觉序列对应目标。训练使用 Per-Head Muon、K2 weight clipping、QB、cosine decay、1% linear warmup、weight decay 0.1。作者分别为 cosine 与 WSD 搜索最优超参数后，cosine loss 更低；这避免用同一 LR/batch 偏袒某种 schedule。【原文 PDF p.10-12】

### 8.5 四阶段长度课程

| 阶段 | context | 主要作用 |
| --- | --- | --- |
| 主预训练早期 | 8K | 高吞吐学习语言、知识、视觉基础 |
| 主预训练后期 | 64K | 适应中长文与混合注意力 |
| cooldown 早期 | 256K | 进入昂贵长序列计算，增加长文/视频 |
| cooldown 后期 | 1M | 训练全窗口分散证据和长程任务 |

长文/视频先做精确/模糊去重、视频帧感知哈希、质量过滤与结构校验，再上采样。另通过打乱和拼接多模态文档/子任务，让解题证据分散在整个 1M 范围，避免模型只靠局部片段完成。【原文 PDF p.12】

NoPE 让位置参数无需插值，但 KDA state、MLA cache、AttnRes、优化统计和任务分布仍需要长序列训练。长 context 配置与长 context 能力不能混为一谈。

## 9. 后训练：SFT 冷启动、九个 RL 专家与 MOPD

### 9.1 SFT 冷启动的数据从哪里来

K3 用此前 Kimi 系列的领域专用模型合成复杂 Agent 轨迹，再做多阶段验证和 human-in-the-loop 标注；所有样本序列化为 XTML chat template。目标是给 RL 一个会推理、会精确调用工具、会根据环境结果继续执行的初始策略。【原文 PDF p.12，Appendix F】

若 XTML 中的 thinking token 没有 loss mask，它们与工具调用、final answer 一样受到 SFT token-level 交叉熵监督。报告没有公开全部样本 schema 的监督 mask、SFT 条数、模型/人工数据比例，因此应把“具体哪些 thinking 被监督”保留为未披露，而不是用业界惯例补全。

从 SFT 起，MoE 专家权重已按 MXFP4、激活按 MXFP8 做 QAT，让后续 RL 的 rollout 与训练使用同一量化分布。

### 9.2 为什么是 3 x 3 共 9 个专家

三个任务域：

- general：通用体验、视觉、推理、faithfulness、搜索和知识工作。
- general agent：长程助手、deep research、段落级写作。
- coding agent：SWE、代码体验、GPU kernel、Web 开发。

每个域分别训练 low/high/max 三种 reasoning effort，得到 9 个 policy experts。这里的“专家”是 9 个模型 checkpoint，不是 MoE 层内的 896 个 FFN experts；二者层级完全不同。【原文 PDF p.12-13，Figure 8】

### 9.3 partial rollout 如何避免长尾等待

每轮对 `N` 个 prompt 各采样 `K` 条轨迹。同步算法要等全部 `N x K` 完成；K3 只等比例 `lambda` 的轨迹完成就开始更新，未完成轨迹保存模型 KV、环境与 sandbox 状态，下轮优先恢复。

一条超长轨迹可能跨多个 policy iteration，因此会变得 stale/off-policy。论文说沿用 K2.5 的 per-token regularization 把更新限制在局部邻域，但本报告未重新给出完整目标式；不能仅凭 K3 报告把它称为标准 GRPO。【原文 PDF p.13】

### 9.4 reasoning effort 的预算奖励

冷启动模型先为每题估计初始预算 `b_0(x)`。若轨迹实际预算 `T(y)` 超过 `tau b_0(x)`，任务 reward 被覆盖为 -1：

<!-- formula-latex
R'(x,y)=-1\;\;\mathrm{if}\;T(y)>\tau b_0(x),\qquad R'(x,y)=R(x,y)\;\;\mathrm{otherwise}
-->

![K3 按问题基准预算惩罚过度推理](assets/formulas/formula-011.png)

general 任务中 `T(y)` 只统计 thinking token；Agent 任务统计所有输出，包括推理和工具参数。先用较大 `tau` 训练 max，再逐步减小得到 high/low；每域由 human-in-the-loop 调整。【原文 PDF p.13】

这不是简单把同一回答硬截短。RL 让模型学习在较小预算内选择更有效的思路和工具调用。风险是 `b_0` 或阈值设错会惩罚本来需要更长推理的题。

### 9.5 Agentic GRM 怎样评开放任务

对无法执行验证的工作，GRM 做 tournament-style binary comparison：

1. 读取最终产品、文本或交付物。
2. 根据任务生成 rubric。
3. 逐项评价候选。
4. 把分项得分写入 scorepad，再决定胜者。

为防 reward hacking 成“越长越好”，冷启动模型先估计 verbosity `l_0`；超过 `sigma l_0` 的候选自动输掉比较。它能抑制长度偏差，但仍可能继承 judge 的风格和事实偏见。【原文 PDF p.13】

### 9.6 MOPD 怎样把 9 个模型合回一个

学生按领域 `d` 和 effort `e` 采样自己的 token；对应教师给该 token 的 log-prob。每 token distillation reward 是教师与学生 log-prob 比的 stop-gradient，并裁剪到 `[-R_max,R_max]`：

<!-- formula-latex
r_{\rm opd}=\operatorname{clip}\!\left(\operatorname{sg}\!\left[\log\pi_{\rm teacher}^{(d,e)}(y_t)-\log\pi_\theta(y_t)\right],-R_{\max},R_{\max}\right)
-->

![K3 多教师在策略蒸馏的 token reward](assets/formulas/formula-012.png)

【原文 PDF p.13-14，Equation 15】

它不是对全词表求 KL，而是对学生实际采样 token 给连续稠密信号；论文测试更细的 top-k distillation，未见明显优势。on-policy 的好处是教师专门纠正学生会访问的状态，缺点是未采样 token 的分布信息没有直接进入该步目标。

### 9.7 QAT 与 EAGLE-3 draft

- 只把占参数主体的 routed expert weights 量化为 MXFP4、输入 activation 为 MXFP8；attention、latent projections、shared experts 和 router 保持高精度。
- SFT、RL rollout 和 learner 都用同一量化方案，减少训练-部署分布差。
- 预训练 MTP 层改造成单层 EAGLE-3 draft，融合第 1、4、最后 AttnRes block 的低/中/高层特征，训练展开 7 步。

draft 的目标直接最大化与主模型分布的 speculative acceptance overlap：

<!-- formula-latex
\mathcal{L}_{LK}=-\log\sum_{x\in\mathcal{V}}\min\!\left(p(x),q(x)\right)
-->

![EAGLE-3 draft 直接优化 speculative acceptance rate](assets/formulas/formula-013.png)

其中 `p` 是 target 分布，`q` 是 draft 分布。普通 KL 逼近全分布，不一定让容量较小 draft 的接受率最高；LK loss 直接优化部署指标。【原文 PDF p.14，Equation 16】

## 10. Agent 环境与系统为什么是模型能力的一部分

### 10.1 White-box harness 多样化

统一环境把 tool schema、system prompt、context management、skills、memory、subagents 等做成可组合模块，可模拟 Kimi Code、Claude Code、Codex、OpenClaw、Hermes 等 harness。训练时动态换组合，降低模型过拟合某一种工具协议的风险。【原文 PDF p.14-15】

### 10.2 任务合成与可验证环境

- 知识图谱从粗领域递归扩展到细概念，采样相关节点，检索公开材料后合成多种任务。
- 视觉推理环境允许模型用 Python crop、zoom、变换图像，并把新图作为下一观察。
- GPU kernel 任务从单算子到 fused mega-kernel，以 correctness 和性能 gate 验证。
- persistent assistant 可跨数千工具调用、累计数百万 context token，状态需要跨轮保存。
- Web development 把代码、浏览器截图和功能检查放在同一闭环。

环境越丰富，reward 越可能贴近真实能力；但合成器、验证器和任务分布也会成为新偏差源。【原文 PDF p.15-17】

### 10.3 百万 token RL 的系统支撑

K3 使用 co-located RL、外置 KV 保留、partial rollout、adaptive throttling 和可恢复 microVM。训练/评测期间共创建 51,219,741 个 sandbox，来自 1,505,678 个镜像；这是报告的系统规模声明，不等于独立审计的环境质量。【原文 PDF p.20-22】

KDA state 与 MLA KV 是两种缓存：前者每请求固定大小并不断更新，后者按 token 线性增长。prefix cache 命中必须同时恢复二者。系统把 KDA checkpoint 与 MLA page 统一管理，并将 hash 粒度从物理大块解耦到 512-token 边界，使共享前缀可细粒度复用。【原文 PDF p.22-24，Figure 12】

## 11. 模型评测：四条能力轴与协议陷阱

### 11.1 总体设计

评测分 reasoning/knowledge、coding、agentic、vision。K3 全部使用 max effort、temperature=1；单轮推理与无工具视觉任务 top-p=0.95，coding/agentic top-p=1.0。代码任务在 Kimi Code、Claude Code 或 Codex 三种 harness 中运行，个别 benchmark 取不同 harness 最佳分。【原文 PDF p.25-27】

因此主表回答的是“模型在报告配置下的系统表现”，不是统一裸模型采样。Fable 5 结果可能 fallback，GPT-5.6 Sol 可能有 cyberguards；作者已在表注标出，这些也会影响可比性。

### 11.2 Reasoning & Knowledge

| benchmark | 测什么 | 形式 | 自拟同类案例 |
| --- | --- | --- | --- |
| GPQA Diamond | 研究生级科学推理 | 高难选择题 | 根据量子实验装置判断哪种噪声解释数据 |
| HLE-Full | 跨学科极难知识与推理 | 混合题型，可有/无工具 | 查证两个冷门史料并推导事件先后 |
| CritPt | 批判性推理难点 | 复杂论证 | 找出实验结论中未被控制的混杂变量 |
| AA-LCR | 长链推理 | 多步问题 | 从一组规则推出唯一满足条件的方案 |

K3 报告 GPQA 93.5，HLE 43.5 / with tools 56.0。工具增益说明模型能使用检索或计算补充参数知识，也意味着无工具和有工具分数不能混在同一排名里。【原文 PDF p.27，Table 2】

### 11.3 Coding

| benchmark | 任务单位 | 判分 | 自拟同类案例 |
| --- | --- | --- | --- |
| DeepSWE / FrontierSWE | 真实仓库 issue | patch 测试 | 修复缓存失效并保证并发测试通过 |
| Terminal-Bench 2.1 | 终端环境任务 | 最终环境验证 | 恢复损坏数据库并生成审计记录 |
| SWE-Marathon | 长时软件工程 / GPU 任务 | correctness + performance gate | 优化矩阵 kernel 且误差/速度均达标 |
| SciCode | 科学计算实现 | 数值测试 | 按论文公式实现稳定积分器 |

K3 报告 DeepSWE 67.5、ProgramBench 77.8、Terminal-Bench 2.1 为 88.3、FrontierSWE 81.2。SWE-Marathon 使用 2026-07-09 的 H20 校准分支而非最终 v1.1，且部分对手发生 fallback；这些表注比小数点排名更重要。【原文 PDF p.26-27】

### 11.4 Agentic

Agent 集覆盖 BrowseComp、DeepSearchQA、Toolathlon、MCP、AutomationBench、JobBench、OfficeQA、SpreadsheetBench、OSWorld、SaaS、银行、法律和金融等。

自拟 BrowseComp 类案例：用户问一家公司的某项监管承诺是否在三年后兑现。模型要搜索当年承诺、后续公告和监管文件，消解公司重名，最后给答案与证据。失败可能来自搜索召回、网页访问、上下文压缩、事实综合或引用，而不仅是“推理差”。

K3 报告 BrowseComp 91.2、DeepSearchQA F1 95.0、Toolathlon-Verified 76.5、AutomationBench 30.8、JobBench 54.3。不同任务的工具权限、步数和 judge 不同，横向平均没有统一含义。【原文 PDF p.27，Table 2】

### 11.5 Vision：无工具与 Python 工具要分开

| benchmark | 主要能力 | 自拟同类案例 |
| --- | --- | --- |
| OmniDocBench | 文档 OCR 与结构解析 | 从双栏论文图表中恢复表格与脚注关系 |
| Video-MME | 视频时序理解 | 判断操作视频中故障首先出现在哪一步 |
| CharXiv RQ | 学术图表问答 | 读取曲线交点并解释不确定性 |
| Math-Vision / ZeroBench | 视觉数学与难谜题 | crop 图形、运行 Python 测量后推导答案 |

带 Python tool 时，模型可多轮裁剪、放大、计算和重新观察。分数提升测的是 vision-in-the-loop Agent，而非一次视觉编码。报告还给出内部视觉轨迹随工具步数增多而提升的曲线。【原文 PDF p.15-16、p.27-30】

### 11.6 长上下文不是单独一张“needle”表

K3 的 1M 能力贯穿 Research、OfficeQA 和 Agent 任务。报告配置中 BrowseComp context compaction 在 300K 附近触发；纯 1M 设置得分 90.4。不同 context policy 会改变模型实际看到的历史，必须与分数一起记录。【原文 PDF p.26-27】

更完整的长上下文评测应同时报告：不同长度分桶、证据位置、needle 数、自然长文/合成长文、是否压缩、prefill 成本和任务成功率。只报告 context window 无法证明使用质量。

## 12. 证据审计与最终判断

### 12.1 披露较强的部分

- KDA、AttnRes、Stable LatentMoE、QB 和 SiTU-GLU 都给出公式与实现动机。
- 3 x 3 RL 专家、预算控制、MOPD、QAT 和 EAGLE draft 给出清晰数据流。
- 评测表注详细说明 effort、top-p、harness、硬件校准与 fallback。
- 系统章节把 KDA state、MLA cache、MoE 通信和长 rollout 的实际代价写得较具体。

### 12.2 披露不足的部分

- 预训练总 token、各域配比、数据源/许可证和污染控制。
- SFT/RL 样本量、各阶段训练 token、算力、标准策略目标和全部超参数。
- 2.5x scaling gain 的组件级正交消融。
- 大量内部环境、reward rubric、人类一致性和失败率。

### 12.3 最值得继续追问的问题

- KDA 固定 state 在多事实覆盖、精确引用和极远证据上何时失真？周期 MLA 能补回多少？
- AttnRes 各 block 权重是否形成可解释分工，收益是否主要来自额外参数/路径？
- QB 在数据域切换时的滞后与 histogram 误差多大？
- 9 位教师出现策略冲突时，MOPD 如何避免学生只学到折中行为？
- 1M Agent 的真实延迟、KV/state 占用、cache 命中率和成本分布是什么？

> **最终判断**
>
> Kimi-K3 最值得学习的是“在四个维度分别识别信息瓶颈”：KDA/MLA 处理序列，AttnRes 处理深度，LatentMoE 处理宽度，MoonViT 处理模态；再用长度课程、长轨迹 RL、MOPD、QAT 和专用系统把这些组件变成可训练、可部署的整体。它也是三份报告里最需要保持证据克制的一份：架构细节很丰富，但完整数据与训练预算披露不足。

---

如发现原文页码、指标口径或机制解释存在问题，请按仓库贡献指南提交 Issue 或 Pull Request。

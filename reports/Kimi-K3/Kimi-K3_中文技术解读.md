---
title: "Kimi-K3 中文技术解读"
vendor: "Moonshot AI / Kimi"
model: "Kimi-K3"
source: "https://arxiv.org/abs/2607.24653"
source_version: "arXiv:2607.24653v2"
language: "zh-CN"
status: "maintained"
last_updated: "2026-09-02"
---

# Kimi-K3 中文技术解读

> **一句话判断**：Kimi-K3 同时沿序列、深度、宽度和模态四个方向扩展信息流，并把长轨迹 Agent RL、视觉闭环和部署量化从一开始纳入同一系统。

**原始报告**：[查看一手来源](https://arxiv.org/abs/2607.24653)（arXiv:2607.24653v2）  
**文档性质**：原始报告：Kimi K3: Open Frontier Intelligence（arXiv:2607.24653v2，2026-08-07）  
**协作约定**：Markdown 是内容源文件；具体数字保留原始 PDF 页码；示意案例不得冒充 benchmark 原题。

| 关键数字 | 含义 |
| --- | --- |
| 2.78T / 104.2B | 总参数 / 激活参数 |
| 896 / 16 | 路由专家 / 激活专家 |
| 1M | 上下文窗口 |

## 先看结论

- 架构：2.78T 总参数、104.2B 激活、93 层。每个 block 用 3 个 KDA + 1 个 Gated MLA；AttnRes 在深度方向选择历史层；Stable LatentMoE 让 896 个专家中激活 16 个。
- 模态：MoonViT-V2 从零开始与语言模型共同做 next-token training，图像、视频、代码与渲染结果共享同一 token 流，不做后贴式对齐。
- 训练：先 8K 后 64K，cooldown 再走 256K 到 1M；但报告没有披露预训练总 token 数和数据域比例，这是重要缺口。
- 后训练：SFT → 3 域 × 3 推理强度的 9 个 RL 专家 → 多教师在策略蒸馏；整个 SFT/RL 阶段对 MoE 专家做 MXFP4 QAT。
- 我的判断：K3 是四份里最“架构创新密集、原生多模态、面向极长 Agent”的报告，但复现门槛也最高。

### Kimi K3 架构快照

| 维度 | 配置 | 与 K2 相比 |
| --- | --- | --- |
| 规模 | 93 层；2.78T / 104.2B；hidden 7168 | 总参数 +167%；激活参数 +220%；层数 +52% |
| 注意力 | 69 KDA + 24 MLA；最后额外保证全局注意力；NoPE | 从全 MLA 转为 KDA-MLA 混合；训练上下文 128K → 1M |
| MoE | 896 routed；16 active；2 shared；latent width 3584 | 专家数 +133%，激活专家数翻倍；路由支路在半宽 latent 空间计算 |
| 视觉 | 401M、27 层 MoonViT-V2；patch 14；最高 3584×3584 | 原生加入；视觉塔从零训练 |

## 1. 架构：沿四个方向扩展信息流

### 1.1 Hybrid Attention：KDA 负责高效长程状态，MLA 定期做全局读取

每个 block 固定为 3 层 KDA + 1 层 Gated MLA，backbone 末尾再放一层 MLA，形成 69 KDA + 24 MLA。KDA 用带通道遗忘门的 delta-rule 维护固定大小 recurrent state，序列增长时不需要线性膨胀的 KV cache；MLA 周期性提供不受局部递归约束的全局 token-to-token 交互。【原文 PDF p.3-5、p.11 Table 1】

K3 把 KDA log-decay 限制在 (gmin,0)，gmin=-5，使 16-token tile 的数值范围仍落在 BF16 内，从而让对角与非对角 tile 都可使用 Tensor Core 稠密矩阵乘。KDA 与 MLA 都增加输入依赖的 full-rank 输出 gate。【原文 PDF p.4-5】

> **解读**
>
> KDA 不是简单的“线性注意力替代品”。它承担低成本、位置敏感、固定状态的连续混合；周期 MLA 提供高容量全局回看。两者互补，才构成 1M 场景的主干。

### 1.2 NoPE 与 1M 外推

MLA 不使用 RoPE，KDA 通过门控与衰减隐式编码顺序，因此扩到 1M 时不需要调整 RoPE base 或 YaRN。这里的“无需位置编码修改”不等于无需长上下文训练：报告仍用专门的 256K、1M cooldown 数据适配长程依赖。【原文 PDF p.5、p.12】

### 1.3 Attention Residuals：深度方向也做注意力

传统残差把所有历史层压到一个状态。AttnRes 为每层提供 learnable pseudo-query，在 embedding 与此前 block 输出之间做 softmax 加权读取。K3 用 Block AttnRes 把 93 层分成 8 个 12 层 block（另有 partial block，并计 embedding），把跨层保存与通信从 O(Ld) 降为 O(Nd)。【原文 PDF p.6】

### 1.4 Stable LatentMoE：超多专家下的稳定性

| 组件 | 机制 | 为何需要 |
| --- | --- | --- |
| Latent routed path | token 先投影到 3584 维 latent，进入 896 个路由专家中的 16 个，再投回 7168；另有 2 个 full-width shared experts | 将 16 路路由的通信和权重流量控制在可接受范围 |
| RMSNorm | 路由专家聚合后、上投影前归一化 | 降低不同专家组合导致的尺度波动 |
| SiTU-GLU | 对 gate 与 up 两分支分别做 tanh soft-cap，β1=4、β2=25 | 抑制极端稀疏与 2.8T 规模下的激活爆炸 |
| Quantile Balancing | 按全局 batch 的 router margin 分位数更新每个 expert bias；直方图 all-reduce 近似全局 quantile | 896 专家时固定步长 bias 容易慢响应或振荡；QB 直接瞄准目标负载 |

### 1.5 原生视觉

MoonViT-V2 是约 0.4B、27 层的视觉 Transformer，去掉线性与注意力 bias，图像/视频共享参数，空间与时间注意力分解；2×2 pixel shuffle 把视觉 token 减少 4 倍。视觉塔不从 SigLIP 初始化，而是从第一天与 LLM 一起用 next-token loss 训练。消融显示其 gradient norm 更低、更少尖峰，并在视觉评测上追平 SigLIP 初始化基线。【原文 PDF p.9-10】

## 2. 预训练与数据构建

### 2.1 文本与视觉数据

| 数据域 | 处理方式 | 公开程度 |
| --- | --- | --- |
| 文本 | Web、Code、Mathematics、Knowledge；规则 + 分类器质量分 + 去重；小模型消融决定采样率 | 未给各域比例与总 token |
| 知识 / 数学改写 | 多风格、多视角提示；chunk-wise 自回归改写；与源文档做 fidelity verification | 说明合成方法，未给合成占比 |
| 视觉 | caption、图文交错、OCR、感知、视频、visual coding；开源集合 + 内部过滤/合成/去重 | 未给规模与来源清单 |
| 程序化多模态 | 代码与 SVG、3D、网页、游戏、CAD 渲染结果配对；坐标同时用绝对值与 [0,1] 监督 | 目标是视觉闭环与分辨率鲁棒定位 |

论文报告约 2.5 倍总体 scaling efficiency 改善，并通过 OOD validation scaling law 重新搜索 batch、学习率、TPP 与模型形状；cosine decay 在各自独立调参后优于 WSD。但曲线没有给出可直接复算的拟合系数和训练 token 总量。【原文 PDF p.10-11】

> **重要缺口**
>
> Kimi K3 报告没有公开预训练总 token、文本/视觉比例、主要语言分布、合成数据比例与去污染明细。对数据研究而言，这比没有列出某个小超参更关键。

### 2.2 训练配方与上下文课程

1. **8K 预训练**：原生图文共同 next-token training；Per-Head Muon；1% warmup；weight decay 0.1
2. **64K 预训练**：扩大自然长文档与视频；保持统一多模态目标
3. **256K Cooldown**：上采样长而连贯的自然材料，加入跨文档合成任务
4. **1M Cooldown**：把依赖分散到全上下文，迫使模型学习真正远程引用

长文档与视频经过精确/模糊去重、视频帧感知哈希、规则/分类器质量过滤和结构验证。由于真正连贯的长材料稀缺，后期会主动上采样；同时通过排列、拼接多模态文档与子任务，构造只有跨越完整 1M 才能求解的样本。【原文 PDF p.12】

## 3. 后训练：9 个专家汇总为一个模型

### 3.1 SFT 冷启动

SFT 使用前代 Kimi 领域模型合成长 Agent 轨迹，再做多阶段验证与 human-in-the-loop 标注，以 XTML 模板统一序列化。从 SFT 开始即对 MoE expert weights 使用 MXFP4、activations 使用 MXFP8 的 QAT；其他模块保持高精度。【原文 PDF p.12、p.14】

### 3.2 RL：3 个域 × 3 种推理强度

| RL 域 | 覆盖任务 | 努力级别 |
| --- | --- | --- |
| General | 通用体验、视觉、推理、忠实性、搜索、知识工作 | low / high / max |
| General Agents | 长周期助理、deep research、段落级写作 | low / high / max |
| Coding Agents | SWE、编码体验、kernel、web development | low / high / max |

推理强度通过 per-problem budget 控制：先用 cold-start 模型估计基础预算 b0，对超过 τ·b0 的轨迹把任务奖励改为 -1；先训练 max，再逐步收紧 τ 得到 high 与 low。Agent 任务预算统计累计输出 token，包括思考和工具参数。【原文 PDF p.12-13】

### 3.3 Partial rollout 与百万 token 轨迹

每轮维护 N×K 条轨迹，不等全部完成；当 λ 比例完成就暂停生成并开始更新，未完成轨迹进入队列，下轮从保存的 KV 与 sandbox 状态继续。长轨迹跨多次权重更新，算法依赖 token 级正则来容忍极端 stale/off-policy 数据。【原文 PDF p.13】

### 3.4 Multi-Teacher On-Policy Distillation

9 个专家模型最终通过 MOPD 合并。训练时先采样域 d 和 effort e，再用对应教师给学生自身 token 轨迹提供 clipped log-ratio dense reward。相比混合 SFT，它更贴近学生部署分布；相比直接权重合并，它降低技能冲突。【原文 PDF p.13-14】

## 4. Agent 环境与任务构建

| 方向 | 构建方法 | 验证 / 防作弊 |
| --- | --- | --- |
| 统一 harness | 把 tool、system prompt、context management、skill、memory、subagent 作为可组合模块；模拟 Kimi Code、Claude Code、Codex 等 | 训练时动态换 scaffold，减少对单一工具 schema 过拟合 |
| 知识图谱任务 | Agent 递归扩展多层概念图；按概念采样并检索公开材料，生成知识、代码、视觉任务 | 覆盖细粒度与长尾概念 |
| Kernel | CUDA、Triton、CuTe、Gluon、TileLang 等；从单算子到 mega-kernel | 正确性阈值不过则 0 分；性能对照专家与 roofline；检测 cache、降精度等作弊 |
| 个人助理 | Gmail、Notion、Slack、Canvas 的 mock；多应用、多天、数十事件 | 最多数千 tool calls、数百万上下文 token；规则与 LLM 共同评估 |
| AET | 给初始状态、目标、工具、预算和独立 verifier，不给参考轨迹 | 公开 verifier 反馈 + 隐藏 verifier；限制提交次数，奖励最终世界状态 |
| Webdev | 容器化网站、游戏、3D、可视化与全栈任务；多种 agent scaffold | build/error/fake 直接归零；功能检查 + 源码/视觉交互 judge |

> **解读**
>
> K3 的 Agent 训练不是把静态 QA 加上 tool-call 标签，而是训练“推理—行动—观察—验证—调整”的循环，并刻意让轨迹跨越数百/数千次工具调用。

## 5. 评测：旗舰成绩与可比性

| 能力 | Kimi K3 (max) 代表结果 | 关键解释 |
| --- | --- | --- |
| 推理 / 知识 | GPQA 93.5；HLE 43.5 / 工具 56.0；CritPt 23.4 | GPQA 接近前沿，但 research-level HLE/CritPt 仍落后最强专有模型 |
| 代码 | DeepSWE 67.5；TerminalBench 2.1 88.3；FrontierSWE 81.2；SWE-Marathon 42.0 | Terminal 接近 GPT-5.6 Sol；不同项目使用 Kimi Code、Claude Code 或 Codex harness |
| Agent | BrowseComp 91.2；MCPMark 94.5；AutomationBench 30.8；GDPval-AA v2 1686 | BrowseComp 用 300K 触发 compaction；纯 1M 无管理为 90.4 |
| 视觉 | OmniDocBench 91.1；MMMU-Pro 81.6 / Python 83.4；ZeroBench pass@5 23 / Python 41 | 工具增益很大，说明视觉能力与执行闭环共同贡献 |

表中结果来自原文 Table 2。K3 均使用 max effort、temperature=1；单步任务 top-p=0.95，Agent 任务 top-p=1。Fable 5 可能触发 fallback，GPT-5.6 Sol 可能触发 cyberguard；第三方分数取特定日期快照。【原文 PDF p.26-28】

### 5.1 内部评测与独立评测

内部套件显示 K3 在 Swarm Bench 76.3、Deep Research 90.0、Kimi Code Bench 2.0 73.7 等任务强，但 Agent Behavior、MIRA、24/7 ClawBench、Agentic Vision 仍落后领先者。内部 Kimi Webdev Bench 对 Opus 4.8 的总体 win/tie/lose 为 58.6/13.8/27.6。【原文 PDF p.29-30】

报告同时列出第三方结果：Artificial Analysis Intelligence Index v4.1 为 57.1（当时 #4/580），Vals Index 74.7（#2/39），WebDev Arena 1678 Elo（#1/99）。排行榜会漂移，这些只代表 2026-07-23 左右的快照。【原文 PDF p.31-32】

### 5.2 明示短板

- 研究级推理仍弱于最强专有模型：HLE、CritPt 有明显差距。
- 长周期协作与行为纪律不是全面领先：MIRA、24/7、Agent Behavior 仍有短板。
- 网络安全 exploit 36 题解出 14 题，kernel track 多数未解；常见失败是最后链路未完成、策略选错、长时间无效调试和提交前验证不足。
- 超长上下文运行依赖缓存、compaction、预算和 sandbox 状态；单一 1M 指标不能代表所有任务。

## 6. 其他重点与最终判断

### 6.1 系统协同

KDA 的 fixed-size state 需要专用 FlashKDA kernel、设备内/跨设备 context parallel；2.8T MoE 用 MoonEP 保证专家执行负载完全平衡；RL 用可恢复 microVM 与外部 KV 保持轨迹；部署再通过 KDA prefix cache、EAGLE-3 draft 与 MXFP4 expert weights 降成本。【原文 PDF p.17-24】

### 6.2 最应追问

- 未公开预训练 token 总量与完整数据配方，2.5× scaling efficiency 难以独立复算。
- KDA、AttnRes、Stable LatentMoE、数据改进各自的全尺度增益和交互消融仍不充分。
- 多 harness 训练提高泛化，但评测时 harness 分配不同仍可能影响模型横比。
- 长期 persistent Agent 的安全、权限、记忆污染与 verifier 攻击需要比静态 benchmark 更系统的测试。

> **最终判断**
>
> Kimi-K3 最像一个面向下一代长周期多模态 Agent 的联合架构：线性/全局注意力、跨层读取、极稀疏专家、原生视觉和可恢复 RL 状态互相咬合。它非常适合研究系统协同，但若关心数据透明度与低成本复现，当前报告仍留下明显空白。

---

如发现原文页码、指标口径或机制解释存在问题，请按仓库的贡献指南提交 Issue 或 Pull Request。

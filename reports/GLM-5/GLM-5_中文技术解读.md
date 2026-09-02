---
title: "GLM-5 中文技术解读"
vendor: "智谱 GLM"
model: "GLM-5"
source: "https://arxiv.org/abs/2602.15763"
source_version: "arXiv:2602.15763v2"
language: "zh-CN"
status: "maintained"
last_updated: "2026-09-02"
---

# GLM-5 中文技术解读

> **一句话判断**：GLM-5 的核心不只是更大的 MoE，而是围绕真实软件工程代理重做数据、可验证环境、异步 RL、上下文管理和评测协议。

**原始报告**：[查看一手来源](https://arxiv.org/abs/2602.15763)（arXiv:2602.15763v2）  
**文档性质**：原始报告：GLM-5: from Vibe Coding to Agentic Engineering（arXiv:2602.15763v2，2026-02-24）  
**协作约定**：Markdown 是内容源文件；具体数字保留原始 PDF 页码；示意案例不得冒充 benchmark 原题。

| 关键数字 | 含义 |
| --- | --- |
| 744B / 40B | 总参数 / 激活参数 |
| 28.5T | Base 训练 token |
| 202,752 | SFT 最大上下文 |

## 先看结论

- 架构：744B 总参数、40B 激活、80 层、256 专家；MLA 降 KV，DSA 在长序列中按内容选择关键 token，MTP 服务投机解码。
- 训练：27T 通用预训练 + 1.55T 分阶段 mid-training，合计 28.5T；上下文从 4K 扩到 200K，并集中加入 repo/issue/PR、长文档和 agent 轨迹。
- 后训练：多任务 SFT → Reasoning RL → Agentic RL → General RL → 在策略跨阶段蒸馏；异步 Agent RL 是报告最独特的部分。
- 评测：公开 ARC benchmark 与内部 CC-Bench-V2 并行。公开结果强，但 harness、context management、judge 和 benchmark 修订会显著改变分数。
- 我的判断：GLM-5 是一份“模型 + 环境 + RL 基础设施”的报告，重点应放在 agent 工程闭环，而不是某个单榜名次。

### 模型与训练概览

| 维度 | 公开信息 | 解读 |
| --- | --- | --- |
| 规模 | 744B 总参数；40B 激活；80 层；256 专家 | 通过 MoE 扩总容量，同时控制 token 级算力；减少层数以降低专家并行通信 |
| 注意力 | MLA-256 + DSA；约 1.5-2 倍长序列 attention 计算降低 | DSA 是从稠密 MLA 后续转换，不是从零稀疏训练 |
| 训练量 | Base 总计 28.5T token | 27T 主预训练；32K/128K/200K 中训共 1.55T |
| Agent 数据 | 约 10M issue-PR 对；过滤后约 160B unique token；1 万+ 可验证环境 | 数据不仅是代码，还包括任务、变更、测试与执行反馈 |

## 1. 模型架构

### 1.1 MoE 规模与 MLA

GLM-5 将专家数扩到 256，同时把层数降至 80，得到 744B 总参数、40B 激活参数。设计意图是扩大知识与技能容量，又避免过多层带来的 expert parallel 通信。【原文 PDF p.4】

注意力底座是 MLA。团队发现普通 MLA 配 Muon 时弱于 GQA，于是对 Q/K/V 的每个 head 分开做 Newton-Schulz 正交化（Muon Split），并把 head dim 从 192 提高到 256、head 数减少三分之一，使训练参数量近似不变但降低 decode 点积开销。小模型消融显示性能大体追平 GQA。【原文 PDF p.4-5，Table 1】

### 1.2 MTP 参数共享

训练时使用 3 层 MTP，但共享参数，因此不会随预测步数线性增加参数与 KV。内部提示集上，在 4 个 speculative steps 下平均接受长度为 2.76，对照 DeepSeek-V3.2 为 2.55；这是内部数据，主要说明设计方向而非通用吞吐结论。【原文 PDF p.5，Table 2】

### 1.3 DSA：先训练稠密模型，再转换稀疏注意力

1. **稠密 MLA**：Base 与大部分 mid-training 使用稠密注意力建立能力
2. **索引器预热**：1000 步；每步 14 条、每条 202,752 token；冻结主体
3. **稀疏适配**：共同训练 20B token；索引器检索 top-k=2048
4. **RL 固定索引**：RL 中使用 deterministic top-k，并默认冻结 indexer 保持稳定

DSA 通过轻量 indexer 为每个 query 选最相关 token，再只对选中的 KV 做注意力。报告称长序列 attention 计算约减少 1.5-2 倍；20B token 的稀疏适配后，长上下文结果接近原 MLA 模型。【原文 PDF p.5-6】

> **解读**
>
> 报告把 DSA 称为“lossless by construction”，更准确的理解是：它允许所有层按内容动态选 token，且充分联合训练后在所测 benchmark 上接近稠密基线；这不是数学上对任意输入零损失的保证。

### 1.4 有价值的负结果

团队比较了固定滑窗、搜索得到的滑窗布局、GDN 与 SimpleGDN。固定交错 SWA 在 RULER@128K 上从 75.28 跌到 6.51；搜索布局与线性注意力虽改善，仍在细粒度检索上有明显差距。小型 GLM-4.7-Flash 的 DSA 联合训练 150B token 后，RULER@128K 仅比基线低 0.35。【原文 PDF p.6-8，Table 4-6】

## 2. 预训练与数据构建

### 2.1 总训练阶段

1. **主预训练**：27T token；较早提高代码与推理权重
2. **32K 中训**：1T token；长文档与工程上下文开始增强
3. **128K 中训**：500B token；长上下文与 Agent 轨迹上采样
4. **200K 中训**：50B token；加入 MRCR 类数据，强化超长多轮回忆

四段合计 28.55T，报告以 28.5T 概括。应注意 DSA 的 20B 稀疏适配发生在 mid-training 末端，不能简单额外相加为独立数据预算。【原文 PDF p.3-4、p.8】

### 2.2 各数据域如何构建

| 数据域 | 构建方式 | 重点 |
| --- | --- | --- |
| 网页 | 句向量 DCLM 分类器补捞高质量文本；World Knowledge 分类器从中低质量池挖长尾知识 | 不只做高分过滤，也主动回收被通用质量模型漏掉的知识 |
| 代码 | 更新代码托管快照与代码网页；修 Software Heritage 元数据；更准的语言识别；低资源语言分类器 | 模糊去重后的 unique token 增加 28% |
| 数学 / 科学 | 网页、书籍、论文；改进正文抽取和 PDF 解析；LLM 教育价值打分；长文档 chunk-aggregate | 主预训练阶段明确严格过滤合成、AI 生成与模板数据 |
| 软件工程 | repo 文件 + commit diff + issue + PR + 相关源文件拼成长序列 | 约 10M issue-PR 对；过滤后约 160B unique token |
| 长上下文 | 书籍、论文、文档的 PPL/去重/长度过滤；相似文本交错 packing；MRCR-like 合成 | 训练“跨远距离找信息”，而非只拉长序列 |

> **数据判断**
>
> GLM-5 的数据构建最鲜明之处，是把软件工程问题从“代码文本”提升为“仓库状态 + Issue/PR + 测试反馈”的序列任务。主预训练过滤 AI 合成数据，但 mid-training 与 Agent 后训练显式使用合成轨迹，两者不要混淆。

## 3. 后训练与 Agentic RL

### 3.1 SFT：三类任务、三种思考控制

SFT 覆盖 General Chat、Reasoning、Coding &amp; Agent，最大上下文 202,752。思考支持 interleaved thinking（每次回答/工具前思考）、preserved thinking（编码 Agent 跨轮保留思考块）和 turn-level thinking（逐轮开关）。错误轨迹中的错误段被保留但 mask loss，让模型看到纠错上下文又不直接学习错误 action。【原文 PDF p.10-11】

### 3.2 Reasoning RL

Reasoning RL 在数学、科学、代码、工具增强推理四域混合训练，整体配比近似平衡。算法以 GRPO 为主，引入 IcePop 处理训练引擎与推理引擎的分布偏差；group size=32、batch size=32。题目经难度过滤，重点保留 GLM-4.7 很少答对但更强教师可解的问题。【原文 PDF p.11-12】

### 3.3 异步 Agentic RL

长轨迹的最大问题是尾部延迟：同步 RL 会等最慢 rollout，GPU 大量空转。GLM-5 将训练与推理解耦，中央 Multi-Task Rollout Orchestrator 管理不同任务微服务，支持 1000+ 并发 rollout。TITO gateway 直接保存 inference 产生的 token IDs，避免文本解码后再分词造成 action/reward 错位。【原文 PDF p.12、p.15-16】

异步产生 off-policy 偏差。报告用 rollout log-prob 直接做双边重要性筛选，区间外 token 不参与梯度；过旧轨迹按模型版本丢弃；环境崩溃样本从组中去除；同一 rollout 通过 consistent hashing 固定到同一 DP rank 以复用 KV。【原文 PDF p.16-17】

### 3.4 General RL 与跨阶段蒸馏

General RL 同时优化基础正确性、情绪智能和任务特定质量，奖励混合规则、ORM 与 GRM，并用专家人工回答作为风格锚点。最后把 SFT、Reasoning RL、General RL 等阶段 checkpoint 作为教师，以 batch 1024、group size 1 做在策略跨阶段蒸馏，恢复被顺序 RL 覆盖的能力。【原文 PDF p.13-14】

## 4. 可验证环境如何构建

| 环境 | 数据 / 构造 | 奖励与难点 |
| --- | --- | --- |
| SWE | 真实 Issue-PR；RepoLaunch 自动建环境、测试命令、F2P/P2P 解析；1 万+ 环境、9 种语言 | 单元测试给可验证奖励；环境安装稳定性本身是瓶颈 |
| Terminal | 真实种子与网页代码语料；LLM 生成 Harbor 任务并自验证；数千环境 | Docker 构建准确率超过 90%；需防 shortcut |
| Search | 200 万+ 高信息网页构成 Web Knowledge Graph，多跳问题三阶段过滤 | 答案唯一性、证据一致性与 judge 偏差控制 |
| Slides | HTML 生成；静态属性、运行时几何、视觉感知三级奖励 | 硬截断和填空白等 reward hacking 需要 renderer 堵漏洞 |

搜索 Agent 的推理能力还依赖 context management。keep-recent-k（k=5）把 BrowseComp 从 55.3% 提到 62.0%；再加超 32K 时 discard-all 的层级管理后达到 75.9。这个例子说明 agent 分数不只由模型权重决定。【原文 PDF p.19】

## 5. 模型评测与证据审计

| 类别 | GLM-5 代表结果 | 关键协议 / 可比性 |
| --- | --- | --- |
| 推理 / 长上下文 | HLE 30.5；HLE+Tools 50.4；LongBench v2 64.5 | HLE 用 GPT-5.2 medium judge；推理输出上限 131,072，HLE 工具版 202,752 |
| 代码 | SWE Verified 77.8；SWE Multilingual 73.3；TerminalBench 56.2 / verified 60.7 | OpenHands、Terminus-2、Claude Code 等 harness 不同；修订歧义任务会改变分数 |
| Agent | BrowseComp 62.0 / context manage 75.9；MCP-Atlas 67.8；GDPval-AA 1409 | 上下文管理对 BrowseComp 贡献 13.9 点；MCP-Atlas judge 为 Gemini 3 Pro |
| 内部 CC-Bench-V2 | Backend 25.8；Repo Exploration 65.6；React CSR 71.0 | 前端用 Claude Sonnet 4.5 + Playwright 作 Agent-as-Judge；内部任务未完全开放 |

公开 ARC 结果集中于原文 Table 7。【原文 PDF p.22-24】CC-Bench-V2 先 build，再由 GUI judge 逐 checklist 交互；130 个检查项上与人类判断一致率 94%，8 个模型排序的 Spearman 相关 85.7%。这提高了 judge 可信度，但仍不能替代开放任务与复测。【原文 PDF p.25-27】

### 5.1 报告自己暴露的短板

- CC-Bench-V2 中 React/Vue 的 check-item 完成率已接近或超过 Opus 4.5，但整实例 ISR 仍明显落后，说明局部规格满足不等于端到端完成。
- 多步 chained tasks 中 GLM-5 为 52.3，Opus 4.5 为 61.6；错误会沿任务链复合。
- SWE-rebench 2026-01 上 GLM-5 resolved 42.1%，低于 Opus 4.6 的 52.9% 和 GPT-5.2 xhigh 的 51.7%。
- 内部翻译、对话、工具 badcase 等套件贴近产品，但 judge 与数据不完全公开。

## 6. 其他重点与最终判断

### 6.1 全栈适配与推理工程

报告强调从 kernel 到推理框架适配七类中国芯片，并在 Ascend 上实现 Lightning Indexer、Sparse Flash Attention、MLAPO 等融合算子。SFT 阶段做 INT4 QAT；rollout 使用 FP8、MTP 与 prefill-decode 分离，目标是减少长轨迹尾延迟而非只优化平均吞吐。【原文 PDF p.9-10、p.14-15、p.21-22】

### 6.2 需要继续追问

- 28.5T 的细粒度域比例、数据许可证、去污染与 benchmark overlap 没有完整披露。
- 异步 RL 的有效 off-policy 程度、丢弃率、样本效率和与同步 RL 的对照仍缺少量化。
- DSA 的“近似无损”证据主要来自指定长上下文 benchmark，需更多领域与 adversarial retrieval 测试。
- 真实 agent 横比应固定 harness、工具、token/step 预算、context management 与 judge。

> **最终判断**
>
> GLM-5 最值得读的是 Agentic RL 与环境构建章节：它清楚展示旗舰模型能力已经从“回答题目”转向“在持续变化的系统里完成任务”。若要复现，最难的不会是某个 RL 公式，而是可验证环境、长尾调度、token 对齐与故障治理。

---

如发现原文页码、指标口径或机制解释存在问题，请按仓库的贡献指南提交 Issue 或 Pull Request。

# 待解读材料登记与取证记录

本文件只登记**候选材料、来源和取证结论**，不写中文解读。解读正文请按 [report-design-guide.md](report-design-guide.md) 在 `models/<model>/` 下新建。

- 最近一次更新：2026-12-12
- 取证规则：仅把实际打开的厂商一手页面（arXiv 摘要页、官方博客、System Card 页面）记为「已核实」；只有二手来源的条目记入「暂不收录」。
- 厂商范围：Kimi / GLM / DeepSeek / Qwen / OpenAI / Anthropic 的旗舰模型；不收录小模型、垂直模型与纯 benchmark 论文。
- OpenAI 与 Anthropic 不为旗舰模型发布传统 arXiv 技术报告，其事实上的技术文档是 **System Card（PDF）+ 配套发布博客**。

## 已登记的一手材料

| 厂商 | 模型 / 材料 | 日期 | 材料类型 | 一手来源 | 本地 PDF | 核实状态 |
| --- | --- | --- | --- | --- | --- | --- |
| Moonshot AI | Kimi K3.1 Pro | 2026-10-24 | 官方技术博客 | [英文 blog](https://www.kimi.com/blog/kimi-k3-1-pro) · [中文发布页](https://www.kimi.com/news/kimi-k3-1-pro) | 无（博客） | 已核实 |
| 智谱 GLM | GLM-5.4 | 2026-11-23 | 官方技术博客 | https://z.ai/blog/glm-5.4 | 无（博客） | 已核实 |
| Qwen | Qwen4-Max | 2026-11-16 | 官方技术博客 | https://qwen.ai/blog?id=qwen4-max | 无（博客） | 已核实 |
| OpenAI | GPT-6.2 Astra / Sol | 2026-11-17 | System Card | [System Card](https://deploymentsafety.openai.com/gpt-6-2-astra-sol) · [发布博客](https://openai.com/index/introducing-gpt-6-2-astra-sol/) | [PDF](../sources/GPT-6.2-Astra-Sol-System-Card.pdf) | 已核实 |
| OpenAI | GPT-6.2 in ChatGPT | 2026-11-23 | System Card | https://deploymentsafety.openai.com/gpt-6-2-chatgpt | [PDF](../sources/GPT-6.2-ChatGPT-System-Card.pdf) | 已核实 |
| OpenAI | GPT-6 Astra | 2026-09-03 | System Card | https://deploymentsafety.openai.com/gpt-6-astra | [PDF](../sources/GPT-6-Astra-System-Card.pdf) | 已核实 |
| OpenAI | GPT-5.6 | 2026-07-09 | System Card | https://deploymentsafety.openai.com/gpt-5-6 | [PDF](../sources/GPT-5.6-System-Card.pdf) | 已核实 |
| Anthropic | Claude Fable 5.2 / Mythos 5.2 | 2026-11-09 | 发布博客 + System Card | [博客](https://www.anthropic.com/claude-fable-and-mythos-5-2) · [System Card](https://www.anthropic.com/document/claude-fable-5-2-mythos-5-2-system-card) | [PDF](../sources/Claude-Fable-5.2-Mythos-5.2-System-Card.pdf) | 已核实 |
| Anthropic | Claude Opus 5.5 | 2026-09-22 | 发布博客 + System Card | [博客](https://www.anthropic.com/claude-opus-5-5) · [System Card](https://anthropic.com/claude-opus-5-5-system-card) | [PDF](../sources/Claude-Opus-5.5-System-Card.pdf) | 已核实 |
| Anthropic | Claude Sonnet 5.5 | 2026-09-28 | 发布博客 + System Card | [博客](https://www.anthropic.com/claude-sonnet-5-5) · [System Card](https://www.anthropic.com/claude-sonnet-5-5-system-card) | [PDF](../sources/Claude-Sonnet-5.5-System-Card.pdf) | 已核实 |
| Anthropic | Claude Haiku 5.5 | 2026-10-07 | 发布博客 + System Card | [博客](https://www.anthropic.com/claude-haiku-5-5) · [System Card](https://www.anthropic.com/claude-haiku-5-5-system-card) | [PDF](../sources/Claude-Haiku-5.5-System-Card.pdf) | 已核实 |
| Anthropic | Claude Fable 5.1 / Mythos 5.1 | 2026-09-01 | 发布博客 + System Card | [博客](https://www.anthropic.com/claude-fable-and-mythos-5-1) | [PDF](../sources/Claude-Fable-5.1-Mythos-5.1-System-Card.pdf) | 已核实 |
| Anthropic | Claude Opus 5 | 2026-07-24 | 发布博客 + System Card | [博客](https://www.anthropic.com/news/claude-opus-5) · [System Card](https://www.anthropic.com/claude-opus-5-system-card) | [PDF](../sources/Claude-Opus-5-System-Card.pdf) | 已核实 |
| Anthropic | Claude Fable 5 / Mythos 5 | 2026-06-09 | 发布博客 + System Card | [博客](https://www.anthropic.com/news/claude-fable-5-mythos-5) | [PDF](../sources/Claude-Fable-5-Mythos-5-System-Card.pdf) | 已核实 |
| Moonshot AI | Kimi K2.5 | 2026-02-02（v2：2026-08-07） | arXiv 技术报告 | [arXiv:2602.02276](https://arxiv.org/abs/2602.02276) | [PDF](../sources/Kimi-K2.5-Tech-Report-arxiv-2602.02276.pdf) | 已核实 |
| 智谱 GLM | GLM-5.3 | 2026-08-14 | 官方技术博客 | https://z.ai/blog/glm-5.3 | 无（博客） | 已核实 |
| Qwen | Qwen3.8-Omni-Flash | 2026-09-18 | 官方技术博客 | [Qwen 研究索引](https://qwen.ai/research) | 无（博客） | 已核实（索引页） |
| Qwen | Qwen3.8-Flash-Next | 2026-08-26 | 官方技术博客 + 技术报告 | https://qwen.ai/blog?id=qwen3.8-flash-next | 无（博客） | 已核实（Qwen4 架构预览，非旗舰本身；因 51B N-gram Embedding 取证登记） |

## 现有条目的证据源升级

| 现有条目 | 建议动作 | 一手依据 |
| --- | --- | --- |
| DeepSeek-V4.1-Flash | 原始报告补上 arXiv:2609.19969（2026-09-17，晚于仓库原更新时间）；HF PDF 链接保留 | [arXiv:2609.19969](https://arxiv.org/abs/2609.19969) · [本地 PDF](../sources/DeepSeek-V4.1-Flash-Tech-Report-arxiv-2609.19969.pdf) |
| Kimi-K3 | 解读中补注 v2（2026-08-07）；与 K3.1 Pro 建立关联阅读 | [arXiv:2607.24653](https://arxiv.org/abs/2607.24653) · [K3.1 Pro 官方博客](https://www.kimi.com/blog/kimi-k3-1-pro) |

## 暂不收录

| 候选 | 结论 | 依据 |
| --- | --- | --- |
| Kimi K2.6 | 未核实，勿入库 | 仅见二手聚合站；官方 GitHub `MoonshotAI/Kimi-K2.6` 返回 404，官方 HF / 官网未取到对应页面 |
| DeepSeek-V4.2 | 已证伪 | DeepSeek 官方动态页最新一条仍为 2026-09-10 的 V4.1-Flash |
| Qwen4 开放权重小模型 | 官方预告，尚未发布 | Qwen4-Max 博客仅写「Smaller models in the family are coming to open source」 |
| Qwen3.5 / Qwen3-Max | 未核实 | 只见于二手站；勿与 Qwen3.8-Max（仅由 Qwen4-Max 博客间接提及）和 Qwen4-Max 混淆 |
| GLM-6 | 无一手证据 | 未发现官方公告 |
| GPT-6 Cyber System Card | 一手索引存在，但属网络安全专用模型 | 非通用旗舰，优先级低；如做安全专模专题再收 |

## 精读优先级建议

1. **GLM-5.4**（2026-11-23）：仓库截止日之后的旗舰；Loop Transformer 的等参消融、三项工程改动、1M 上下文成本分析，适合做证据分级与机制/推断分离。
2. **Qwen4-Max**（2026-11-16）：全新 Qwen4 架构；参数拆分、QSA+GDN、Gated Residual 适合架构精读。注意博客不等于完整论文，内部 BPB / token 效率数据缺少外部复现。
3. **Kimi K3.1 Pro**（2026-10-24）：与已收录 K3 直接衔接；主题为后训练算力放大与网络能力数据清洗。
4. **GPT-6.2 Astra / Sol System Card**（2026-11-17）：节点意义——首个外部部署达到 AI Self-Improvement High；PDF 可直接下载。
5. **Claude Fable 5.2 / Mythos 5.2 System Card**（2026-11-09）：sandbox escape 专项评测、约 1,900 场景行为审计、反蒸馏保护。

备选：Kimi K2.5（多模态 Agent Swarm，arXiv 全文）、DeepSeek-V4.1-Flash arXiv 版（KV cache 系统化优化专题）。若只做一篇安全方法论基础样本，选 Claude Opus 5 System Card。

## 证据边界

- 一手 ≠ 论文：System Card 与官方发布博客均为厂商自述，评测可能使用内部基准或自选榜单；引用数字时标注来源与口径。
- 日期以厂商页面标注为准；同一发布在中英文页或新闻索引上可能相差 1 天（如 Fable 5.2 出现 11-09 / 11-10）。
- arXiv 条目记录最新版本日期；Kimi-K3 与 DeepSeek-V4.1-Flash 已有 v2 / 正式 arXiv 版。
- 权重开放状态按官方原文记录，不代替用户确认实际是否已开放。

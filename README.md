# 大模型技术报告精读

这个仓库面向希望系统理解旗舰大模型的读者。它不只摘录 benchmark 分数，而是围绕模型架构、训练阶段、数据构建、后训练、模型评测和证据边界，整理可协作维护的中文解读。当前已有 Qwen、DeepSeek、GLM 与 Kimi 的中文解读，并登记了 OpenAI、Anthropic 等团队的最新一手材料；待解读清单见 [meta/report-backlog.md](meta/report-backlog.md)。

Markdown 是内容源文件，便于在线阅读、评论和提交 Pull Request；PDF 是对应的稳定阅读版，适合下载、打印和批注。

为兼容没有启用 MathJax/KaTeX 的 Markdown preview，正文公式使用仓库内高分辨率 PNG 显示，原始 LaTeX 保存在紧邻图片的 HTML 注释中。这样 GitHub、普通预览器和本地编辑器都能看到一致公式，同时仍可维护公式源码。

## 已收录报告

| 厂商 | 模型 | 原始技术报告 | 中文 Markdown | 中文 PDF |
| --- | --- | --- | --- | --- |
| Qwen | Qwen3 | [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) | [阅读](models/Qwen3/Qwen3_中文技术解读.md) | [下载](models/Qwen3/Qwen3_中文技术解读.pdf) |
| DeepSeek | DeepSeek-V4 | [arXiv:2606.19348](https://arxiv.org/abs/2606.19348) | [阅读](models/DeepSeek-V4/DeepSeek-V4_中文技术解读.md) | [下载](models/DeepSeek-V4/DeepSeek-V4_中文技术解读.pdf) |
| DeepSeek | DeepSeek-V4.1-Flash | [Hugging Face Tech Report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) · [arXiv:2609.19969](https://arxiv.org/abs/2609.19969) · [本地 PDF](sources/DeepSeek-V4.1-Flash-Tech-Report-arxiv-2609.19969.pdf) | [阅读](models/DeepSeek-V4.1-Flash/DeepSeek-V4.1-Flash_中文技术解读.md) | [下载](models/DeepSeek-V4.1-Flash/DeepSeek-V4.1-Flash_中文技术解读.pdf) |
| 智谱 GLM | GLM-5 | [arXiv:2602.15763](https://arxiv.org/abs/2602.15763) | [阅读](models/GLM-5/GLM-5_中文技术解读.md) | [下载](models/GLM-5/GLM-5_中文技术解读.pdf) |
| Moonshot AI | Kimi-K3 | [arXiv:2607.24653](https://arxiv.org/abs/2607.24653)（v2：2026-08-07） | [阅读](models/Kimi-K3/Kimi-K3_中文技术解读.md) | [下载](models/Kimi-K3/Kimi-K3_中文技术解读.pdf) |
| Anker | MultiModal-LLM | 岗位面试知识系统 | [阅读](models/Anker-MultimodalLLM/Anker-MultimodalLLM_中文技术解读.md) | [下载](models/Anker-MultimodalLLM/Anker-MultimodalLLM_中文技术解读.pdf) |

### 已登记的一手材料（待中文解读）

> 以下条目只登记来源与本地原始 PDF，尚未撰写中文解读。取证记录、优先级与暂不收录项见 [meta/report-backlog.md](meta/report-backlog.md)。

| 厂商 | 模型 / 材料 | 日期 | 一手来源 | 本地 PDF |
| --- | --- | --- | --- | --- |
| Moonshot AI | Kimi K3.1 Pro | 2026-10-24 | [技术博客](https://www.kimi.com/blog/kimi-k3-1-pro) · [中文发布页](https://www.kimi.com/news/kimi-k3-1-pro) | 无（博客） |
| 智谱 GLM | GLM-5.4 | 2026-11-23 | [技术博客](https://z.ai/blog/glm-5.4) | 无（博客） |
| Qwen | Qwen4-Max | 2026-11-16 | [技术博客](https://qwen.ai/blog?id=qwen4-max) | 无（博客） |
| OpenAI | GPT-6.2 Astra / Sol | 2026-11-17 | [System Card](https://deploymentsafety.openai.com/gpt-6-2-astra-sol) | [PDF](sources/GPT-6.2-Astra-Sol-System-Card.pdf) |
| OpenAI | GPT-6.2 in ChatGPT | 2026-11-23 | [System Card](https://deploymentsafety.openai.com/gpt-6-2-chatgpt) | [PDF](sources/GPT-6.2-ChatGPT-System-Card.pdf) |
| OpenAI | GPT-6 Astra | 2026-09-03 | [System Card](https://deploymentsafety.openai.com/gpt-6-astra) | [PDF](sources/GPT-6-Astra-System-Card.pdf) |
| OpenAI | GPT-5.6 | 2026-07-09 | [System Card](https://deploymentsafety.openai.com/gpt-5-6) | [PDF](sources/GPT-5.6-System-Card.pdf) |
| Anthropic | Claude Fable 5.2 / Mythos 5.2 | 2026-11-09 | [发布博客](https://www.anthropic.com/claude-fable-and-mythos-5-2) · [System Card](https://www.anthropic.com/document/claude-fable-5-2-mythos-5-2-system-card) | [PDF](sources/Claude-Fable-5.2-Mythos-5.2-System-Card.pdf) |
| Anthropic | Claude Opus 5.5 | 2026-09-22 | [发布博客](https://www.anthropic.com/claude-opus-5-5) · [System Card](https://anthropic.com/claude-opus-5-5-system-card) | [PDF](sources/Claude-Opus-5.5-System-Card.pdf) |
| Anthropic | Claude Sonnet 5.5 | 2026-09-28 | [发布博客](https://www.anthropic.com/claude-sonnet-5-5) · [System Card](https://www.anthropic.com/claude-sonnet-5-5-system-card) | [PDF](sources/Claude-Sonnet-5.5-System-Card.pdf) |
| Anthropic | Claude Haiku 5.5 | 2026-10-07 | [发布博客](https://www.anthropic.com/claude-haiku-5-5) · [System Card](https://www.anthropic.com/claude-haiku-5-5-system-card) | [PDF](sources/Claude-Haiku-5.5-System-Card.pdf) |
| Anthropic | Claude Fable 5.1 / Mythos 5.1 | 2026-09-01 | [发布博客](https://www.anthropic.com/claude-fable-and-mythos-5-1) | [PDF](sources/Claude-Fable-5.1-Mythos-5.1-System-Card.pdf) |
| Anthropic | Claude Opus 5 | 2026-07-24 | [发布博客](https://www.anthropic.com/news/claude-opus-5) · [System Card](https://www.anthropic.com/claude-opus-5-system-card) | [PDF](sources/Claude-Opus-5-System-Card.pdf) |
| Anthropic | Claude Fable 5 / Mythos 5 | 2026-06-09 | [发布博客](https://www.anthropic.com/news/claude-fable-5-mythos-5) | [PDF](sources/Claude-Fable-5-Mythos-5-System-Card.pdf) |
| Moonshot AI | Kimi K2.5 | 2026-02-02（v2：2026-08-07） | [arXiv:2602.02276](https://arxiv.org/abs/2602.02276) | [PDF](sources/Kimi-K2.5-Tech-Report-arxiv-2602.02276.pdf) |
| 智谱 GLM | GLM-5.3 | 2026-08-14 | [技术博客](https://z.ai/blog/glm-5.3) | 无（博客） |

更新时间：2026-12-12。

## 技术专题

除单模型解读外，仓库还收录跨模型共性问题的深度专题，放在 `topics/`，一个专题一个目录，自带配图资源：

| 专题 | 内容 | 阅读 |
| --- | --- | --- |
| KV Cache | 从标准 Transformer 的 KV Cache 讲起，分类 MQA/GQA/MLA、稀疏选择、线性注意力与门控状态更新等优化路线，并标注采用的模型 | [在线阅读](topics/kv-cache/README.md) |
| 条件记忆 | 从 Engram 论文讲起，拆解检索/融合两阶段、U 型稀疏分配律与主机内存预取，并梳理 DeepSeek、Qwen、美团在旗舰模型上的落地 | [在线阅读](topics/conditional-memory/README.md) |

专题不绑定某一篇技术报告，而是把多个模型用到的同类技术放在一起讲透。新增专题请按 `topics/<主题>/README.md` + `assets/` 的结构建立。

## 每份解读关注什么

- 模型规模、Dense/MoE 结构和注意力机制。
- 预训练、后训练与蒸馏阶段如何衔接。
- 数据从哪里来，如何清洗、标注、合成和混合。
- 评测实验如何设计，数据集测什么，指标能说明什么。
- 报告明确披露了什么，哪些只是通用机制解释或合理推断。
- 对复现、工程使用和跨模型比较真正重要的限制条件。

## 推荐阅读顺序

第一次系统学习时建议先读 Qwen3。它的扩展版从 Transformer、RoPE、GQA、Tokenizer 和 MoE 基础讲起，再进入数据与训练。随后可按兴趣选择：

1. DeepSeek-V4：百万 token 上下文、稀疏注意力与系统效率。
2. DeepSeek-V4.1-Flash：非对称 CED、CSA2 跨层复用与把 KV cache 压到 890 bytes/token。
3. GLM-5：面向真实软件工程 Agent 的训练环境和异步强化学习。
4. Kimi-K3：混合注意力、超多专家、原生视觉与长轨迹 Agent RL。

新登记材料的精读优先级见 [meta/report-backlog.md](meta/report-backlog.md#精读优先级建议)；这些材料目前只有一手来源登记，暂无中文解读。

## 仓库结构

顶层按**内容对象**分类，每类只回答一个问题：解读哪个模型、讲透哪项技术、证据原件在哪、项目本身如何运转。

```text
.
├── README.md                 总索引与阅读指引
├── CONTRIBUTING.md           贡献契约
├── models/                   单模型技术报告解读（一个模型一个目录）
│   ├── Qwen3/
│   │   ├── Qwen3_中文技术解读.md
│   │   ├── Qwen3_中文技术解读.pdf
│   │   └── assets/formulas/
│   ├── DeepSeek-V4/
│   ├── DeepSeek-V4.1-Flash/
│   ├── GLM-5/
│   ├── Kimi-K3/
│   └── Anker-MultimodalLLM/
├── topics/                   跨模型技术专题（一个专题一个目录）
│   ├── kv-cache/
│   │   ├── README.md
│   │   └── assets/
│   └── conditional-memory/
│       ├── README.md
│       └── assets/
├── sources/                  一手原始材料（不写解读）
│   ├── README.md             来源链接与版权说明
│   └── <厂商原始报告 PDF> × 13
├── meta/                     仓库自身的规划与规范
│   ├── report-backlog.md     候选材料取证、优先级与暂不收录项
│   └── report-design-guide.md 解读写作与 PDF 设计规范
├── templates/                新报告模板
│   ├── report-template.md
│   └── assets/formulas/
└── tools/                    构建与校验脚本
    ├── build_report_pdfs.py
    ├── check_repo.py
    └── render_formula_assets.py
```

## 证据标记

- **论文事实**：技术报告直接披露的配置、流程或结果，应附原始 PDF 页码或表图编号。
- **通用机制**：用于解释术语和公式，不代表原报告给出了同样的推导。
- **合理解释**：从公开机制推导出的动机或影响，不能写成作者已经证明。
- **论文未说明**：报告没有公开的超参数、数据比例或实现细节，不用猜测填空。
- **自拟同类 case**：帮助理解 benchmark 题型的教学示例，不是测试集原题。

## 参与贡献

欢迎纠正事实、补充一手证据、改进中文解释、增加评测案例、提交新的旗舰模型报告或新增技术专题。新建或重构内容时，请先阅读 [技术报告解读与 PDF 设计规范](meta/report-design-guide.md) 和 [CONTRIBUTING.md](CONTRIBUTING.md)，并优先从原始技术报告、官方模型卡、官方代码仓库和官方博客取证。新增候选材料先登记到 [meta/report-backlog.md](meta/report-backlog.md) 并记录取证结论；可下载的原始 PDF 放在 `sources/`，来源清单见该目录 README。单模型解读放 `models/<模型>/`，跨模型专题放 `topics/<主题>/`。

公式与 PDF 可以从 Markdown 统一重建：先运行 `python3 tools/render_formula_assets.py`，再运行 `python3 tools/build_report_pdfs.py models/<模型>/<模型>_中文技术解读.md`。所需依赖见贡献指南。

## License

正式公开前请由仓库维护者确定许可证。文档类内容可考虑 Creative Commons Attribution 4.0，工具脚本可考虑 MIT License；本仓库当前没有代替所有者作出许可证选择。

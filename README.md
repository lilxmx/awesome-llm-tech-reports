# 大模型技术报告精读

这个仓库面向希望系统理解旗舰大模型的读者。它不只摘录 benchmark 分数，而是围绕模型架构、训练阶段、数据构建、后训练、模型评测和证据边界，整理可协作维护的中文解读。当前首批内容聚焦 Qwen、DeepSeek、GLM 与 Kimi，后续可继续扩展其他模型团队。

Markdown 是内容源文件，便于在线阅读、评论和提交 Pull Request；PDF 是对应的稳定阅读版，适合下载、打印和批注。

为兼容没有启用 MathJax/KaTeX 的 Markdown preview，正文公式使用仓库内高分辨率 PNG 显示，原始 LaTeX 保存在紧邻图片的 HTML 注释中。这样 GitHub、普通预览器和本地编辑器都能看到一致公式，同时仍可维护公式源码。

## 已收录报告

| 厂商 | 模型 | 原始技术报告 | 中文 Markdown | 中文 PDF |
| --- | --- | --- | --- | --- |
| Qwen | Qwen3 | [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) | [阅读](reports/Qwen3/Qwen3_中文技术解读.md) | [下载](reports/Qwen3/Qwen3_中文技术解读.pdf) |
| DeepSeek | DeepSeek-V4 | [arXiv:2606.19348](https://arxiv.org/abs/2606.19348) | [阅读](reports/DeepSeek-V4/DeepSeek-V4_中文技术解读.md) | [下载](reports/DeepSeek-V4/DeepSeek-V4_中文技术解读.pdf) |
| DeepSeek | DeepSeek-V4.1-Flash | [Hugging Face Tech Report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) | [阅读](reports/DeepSeek-V4.1-Flash/DeepSeek-V4.1-Flash_中文技术解读.md) | [下载](reports/DeepSeek-V4.1-Flash/DeepSeek-V4.1-Flash_中文技术解读.pdf) |
| 智谱 GLM | GLM-5 | [arXiv:2602.15763](https://arxiv.org/abs/2602.15763) | [阅读](reports/GLM-5/GLM-5_中文技术解读.md) | [下载](reports/GLM-5/GLM-5_中文技术解读.pdf) |
| Moonshot AI | Kimi-K3 | [arXiv:2607.24653](https://arxiv.org/abs/2607.24653) | [阅读](reports/Kimi-K3/Kimi-K3_中文技术解读.md) | [下载](reports/Kimi-K3/Kimi-K3_中文技术解读.pdf) |
| Anker | MultiModal-LLM | 岗位面试知识系统 | [阅读](reports/Anker-MultimodalLLM/Anker-MultimodalLLM_中文技术解读.md) | [下载](reports/Anker-MultimodalLLM/Anker-MultimodalLLM_中文技术解读.pdf) |

更新时间：2026-09-10。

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

## 仓库结构

```text
.
├── README.md
├── CONTRIBUTING.md
├── docs/
│   └── report-design-guide.md
├── templates/
│   └── report-template.md
├── tools/
│   ├── build_report_pdfs.py
│   ├── check_repo.py
│   └── render_formula_assets.py
└── reports/
    ├── Qwen3/
    │   ├── Qwen3_中文技术解读.md
    │   └── Qwen3_中文技术解读.pdf
    ├── DeepSeek-V4/
    ├── DeepSeek-V4.1-Flash/
    ├── GLM-5/
    ├── Kimi-K3/
    └── Anker-MultimodalLLM/
```

## 证据标记

- **论文事实**：技术报告直接披露的配置、流程或结果，应附原始 PDF 页码或表图编号。
- **通用机制**：用于解释术语和公式，不代表原报告给出了同样的推导。
- **合理解释**：从公开机制推导出的动机或影响，不能写成作者已经证明。
- **论文未说明**：报告没有公开的超参数、数据比例或实现细节，不用猜测填空。
- **自拟同类 case**：帮助理解 benchmark 题型的教学示例，不是测试集原题。

## 参与贡献

欢迎纠正事实、补充一手证据、改进中文解释、增加评测案例或提交新的旗舰模型报告。新建或重构报告时，请先阅读 [技术报告解读与 PDF 设计规范](docs/report-design-guide.md) 和 [CONTRIBUTING.md](CONTRIBUTING.md)，并优先从原始技术报告、官方模型卡、官方代码仓库和官方博客取证。

公式与 PDF 可以从 Markdown 统一重建：先运行 `python3 tools/render_formula_assets.py`，再运行 `python3 tools/build_report_pdfs.py reports/<模型>/<模型>_中文技术解读.md`。所需依赖见贡献指南。

## License

正式公开前请由仓库维护者确定许可证。文档类内容可考虑 Creative Commons Attribution 4.0，工具脚本可考虑 MIT License；本仓库当前没有代替所有者作出许可证选择。

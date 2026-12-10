---
title: "Anker 多模态 LLM 面试讲义：从视觉映射到跨模态推理"
vendor: "Anker"
model: "Multimodal LLM"
source: "https://github.com/lilxmx/awesome-llm-tech-reports"
source_version: "2026-09-09"
language: "zh-CN"
status: "maintained"
last_updated: "2026-09-09"
---

# Anker 多模态 LLM 面试讲义：从视觉映射到跨模态推理

> 这份内容是面试导向的中文资料汇总，已将公式图片资源转为仓库内相对路径，便于在 GitHub 直接查看。

## 原始报告与文档说明

**原始报告**：本目录的主要正文来自：
- 2026-09-06《安克创新具身智能 / 多模态大模型面试准备》
- 2026-09-07《多模态 LLM 核心原理精讲：视觉如何进入语言模型》
- 《多模态LLM技术演进：10分钟可读版》

文献方向：论文机制、模型架构、数据与训练、评测，以及多模态模型在具身智能中的应用。该文档面向中文读者，强调“可复述、可解释、可举例”而非纯术语堆砌。

# 多模态 LLM 核心原理精讲：视觉如何进入语言模型

> 安克创新具身智能岗位面试准备，视觉零基础版。
>
> 本文刻意缩小范围，只讲透一条核心链路：图片如何从像素变成 LLM 能使用的视觉 token，以及这条链路怎样训练、怎样失败、怎样扩展到视频、VLA 和世界模型。
>
> 本文不是完整多模态领域综述。案例主要来自你本地保存的 Kimi K2.5、GLM-5V-Turbo、DeepSeek-OCR 2、Qwen3.5-Omni 和 Qwen Robot 系列报告；论文中的实验观察不自动等于行业普遍结论。

## 0. 阅读目标

读完后，你应当能不背稿地回答：

1. 图片为什么要切成 patch？
2. 一个 patch 怎样变成向量？
3. ViT 到底对这些向量做了什么？
4. Projector 只是在改维度，还是也在做语义对齐？
5. 视觉 token 为什么能与文本 token 一起进入 LLM？
6. CLIP 对齐、caption 训练、SFT、RL 分别在对齐什么？
7. 为什么模型有时完全忽略图片？
8. 为什么 OCR、计数、空间关系比普通图片描述难？
9. Q-Former、直接 MLP、Cross-Attention、Native Multimodality 有什么区别？
10. 同一套表示怎样继续连接机器人 action head 或世界模型？

如果只能记一句话：

> 多模态映射不是“把图片翻译成文本”，而是“把图片压缩成一串能影响 LLM 计算过程的连续向量”；所谓对齐，是通过训练让这些向量在不同任务上产生正确、稳定、可验证的语言或动作输出。

---

# 第一部分：跟着一张图片走完整条数据链路

## 1. 贯穿全文的例子

假设用户上传一张 448×672 的商品图片并问：

> 左侧黑色充电器旁边的接口是什么类型？包装上写的最大功率是多少？

模型需要同时完成：

1. 找到左侧的黑色充电器；
2. 理解“旁边”这一空间关系；
3. 识别接口外形；
4. 对包装文字做 OCR；
5. 将两类证据与问题中的实体绑定；
6. 生成最终文字答案；
7. 最好能说明证据来自哪里，而不是凭常识猜。

这已经说明普通 caption 不够。即便模型知道图片主题是“充电器包装”，它仍可能看不清接口，读错功率，或把右侧商品的信息答成左侧商品的信息。

完整数据流可以写成：

~~~text
448×672 RGB 图片
    ↓ 图像预处理
448×672×3 数值张量
    ↓ Patch Embedding，patch size = 14
32×48 = 1536 个 patch token
    ↓ Vision Transformer
1536 个上下文化视觉特征
    ↓ 2×2 Patch Merge 或其他压缩
384 个视觉 token
    ↓ MLP Projector
384 个与 LLM hidden size 相同的向量
    ↓ 与问题的文本 embedding 拼接
统一序列进入 LLM
    ↓ Self-Attention 跨模态交互
生成“USB-C，包装标注 100 W”
~~~

后面所有概念都围绕这条链路解释。

---

# 第二部分：从图片到视觉 token

## 2. 图片在模型里是什么

一张 RGB 图片可以表示为高度 H、宽度 W、通道数 C 的三维张量。RGB 情况下 C 等于 3。

<p align="center"><img src="assets/formulas/01_image_tensor.png" alt="图片张量公式" width="70%"></p>

图片文件中的 JPEG/PNG 字节不能直接送入 ViT。通常先做：

1. 解码：JPEG/PNG → 像素数组；
2. 色彩转换：统一为 RGB；
3. 尺寸处理：resize、padding、crop 或动态分辨率；
4. 数值缩放：例如从 0–255 缩放到 0–1；
5. 归一化：减均值、除标准差；
6. 按 batch 组织为 B×C×H×W。

### 2.1 Resize、Crop、Padding 分别会损失什么

**Resize 到固定正方形**

例如把 448×672 强制缩放到 448×448。优点是 batch 简单，缺点是物体比例被拉伸，文字和几何关系可能变形。

**Center Crop**

先缩放，再裁中间。优点是输入规则；缺点是边缘商品、按钮或文字可能直接消失。

**Padding**

保持宽高比，将短边补空白。内容不变形，但空白也会产生 patch，浪费 token。

**Native/Dynamic Resolution**

保留原始宽高比，根据图像实际大小产生不同数量的 patch。效果通常更适合文档、GUI 和商品图，但 batch 中每张图 token 数不同，需要 packing、mask 和负载均衡。

面试时如果被问“为什么现在很多模型强调 native resolution”，不要只回答“更清晰”。更准确的回答是：

> 固定正方形会同时引入形变与裁剪风险；native resolution 保留几何结构和小字细节，但代价是视觉 token 长度可变，训练并行、显存控制与位置编码更复杂。

---

## 3. 为什么要切 Patch

如果把每个像素作为 token，448×672 图片有 301056 个空间位置，self-attention 完全不可承受。ViT 把局部像素组成 patch，用一个向量表示一个小区域。

patch 边长为 p 时，带 padding 的 patch 数量为：

<p align="center"><img src="assets/formulas/02_patch_count.png" alt="Patch 数量公式" width="70%"></p>

在贯穿例子中：

- H = 448；
- W = 672；
- p = 14；
- 高度方向 32 个 patch；
- 宽度方向 48 个 patch；
- 总计 1536 个 patch。

单个 RGB patch 包含 14×14×3 = 588 个数。展平后：

<p align="center"><img src="assets/formulas/03_patch_vector.png" alt="Patch 向量维度" width="70%"></p>

然后用一层线性变换，将 588 维像素向量投影为视觉隐藏维 d_v：

<p align="center"><img src="assets/formulas/04_patch_embedding.png" alt="Patch Embedding 公式" width="70%"></p>

假设 d_v = 1152，那么每个 patch 从 588 个原始像素数值变成一个 1152 维向量。

### 3.1 Patch Embedding 和卷积是什么关系

把每个 p×p patch 展平后做线性层，在数学上可等价实现为：

- 卷积核大小 p×p；
- stride 等于 p；
- 输出通道等于 d_v。

因此很多代码直接用 Conv2d 完成 patchify + projection。这不是为了让 ViT 变成传统 CNN，而是因为卷积实现更高效。

### 3.2 Patch Size 的真实权衡

**patch 越大**

- token 越少；
- attention 更便宜；
- 每个 token 覆盖区域更大；
- 小字、小物体和边缘细节更容易丢。

**patch 越小**

- token 更多；
- 小目标和 OCR 更有利；
- attention 与显存更贵；
- 视频场景尤其容易爆上下文。

所以 patch size 不是越小越好。它与输入分辨率、token merge、局部 crop 和任务类型共同决定实际信息量。

### 3.3 Patch 本身还没有语义

刚做完 patch embedding 时，一个 token 只编码局部像素。它可能包含一小段字母、半个接口边缘或背景纹理，还不知道自己属于“USB-C 接口”。

语义是在后续 ViT 层中通过全局交互逐步形成的。

---

## 4. 为什么一定要位置编码

将 1536 个 patch 展平为一维序列后，如果没有位置编码，Transformer 只看到一组向量，不知道：

- 哪个 patch 在左上；
- 哪些 patch 相邻；
- 哪些 patch 属于同一行文字；
- “左边的商品”和“右边的商品”分别在哪里。

ViT 输入通常是 patch embedding 加位置 embedding：

<p align="center"><img src="assets/formulas/05_vit_input.png" alt="ViT 输入公式" width="70%"></p>

位置方法常见三类：

### 4.1 Learned Absolute Position

为训练分辨率下每个位置学习一个向量。简单，但换分辨率时需要插值，可能伤害外推。

### 4.2 2D Relative Position / 2D RoPE

把高度和宽度分别编码，让 attention 显式感知二维相对位置。对多分辨率、grounding 和空间关系更自然。

### 4.3 3D / Temporal Position

视频多一个时间轴。位置不再只是行和列，还包括时间 t。音视频系统还需要统一真实时间，例如音频的第 2.4 秒与视频的第 2.4 秒应能够对应。

### 4.4 为什么简单 Raster Scan 有局限

大多数模型按从左到右、从上到下将二维 patch 展平。但图片并不总有自然的一维阅读顺序：

- 双栏论文应先读左栏还是逐行横跨？
- 表格应按行读还是按字段关系读？
- 流程图应沿箭头读；
- 海报中文字块的顺序由布局决定。

DeepSeek-OCR 2 的核心动机正是：固定 raster order 是一种不一定正确的一维先验，因此引入 causal-flow query，根据内容学习更合适的视觉阅读顺序。

---

# 第三部分：ViT 到底做了什么

## 5. 一层 Self-Attention 的输入输出

对每个 token 的 hidden state 分别线性投影得到 Query、Key、Value，然后计算：

<p align="center"><img src="assets/formulas/06_attention.png" alt="Attention 公式" width="70%"></p>

直觉：

- Query：当前 patch 想找什么；
- Key：其他 patch 能提供什么匹配线索；
- Value：匹配后真正聚合的信息；
- softmax 权重：当前 patch 应该从哪些 patch 读取多少信息。

对于包含 USB-C 接口的 patch：

- 早期层可能关注相邻的边缘、阴影和金属纹理；
- 中间层可能把多个 patch 聚合成椭圆接口形状；
- 后期层可能将接口与充电器主体、包装文字及问题语义关联。

### 5.1 Multi-Head Attention 为什么需要多个头

一个 attention head 很难同时处理所有关系。不同头可能分别学习：

- 局部纹理；
- 长距离对象关系；
- 水平文字行；
- 垂直布局；
- 对象边界；
- 相同颜色或相同部件。

“某个头一定负责某种语义”不是硬规则，但多头机制确实提供不同子空间中的并行关系建模能力。

### 5.2 ViT Block 的完整结构

典型 pre-norm Transformer block 包含：

1. LayerNorm；
2. Multi-Head Self-Attention；
3. Residual；
4. LayerNorm；
5. MLP；
6. Residual。

<p align="center"><img src="assets/formulas/07_vit_block.png" alt="ViT Block 公式" width="70%"></p>

Self-Attention 负责 token 之间交换信息，MLP 负责对每个 token 的通道维做非线性变换，Residual 保留原信息并改善深层训练。

### 5.3 ViT 最终输出是什么

<p align="center"><img src="assets/formulas/08_vision_output.png" alt="视觉编码器输出公式" width="70%"></p>

这是 N 个上下文化视觉特征，而不是 N 个类别标签。

每个 token 已不再只代表固定 patch 的原始像素。经过多层 attention 后，它包含：

- 本地纹理；
- 周围区域；
- 全局对象；
- 与其他对象的关系；
- 训练任务塑造出的语义。

### 5.4 CLS Token 与 Dense Tokens

CLIP 分类/检索模型常使用一个 CLS 或 pooled embedding 表示整张图。它适合回答“整张图大致是什么”。

MLLM 更需要 dense patch tokens，因为：

- OCR 需要知道每个字在哪里；
- grounding 需要输出坐标；
- 计数需要区分多个实例；
- GUI 需要定位按钮；
- VLA 需要看局部接触状态。

只把一张图压成单个全局向量，细粒度任务通常会成为瓶颈。

### 5.5 CLIP、SigLIP、DINO 学到的东西有何不同

**CLIP/SigLIP**

从图文配对学习，偏向与语言相关的高层语义，例如物体类别、场景和概念。适合做 MLLM 视觉塔初始化。

**DINO 类自监督**

主要从图像本身学习，对纹理、边界、局部对应和 dense feature 往往更强。

**为什么会组合教师**

GLM-5V-Turbo 的 CogViT 报告使用 SigLIP2 语义特征与 DINOv3 纹理特征进行蒸馏式 masked image modeling，随后再做图文对比训练。动机是：只强调语义可能忽略局部纹理，只强调视觉结构又可能不易与语言对齐。

这揭示一个重要原则：

> 一个好的多模态视觉编码器不仅要“像视觉模型一样看得细”，还要“像语言条件模型一样知道哪些视觉差异对语言和行动重要”。

---

# 第四部分：Projector 如何连接视觉与语言

## 6. 两种“维度对齐”不要混淆

假设 ViT 输出维度 d_v = 1152，LLM hidden size d_l = 4096。二者首先有一个纯工程问题：张量最后一维不同，不能直接放进同一 Transformer。

这叫**数值维度对齐**。

但即使加一层 1152→4096 的线性变换，输出向量的统计分布和语义用途仍可能与词 embedding 完全不同。LLM 不一定知道这些向量该怎么用。

这叫**功能/语义对齐**。

Projector 的公式可以是两层 MLP：

<p align="center"><img src="assets/formulas/09_projector.png" alt="Projector 公式" width="70%"></p>

这里 M 不一定等于 N：

- 不压缩时 M=N；
- 2×2 patch merge 后 M 约为 N/4；
- Q-Former 使用固定 K 个 query，M=K；
- Perceiver Resampler 也可把可变 N 映射为固定 M。

### 6.1 为什么两层 MLP 经常比单线性层好

视觉特征和文本 embedding 的分布不同。非线性 MLP 有更强的分布变换能力：

- 改变维度；
- 调整尺度；
- 重新组合视觉通道；
- 学习哪些视觉特征对语言任务重要。

但 MLP 仍是逐 token 处理。如果在进入 MLP 前没有 token merge，它不会主动减少 token 数；如果需要不同 patch 之间重新汇总，通常要在视觉塔、resampler 或额外 attention 中完成。

### 6.2 Projector 能不能单独完成所有对齐

通常不能。

假设视觉塔输出完全丢失了包装上的小字，projector 不可能凭空恢复。它只能重组已有信息。因此性能瓶颈可能在：

- 输入分辨率；
- patch size；
- 视觉塔；
- token 压缩；
- projector；
- LLM；
- 训练数据；
- loss。

不要看到视觉任务差就本能地“加大 projector”。

---

## 7. Prefix 拼接：视觉 token 为什么能进入 LLM

视觉 token 经 projector 后，最后一维与 LLM token embedding 相同，就可以拼成一条序列：

<p align="center"><img src="assets/formulas/10_sequence.png" alt="统一序列公式" width="70%"></p>

实际结构可能是：

~~~text
[BOS]
[system prompt tokens]
[user tokens: “请回答图片问题”]
[IMAGE_START]
[384 visual embeddings]
[IMAGE_END]
[user question tokens]
[assistant answer tokens]
~~~

### 7.1 视觉 token 没有词 ID，LLM 为什么还能处理

Transformer 接收的本质是 inputs_embeds，不是 token ID。

文本路径：

~~~text
token id → embedding lookup → d_l 维向量
~~~

视觉路径：

~~~text
pixels → ViT → projector → d_l 维向量
~~~

两条路径最终都产出 d_l 维输入向量。Transformer 并不要求每个输入都来自词表。

### 7.2 特殊 token 的作用

IMAGE_START、IMAGE_END 等特殊 token 用来告诉模型：

- 视觉块从哪里开始、哪里结束；
- 不同图片之间如何分隔；
- 后续 token 是问题还是图片；
- 多图输入中每块视觉特征属于哪张图。

它们是边界和类型标记，不承担整张图的信息。

### 7.3 Attention Mask 怎么设计

Decoder-only LLM 默认使用 causal mask：位置 t 只能看当前位置之前的 token。

如果视觉 token 被放在问题和答案之前，则答案 token 可以看到所有视觉 token。视觉 token 是否彼此双向可见取决于具体实现：

- ViT 内部已经做过双向 self-attention；
- 进入 decoder-only LLM 后可能按序列前缀参与 causal attention；
- 某些模型使用特殊 block mask，使视觉块内部双向、文本保持因果；
- DeepSeek-OCR 2 则在 encoder 中明确组合双向视觉注意力和因果 query。

### 7.4 Label Mask：训练时哪些位置计算 loss

输入里有系统提示、用户问题、视觉向量和答案。常见 SFT 并不会要求模型预测视觉 embedding，而是只在答案 token 上计算 next-token loss。

伪代码：

~~~python
vision = vision_encoder(pixel_values)       # [B, N, d_v]
vision = token_compressor(vision)            # [B, M, d_v]
vision = projector(vision)                   # [B, M, d_l]

text = llm.embed_tokens(input_ids)           # [B, L, d_l]
inputs_embeds = insert_visual_tokens(text, vision)

labels = input_ids.clone()
labels[prompt_positions] = -100
labels[visual_positions] = -100
loss = llm(inputs_embeds=inputs_embeds,
           labels=labels).loss
~~~

-100 表示这些位置不计交叉熵。视觉 token 通过影响答案预测得到梯度，而不是作为语言词表目标被预测。

---

## 8. Cross-Attention：另一种连接方式

Prefix 方案把视觉 token 与文本放入同一序列。Cross-Attention 则保留两条流：

- 文本 hidden state 产生 Query；
- 视觉 feature 产生 Key 和 Value；
- 文本在需要时从视觉 memory 读取。

<p align="center"><img src="assets/formulas/11_cross_attention.png" alt="Cross-Attention 公式" width="70%"></p>

### 8.1 它与 Self-Attention 的差别

Self-Attention 的 Q/K/V 来自同一序列。

Cross-Attention 的 Q 来自文本，K/V 来自视觉。文本 token “最大功率”可以直接查询包装区域的视觉特征。

### 8.2 优点

- 视觉 memory 不一定占据文本上下文；
- 可在若干 LLM 层重复读取视觉信息；
- 视觉与文本可使用不同长度和缓存策略；
- 适合多图、大图或持续视觉流。

### 8.3 缺点

- 要修改 LLM block；
- 增加参数与训练复杂度；
- KV cache、tensor parallel 和 serving 更难；
- 视觉流与文本流长期隔离时，可能融合不足；
- 如果 cross-attention 插入层太少，视觉信号可能不够深。

面试时可以概括：

> Prefix 方案把视觉当作一种输入 token，架构简单但占上下文；cross-attention 把视觉当作外部 memory，读取灵活但要改模型和系统。

---

## 9. Q-Former：压缩器而不是翻译器

Q-Former 准备 K 个 learnable query。每个 query 通过 cross-attention 从 N 个视觉 token 中读取信息：

<p align="center"><img src="assets/formulas/17_qformer.png" alt="Q-Former 公式" width="70%"></p>

例如：

- ViT 输出 1536 个 token；
- Q-Former 只有 32 个 query；
- 输出固定 32 个视觉 token；
- 再投影到 LLM hidden size。

### 9.1 Query 学的是什么

它们不是预先规定“第一个 query 找人、第二个 query 找文字”。训练会自动塑造 query 的信息抽取模式。不同 query 可能出现分工，但不是严格可解释槽位。

### 9.2 为什么能压缩

语言回答通常不需要逐像素重建图片。Q-Former 可以只提取与训练目标相关的信息。

### 9.3 为什么会丢细节

固定 K 是信息瓶颈。如果任务从“描述场景”变为“逐字识别两页密集表格”，32 个向量很难完整承载全部字符和布局。

因此固定 query 压缩适合：

- 普通 VQA；
- 图片 caption；
- 粗粒度推理。

不一定适合：

- 超高分辨率 OCR；
- dense grounding；
- 复杂 GUI；
- 需要回看局部细节的长轨迹 Agent。

---

## 10. 四种连接路线的本质区别

| 路线 | 视觉信息怎样进入语言模型 | Token 成本 | 模型改造 | 主要风险 |
|---|---|---:|---:|---|
| MLP Prefix | 投影后直接拼接 | 高，随图像 token 增长 | 小 | 占上下文，融合依赖训练 |
| Q-Former/Resampler | 固定 query 压缩后拼接 | 低且固定 | 中 | 信息瓶颈、细节丢失 |
| Cross-Attention | 文本层按需查询视觉 memory | 视觉流独立 | 大 | 实现复杂、可能融合不足 |
| Native Interleaving | 从预训练早期联合处理多模态 token | 取决于 tokenizer | 最大 | 数据配比、稳定性、成本 |

“哪种最好”没有脱离任务的答案：

- 手机端商品识别：可能偏好强压缩；
- 文档 OCR：需要更多细粒度 token 或 crop；
- GUI Agent：需要 spatial grounding 与多轮新截图；
- Omni 实时对话：还要考虑流式音频、视频同步和首包延迟；
- 机器人：需要 action head 与高频闭环。

---

# 第五部分：对齐训练到底在训练什么

## 11. 对齐不是一个 loss，而是一组层次

可以把对齐分成四层：

### 11.1 全局语义对齐

目标：正确图片与正确文本在全局表示上接近。

典型方法：CLIP/SigLIP 对比学习。

<p align="center"><img src="assets/formulas/12_clip_loss.png" alt="图文对比损失" width="70%"></p>

一个 batch 中有 B 对图文。对于第 i 张图：

- 正样本是第 i 条文本；
- 其他文本是 batch 内负样本；
- 相似度通常是归一化向量的点积；
- 温度参数控制 softmax 尖锐程度。

它学到“这张图和哪段话整体匹配”，但不保证“功率文字位于哪里”。

### 11.2 匹配判别对齐

给定图文对，预测是否匹配。二分类损失：

<p align="center"><img src="assets/formulas/21_bce.png" alt="图文匹配损失" width="70%"></p>

如果 hard negative 只是随机图片，任务太简单。更有价值的负样本是：

- 同一类商品但功率不同；
- 同一界面但按钮状态不同；
- 同一场景但左右位置交换；
- 同一视频但事件顺序相反。

### 11.3 生成式对齐

模型在图片条件下生成答案：

<p align="center"><img src="assets/formulas/13_lm_loss.png" alt="语言模型损失" width="70%"></p>

求和集合 A 通常只包含 assistant answer token。它让视觉表示对“完成语言任务”有用。

但如果训练问题可以靠常识回答，模型可能绕开图片。因此数据必须包含反事实和细粒度差异。

### 11.4 空间与结构对齐

仅靠 caption 很难学好坐标和布局，因此加入：

- bbox 回归或坐标 token；
- point prediction；
- segmentation mask；
- OCR；
- 表格/公式结构；
- 阅读顺序；
- 视频 timestamp；
- 多视角身份标签。

Grounding 常用 IoU：

<p align="center"><img src="assets/formulas/20_grounding_iou.png" alt="IoU 公式" width="70%"></p>

综合损失可能是：

<p align="center"><img src="assets/formulas/14_total_loss.png" alt="多任务损失" width="70%"></p>

权重不是越平均越好。数据规模、loss 数值范围和任务难度不同，需要监控每个任务的梯度与实际验证集收益。

---

## 12. 一个可执行的五阶段训练流程

### 12.1 阶段 A：训练或选择视觉塔

目标：先保证模型“看得见”。

数据：

- 自然图像；
- 商品、文档、GUI；
- OCR 与图表；
- grounding；
- 视频帧。

训练可使用 contrastive、masked image modeling、distillation 或 caption。

输出验收：

- 分类/检索只是第一层；
- 还要看 dense feature、OCR、小物体、空间关系；
- 检查不同分辨率与长宽比。

### 12.2 阶段 B：Projector Warm-up

典型做法：

- 冻结 Vision Encoder；
- 冻结 LLM；
- 只训练 Projector；
- 使用相对容易、图文对应清楚的 caption/VQA 数据。

为什么先冻结两端：

- 让小模块先学会连接两个已有表示空间；
- 防止随机 projector 的噪声一开始破坏 LLM；
- 成本低、收敛快。

但这一步能力上限有限，因为视觉塔与 LLM 都不会为新任务适配。

### 12.3 阶段 C：联合多模态预训练

逐步解冻：

- projector 全量训练；
- 视觉塔全部或部分训练；
- LLM 全量、LoRA 或部分层训练；
- 模块使用不同学习率。

常见经验：

- projector 学习率最大；
- 视觉塔学习率较小，避免破坏已有视觉表示；
- LLM 学习率也较小，避免语言能力退化；
- 混入纯文本 replay，持续监控文本 benchmark；
- 视觉数据不能在训练末期突然以极高比例注入。

Kimi K2.5 报告的 early low-ratio 观察可在这里理解：早期持续少量视觉信号，让共享主干逐渐适应，而不是最后阶段突然用高比例视觉数据强行改造模型。

### 12.4 阶段 D：多模态 SFT

预训练让模型具有能力，SFT 教会它按人类指令使用能力。

任务应分层：

1. 基础感知：颜色、属性、对象；
2. OCR/计数；
3. grounding；
4. 图表与空间推理；
5. 多图比较；
6. 视频时序；
7. 工具调用；
8. 短轨迹 Agent；
9. 长轨迹 Agent。

为什么不能只放长 CoT：

如果基础感知错了，长 CoT 会把错误包装得更合理。GLM-5V-Turbo 的层级训练经验强调 perception → grounding → single action → trajectory。

### 12.5 阶段 E：RL / Preference Alignment

适合可验证任务的 reward：

- OCR：normalized edit distance；
- bbox：IoU；
- point：距离；
- table：TEDS；
- JSON：解析与 schema；
- GUI：实际任务成功；
- VLA：成功率、碰撞、平滑度和安全；
- 开放回答：GRM/人偏好模型。

RL 不应替代感知数据。它更适合优化“如何利用已有能力”和“如何选择策略”。如果视觉塔根本没有小字信息，RL 很难凭空创造像素证据。

---

## 13. 一次训练 Step 中梯度怎样流动

前向：

~~~text
图片 → Vision Encoder → V
V → Projector → Z
问题 → Text Embedding → T
[T; Z] → LLM → 答案概率
答案与标签 → Cross Entropy Loss
~~~

反向时，如果三个模块都解冻：

<p align="center"><img src="assets/formulas/16_gradient.png" alt="梯度流公式" width="70%"></p>

含义：

- loss 先告诉 LLM 哪个答案 token 错；
- 梯度回到视觉 embedding Z，指出哪些视觉条件没有帮助正确预测；
- 再经过 projector 回到 V；
- 最后更新视觉塔，使它以后更容易提取任务需要的信息。

### 13.1 冻结不同模块意味着什么

**冻结 Vision + LLM，只训 Projector**

只能学习接口；稳定便宜，能力上限低。

**冻结 Vision，训练 Projector + LLM**

LLM 学会解释固定视觉特征；如果视觉特征缺细节，无能为力。

**训练 Vision + Projector，冻结 LLM**

让视觉前端适应一个固定语言接口；可能适合保护语言能力。

**全部联合训练**

上限最高，但计算大、稳定性难、容易遗忘文本能力。

### 13.2 为什么会出现 Modality Collapse

如果训练数据中答案大多可从文本猜出，最省力的策略是忽略视觉。

例如问题总是“天空是什么颜色”，答案几乎总是“蓝色”。即使图片是一张夜景，语言先验也可能占优。

修复：

- 同一问题配不同视觉答案；
- 构造反事实图片；
- 图像置换测试；
- 视觉 ablation；
- 增加 grounding/证据位置；
- 对视觉敏感性设辅助目标；
- 避免模板化答案分布。

---

# 第六部分：什么叫真正对齐

## 14. 不要把对齐误解成向量一一对应

视觉对齐并不要求：

- “猫”的视觉向量等于“猫”这个词的 embedding；
- 每个视觉 patch 对应一个文本词；
- 视觉与文本 embedding 可以直接用欧氏距离解释；
- attention 权重就是可靠因果解释。

真正有用的是**功能对齐**：

> 当图片内容改变时，模型的预测应以正确方式改变；当文本问题指定一个对象时，模型应从对应视觉区域提取证据；当任务要求动作时，视觉变化应导致合理动作变化。

### 14.1 三种对齐层次

**表示级**

图和文本的全局 embedding 匹配，适合检索。

**任务级**

视觉 token 能支持 caption、VQA、OCR、grounding。

**因果级**

修改图片中的关键因素，输出只发生相应变化。例如把包装上的“100 W”改为“65 W”，答案应从 100 W 变成 65 W，其他描述保持不变。

面试中说“共享 embedding space”时，最好补一句：

> 共享并不代表视觉和文本向量在几何上完全相同，而是它们能通过共享注意力和训练目标参与同一任务计算。

---

## 15. 怎样验证模型真的用了图片

### 15.1 Image Shuffle

在 batch 内随机交换图片，问题不变。如果准确率几乎不降，说明模型可能主要靠文本。

### 15.2 Counterfactual Editing

只修改一个视觉属性：

- 红色改蓝色；
- 65 W 改 100 W；
- 左右位置交换；
- 按钮开改关。

输出应只对应变化。

### 15.3 Region Occlusion

遮住答案相关区域和无关区域：

- 遮关键区域应显著降性能；
- 遮无关区域不应影响答案。

### 15.4 Evidence Grounding

要求模型同时输出答案和 bbox/point。即使答案碰巧猜对，错误坐标也会暴露它没有真正定位证据。

### 15.5 Visual Token Ablation

屏蔽视觉 token 或替换为零向量，比较 logits 或准确率变化。

### 15.6 Attention 不是充分证据

模型 attend 某区域不代表该区域对结果具有因果作用。更可靠的是干预：删除、替换、遮挡视觉信息，观察输出是否按预期变化。

---

# 第七部分：为什么高分辨率、OCR 和空间关系特别难

## 16. Token 成本的数量级

视觉 token 数与图像面积成正比，而全局 attention 成本近似随 token 数平方增长：

<p align="center"><img src="assets/formulas/15_token_cost.png" alt="视觉 Token 成本" width="70%"></p>

例子，patch=14：

| 分辨率 | Patch 网格 | 原始 Token 数 |
|---|---:|---:|
| 224×224 | 16×16 | 256 |
| 448×448 | 32×32 | 1024 |
| 448×672 | 32×48 | 1536 |
| 896×896 | 64×64 | 4096 |

从 448×448 提到 896×896：

- token 变成 4 倍；
- 全局 attention 理论项约变 16 倍；
- 进入 LLM 后还增加 prefill 和 KV cache 成本。

因此高分辨率模型的关键不是“支持输入 2K”，而是“以什么 token 数、什么压缩率、是否保留小字和空间结构”。

---

## 17. 常见压缩方案逐一解释

### 17.1 2×2 Patch Merge

将相邻 4 个 token 合并为 1 个。1536 变为 384。

优点：简单、保留局部结构。

问题：4 个 patch 的细节被混合，OCR 可能受损。

### 17.2 Average/Attention Pooling

对局部 token 平均或加权汇总。平均池化便宜，但会模糊细节；attention pooling 可学习重要性，但增加参数和计算。

### 17.3 Global + Local Crops

- 全图低分辨率提供场景；
- 若干局部高分辨率 crop 提供文字和小物体；
- 最终将全局与局部 token 一起输入。

问题：

- crop 之间可能重复；
- 局部坐标要映射回原图；
- crop 顺序与边界需要显式标识；
- 图像数量和 token 数变化大。

### 17.4 Q-Former / Resampler

压成固定 K 个语义 token，适合普通 VQA，但 dense OCR 风险大。

### 17.5 Task-Adaptive Token Budget

先根据问题或粗视觉信息决定 token 预算：

- “图片大致是什么”用低分辨率；
- “读取包装角落小字”增加局部 token；
- GUI Agent 只保留可交互区域；
- 导航按任务调整近期帧和历史帧权重。

Qwen-RobotNav 对观察策略的参数化就是类似思想：token budget、时间衰减和不同摄像头权重可由上层任务决定。

---

## 18. OCR 的四层困难

### 第一层：字符像素

字太小、模糊、旋转、反光。解决靠分辨率、数据增强、视觉塔。

### 第二层：字符序列

多个 patch 属于同一行，要按顺序组合成字符。解决靠局部连续性、阅读顺序和 decoder。

### 第三层：二维布局

双栏、表格、公式、标题、脚注。需要位置、layout 和结构监督。

### 第四层：结构化生成

输出 Markdown/HTML/JSON 时还要保证标签闭合、行列关系和字段完整。

GLM-OCR 使用两阶段系统：

1. PP-DocLayout-V3 先检测区域；
2. 各区域并行交给 0.9B OCR 核心模型；
3. 最后按阅读顺序合并；
4. MTP 加速长结构化文本；
5. RL reward 检查 edit distance、TEDS、JSON 和标签结构。

这是一个重要工程结论：

> 端到端大模型不等于必须把所有子问题塞进一次前向；当任务结构清晰时，layout + crop + region recognition 可能更稳定、更便宜、更易验证。

---

## 19. DeepSeek-OCR 2 为什么使用 Causal-Flow Query

其 attention mask 可以理解为两个区域：

~~~text
视觉 Token 区：
- 彼此双向可见
- 获得全局二维内容

Causal Query 区：
- 可以看全部视觉 token
- 只能看之前的 query
- 逐步形成带阅读顺序的视觉表示
~~~

与普通 Q-Former 的差异：

- 普通 Q-Former query 往往彼此双向交互；
- causal-flow query 按因果顺序生成表示；
- query 数与视觉 token 数相等，不追求极端固定压缩；
- 目标是重排和因果阅读，而不仅是汇总。

为什么只输出 query：

原视觉 token 负责提供全局内容，query 负责将内容重新组织成更适合语言 decoder 的顺序。decoder 接收后者，形成两级因果处理：

1. encoder 内部学习视觉阅读流；
2. decoder 自回归生成文字。

这是一种针对“二维内容怎样进入一维语言模型”的具体回答。

---

# 第八部分：三份重点报告怎样串起来

## 20. Kimi K2.5：重点是联合训练时间，而不只是 Connector

结构：

~~~text
图片/视频 → MoonViT-3D → MLP Projector → Kimi K2 MoE LLM
~~~

MoonViT-3D：

- native resolution；
- NaViT patch packing；
- 图片和视频共享参数；
- 最多 4 帧组成时空体；
- temporal pooling 做约 4×压缩。

训练观点：

- 不是最后才加大量视觉；
- 在固定图文 token 预算下，早期低比例注入表现更好；
- 联合预训练建立好对齐后，文本 SFT 能迁移出部分视觉工具能力；
- 再用视觉 outcome RL 与文本任务联合优化。

为什么值得记：

> 它说明 connector 只是接口。真正决定两种模态能否协同的，是视觉信号在训练生命周期中何时进入、以什么比例进入、是否与文本共同优化。

局限：

zero-vision SFT 是该报告中的经验，依赖其大规模联合预训练；不能机械推广到没有强对齐的模型。

---

## 21. GLM-5V-Turbo：重点是感知、对齐与系统共同设计

CogViT 的两阶段训练：

1. masked image modeling + 双教师蒸馏；
2. 变分辨率图文对比训练。

它希望同时保留：

- SigLIP2 的语言语义；
- DINOv3 的纹理/dense 视觉信息；
- 多分辨率适应；
- 后续 Agent 需要的空间和细粒度感知。

MMTP 的工程问题：

传统 MTP 的输入可由文本 token ID 重新 embedding。视觉 token 没有词 ID，如果把完整视觉 embedding 传给每个 MTP stage，会增加 pipeline 通信和实现复杂度。

报告最终在 MTP 辅助头中使用共享 image placeholder，保留视觉位置结构，同时避免传播完整视觉 embedding。

为什么值得记：

> 多模态模型设计不仅要问“表达能力是否更强”，还要问“这个视觉张量在 pipeline parallel、context parallel、MTP 和 serving 中怎样传输”。

训练观点：

- 感知是推理与 Agent 的上限；
- 用多任务 RL 同时覆盖 perception、grounding、reasoning 和 action；
- 长轨迹之前先优化低层能力；
- 多模态 rollout 要按文本长度和 ViT token 数共同做负载均衡。

---

## 22. DeepSeek-OCR 2：重点是二维到一维的结构矛盾

传统视觉前缀的问题：

- 图像是二维；
- decoder-only LLM 是一维因果序列；
- raster scan 把空间顺序硬编码成阅读顺序；
- 复杂文档的逻辑顺序不等于物理扫描顺序。

DeepEncoder V2 的回答：

- 视觉 token 双向看全图；
- 因果 query 逐步读取视觉 token 与历史 query；
- 输出被重新组织的 query 序列；
- 再交给语言 decoder。

为什么值得记：

> “映射”不只是改 hidden dimension，还包括把二维空间结构重新组织为语言模型可处理的一维因果结构。

---

# 第九部分：从视觉语言表示扩展到视频、VLA 和世界模型

## 23. 视频：只是多一个时间轴吗

不只是。

图片中 token 的身份由二维位置确定；视频还要解决：

- 同一物体跨帧对应；
- 动作速度和方向；
- 事件起止；
- 帧率变化；
- 音视频同步；
- 长视频 token 爆炸。

常见流程：

~~~text
视频 → 抽帧
     → 每帧 Patch Embedding
     → 空间 Attention
     → 时间 Attention / 3D ViT / Temporal Pooling
     → 带 Timestamp 的视觉 Token
     → LLM
~~~

固定 1 FPS 可能漏掉快速动作；高 FPS 又太贵。更合理的是任务自适应：

- 全局稀疏采样定位事件；
- 对候选区间密集采样；
- 保存时间索引；
- 需要时回看原始片段。

Qwen3.5-Omni 将视频帧与音频 token 通过时间 ID 和显式 timestamp 对齐，说明长音视频中的“位置”必须包含真实时间。

---

## 24. VLA：从语言答案改成动作输出

VLA 的输入：

~~~text
视觉 observation
+ 语言 instruction
+ proprioception
+ 可选历史动作/观察
~~~

VLM 主干输出统一 hidden representation，然后接 action head。

### 24.1 离散动作 Token

将“前进、左转、抓取”等动作当特殊词表 token。

优点：完全复用自回归 LLM。

缺点：连续精度有限，长动作序列慢，离散化方式影响大。

### 24.2 回归 Head

从最后 hidden state 直接回归 waypoint、关节角或末端位姿。

优点：简单、快。

缺点：MSE 容易平均多个可行动作，产生不自然中间值。

### 24.3 Diffusion / Flow Action Head

从噪声生成一段连续 action chunk，可以表示多峰动作分布。

<p align="center"><img src="assets/formulas/19_flow_matching.png" alt="Flow Matching 动作损失" width="70%"></p>

直觉：

- 真实动作是 a；
- 高斯噪声是 epsilon；
- 在噪声和真实动作之间取中间点；
- 模型学习从噪声流向真实动作的速度；
- 推理时从噪声逐步得到动作轨迹。

Qwen-RobotManip 还要解决跨 embodiment：

- canonical action vector；
- 无效维度 mask；
- camera-frame delta pose；
- 历史 observation-action 作为隐式 embodiment 信息；
- VLA 数据与 VLM 数据联合训练，防止视觉语言能力退化为纯视觉动作匹配。

---

## 25. 世界模型：不输出动作，而是预测动作后果

<p align="center"><img src="assets/formulas/18_world_model.png" alt="世界模型条件概率" width="70%"></p>

输入当前状态和候选动作，输出未来若干状态。

Qwen-RobotWorld：

~~~text
动作语言 → 冻结 Qwen2.5-VL 语义流
当前/未来视频 → Video VAE latent 流
             ↓
       Double-Stream MMDiT
             ↓
        生成未来视频
~~~

语言作为统一 action interface 的好处：

- 机器人操作、驾驶、导航可以用同一条件形式；
- 高层目标容易跨 embodiment；
- MLLM 的世界知识可作为物理和语义先验。

但局限也明显：

- “拿起杯子”没有精确关节轨迹；
- 同一句语言允许多种执行；
- 视频视觉合理不等于真实可控；
- 接触力和隐藏状态可能无法从 RGB 推断。

所以可以这样区分：

| 模型 | 学什么映射 | 主要输出 | 用途 |
|---|---|---|---|
| VLM | 视觉 + 文本 → 语义 | 文本/坐标 | 理解 |
| VLA | 视觉 + 指令 + 状态 → 动作 | Action Chunk | 执行 |
| World Model | 状态 + 动作 → 未来状态 | 视频/Latent | 预测、规划、模拟 |

---

# 第十部分：故障定位——不要把所有问题叫作幻觉

## 26. 四级故障树

### Level 1：Perception Failure

表现：

- 小字读错；
- 物体漏检；
- 颜色、数量错。

诊断：

- 提高分辨率是否改善；
- crop 后是否改善；
- 独立视觉塔任务是否已经失败。

修复：

- 更强视觉预训练；
- 更小 patch；
- 高分辨率/局部 crop；
- OCR、dense feature 监督。

### Level 2：Alignment Failure

表现：

- 视觉塔单独能识别，但接 LLM 后答案错；
- 替换图片，输出变化很小；
- 问题与图中对象绑定错误。

诊断：

- projector 输出分布；
- image shuffle；
- 视觉 token ablation；
- 冻结/解冻对比；
- 跨模态 hard negative。

修复：

- projector warm-up；
- 更强 connector；
- 更好的 image-conditioned data；
- grounding 与 region-text 对齐；
- 调整模态数据比例。

### Level 3：Reasoning Failure

表现：

- OCR 已正确，但加减、比较或空间推理错；
- 能定位证据，却不能组合多处信息。

诊断：

- 将视觉证据人工转成文本再问 LLM；
- 如果文本条件下仍错，是推理问题；
- 分解单步/多步任务。

修复：

- 高质量推理 SFT；
- 可验证 RL；
- 工具调用；
- 过程监督与 verifier。

### Level 4：Decoding/Formatting Failure

表现：

- 内容正确但 JSON 不合法；
- 表格标签未闭合；
- 坐标格式不一致；
- 重复生成。

修复：

- constrained decoding；
- schema reward；
- MTP/结构训练；
- repetition penalty；
- 后处理和解析验证。

这个故障树是面试中非常有价值的表达，因为它体现“定位根因”而不是堆模型。

---

# 第十一部分：深度面试问答

## Q1：视觉 token 映射到 LLM 时，是否真的进入了同一个语义空间？

建议回答：

> 先区分维度一致与语义一致。Projector 把视觉特征最后一维映射到 LLM hidden size，只解决张量兼容；语义一致来自图文对比、image-conditioned next-token prediction、grounding/OCR 等训练目标。所谓共享空间更准确地说是功能兼容：视觉向量可以参与同一注意力计算，并稳定改变语言输出，而不是要求某个视觉向量在几何上等于某个词 embedding。

追问准备：

- 怎样验证功能兼容？做图像置换、遮挡、反事实编辑和证据 grounding。
- 只看 attention 行不行？不行，attention 不是充分因果证据。

## Q2：Projector 用一层 Linear 还是两层 MLP？

建议回答：

> Linear 参数少、稳定，适合初始化和快速对齐；两层 MLP 能做非线性分布变换，通常表达更强。真正选择要结合视觉塔是否冻结、数据规模、LLM hidden size 与下游任务。若瓶颈是小字已经在视觉塔里丢失，加深 projector 无法恢复；若视觉 feature 完整但与 LLM 分布差异大，MLP 更可能有帮助。应该通过冻结视觉塔的 probe、不同 connector 消融和视觉敏感性测试定位。

## Q3：为什么不直接把图片先 caption，再把 caption 交给 LLM？

建议回答：

> Caption 是不可逆的信息瓶颈。它适合开放式粗语义，但会丢失问题未知时可能需要的细节。例如预先 caption 可能没有记录角落的 100 W、接口方向或按钮坐标。Visual token 让 LLM 根据当前问题动态读取不同视觉证据。Caption pipeline 的优点是便宜、可解释、便于检索；若任务只需要固定字段，它仍可能很实用。

## Q4：Q-Former 为什么能压缩视觉信息？

建议回答：

> K 个 learnable query 通过 cross-attention 从 N 个视觉 token 中读取任务相关信息，相当于把可变长视觉 memory 汇总为 K 个槽位。压缩成立的前提是下游任务需要的信息量远小于原图像素信息量。它对 caption/VQA 合适，但对密集 OCR、精细 GUI 和 dense grounding，固定 K 容易成为信息瓶颈。

## Q5：Prefix 与 Cross-Attention 怎么选？

建议回答：

> Prefix 架构简单，几乎不改 decoder-only LLM，视觉与文本在同一 self-attention 中深度交互，但视觉 token 占上下文、增加 prefill/KV 成本。Cross-attention 将视觉保留为独立 memory，适合长视觉输入和重复查询，但要改 LLM block、缓存与并行系统。小规模快速适配常选 prefix；持续视频流或大规模视觉 memory 更可能考虑 cross-attention 或分层检索。

## Q6：为什么模型会忽略图片？

建议回答：

> 从优化角度，模型会选择最容易降低 loss 的信号。如果训练问题可由文本先验回答、视觉质量差、projector 初始噪声大、视觉 token 被过度压缩，忽略图像反而是局部最优。需要用同问题不同图片、hard negative、视觉证据/坐标监督、image shuffle 测试和合理的冻结解冻策略，强迫答案对视觉内容敏感。

## Q7：视觉编码器应冻结还是联合训练？

建议回答：

> 早期 projector warm-up 可冻结两端以保证稳定；之后若目标是通用 caption，固定强视觉塔可能够用；若目标是 OCR、GUI、商品细节、空间或机器人接触状态，视觉塔通常需要至少部分解冻。联合训练上限高，但要用较小视觉学习率、纯文本 replay、梯度和 benchmark 监控防止视觉/语言能力相互破坏。

## Q8：高分辨率为什么不能只是提高输入尺寸？

建议回答：

> 因为 token 数与图像面积增长，attention 近似平方增长；进入 LLM 后还增加 prefill 和 KV cache。需要同时设计 patch size、动态分辨率、global/local crop、patch merge、任务自适应 token budget 和并行负载均衡。质量评测还要确认压缩后 OCR 与小目标是否真的保留。

## Q9：视觉 CoT 是什么？一定有效吗？

建议回答：

> 视觉 CoT 可以指模型显式描述观察、定位区域、分步计算，或调用 crop/OCR/grounding 工具形成可验证轨迹。它可能提升复杂推理，但若第一步感知错误，长 CoT 会放大错误；人工视觉 CoT 质量差还可能限制策略多样性。更可靠的方向是视觉证据 grounding、工具结果和 outcome verifier，而不仅是生成更长文字。

## Q10：怎样区分视觉问题和语言推理问题？

建议回答：

> 先把正确视觉事实人工转成文本喂给同一个 LLM。如果仍答错，主要是推理；如果文字条件下正确、原图条件下错误，再检查视觉塔、token 压缩和 connector。还可用 crop、高分辨率、OCR 工具逐步替换视觉链路，定位性能在哪一层恢复。

## Q11：VLA 为什么不直接让 LLM 输出关节数值字符串？

建议回答：

> 文本 token 离散、生成频率低，连续控制需要精确、平滑、高频且可能多峰的动作分布。把浮点数当字符串会增加序列长度和量化误差。常见做法是让 VLM 负责语义和规划，再接回归、离散 action token 或 diffusion/flow matching action head，一次生成 action chunk；同时处理坐标系、embodiment 和执行延迟。

## Q12：World Model 的视频生成很逼真，是否说明能用于机器人规划？

建议回答：

> 不一定。视觉逼真可能掩盖错误动力学。规划需要动作条件敏感、接触物理、对象身份、多视角和长期状态一致，还要评估反事实排序是否可靠。世界模型可先用于数据增强和候选动作筛选，再通过真实环境 verifier 校正，不能只用视频美学指标判断。

---

# 第十二部分：面试时的最终表达

## 27. 两分钟核心回答

如果面试官直接问“多模态 LLM 如何把视觉与文本对齐”，可以回答：

> 我把它分成表示、接口和训练三个层次。表示层先把图片切成 patch，经 ViT 得到带二维位置和全局上下文的视觉 token；接口层用 MLP projector、Q-Former 或 cross-attention，把视觉特征变成 LLM hidden size 下可消费的向量，或者作为独立视觉 memory；训练层再用对比学习建立全局语义，用 image-conditioned next-token prediction 学会生成式使用视觉信息，用 OCR、grounding 和 timestamp 保留细节、空间与时间结构。  
>
> 我认为核心不只是维度映射，而是信息瓶颈和功能对齐：视觉 token 是否保留任务需要的证据，图片变化能否因果地改变输出。工程上还要平衡分辨率、token 数、prefill/KV 成本与训练负载。Kimi K2.5 强调早期联合训练，DeepSeek-OCR 2 强调二维视觉到一维因果阅读顺序，GLM-5V-Turbo则把视觉表征、跨模态训练和并行系统共同设计。这些路线解决的是同一个问题的不同层面。

## 28. 你的个人衔接

> 我的已有优势在文本 LLM 和 Agent，因此对 planner、tool use、memory、verifier 和长轨迹训练比较熟悉。迁移到多模态后，我会把视觉编码与 grounding 看作 observation layer，把 VLM 看作状态理解与语义推理层，把 action head 或工具调用看作执行层。当前重点补齐的是视觉 token 的形成、跨模态对齐、时空位置和连续动作建模。这让我可以从完整闭环而不只是单个视觉 benchmark 来定位问题。

---

# 附录：本地重点报告

1. Kimi K2.5：Visual Agentic Intelligence（官方报告）
2. GLM-5V-Turbo：Native Foundation Model for Multimodal Agents（官方报告）
3. DeepSeek-OCR 2：Visual Causal Flow（官方报告）
4. GLM-OCR Technical Report（官方报告）
5. Qwen3.5-Omni Technical Report（官方报告）
6. Qwen-RobotWorld Technical Report（官方报告）
7. Qwen-RobotManip Technical Report（官方报告）
8. Qwen-RobotNav Technical Report（官方报告）


---

## 附录：安克创新具身智能 / 多模态大模型面试准备

# 安克创新具身智能 / 多模态大模型面试准备

> **版本说明：本文保留为知识地图与查漏清单。核心原理请优先阅读新版：**
> [《多模态 LLM 核心原理精讲：视觉如何进入语言模型》](Anker-MultimodalLLM_中文技术解读.md)。新版围绕一张图片的完整数据链路展开，公式已全部改为图片。

> 面向：多模态大模型、世界模型、生成式模型、AIGC、VLA/具身 Agent、数据与评测、训练与系统优化。
>
> 你的已有优势：纯文本 LLM、Agent、任务分解、工具调用、长链路执行和结果验证。
>
> 本讲义的目标：把这些能力迁移到“看见环境 → 理解状态 → 规划 → 调用工具或输出动作 → 根据反馈修正”的多模态闭环。

## 0. 先给结论：这场面试最应该准备什么

你不需要在短时间内补完整个计算机视觉课程。优先掌握下面 8 个问题，并能够用自己的话解释：

1. 一张图片如何变成语言模型可以处理的输入？
2. 视觉 token 和文本 token 在什么空间里对齐？
3. 为什么只接一个 CLIP/ViT 还不够，还需要 projector、cross-attention 或联合训练？
4. 多模态模型怎样训练：视觉编码器预训练、跨模态对齐、联合预训练、SFT、偏好/RL 分别解决什么问题？
5. 为什么高分辨率、OCR、空间关系和视频理解难？如何控制视觉 token 数量和上下文成本？
6. VLM、MLLM、Omni、VLA、世界模型、AIGC 模型分别是什么关系？
7. 具身模型如何把语言指令变成动作或未来视觉轨迹？
8. 如何设计一个可靠的多模态 Agent 评测与工程系统？

一句话主线可以这样背：

> 多模态模型的核心不是把图片翻译成几句话，而是把不同模态编码成可在同一 Transformer 中交互的表示；视觉或音频编码器负责提取信息，连接器负责把表示映射到语言模型隐空间，语言模型负责统一的语义推理与决策，动作头或生成头再把决策映射到环境中的动作、图像、视频或语音。真正的难点在于信息压缩、跨模态对齐、空间/时间建模、长上下文成本，以及训练信号和真实任务之间的匹配。

---

## 1. 岗位拆解：安克可能在找什么人

| 层次 | 要解决的问题 | 典型技术 | 面试关注点 |
|---|---|---|---|
| 感知与理解 | 模型能否正确看到、听到、读到环境 | ViT、OCR、VLM、视频/音频编码器、grounding | 视觉 token、分辨率、时空位置、幻觉 |
| 统一推理 | 能否把图像、文本、音频放在同一上下文中推理 | MLLM、Omni、交叉注意力、联合预训练 | 模态映射、训练目标、长上下文 |
| 规划与执行 | 能否根据观察和语言完成多步任务 | Agent、VLA、GUI Agent、工具调用、RL | action space、闭环、信用分配、反馈 |
| 生成与模拟 | 能否生成未来状态、图像、视频、语音或世界变化 | Diffusion/DiT、VAE、World Model | 条件控制、物理一致性、时序一致性、成本 |

### 1.1 你的文本 LLM/Agent 背景怎样迁移

不要把自己描述成“我没有做过视觉，所以只能从头学”。更好的表达是：

> 我原来的工作主要在文本 LLM 和 Agent，包括任务分解、工具调用、状态管理、长链路执行和结果验证。多模态场景把 Agent 的 observation 从文本扩展为图像、视频、音频和传感器状态，把 action 从工具参数扩展为 GUI 点击、机器人轨迹或连续控制；核心仍然是状态表示、规划、执行、反馈和评测。我目前重点补齐的是视觉编码、跨模态对齐、时空建模和 VLA 动作接口。

---

## 2. 一张图理解整个多模态系统

~~~text
图像 / 视频帧 / 音频 / 传感器状态
          │
          ▼
  模态专用编码器（ViT / Audio Transformer / VAE / MLP）
          │  得到模态特征
          ▼
  Connector / Projector / Q-Former / Cross-Attention
          │  映射到语言模型隐藏维度
          ▼
  与文本 token 拼成统一序列，或通过 cross-attention 注入
          │
          ▼
  LLM / MLLM：理解、推理、规划、工具调用
          │
          ├── 文本输出
          ├── JSON / 坐标 / UI 操作
          ├── 机器人动作头
          ├── 未来视频或图像生成头
          └── 语音 Talker / 音频生成器
~~~

最关键的一点：视觉特征通常不是先变成中文句子，而是被变成一串与文本 embedding 处于兼容隐藏空间的连续向量。

### 2.1 最小数学例子

输入图片为：

\[
I\in\mathbb{R}^{H\times W\times 3}
\]

切成 \(p\times p\) 的 patch 后，patch 数量为：

\[
N=\frac{H}{p}\times\frac{W}{p}
\]

例如 224×224 图片、patch size=14，则有 16×16=256 个视觉 patch token。

视觉编码器输出：

\[
V=E_{vision}(I)\in\mathbb{R}^{N\times d_v}
\]

如果 LLM 隐藏维度是 \(d_l\)，而 \(d_v\neq d_l\)，使用 projector：

\[
Z=P(V)\in\mathbb{R}^{M\times d_l}
\]

\(M\) 可以等于 \(N\)，也可以通过 Q-Former、池化或 resampler 压缩得更小。

文本 token 的 embedding 为：

\[
T=E_{text}(x)\in\mathbb{R}^{L\times d_l}
\]

输入序列可组织为：

~~~text
[system] [user] 请描述图片 [image boundary] z1 z2 ... zM [assistant]
~~~

LLM 学习的是：

\[
p(y_t\mid y_{<t},x_{text},Z_{vision})
\]

也就是在文字上下文和视觉向量条件下预测下一个 token。梯度可以经过 LLM、projector，甚至视觉编码器，使视觉表示逐步变成语言模型可以使用的表示。

### 2.2 为什么映射是核心难点

视觉与文本结构完全不同：

- 文本是离散、顺序化、强语义的 token；
- 图像是二维连续像素，空间相邻不等于语义相邻；
- 视频多了时间维度，关键事实可能只出现在几帧；
- 音频既含语言内容，也含说话人、情绪、环境声和音乐；
- 机器人动作还包括连续数值、坐标系、速度、力和 embodiment 差异。

因此跨模态映射至少包含四件事：

1. 语义对齐：图中的“杯子”与文本中的“杯子”关联；
2. 细节保真：OCR、公式、颜色、数量不能在压缩时丢失；
3. 空间/时间对齐：相对位置、事件顺序、持续时间要保留；
4. 计算预算对齐：不能为了保留全部 patch 耗尽上下文和显存。

---

## 3. 视觉基础：从像素到 ViT

### 3.1 Pixel、Patch 和 Token

RGB 图片是高度 × 宽度 × 3 通道的数组。像素本身没有“猫”“杯子”“按钮”这些语义。模型需要从边缘、纹理、形状和对象关系中学习概念。

ViT 不把每个像素都当 token，而是将图片切成 patch：

~~~text
原图 224×224，patch=14
      ↓
16×16 个 patch
      ↓
256 个视觉 token
~~~

每个 patch 展平后经线性层或卷积投影成向量，并加上二维位置编码，于是二维图像变成 Transformer 可处理的一维序列。

### 3.2 Self-Attention

\[
Attention(Q,K,V)=softmax(\frac{QK^T}{\sqrt d})V
\]

一个 patch 可以与全图其他 patch 交互，因此能建模“手在杯子旁边”“按钮位于右上角”等全局关系。

全局 attention 的复杂度约为 \(O(N^2)\)。图片边长翻倍时，patch 数约变为 4 倍，attention 计算可能约变为 16 倍，因此高分辨率图像和长视频必须做 token 压缩、动态分辨率和时序采样。

### 3.3 对比学习与生成式对齐

对比学习让配对图文的全局向量靠近：

\[
L_{CLIP}=-\log\frac{\exp(sim(g_I,g_T)/\tau)}
{\sum_j\exp(sim(g_I,g_{T_j})/\tau)}
\]

CLIP/SigLIP 适合图文检索和粗语义对齐，但全局 embedding 不一定保留 OCR、计数、细小物体和复杂空间结构。

生成式视觉语言预训练直接在图像条件下预测文本：

\[
L_{LM}=-\sum_t\log p(y_t\mid y_{<t},I,x)
\]

它更直接地教模型如何用视觉信息回答、描述、OCR 或输出结构化结果。成熟系统往往还加入 grounding、bbox、point、文档结构和视频时间戳等监督。

---

## 4. 视觉如何映射到文本：四条主流路线

### 4.1 Encoder + Projector + LLM

~~~text
Vision Encoder
       ↓
MLP / Linear Projector
       ↓
Visual Tokens in LLM Hidden Space
       ↓
LLM
~~~

优点：结构清晰、易复用现有 LLM、工程改造小。

问题：

- 视觉编码器可能只有粗粒度语义；
- projector 太弱会成为信息瓶颈；
- 视觉 token 会挤占文本上下文；
- 后期外挂视觉容易导致语言与视觉能力冲突。

Kimi K2.5 就是 MoonViT-3D + MLP projector + Kimi K2 MoE LLM。MoonViT-3D 处理原始分辨率图片/视频，MLP 将视觉表示映射到语言模型隐藏空间。

### 4.2 Q-Former / Perceiver Resampler

~~~text
N 个视觉 tokens + K 个 learnable queries
                  ↓ cross-attention
             K 个压缩视觉 tokens
~~~

可学习 query 从所有视觉 token 中抽取最有用信息，从而将 N 压缩为固定 K，降低上下文成本。

优点：压缩强、适合复用冻结 LLM。

缺点：K 太小会丢细节；固定 query 数不一定适合不同分辨率；文档、OCR、复杂空间关系容易受损。

### 4.3 Cross-Attention 注入

文本 hidden state 作为 Query，视觉 features 作为 Key/Value。文本流按需读取视觉信息。

优点：视觉流与文本流可分开计算，视觉 token 不必全部占用语言上下文。

缺点：要改造 LLM 层、KV cache 和并行策略；训练稳定性与系统复杂度更高。

### 4.4 Native / Early Fusion / Interleaved Multimodality

在预训练早期就混合文本、图片、视频和音频，而不是先训完语言模型再外挂视觉。

Kimi K2.5 报告中的关键实验观察是：固定视觉-文本 token 总预算时，更早注入、较低视觉比例优于后期高比例注入。可能原因是模型有更长时间学习两种模态协同，且不会突然把全新视觉分布塞入已高度专化的语言模型。

优点：表示更统一，文本和视觉能力可能互相促进。

成本：数据配比、训练基础设施、长序列、模态平衡和灾难性遗忘都更难。

---

## 5. 视觉 token 进入 LLM 必须理解的 7 个细节

### 5.1 视觉 token 通常不是词表 token

文本 token 有词表 ID，再查 embedding；视觉 token 通常是连续向量，由 projector 直接映射到 LLM hidden dimension。图片边界会用特殊 token 标记，但承载图像内容的是连续 visual embedding。

GLM-5V-Turbo 的 MMTP 讨论了这个工程问题：若 MTP 头直接接高维视觉 embedding，会增加 pipeline 通信并引入分布差异；报告最终选择共享 image placeholder，兼顾训练稳定性、系统效率和并行兼容性。

### 5.2 空间、时间与视角位置

视觉序列至少要表达：

- 二维空间位置：patch 的行/列；
- 时间位置：视频帧或音频片段的 timestamp；
- 模态/视角：第几张图、前视/腕视/左摄像头。

常见方案是 2D/3D RoPE、时间 ID、显式时间字符串、视角标签和模态分隔符。

Qwen3.5-Omni 将音频编码为约 160 ms 一个时间粒度，视频帧使用实际时间戳，还把 timestamp 作为格式化文本显式插入，增强长音视频的时序外推和音画对齐。

### 5.3 高分辨率为什么贵

如果 patch size 固定，图片边长翻倍，patch 数约为 4 倍。解决方法包括：

- 动态分辨率或 NaViT patch packing；
- 全局低分辨率 + 局部高分辨率 crop；
- 多尺度视觉特征；
- pooling、Q-Former 或 resampler 压缩；
- OCR/布局检测先裁剪感兴趣区域；
- 只保留任务所需帧和摄像头。

Kimi K2.5 的 MoonViT-3D 支持原始分辨率和 NaViT packing。连续 4 帧被当作时空体处理，再做 temporal pooling，得到约 4×时间压缩。

### 5.4 OCR 为什么是硬问题

OCR 不只是识别字符，还要保留：

- 字符和语言；
- 行列布局、阅读顺序；
- 表格结构、公式结构；
- 图文、标题和脚注关系；
- 坐标与相对位置。

DeepSeek-OCR 2 的 DeepEncoder V2 可作为好例子：

- 80M SAM-base + 卷积视觉 tokenizer，约 16× token compression；
- 再接 Qwen2-0.5B 风格的 LM encoder；
- 原始视觉 token 用双向 attention 看全图；
- causal-flow query 用因果 attention 逐步重排视觉内容；
- 只将 query 输出送给 LLM decoder；
- 多 crop 下约 256–1120 个视觉 token。

直觉是：先全局看图，再按语义阅读顺序重新组织视觉信息，最后交给语言模型生成 OCR、Markdown 或结构化结果。

### 5.5 视觉幻觉的来源

1. 模型没有真正 attend 图片，而是用语言先验猜；
2. 编码器/projector 压掉细节；
3. caption 标注错误或模板化；
4. next-token objective 奖励流畅，不直接奖励视觉事实；
5. 训练缺少计数、空间、OCR、grounding 信号；
6. 视频采样漏掉关键帧；
7. 长上下文中早期视觉证据被丢弃或过度摘要。

排查时要区分“没看见”“看见但没对齐”“对齐后推理错”“推理对但格式错”。

### 5.6 Visual RL 为什么可能提升文本能力

视觉任务包含结构化抽取、计数、OCR、空间约束和证据核验，这些也训练校准与分步验证。Kimi K2.5 报告观察到 outcome-based visual RL 后部分纯文本 benchmark 也提升。面试时应说成该报告的实验观察，不要说成普遍定律。

### 5.7 视觉 token 不是越多越好

更多 token 保留更多细节，但也会：

- 增加 attention 与 KV cache；
- 稀释文本上下文中的关键信息；
- 降低训练/推理吞吐；
- 引入重复帧和无关背景；
- 造成视觉/文本 token 配比失衡。

更好的目标是：在任务需要的最小 token 预算下，保留足够的语义、细节、空间和时间信息。

---

## 6. VLM、MLLM、Omni、VLA、World Model、AIGC

### 6.1 VLM

图像/视频 + 文本理解模型，主要输出文本、分类或结构化理解结果。重点是“看懂并回答”。

### 6.2 MLLM

以 LLM 为统一推理中心，接入视觉、音频、视频、文档等模态，可输出回答、代码、工具调用、坐标和规划。

### 6.3 Omni Model

输入和输出都支持多模态，并关注实时交互。Qwen3.5-Omni 的 Thinker-Talker 是典型结构：

- Thinker 统一理解文本、图片、视频与音频，负责推理和文本；
- Talker 根据 Thinker 高层表示与上下文生成语音；
- AuT 负责低帧率音频表征；
- Talker 使用 RVQ 多码本、MTP 和 Code2Wav；
- ARIA 动态对齐文本 token 与 speech token，降低流式语音漏词、错读和数字歧义。

### 6.4 VLA

输入视觉 observation、语言 instruction，有时还包括 proprioception，输出机器人动作。

~~~text
视觉 + 指令 + 机器人状态
          ↓
       VLM/LLM
          ↓
      Action Head
          ↓
末端位姿 / 关节 / 夹爪 / waypoint / action chunk
~~~

关键是把语义决策落到连续、可执行、受 embodiment 约束的动作空间，而不只是输出自然语言步骤。

### 6.5 World Model

世界模型学习状态随动作怎样变化：

\[
s_{t+1}=f(s_t,a_t)
\]

视频世界模型预测未来视觉轨迹：

\[
p(s_{t+1:t+H}\mid s_{\le t},a_{\le t})
\]

用途：

- 合成策略训练数据；
- 构建可扩展虚拟评测环境；
- 为规划器提供未来状态；
- 做反事实推演。

### 6.6 AIGC / 生成式多模态

~~~text
条件（文本 / 图像 / 视频 / 控制信号）
          ↓
条件编码器 / MLLM
          ↓
DiT / Diffusion / Flow Matching
          ↓
VAE latent / codec token
          ↓
图像、视频或音频
~~~

Qwen-Image-2.0 采用 Qwen3-VL 条件编码器、MMDiT 和 16× 空间压缩 VAE，统一图像生成和编辑。它说明理解模型与生成模型正在通过共享条件空间融合。

---

## 7. 多模态训练全流程

### Stage 1：模态编码器预训练

目标：得到稳定、可迁移的视觉/音频表示。

图像常用：

- CLIP/SigLIP 对比学习；
- masked image modeling；
- DINO 类自监督；
- 大教师蒸馏语义和纹理特征；
- OCR、检索、grounding 等区域监督。

GLM-5V-Turbo 的 CogViT 先做蒸馏式 masked image modeling：遮挡约 35%，从 SigLIP2 学语义、从 DINOv3 学纹理；之后用可变分辨率 NaFlex 与大规模图文数据做对比对齐。

Qwen3.5-Omni 的 AuT 将 16 kHz 音频转为 128 通道 mel 频谱，经卷积下采样和 self-attention 后输出约 6.25 Hz audio token。

### Stage 2：Connector Alignment

目标：将模态表示映射到 LLM hidden space。

常见策略：

- 冻结视觉塔和 LLM，只训练 connector；
- 冻结视觉塔，训练 connector + LLM；
- 先 connector warm-up，再逐步解冻；
- 用 caption/next-token loss 直接对齐。

### Stage 3：联合多模态预训练

数据可包括：

- 图文对、交错图文网页；
- OCR、文档和图表；
- 视频字幕、动作、时间戳；
- screenshot → code；
- GUI 操作轨迹；
- audio-text 与 audio-video-text；
- embodied video + action language。

关键是配比、质量过滤、去重、分辨率、caption 颗粒度和 curriculum。不是图片越多越好，而是不同数据源能否提供互补监督。

### Stage 4：SFT

典型任务：

- VQA、caption、OCR、grounding、counting；
- 文档、图表、数学；
- 视频事件定位与时序问答；
- 多模态代码生成；
- GUI 截图到点击/输入/滚动；
- 机器人观测 + 指令到 action chunk；
- 视觉工具调用与证据引用。

Kimi K2.5 报告提出 zero-vision SFT：联合预训练已形成较强对齐后，仅用高质量文本 SFT 也可能激活视觉工具使用；低质量人工视觉轨迹反而可能伤害泛化。这是特定实验观察，不表示视觉 SFT 永远不需要。

### Stage 5：偏好优化 / RLHF / RLAIF

多模态 reward 可包括：

- OCR normalized edit distance；
- grounding IoU、point distance；
- segmentation IoU；
- counting absolute error；
- JSON parse validity；
- table TEDS；
- 代码可执行性；
- GUI task success；
- 机器人成功率、碰撞、轨迹平滑；
- 生成图像的美学、文本对齐、人物/结构一致性。

GLM-OCR 的任务 reward 很适合面试举例：文字识别用 edit distance，公式用 CDM，表格用 TEDS 和标签闭合检查，KIE 用字段 F1、JSON 解析及缺失/重复字段惩罚。

### Stage 6：Agentic RL

~~~text
observe → think → act/tool → observe result
       → verify → recover/replan → finish
~~~

难点是稀疏、延迟 reward 与长轨迹信用分配。需要 outcome reward、intermediate verifier、工具执行反馈、预算惩罚、多任务训练和失败恢复。

GLM-5V-Turbo 的经验是层级优化：元素感知 → GUI grounding → 单步 action → 轨迹 action。低层能力更易构造、验证和归因，直接只训长轨迹通常不稳定。

---

## 8. 数据建设

### 8.1 一条合格图文样本

~~~json
{
  "image": "...",
  "instruction": "找出右侧第二个按钮并说明颜色",
  "answer": "右侧第二个按钮是蓝色",
  "regions": [{"label": "button", "bbox": [x1, y1, x2, y2]}],
  "metadata": {"source": "gui", "resolution": [W, H]}
}
~~~

如果只有图片 + 粗 caption，模型多半只学图像主题；加入区域、坐标、OCR、阅读顺序和关系，才能训练细粒度 grounding。

### 8.2 常见数据问题

- 图文不匹配、caption 幻觉；
- OCR 错字与阅读顺序错误；
- 分辨率过低；
- 视频关键帧缺失、时间戳漂移；
- 图像/视频近重复；
- synthetic data 模板化；
- 答案可以靠语言常识猜，不需要看图；
- 机器人动作与视觉结果不同步；
- 训练/测试场景泄漏。

### 8.3 合成数据的正确闭环

1. 从评测和日志发现具体失败模式；
2. 针对错误生成图片、视频、指令和 hard negative；
3. 用规则、OCR、几何检查、执行器或强模型多阶段验证；
4. 去重并控制 synthetic/real 比例；
5. 重测是否只学到模板。

Qwen-Image-2.0 使用多阶段过滤、分辨率 curriculum、编辑对、合成数据和用户反馈构建数据飞轮。

### 8.4 具身数据先对齐，再扩规模

不同机器人在关节、动作维度、坐标系、相机、控制频率与速度上不同。直接拼接会让相同物理动作对应完全不同数值，数据越多干扰越大。

Qwen-RobotManip 的做法包括：

- canonical state-action representation + per-dimension mask；
- camera-frame delta pose，使视觉相似运动在数值上接近；
- episode 内 observation-action history 做 in-context policy adaptation；
- manipulation stream 与 vision-language stream 双流 co-training，避免 VLA 训练损坏通用视觉语言能力。

---

## 9. 视频、音频、世界模型与 VLA

### 9.1 视频理解不是简单多图输入

要建模：

- 事件顺序与持续时间；
- 物体状态变化；
- 快速动作；
- 关键帧；
- 长程依赖；
- 多摄像头同步。

常用方案：

- 固定/动态 FPS；
- 关键帧 + 局部密集采样；
- temporal pooling；
- 3D ViT 或 factorized spatial-temporal attention；
- 时间戳 token / time ID；
- 全局摘要 + 可回看的关键帧 memory。

Kimi K2.5 将连续 4 帧视为时空体，用共享 MoonViT-3D 处理，再做约 4× temporal compression，使图片预训练知识能迁移到视频。

### 9.2 音频为什么不能只做 ASR

ASR 文本会丢失：

- 说话人身份；
- 情绪、韵律和音量；
- 背景声音；
- 音乐结构；
- 声音事件的时间位置；
- 重叠对话。

Omni 模型需要保留连续或离散 audio representation。Qwen3.5-Omni 的 Thinker 做理解，Talker 做流式语音；AuT 编码音频，RVQ 多码本保留声学细节，ARIA 处理文本与语音 token 速率不匹配。

### 9.3 世界模型

普通视频生成追求视觉逼真；具身世界模型还要满足：

- 动作真的改变状态；
- 对象身份与形状稳定；
- 接触、遮挡、刚体关系合理；
- 长期预测不漂移；
- 多视角一致；
- 语言动作与未来状态对应。

Qwen-RobotWorld 的结构：

~~~text
当前视觉状态 → Video VAE latent
自然语言动作 → 冻结 Qwen2.5-VL 语义表示
          ↓
    Double-Stream MMDiT
          ↓ 每层 joint attention
预测未来视频 / 视觉状态
~~~

其 Embodied World Knowledge 数据把操作、驾驶、导航和 human-to-robot 迁移统一成语言条件视频生成，并使用 general + expert progressive curriculum。

### 9.4 VLA 与动作头

VLM/LLM 负责语义和规划，但不天然适合连续高频控制。因此常接 action head：

- 离散技能 token；
- waypoint；
- 关节/末端位姿；
- 连续 action chunk；
- diffusion/flow matching 轨迹。

Qwen-RobotNav 在 Qwen3-VL 上接轻量 4-layer MLP action head，映射为 8 个 waypoint；还参数化视觉 token budget、temporal decay 和 per-camera weight，让上层 planner 按任务控制观察策略。

Qwen-RobotManip 的 flow matching 目标可写为：

\[
x_t=(1-t)\epsilon+ta
\]

\[
L_{FM}=\|f_\theta(x_t,t,o)-(a-\epsilon)\|_2^2
\]

其中 \(a\) 是 action chunk，\(o\) 是视觉、语言与机器人状态。连续生成比把所有动作硬离散为词更自然，也能表达多峰策略。

### 9.5 图像与音频生成

Qwen-Image-2.0：

~~~text
文本 / 参考图 / 编辑指令
        ↓
Qwen3-VL condition encoder
        ↓
MMDiT 联合处理条件 token 与图像 latent
        ↓
16× spatial compression VAE
        ↓
图像生成或编辑
~~~

Diffusion/flow 的直觉是从噪声逐步变为符合条件的样本；DiT 在 latent token 上运行。VAE 压缩提高效率，但压缩过强会损失文字和细节。

Qwen-Audio-3.0-Gen-Preview 使用共享连续 VAE，把 48 kHz 立体声音频压到 25 Hz latent sequence，DiT 根据结构化时间条件生成完整混合音频。关键不只是生成某种声音，而是组织多人对话、环境声、事件起止和长期时间线。

---

## 10. 多模态 Agent 闭环

~~~text
1. 感知：截图 / 图像 / 视频 / 传感器
2. 结构化：对象、位置、状态、时间、不确定性
3. 规划：拆解目标，选择工具或动作
4. 执行：点击、滚动、抓取、移动或搜索
5. 观察反馈：读取新截图、传感器和工具结果
6. 验证：检查目标是否满足
7. 恢复：回退、重试或换策略
~~~

状态可以显式写成：

\[
S_t=\{视觉证据,文本历史,工具结果,时序信息,proprioception,任务约束,不确定性\}
\]

你原来文本 Agent 的 planner、memory、verifier 可以直接迁移，但 memory 不再只压缩“说了什么”，还要保存“看见了什么、空间关系怎样、视觉状态如何变化”。

### 10.1 视觉工具

- crop：放大局部；
- OCR：图中文字转为可检索文本；
- grounding：bbox 或 point；
- screenshot：刷新 GUI 状态；
- image search：补外部知识；
- tracking：跨帧跟踪；
- depth/3D box：空间推理；
- code interpreter：精确计数和几何计算。

GLM-5V-Turbo 的工具链包括视觉识别、以图搜图、网页读取、裁剪、框/点标注、视频追踪、网页/幻灯片生成和多模态深度研究。它与文本 Agent tool-use 本质相同，只是参数与 observation 加入图像、位置和时间。

### 10.2 多 Agent

Kimi K2.5 的 Agent Swarm 把大任务拆成多个并行子任务，既提高宽搜索性能，也把长上下文转化为 context sharding。多模态下可以让不同子 Agent 负责 OCR、规格检索、视觉布局、事实验证。

但必须处理子任务边界、共享状态、冲突、结果可信度、并行/串行选择、失败重试和证据汇总。

---

## 11. 系统与推理优化

### 11.1 输入和视觉 token

- 动态分辨率；
- 全局 + 局部多尺度；
- patch pooling / query compression；
- 视频关键帧和时间池化；
- 音频低帧率 token 与 streaming chunk；
- 文档先 layout crop；
- 长轨迹保留结构化状态与关键帧索引。

### 11.2 模型与服务

- KV cache、prefix cache；
- FlashAttention、PagedAttention；
- continuous batching；
- MoE 条件计算；
- quantization；
- speculative decoding / MTP；
- sequence/context parallel；
- chunked prefill 降低 TTFT。

GLM-OCR 使用 MTP 一步预测多个 token。报告称推理平均约 5.2 token/step，吞吐约提升 50%，并通过参数共享控制额外显存。

### 11.3 多模态训练系统

视觉长度和分辨率变化使 pipeline Stage-0 负载剧烈波动。Kimi K2.5 的 DEP 把视觉 forward、主干训练、视觉重算/反传拆开，使文本训练中的成熟并行方案可复用，并做视觉负载均衡。

GLM-5V-Turbo 的多模态 RL 系统使用：

- rollout、reward、batch construction、weight transfer 异步解耦；
- vision tower/projector 定向重算与 CPU offload；
- 数据加载阶段进行 topology-aware patch partition；
- 按文本序列长度和 ViT token 数联合 bin packing；
- 长尾请求 early abort 与缓存复用。

### 11.4 延迟拆解

~~~text
总延迟 = 视觉/音频预处理
       + encoder
       + projector / prefill
       + LLM decode
       + tool / network round-trip
       + action execution
~~~

不要只看 tokens/s，还要看 TTFT、TTFC、steady-state TPOP、首个可播放音频包、并发、显存峰值和失败重试成本。

### 11.5 端侧和消费硬件

- 模型大小和量化；
- 云端/端侧切分；
- 图像上传隐私；
- 断网 fallback；
- 功耗、温度和实时性；
- 感知频率与控制频率差异；
- 安全边界、人工确认和接管。

---

## 12. 评测体系

| 能力 | 典型任务 | 示例 | 主要风险 |
|---|---|---|---|
| 基础感知 | 识别、属性、计数 | SimpleVQA、BLINK、MMVP | 语言猜测 |
| OCR/文档 | 文字、公式、表格、阅读顺序 | OCRBench、OmniDocBench | 高分辨率细节丢失 |
| Grounding | bbox、point、区域引用 | RefCOCO、PointBench | 坐标与边界错 |
| 图表/数学 | 图表问答、视觉数学 | MMMU、MathVista、CharXiv | 感知错误伪装成推理错误 |
| 视频 | 事件、时序、动作、长视频 | Video-MME、LongVideoBench | 漏关键帧 |
| 音频 | ASR、声音事件、对话、音乐 | FLEURS、MMAU、VoiceBench | ASR 丢非语言信息 |
| Agent | GUI、搜索、工具调用 | OSWorld、AndroidWorld、MMSearch | harness 差异 |
| 生成 | 质量、编辑、文本渲染、一致性 | 人评与任务指标 | 自动指标失真 |
| VLA | 成功率、OOD、恢复、迁移 | LIBERO-Plus、RoboTwin、RoboCasa | 场景记忆 |

四个原则：

1. 将感知、对齐、推理、规划、执行、验证分开评；
2. 必须看场景、对象、指令、摄像头和 embodiment 的 OOD；
3. 同时报告成本、延迟和吞吐；
4. Agent 既评终态，也评工具调用、证据、轨迹和恢复。

GLM-5V-Turbo 对 Vision2Web 的经验是：任务规格必须清晰、结果必须可靠验证，最好用 workflow-based verification 拆解依赖步骤，否则开放式任务难以稳定比较和优化。

Qwen-RobotManip 强调，in-domain 机器人 benchmark 容易被视觉模式记忆刷高分，因此要加入同场景不同语言指令、不同 embodiment 和 OOD 环境，区分真正的 language-conditioned control 与视觉 shortcut。

### 12.1 生成模型指标

- FID：图像分布质量/多样性的代理；
- CLIPScore：文本-图像语义对齐；
- OCR/edit distance：生成文字正确性；
- 人评：审美、构图、指令遵循、人物一致性；
- 视频 temporal consistency；
- 音频 speaker similarity、FAD、WER、temporal localization。

自动指标不能替代任务指标、人评和线上反馈。

---

## 13. 常见失败模式与排查

### A. 回答流畅但没有看图

- 替换图片做 counterfactual test；
- mask 视觉 token，观察性能是否下降；
- 追踪 attention/gradient；
- 强制输出视觉证据或坐标；
- 加同文本不同图片的 hard negative。

### B. 粗描述好、细节差

可能是 token 压缩太强、分辨率不足或缺区域监督。用 local crop、提高任务相关 token budget、OCR/grounding SFT、计数 reward、多尺度特征。

### C. 空间关系或坐标错

检查二维位置编码、坐标归一化、crop 坐标回映射和局部关系是否被压缩。加入 2D RoPE、bbox/point 监督、统一坐标格式和几何合成数据。

### D. 长视频前面看懂、后面忘

使用 temporal pooling + 关键帧索引、全局摘要 + 可回看原始帧、多模态 memory、任务自适应 recent/global 观察和 timestamp 监督。

### E. VLA 看到场景就执行默认动作

这是语言条件退化或视觉 shortcut。用同场景不同/相反指令、语言干预、VLM co-training、OOD embodiment 和 language-conditioned success 评测。

### F. RL 后 benchmark 上升、泛化下降

可能是 reward hacking 或任务分布过窄。使用多任务 RL、reward ensemble、general replay、OOD 监控、过程 verifier 和训练/评测隔离。

---

## 14. 本地技术报告的面试版读法

### 14.1 Kimi K2.5

记住：

1. MoonViT-3D + MLP projector + Kimi K2 MoE；
2. native resolution + NaViT packing；
3. 4 帧时空分组与 temporal compression；
4. early low-ratio joint pretraining；
5. zero-vision SFT + joint multimodal RL；
6. DEP 解决视觉负载不均；
7. Agent Swarm 做并行任务分解和 context sharding。

可回答：视觉怎么接 LLM？为什么早期联合？长视频怎样压缩？多模态 RL 怎么冷启动？

### 14.2 Qwen3.5-Omni

记住：

- Thinker 统一理解，Talker 生成语音；
- AuT 音频表征；
- 音视频 timestamp；
- RVQ multi-codebook + MTP + Code2Wav；
- ARIA 解决文本/语音 token 速率失配；
- chunked prefill、Hybrid MoE、streaming 降 TTFT/TTFC。

可回答：Omni 与普通 VLM 的区别？为什么不能只 ASR？怎样实时语音交互？

### 14.3 GLM-5V-Turbo

记住：

- CogViT 两阶段训练：语义/纹理蒸馏，再做图文对比；
- MMTP 兼顾视觉输入、训练稳定和 pipeline 效率；
- 预训练、SFT、30+任务联合 RL；
- perception → grounding → action → trajectory 的层级优化；
- 异步 rollout/reward、重算、CPU offload、topology-aware partition；
- 任务规格、验证和评测流程必须共同设计。

可回答：多模态 Agent 怎样训练和评测？系统并行怎么做？为什么感知是上层能力的基础？

### 14.4 DeepSeek-OCR 2 与 GLM-OCR

共同主题：高效把复杂视觉内容映射为可靠文本/结构。

- DeepSeek-OCR 2：视觉 tokenizer + LM-style encoder + causal-flow query，学习阅读顺序；
- GLM-OCR：0.4B CogViT + 0.5B GLM decoder；layout 后区域并行识别；MTP 加速；任务感知 RL reward；
- 启示：并非越大越好，结构化预处理、视觉压缩和可验证奖励非常重要。

### 14.5 Qwen RobotWorld / RobotManip / RobotNav

- RobotWorld：语言条件视频世界模型，预测动作后的视觉未来；
- RobotManip：跨 embodiment 表示/运动/行为对齐，连续 action chunk，flow matching，VLA/VLM co-training；
- RobotNav：统一 waypoint prediction，参数化 token budget、时间衰减和摄像头权重，使 planner 动态控制观察策略。

### 14.6 Qwen-Image-2.0 与 Qwen-Audio-3.0

- Image：Qwen3-VL 条件编码 + MMDiT + 高压缩 VAE + 分辨率 curriculum + diffusion RLHF；
- Audio：结构化时间条件 + DiT + 共享连续 VAE，直接生成完整混合音频场景。

---

## 15. 高频面试问题与回答骨架

### Q1：什么是多模态大模型？

> 模态编码器把图像、音频或视频转换成连续特征，projector/Q-Former/cross-attention 将特征映射到 LLM 可消费的 hidden space，LLM 在统一上下文中理解、推理和规划，再接文本、动作或生成头。难点是信息压缩、语义/时空对齐、上下文成本和训练信号。

### Q2：视觉 token 与文本 token 如何对齐？

> Vision encoder 输出 \(N\times d_v\)，projector 映射到 \(M\times d_{LLM}\)，再作为 prefix/interleaved token 或 cross-attention 的 K/V。对比损失负责全局语义，image-conditioned next-token loss 负责生成式使用，OCR/grounding/timestamp 监督负责细节、空间与时间。

### Q3：为什么 CLIP 后还要生成式训练？

> CLIP 主要对齐全局图文 embedding，适合检索与粗语义；OCR、计数、空间关系和长答案要求局部视觉信息与逐 token 生成能力，因此还需要 image-conditioned LM、region grounding 和结构化任务训练。

### Q4：为什么多模态训练会损伤文本能力？

> 视觉 token 的分布、长度和损失与文本不同，后期高比例视觉注入会使参数偏移。可用早期低比例 joint pretraining、文本 replay、多任务混合、逐步解冻、模块化学习率和持续文本 benchmark 监控。

### Q5：高分辨率图片怎样处理？

> 先解释 patch 数和 attention 成本，再给动态分辨率、NaViT packing、global+local crop、query 压缩、layout/OCR 裁剪与任务自适应 token budget。目标是细节收益与成本的最优折中。

### Q6：长视频怎样处理？

> 动态帧采样、关键帧 + 局部密集采样、时间池化、时空位置编码、timestamp 和分层 memory。全局层保事件摘要，局部层按需回看原始帧。

### Q7：多模态 RL 的 reward 怎么设计？

> 可验证任务用 OCR edit distance、grounding IoU、point distance、TEDS、JSON validity、GUI success、机器人 task success；开放式质量加 GRM/人偏好。再加结构、重复、预算和安全约束，并用 reward ensemble 与 OOD 监控防 reward hacking。

### Q8：VLM 与 VLA 有什么区别？

> VLM 输出文本/结构理解；VLA 还要把视觉语言表示映射为可执行动作，如 waypoint、末端位姿或 action chunk，因此要处理连续控制、坐标系、embodiment、控制频率、延迟和安全。

### Q9：World Model 与 VLA 是什么关系？

> VLA 是策略：观察和指令到动作；World Model 是动力学：状态与动作到未来状态。世界模型可用于规划、合成数据和反事实评估，VLA 负责执行。

### Q10：怎样做跨机器人泛化？

> 用 canonical state-action、dimension mask、camera-frame delta pose、动作归一化、embodiment prompt 与 in-context adaptation，配合 instruction intervention 与 OOD embodiment 测试。

### Q11：你怎样设计多模态 Agent？

> 沿用 observation、memory、planner、tool/action、verifier、recovery。新增的是视觉证据、时空关系、多模态 memory、bbox/OCR 工具结果和对真实环境状态的终态验证。

### Q12：为什么要分层训练 Agent？

> 长链路把感知、定位、动作和恢复耦合，终态 reward 稀疏且难归因。先训练元素感知、grounding、单步 action，再到短轨迹和长轨迹，能提高数据可验证性和稳定性。

### Q13：怎样降低多模态推理成本？

> 输入侧做动态分辨率、采样与压缩；模型侧用 MoE、MTP、KV cache；系统侧用 chunked prefill、异步流水线、context parallel、bin packing；服务侧用量化、批处理、缓存和端云协同。指标同时看质量、TTFT、吞吐、显存和并发。

### Q14：怎样验证模型真的看了图片？

> 替换图片中的关键对象/颜色/文字做反事实测试；视觉 ablation；要求区域/坐标证据；同文本不同图成对评测；检查注意力与梯度。单一 VQA 分数不足。

### Q15：怎样解决多模态幻觉？

> 先区分感知、对齐、推理、格式错误。再用更合适的分辨率与 token budget、区域/OCR/grounding 监督、证据引用、工具增强、不确定性与拒答、视觉 RL、事实性 reward 和流程 verifier。

### Q16：为什么生成模型在 latent space 里做 diffusion？

> 像素/波形维度过高，直接扩散昂贵。VAE 压缩到低维 latent，DiT/flow 在 latent 中建模，再解码。压缩越强越省算力，但细节和文字重建风险越大。

### Q17：如果做商品图片问答系统？

> 定义属性、材质、数量、包装、尺寸和对比任务；构建图文、OCR、bbox、hard negative 与商品知识；做视觉对齐、VQA/OCR/grounding SFT；用事实性、区域引用和 JSON reward 优化；分别评感知、事实、OOD、延迟和成本。

### Q18：识别能力强但 GUI 任务差，可能为什么？

> 可能是坐标 grounding、动作空间、截图刷新、时序、规划验证或 memory 问题。分别测元素检测、point/bbox、单步点击、短轨迹和长轨迹，加入 screenshot refresh、action verifier 与恢复。

### Q19：视觉经验少，为什么适合？

> 我的文本 Agent 经验覆盖任务分解、工具选择、状态记忆、轨迹验证、异步执行和反馈优化。多模态新增的是 observation encoder、跨模态对齐、时空 token 和 action interface。我已按模型、数据、训练、推理与评测全链路补齐，并能将文本 Agent 迁移为视觉闭环 Agent。

### Q20：你优先研究什么？

> 多模态 Agent 的可靠闭环：视觉证据与 grounding、多模态长轨迹 memory、可验证工具调用、失败恢复，以及感知/规划/执行分层评测。它与我已有 Agent 能力衔接自然，也更接近产品落地。

---

## 16. 可主动讲的产品技术方案

问题：为消费硬件或家庭场景设计一个多模态 Agent。

~~~text
摄像头 → Vision Encoder ┐
语音 → AuT / ASR        ├→ MLLM/Planner → Tool/Action → 环境
设备状态 → State MLP    ┘          ↑          ↓
                      Memory ← Screenshot / Sensor Feedback
~~~

训练：

1. 图文/音频文本预训练；
2. grounding、OCR、状态识别 SFT；
3. 工具调用和短轨迹 SFT；
4. 在仿真器里 outcome-based RL；
5. 用真实设备日志做 OOD 与失败恢复；
6. 保留安全规则、人工确认和低置信度接管。

评测：

- 感知：对象、状态、OCR、空间；
- 规划：分解与工具选择；
- 执行：成功率、动作延迟、误操作；
- 恢复：遮挡、变化、失败重试；
- 系统：TTFT、能耗、网络中断；
- 安全：危险动作、确认和接管。

---

## 17. 面试前冲刺计划

### 如果还有 5–7 天

**第 1 天：视觉基础**

- pixel、patch、ViT、attention、2D position；
- 手算不同分辨率下 patch 数；
- 讲清 CLIP 与生成式对齐。

**第 2 天：视觉到 LLM**

- MLP projector、Q-Former、cross-attention、prefix/interleaving；
- 画完整数据流；
- 解释 hidden dimension、token budget、KV cache。

**第 3 天：Kimi K2.5、Qwen3.5-Omni、GLM-5V-Turbo**

每份只记：架构、数据、训练、系统、评测、局限；准备一个创新、一个局限、一个可迁移经验。

**第 4 天：OCR、视频、音频与生成**

- DeepSeek-OCR 2、GLM-OCR；
- Thinker-Talker；
- DiT、VAE、diffusion、flow matching；
- 结构化 reward。

**第 5 天：VLA 与 World Model**

- VLM 到 action head；
- action chunk 与连续动作；
- cross-embodiment alignment；
- \(s_{t+1}=f(s_t,a_t)\)。

**第 6 天：系统与评测**

- token compression、frame sampling、MTP、MoE、async RL、quantization；
- OOD 评测；
- 准备一个消费硬件方案。

**第 7 天：模拟面试**

- 3 分钟自我介绍；
- 5 分钟讲视觉 token 映射；
- 5 分钟讲 VLA/World Model；
- 10 分钟讲产品方案；
- 白板写 attention、CLIP loss、flow matching；
- 将两个文本 Agent 项目各自迁移为多模态场景。

### 如果只剩 1 天

1. 背熟第 2、4、5 节；
2. 精读 Kimi K2.5、GLM-5V-Turbo 与 Qwen RobotWorld/Manip 的摘要和架构；
3. 准备消费硬件多模态 Agent 方案；
4. 练 Q1、Q2、Q5、Q7、Q8、Q9、Q13、Q19；
5. 不背大量 benchmark 分数，优先讲清因果链。

---

## 18. 必须会画的 5 张图

### VLM

~~~text
Image → ViT → Projector → [visual + text embeddings] → LLM → answer
~~~

### Q-Former

~~~text
N visual tokens + K learnable queries
              ↓ cross-attention
          K compressed tokens
~~~

### 视频

~~~text
frames → patches + spatial position + timestamp
      → temporal pooling / 3D attention → LLM
~~~

### VLA 闭环

~~~text
observation + instruction + proprioception
              ↓ VLM
          action head
              ↓
          action chunk
              ↓
       environment feedback
~~~

### World Model + Planner

~~~text
current state + candidate action
              ↓ world model
       predicted future state
              ↓ evaluate
          choose action
~~~

---

## 19. 主动说出的研究局限

1. 视觉编码器与 LLM 仍存在表示鸿沟，projector 可能是瓶颈；
2. token 压缩越强越省算力，但 OCR、空间关系和小目标越容易丢；
3. 视频与长轨迹 memory 不能直接套用文本摘要；
4. 多模态 Agent 能力由模型与 harness 共同决定；
5. visual RL 需要可靠 verifier，否则容易 reward hacking；
6. VLA benchmark 高分可能来自场景记忆，需要 instruction intervention 与 embodiment OOD；
7. 世界模型视觉逼真不等于物理正确；
8. 生成模型自动指标不能代替人评和任务指标；
9. 消费硬件还必须考虑隐私、延迟、功耗和安全接管。

成熟的结尾可以说：

> 多模态的下一步不是简单把更多模态接到 LLM 上，而是让模型在统一表示中保留真正与任务相关的语义、空间、时间和因果信息，并在可验证的环境反馈下学会可靠行动。

---

## 20. 本地报告与阅读顺序

具体分数和实验结论是各报告的作者报告结果，不等于完整领域共识。

1. Kimi K2.5：Visual Agentic Intelligence（官方报告）
2. Qwen3.5-Omni（官方报告）
3. GLM-5V-Turbo（官方报告）
4. DeepSeek-OCR 2（官方报告）
5. GLM-OCR（官方报告）
6. Qwen-RobotWorld（官方报告）
7. Qwen-RobotManip（官方报告）
8. Qwen-RobotNav（官方报告）
9. Qwen-Image-2.0（官方报告）
10. Qwen-Audio-3.0-Gen-Preview（官方报告）

最短路径：

~~~text
Kimi K2.5
   ↓ 视觉-文本联合训练与 Agent
GLM-5V-Turbo
   ↓ 多模态 Agent、RL、系统优化
DeepSeek-OCR 2 / GLM-OCR
   ↓ 视觉压缩与结构化输出
Qwen3.5-Omni
   ↓ 音频、视频、实时交互
Qwen-RobotWorld + RobotManip + RobotNav
   ↓ 世界模型、VLA、规划与动作
Qwen-Image-2.0 / Qwen-Audio-3.0
   ↓ 生成式多模态
~~~

---

## 附录：多模态LLM技术演进（10分钟可读版）


你要的线是一个非常好的复习脉络：  
从“把视觉 embedding 喂给语言模型”，到“视觉如何被重排、聚合、建模”，再到“不同模型如何处理高分辨率与文档阅读顺序”。

先给一个结论：这一路上最大的变化不是“是否用了 Transformer”，而是  

1) 视觉 token 的形成方式、  
2) 视觉信息和文本 token 在序列里的组织方式、  
3) 视觉 token 怎样被压缩为模型真正能消费的关键语义。  

---

## 1. CLIP + LLM（最早流行的早期方案）

### 做了什么

1. 用 CLIP 视觉编码器把图像编码成 patch token 序列（或池化向量）。  
2. 用一个线性映射（projection）把视觉向量变到 LLM 的 embedding 空间。  
3. 直接和文本 prompt 拼到一起，喂给 LLM。  

### 直觉

- CLIP 本身是“对齐图文语义”的模型。  
- 但它并不擅长给后续生成模型提供“可解释的、可推理的”结构化视觉上下文。  
- 你可以把它理解成：  
  *先把图变成一堆视觉特征向量，再让 LLM 在不知道怎么“读图”的情况下去猜*。

### 主要问题

- 视觉特征和语言 token 的长度比例很难控制。  
- 缺少针对下游任务的对齐训练。  
- 对复杂场景（小目标、多行文档、长图）能力有限。  

> 这就是为什么后续模型都在“图像怎么表示 + 怎么与 LLM 对齐”这两点上做进一步设计。

---

## 2. LLaVA：线性 projector（最直接的可用桥接）

### 关键点

LLaVA 仍然是“CLIP-like视觉编码 + 投影层 + LLM”，但它把“接入方式”更工程化：
- 先冻结强视觉编码器，  
- 用线性层把视觉 token 映射到 LLM 词向量维度，  
- 再做分阶段训练（先对齐，再联合微调）。  

### 为什么有效

- 把图像 token 插入到文本前后后，模型开始学会“视觉上下文+语言提示”的对应关系。  
- 相比直接用 CLIP，指令跟随、问答类型更稳定。  

### 局限

- 视觉信息仍以“固定 patch token 序列”为主。  
- 没有显式机制决定“图里哪些 token 最关键”。  
- 在高分辨率或长文本排版里仍然容易信息冗余/混淆。  

---

## 3. BLIP-2：Q-Former / learnable query（关键转折）

### 核心改变

BLIP-2 引入了 Q-Former：一个小型 transformer，其输入里有一组可学习查询向量（learnable query）。  

这个想法非常重要：  
不再把所有视觉 token 等权地拿去喂主模型，而是先由“查询”去“问”视觉特征，提炼出少量关键表示，再送到 LLM。

### 结构上怎么理解

- 视觉编码器输出长序列 `v1, v2, ... , vN`。  
- 设一组查询 `q1, q2, ..., qM`（M 比 N 小很多）。  
- 通过交叉注意力，让每个 q 看全图并聚合到有用信息。  
- 得到 `z1, z2, ..., zM`，再送给 LLM。  

### 直觉

你可以把 q 看成“可学习的提问模板”，告诉模型先抽取 例如“目标、颜色、关系、文本、布局”等不同方向的信息。

### 局限

- 仍然依赖单一视觉编码器和统一 token 机制。  
- 对文档复杂布局的时序依赖建模还不够细。  

---

## 4. Qwen2-VL：动态分辨率 + 视觉位置建模

### 关键问题

固定 resize 到固定大小会丢细节、扭曲比例，且不同图的 token 数量不统一。  

### 改进

- 动态分辨率：根据图像内容和任务自动处理更适合的尺度。  
- 视觉位置（2D position / 更细粒度位置编码）：保留空间关系。  

### 一句话理解

以前你是“把图重缩放后切成一套固定网格 token”；现在是“尽量不伤害图像原结构地给位置信息和尺度信息”。  

### 结果

- 小文字、稀疏信息、复杂结构更容易保留。  
- 让后续的注意力更好地区分“看到了什么，在哪里”。

---

## 5. InternVL：高分辨率切图（高分辨率感知）

### 痛点

一张超高分辨率图放进模型通常会让 token 数爆炸，直接全量编码既贵又慢。  

### 做法

用“分块/切图（tiling）”策略：
- 保留一个低分辨率全局图，掌握全局布局；  
- 同时切若干高分辨率局部块，抓细节。  
- 融合两者得到更全面表示。  

### 结果

- 细节（如小字、公式、图标）和全局语义（如页面结构）都能同时保留。  
- 解决了“高分辨率文档要么丢细节，要么算力崩掉”的两难。

---

## 6. DeepSeek-OCR 2：视觉 token 重排 + Visual Causal Flow

这一步对你前面问得“raster scan 的局限”做了直接回应。  

### 先说问题

很多模型把 patch 按固定 raster 扫描（从左到右、上到下）线性化。但文档阅读顺序并不总是这样：
- 表格有列/行语义关系，  
- 图表有箭头/流程依赖，  
- 海报/表单有分组和区域逻辑。  

### DeepSeek-OCR 2 的做法（简化解释）

1) 从视觉编码器拿到视觉 token 序列。  
2) 加入可学习的 visual query（不是用户问题，而是模型内部的重排查询）。  
3) 通过 causal flow（因果流）让查询按顺序逐步生成，自动学到更像“文档语义阅读顺序”的组织。  
4) 最终输出的不是原始 patch 直拼，而是重排后更有结构的上下文。  

### 你之前的疑问：`[v1,v2,v3,v4 | q1,q2,q3,q4] -> [v1',v2',v3',v4' | z1,z2,z3,z4]`

这不是固定长度“换位”而已，而是 Transformer 统一处理后得到两个子序列的更新版本：
- `v'`：视觉 token 被看见上下文后重估的表示（仍长度不变）。  
- `z`：由查询生成的语义摘要/指令感知 token（长度通常较小）。  

在 OCR 场景，通常用到的是 `z` 序列（或其部分）去驱动生成，而不是直接把原始 patch 全量喂给语言头部。  

### 因果流直觉

`z1` 先写出“最可能第一段内容”，`z2` 在知道 `z1` 后补充下一段，依此类推。  
这和你“阅读顺序”问题非常接近：顺序不是先验固定，而是从数据中学到的。

---

## 一张图看懂这条链（你可以记这 6 条）

- CLIP + LLM：直接对齐，能跑但粗糙。  
- LLaVA：工程化接入，稳定性上来。  
- BLIP-2：学习 query 抽取关键信息，开始变聪明。  
- Qwen2-VL：保留更可靠空间/尺度信息。  
- InternVL：高分辨率细节和全局布局并重。  
- DeepSeek-OCR 2：重排阅读顺序，按语义先后组织视觉 token。  

---

## 复习建议（10 分钟）

1) 先看 CLIP + LLM 与 LLaVA：理解视觉到语言的“桥接”逻辑。  
2) 再看 BLIP-2：重点抓可学习 query 和交叉注意力为何降序列冗余。  
3) 然后看 Qwen2-VL + InternVL：关注“视觉分辨率与位置信息”的工程 tradeoff。  
4) 最后看 DeepSeek-OCR 2：把“raster scan 假设”替换成“可学习读取顺序”的想法。  

把这条线记牢后，你几乎能理解任何新一代多模态模型的核心问题：  
“怎么把一张 2D 图，变成可被语言模型高效消费的、带顺序和语义结构的 token 序列”。

---

相关论文（英文原文可快速对照）  
- CLIP：https://arxiv.org/abs/2103.00020  
- LLaVA：https://arxiv.org/abs/2304.08485  
- BLIP-2：https://arxiv.org/abs/2301.12597  
- Qwen2-VL：https://arxiv.org/abs/2409.12191  
- InternVL：https://arxiv.org/abs/2404.16821  
- DeepSeek-OCR 2：官方发布页面 / 论文主页（按官方最新发布号为准）

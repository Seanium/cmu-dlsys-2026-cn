本讲为 CMU 10-414/714（Fall 2026）第 22 讲，由 Tianqi Chen 讲授，主题为**预训练模型定制（Customizing Pretrained Models）**。在大规模预训练时代，为每一个垂直领域从零训练独立模型在数据与算力上均不可行；本讲系统梳理如何围绕已有的大型预训练模型进行高效定制，涵盖**图像生成模型**（CLIP、条件扩散、潜空间扩散、ControlNet）与**大语言模型**（可定制组件全景、LoRA 低秩适配、多模态嵌入映射、Logits 后处理与 XGrammar 结构化受限解码）两大核心方向。

---

## 课程大纲与机器学习范式演进（Slides 1–5）

### 课程信息与本讲大纲（Slides 1–3）

- **课程**：10-414/714 – Deep Learning Systems: Algorithms and Implementation（Fall 2026）
- **讲者**：Tianqi Chen（本讲主讲）与 Tim Dettmers，Carnegie Mellon University
- **本讲两大主线**：
  1. **图像生成模型（Image generation models）**
  2. **语言模型（Language models）**

### 回顾：机器学习的三要素（Slide 4）

在讨论预训练模型的定制方法之前，首先回顾经典监督机器学习的三个核心组成要素：

![Lecture 22 Slide 4：机器学习三要素回顾，展示输入图像经过卷积网络映射为假设输出 h_theta(x)、Softmax 交叉熵损失函数与小批量 SGD 参数更新规则](/assets/images/lec22_s04.png)

1. **假设空间（The hypothesis class）**：给定输入样本 $x$（如图像张量），由参数化模型（例如卷积神经网络）映射得到输出预测向量 $h_\theta(x)$。
2. **损失函数（The loss function）**：以多分类交叉熵（Softmax Loss）为例，衡量模型输出 $h_\theta(x)$ 与真实标签 $y$ 之间的差异：
   $$l\bigl(h_\theta(x), y\bigr) = -h_y(x) + \log \sum_{j=1}^{k} \exp\bigl(h_j(x)\bigr)$$
3. **优化方法（An optimization method）**：基于小批量随机梯度下降（Minibatch SGD）迭代更新模型参数 $\theta$：
   $$\theta := \theta - \frac{\alpha}{B} \sum_{i=1}^{B} \nabla_\theta \ell\bigl(h_\theta(x^{(i)}), y^{(i)}\bigr)$$
   其中 $\alpha$ 为学习率，$B$ 为批大小（batch size）。

### 利用预训练模型的范式转变（Slide 5）

传统的机器学习流程通常采用**分领域独立建模（Per-domain approach）**，而现代深度学习系统则广泛转向**利用预训练（Leveraging pretraining）**的范式：

![Lecture 22 Slide 5：分领域独立训练范式与利用大规模预训练再进行领域定制范式的对比流程](/assets/images/lec22_s05.png)

- **分领域独立方法（Per-domain approach）**：
  $$\text{领域 A 的数据（Data in Domain A）} \longrightarrow \text{领域 A 的专属模型（Model for Domain A）} \longrightarrow \text{领域 A 的预测（Prediction in domain A）}$$
- **利用预训练的方法（Leveraging pretraining）**：
  $$\text{大规模通用数据集（Big dataset）} \longrightarrow \text{预训练模型（Pretrained model）} \longrightarrow \underbrace{\text{微调/定制模型（Fine-tuned/customized model）} \longrightarrow \text{领域特定预测（Domain specific predictions）}}_{\text{领域/任务特定定制（Domain/task specific customization）}}$$

由此引出本讲的核心问题：**利用一个预训练模型进行领域与任务定制，有哪些典型方式？（What are typical ways to leverage a pretrained model?）**

---

## 第一部分：图像生成模型的定制（Slides 6–12）

### CLIP：图像与文本的联合嵌入（Slide 6）

> 参考文献：Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*

CLIP（Contrastive Language-Image Pre-training）通过在大规模图文对数据上执行对比学习，将图像和文本映射到同一个共享语义向量空间：

- **文本嵌入（Text embeddings）**：由文本编码器将自然语言描述编码为语义向量。
- **图像嵌入（Image embeddings）**：由视觉编码器将输入图像编码为语义向量。
- **对齐目标（Alignment objective）**：最大化匹配图文对嵌入向量之间的相似度，同时最小化不匹配图文对的相似度。
- **核心价值**：由此学到的跨模态对齐嵌入具有极强的可迁移性，可以直接作为通用特征表示用于众多下游任务（包括零样本分类、图文检索以及后续的条件图像生成控制）。

### 回顾：扩散模型（Slide 7）

> 图源参考：`https://cvpr2022-tutorial-diffusion-models.github.io/`

扩散模型（Diffusion Model）通过前向加噪过程将数据分布 $q(x_0)$ 逐步破坏为先验噪声分布 $q(x_T)$，并学习逆向去噪过程从噪声中生成样本。其连续时间形式的逆向生成随机微分方程（Reverse SDE）表示为：

$$dx_t = -\left[\frac{1}{2}\beta_t x_t - \beta_t \frac{\epsilon_\theta(x_t, t)}{\sigma_t}\right] dt + \sqrt{\beta_t}\, dW_t$$

其中：
- $\beta_t$ 为噪声调度系数，$\sigma_t$ 为对应时刻的噪声标准差，$dW_t$ 为标准维纳过程（布朗运动）增量；
- $\epsilon_\theta(x_t, t)$ 为神经网络实现的**噪声预测（Noise prediction）**模型，输入当前含噪状态 $x_t$ 与时间步 $t$，预测加入的高斯噪声。

在此基础上，一个自然的定制需求是：**如果我们希望根据输入文本来生成图像，该如何改造这一生成过程？（What if we want to generate an image from input texts?）**

### 为生成过程添加控制条件（Slide 8）

> 图源参考：`https://cvpr2022-tutorial-diffusion-models.github.io/`

为了实现条件可控生成，可以在扩散模型的噪声预测网络中引入额外条件 $c$ 的嵌入表示 $\tau_\theta(c)$。此时逆向生成过程变为：

$$dx_t = -\left[\frac{1}{2}\beta_t x_t - \beta_t \frac{\epsilon_\theta\bigl(x_t, \tau_\theta(c), t\bigr)}{\sigma_t}\right] dt + \sqrt{\beta_t}\, dW_t$$

- **噪声预测网络**：变为以 $(x_t, \tau_\theta(c), t)$ 为输入的条件去噪网络 $\epsilon_\theta(x_t, \tau_\theta(c), t)$。
- **额外条件嵌入 $\tau_\theta(c)$**：将用户提供的外部控制信号 $c$ 编码为向量序列并注入去噪网络（通常通过 Cross-Attention 机制）。
- **文本控制实践**：对于文本到图像（Text-to-Image）生成，**直接使用预训练的 CLIP 文本嵌入作为文本输入的条件表示 $\tau_\theta(c)$**，从而将预训练语言-视觉语义无缝嫁接到扩散生成模型中。

### 潜在空间扩散模型（Slide 9）

> 参考文献：Rombach et al., *"High-Resolution Image Synthesis with Latent Diffusion Models"*, CVPR 2022

直接在高分辨率像素空间运行扩散过程的计算与显存开销极高。**潜在空间扩散模型（Latent Space Diffusion Models, LDM，即 Stable Diffusion 的核心架构）**采用两阶段解耦设计：

1. 首先通过感知压缩自编码器（Encoder $\mathcal{E}$ / Decoder $\mathcal{D}$）将高维像素图像 $x$ 压缩至低维潜在表示（Latent space）$z = \mathcal{E}(x)$；
2. 在计算代价低得多的潜空间上执行前向加噪与基于 U-Net 的条件逆向去噪，并通过交叉注意力（Cross-Attention）融合来自 CLIP 等编码器的文本/语义条件 $\tau_\theta(c)$；
3. 去噪完成后，通过解码器 $\mathcal{D}$ 将潜变量重建回高分辨率像素图像。

### ControlNet：为文生图扩散模型添加精细空间控制（Slides 10–12）

> 参考文献：Lvmin Zhang, Anyi Rao, Maneesh Agrawala, *Adding Conditional Control to Text-to-Image Diffusion Models*

仅靠文本提示词难以精确指定生成图像的边缘轮廓、人体姿态或深度结构。**ControlNet** 提出了一种在不破坏大型预训练扩散模型原有生成能力的前提下，为其注入额外空间控制条件的定制架构：

- **核心结构与零卷积初始化（Slide 10）**：
  - 将预训练神经网络模块（如 U-Net 编码器块）冻结为**锁定副本（Locked copy）**，以完整保留从海量数据学到的通用生成能力；
  - 同时复制一份相同权重作为**可训练副本（Trainable copy）**，用来接收外部控制条件（如边缘图、姿态骨架图、深度图等）；
  - 可训练副本的输入端与输出端通过**零卷积层（Zero Convolution，权重与偏置均初始化为 0 的 $1\times 1$ 卷积）**与主干网络相连。
  - **关键性质**：由于零卷积在初始化时输出恒为 0，**ControlNet 在训练开始时刻与原始预训练模型完全等价（Initialized as original model due to zero weight convolution）**，避免了随机初始化适配器在训练初期向主干注入破坏性噪声梯度。
- **应用于 Stable Diffusion（Slide 11）**：
  - 将 Stable Diffusion 的 U-Net 主干（包括编码器块、中间块与解码器块）全部锁定，仅复制其编码器与中间块作为 ControlNet 的可训练分支；
  - 将额外控制条件经小网络编码后送入可训练分支，各层输出经由零卷积残差加和至 Stable Diffusion 解码器对应的跳跃连接（Skip connections）中。
- **多样化空间控制能力（Slide 12）**：
  - 借助该范式，同一套冻结的 Stable Diffusion 基座可按需挂载不同的轻量化 ControlNet 控制分支，实现基于边缘检测（Canny）、涂鸦（Scribble）、人体关键点（OpenPose）、深度图（Depth）或语义分割图的高精度可控图像生成。

---

## 第二部分：大语言模型的定制（Slides 13–17）

### LLM 定制的系统挑战（Slides 13–14）

进入课程第二部分——**语言模型（Language models）**。大语言模型（LLM）的一个显著系统特征是其**参数规模极其庞大（LLMs come with a lot of parameters）**。

这就带来了一个关键的系统与部署问题：

> **我们应当如何构建并交付面向不同垂直领域的定制模型变体？（How do we ship domain specific model variants?）**

如果为每一个客户或每一个业务领域都执行全参数微调并独立存储、加载一整份数十亿乃至数百亿参数的权重副本，存储成本、显存占用与多租户服务开销都将变得难以承受。

### 语言模型全链路中的可定制位置（Slide 15）

从系统数据流的视角观察一个大语言模型的完整推理链路，可以看到四个清晰的可干预节点：

```text
prompts/context ──▶ token embeddings ──▶ [ LLM (weights) ] ──▶ logits ──▶ outputs ...
```

- **提示词与上下文（prompts / context）**：通过上下文学习（In-Context Learning）、系统提示词工程或检索增强生成（RAG）改变输入文本序列。
- **Token 嵌入（token embeddings）**：在连续嵌入向量空间进行定制（例如软提示 Soft Prompts，或将图像等其他模态特征投影为“视觉 Token 嵌入”直接拼入输入序列）。
- **模型权重（weights）**：通过全参数微调或参数高效微调（如 LoRA）调整模型内部线性层变换。
- **输出对数几率（logits）**：在词表分布采样前对原始 Logits 施加后处理（如重复惩罚或语法受限掩码），进而精确控制最终输出 `outputs`。

本页的核心结论在于：**上述每一个高亮组件都可以被独立或组合地进行定制与后处理（Each colored component can be customized/post-processed）**。

### LoRA：低秩适配（Slide 16）

> 参考文献：Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*

针对模型权重（`weights`）层面的高效定制，**LoRA（Low-Rank Adaptation）**是最具代表性的参数高效微调方法：

![Lecture 22 Slide 16：LoRA 低秩适配结构图，展示冻结的预训练权重 W 与并行低秩分支 A、B 的残差相加结构](/assets/images/lec22_s16.png)

- **核心机制**：
  - **冻结预训练权重（Fix pretrained weight）**：原始大权重矩阵 $W$ 在微调过程中保持固定不变，不计算其梯度也不存储其优化器状态；
  - **并行低秩旁路**：引入两个低秩可训练矩阵 $A$ 和 $B$（图中呈沙漏状先降维再升维），输入 $X$ 同时经过主分支 $W$ 和低秩旁路 $A \to B$，两者输出相加得到最终输出 $Y$；
  - 数学上等价于将权重更新量 $\Delta W$ 约束在低秩子空间内进行因式分解，极大减少了需要训练、存储和分发的增量参数量。
- **跨领域通用性**：**LoRA 同样适用于扩散模型（Also applies to diffusion models）**，广泛用于定制图像生成模型的特定画风、人物或物体概念。

### 多模态与嵌入空间映射（Slide 17）

> 参考文献：
> - Zhu and Chen et al., *MiniGPT-4: Enhancing Vision-language Understanding with Advanced Large Language Models*
> - Liu and Li et al., *Visual Instruction Tuning: LLaVA (Large Language-and-Vision Assistant) built towards GPT-4V level capabilities*

针对 `token embeddings` 层面的定制，代表性应用是将纯文本预训练大语言模型扩展为能够理解图像的多模态大模型（VLM）：

![Lecture 22 Slide 17：多模态嵌入映射架构（LLaVA / MiniGPT-4）与“极限熨烫”图像视觉理解示例](/assets/images/lec22_s17.png)

- **嵌入映射架构**：
  - 输入图像（`image`）首先经过预训练的**图像编码器（Image encoder）**及投影层，被映射为一组与语言模型词嵌入维度对齐的**“视觉 Token”嵌入（"visual tokens" as embeddings）**；
  - 这些视觉 Token 嵌入直接与常规的**文本嵌入（Text embeddings）**在序列维度拼接，共同组成完整的 `token embeddings` 输入序列送入 `LLM`；
  - 借此无需重写语言模型主体架构，即可赋予预训练 LLM 强大的视觉推理与对话能力。
- **幻灯片视觉输入示例（Extreme Ironing / 极限熨烫）**：
  - **输入图像**：城市街道上，一名男子站在一辆黄色旅行车/出租车尾部的简易熨衣板旁熨衣服。
  - **用户提问（User）**：*“What is unusual about this image?”（这张图片有什么不寻常的地方？）*
  - **LLaVA 输出**：模型准确识别出一名男子正在一辆小型货车/旅行车后部熨衣服，并指出这并非通常的熨衣场景（通常人们会在室内等稳定安全的环境中熨衣），这种架在车辆后部的临时熨衣装置既不安全也非常规，且在如此不稳定的环境中难以保持平衡。

---

## 第三部分：Logits 后处理与结构化受限解码（Slides 18–21）

### Logits 后处理（Slide 18）

除了定制输入上下文、嵌入空间和内部权重之外，还可以直接在模型解码阶段对输出的原始 `logits` 进行后处理：

```text
LLM ──▶ logits ──▶ Processed logits
```

典型的 Logits 后处理操作包括：
- **添加重复惩罚（Adding penalties for repetitions）**：对已生成过的 Token 降低其 Logits 分数，抑制模型陷入复读循环。
- **强制输出遵循特定语法（Forcing output to follow a grammar, e.g. JSON）**：通过将不符合当前语法状态的非法 Token 的 Logits 置为 $-\infty$（使其采样概率为 0），保证 LLM 生成严格合法的 JSON、SQL、函数调用参数或代码结构。

### 基于受限解码生成结构化输出的三大挑战（Slide 19）

在生产级 LLM 推理系统中，实现**受限解码（Constrained Decoding）**以输出结构化内容面临三个严峻的系统瓶颈：

1. **超大词表规模（Large vocabulary size）**：现代 LLM 词表通常包含数万至十余万个 Token（如 32K–128K+），在每一步解码时逐一检查所有 Token 是否合法的计算开销巨大。
2. **复杂语法的无限状态空间（Infinite possible grammar states for complex grammars）**：相比简单正则表达式（有限状态机），嵌套 JSON、编程语言等复杂结构需要更强的语法表达能力，其运行时解析状态可能无限增长，无法像正则那样简单枚举所有状态。
3. **GPU 提速与 CPU 瓶颈失衡（GPUs getting faster, and mask generation on CPU cannot keep up with them）**：随着 GPU 硬件与底层推理内核（如 FlashAttention、量化解码）越来越快，单步 Token 生成延迟不断下降；而复杂的语法解析与掩码生成通常运行在 CPU 上，若不加优化，CPU 掩码计算将直接拖慢 GPU 吞吐，成为系统瓶颈。

### 上下文无关文法（Slide 20）

为了描述带任意层级嵌套的结构化输出（如嵌套 JSON 对象/数组、编程语言 AST），系统需要采用**上下文无关文法（Context-Free Grammar, CFG）**作为约束规范。在每一步自回归解码中，基于当前 CFG 解析器的状态将合法性掩码作用在 `LLM` 输出的 `logits` 上，得到过滤后的 `Processed logits` 再进行采样。

### XGrammar：高效灵活的语法引擎（Slide 21）

针对上述三大系统挑战，**XGrammar** 提出了一套高效且灵活的受限解码语法引擎设计，其核心洞察（Key insight）如下：

- **上下文无关 Token（Context-independent tokens）**：词表中绝大多数 Token（**超过 99%**）的合法性可以**仅通过查看当前解析栈顶（top of the stack）**来判定，因此完全可以在离线预处理/编译阶段预先计算好对应的 Token 掩码。
- **上下文相关 Token（Context-dependent tokens）**：对于剩下的极少数例外 Token（需要检查更深层栈上下文才能确定合法性），系统仍在**运行时（at runtime）**进行动态检查，以确保对任意复杂 CFG 的完整语义覆盖（full coverage）。
- **运行时高效执行流程**：在解码的每一步，引擎首先根据当前解析状态直接检索**预计算好的 Token 掩码（pre-computed token mask）**，随后仅对极少数上下文相关 Token 执行高效的运行时校验并合并更新掩码，从而将单步掩码生成开销降至微秒级，与高速 GPU 推理流水线完美匹配。

---

## 本讲回顾（Slide 22）

本讲从系统角度串联了预训练模型定制的两大核心战场：

| 预训练模型家族 | 核心定制技术 | 干预位置 | 典型代表工作 |
| :--- | :--- | :--- | :--- |
| **图像生成模型** | 跨模态条件嵌入（CLIP）、潜空间扩散、ControlNet 零卷积 | 条件输入 / 冻结主干 + 零初始化并行分支 | CLIP、LDM / Stable Diffusion、ControlNet |
| **大语言模型** | Prompt/Context、多模态视觉 Token 投影、LoRA 低秩适配、Logits 后处理与 CFG 受限解码 | 上下文 / 嵌入层 / 权重旁路 / Logits 掩码 | LoRA、MiniGPT-4、LLaVA、XGrammar |

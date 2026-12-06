本讲为 CMU 10-414/714（Fall 2026）第 22 讲，由 Tianqi Chen 讲授，主题为**预训练模型定制（Customizing Pretrained Models）**。在大规模预训练时代，为每一个垂直领域从零训练独立模型在数据与算力上均不可行；本讲系统梳理如何围绕已有的大型预训练模型进行高效定制，涵盖**图像生成模型**（CLIP、条件扩散、潜空间扩散、ControlNet）与**大语言模型**（可定制组件全景、LoRA 低秩适配、多模态嵌入映射、Logits 后处理与 XGrammar 结构化受限解码）两大核心方向。

---

## 课程导论与机器学习范式演进（Slides 1–5）

### Slide 01 · 课程信息与本讲主题

![Slide 01：10-414/714 课程第 22 讲封面——Customizing Pretrained models](/assets/slides/lec22/slide-01.jpg)

- **课程编号与名称**：10-414/714 – Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Customizing Pretrained models（预训练模型的定制）
- **学期**：Fall 2026
- **讲者**：Tianqi Chen（本讲主讲）与 Tim Dettmers，Carnegie Mellon University（卡内基梅隆大学）

---

### Slide 02 · 课程大纲（Outline）

![Slide 02：本讲内容大纲，涵盖图像生成模型与语言模型两大主题](/assets/slides/lec22/slide-02.jpg)

本讲围绕两大核心模型家族的定制方法展开：

1. **图像生成模型（Image generation models）**
2. **语言模型（Language models）**

---

### Slide 03 · 第一部分导引：图像生成模型

![Slide 03：大纲高亮第一部分——图像生成模型（Image generation models）](/assets/slides/lec22/slide-03.jpg)

幻灯片高亮第一部分主题**图像生成模型（Image generation models）**（第二部分“Language models”置灰），正式进入预训练定制的理论回顾与视觉生成部分。

---

### Slide 04 · 回顾：机器学习的三要素（Recap: Element of Machine Learning）

![Slide 04：机器学习三要素回顾，展示卷积网络假设函数、Softmax 交叉熵损失与小批量 SGD 更新规则](/assets/slides/lec22/slide-04.jpg)

在讨论预训练模型的定制方法之前，首先回顾经典监督机器学习的三个核心组成要素：

1. **假设空间（The hypothesis class）**：给定输入样本 $x$（图中以一张奔跑的小猎犬图像为例），由参数化模型（例如多层卷积神经网络）映射得到输出预测向量 $h_\theta(x)$。
2. **损失函数（The loss function）**：以多分类交叉熵（Softmax Loss）为例，衡量模型输出 $h_\theta(x)$ 与真实标签 $y$ 之间的差异：

$$l\bigl(h_\theta(x), y\bigr) = -h_y(x) + \log \sum_{j=1}^{k} \exp\bigl(h_j(x)\bigr)$$

3. **优化方法（An optimization method）**：基于小批量随机梯度下降（Minibatch SGD）迭代更新模型参数 $\theta$：

$$\theta := \theta - \frac{\alpha}{B} \sum_{i=1}^{B} \nabla_\theta \ell\bigl(h_\theta(x^{(i)}), y^{(i)}\bigr)$$

其中 $\alpha$ 为学习率，$B$ 为批大小（batch size）。

---

### Slide 05 · 利用预训练模型的范式转变（Making use of pretrained model）

![Slide 05：分领域独立训练范式与利用大规模预训练再进行领域定制范式的对比流程图](/assets/slides/lec22/slide-05.jpg)

幻灯片对比了两种构建领域预测系统的工程与机器学习范式：

- **分领域独立方法（Per domain approach）**：每个领域单独收集数据、从零训练专属模型并完成预测：

$$\text{领域 A 的数据（Data in Domain A）} \longrightarrow \text{领域 A 的专属模型（Model for Domain A）} \longrightarrow \text{领域 A 的预测（Prediction in domain A）}$$

- **利用预训练的方法（Leveraging pretraining）**：先在大规模数据集上训练通用基础模型，再针对下游需求执行**领域/任务特定定制（Domain/task specific customization）**：

$$\text{大规模通用数据集（Big dataset）} \longrightarrow \text{预训练模型（Pretrained model）} \longrightarrow \underbrace{\text{微调/定制模型（Fine-tuned/customized model）} \longrightarrow \text{领域特定预测（Domain specific predictions）}}_{\text{领域/任务特定定制（Domain/task specific customization）}}$$

页底由此引出本讲的核心问题：**利用一个预训练模型进行领域与任务定制，有哪些典型方式？（What are typical ways to leverage a pretrained model?）**

---

## 第一部分：图像生成模型的定制（Slides 6–12）

### Slide 06 · CLIP：图像与文本的联合嵌入（CLIP: Image and Text Embedding）

![Slide 06：CLIP 对比学习双塔架构图，展示文本嵌入与图像嵌入的对齐矩阵目标](/assets/slides/lec22/slide-06.jpg)

> 参考文献：Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*

CLIP（Contrastive Language-Image Pre-training）通过在大规模图文对数据上执行对比学习，将图像和文本映射到同一个共享语义向量空间：

- **文本嵌入（Text embeddings）**：文本输入（例如 `"Pepper the aussie pup"`）经**文本编码器（Text Encoder）**编码为一组语义向量 $T_1, T_2, T_3, \dots, T_N$。
- **图像嵌入（Image embeddings）**：输入图像经**图像编码器（Image Encoder）**编码为对应的视觉语义向量 $I_1, I_2, I_3, \dots, I_N$。
- **对齐目标（Alignment objective）**：构造 $N \times N$ 的图文相似度矩阵 $(I_i \cdot T_j)$，通过对比损失最大化对角线上匹配图文对（$I_1 \cdot T_1, I_2 \cdot T_2, \dots, I_N \cdot T_N$，图中蓝色高亮格）的相似度，同时最小化非对角线上不匹配图文对的相似度。
- **核心价值**：**这些嵌入可以直接用于许多下游任务（These embeddings can be used in many downstream tasks）**——包括零样本分类、图文检索以及后续条件图像生成中的文本语义引导。

---

### Slide 07 · 回顾：扩散模型（Recap: Diffusion Model）

![Slide 07：扩散模型连续时间逆向去噪生成过程与随机微分方程示意图](/assets/slides/lec22/slide-07.jpg)

> 图源参考：`https://cvpr2022-tutorial-diffusion-models.github.io/`

扩散模型（Diffusion Model）通过前向加噪过程将数据分布 $q(x_0)$ 逐步破坏为先验高斯噪声分布 $q(x_T)$，并学习逆向去噪过程（图中从右向左的箭头）从纯噪声中逐步还原清晰图像。其连续时间形式的逆向**生成过程（Generation process）**随机微分方程（Reverse SDE）表示为：

$$dx_t = -\left[\frac{1}{2}\beta(t) x_t - \frac{\beta(t)\epsilon_\theta(x_t, t)}{\sigma_t}\right] dt + \sqrt{\beta(t)}\, dW_t$$

其中：
- $\beta(t)$ 为噪声调度系数，$\sigma_t$ 为对应时刻的噪声标准差，$dW_t$ 为标准维纳过程（布朗运动）增量；
- $\epsilon_\theta(x_t, t)$ 为神经网络实现的**噪声预测（Noise prediction）**模型，输入当前含噪状态 $x_t$ 与时间步 $t$，预测加入的高斯噪声。

在此基础上，幻灯片左下角提出了一个自然的定制需求：**如果我们希望根据输入文本来生成图像，该如何改造这一生成过程？（What if we want to generate Image from input texts?）**

---

### Slide 08 · 为生成过程添加控制条件（Adding Control Condition to Generation）

![Slide 08：引入条件嵌入 tau_theta(c) 的条件扩散模型逆向生成过程](/assets/slides/lec22/slide-08.jpg)

> 图源参考：`https://cvpr2022-tutorial-diffusion-models.github.io/`

为了实现条件可控生成，只需在扩散模型的噪声预测网络中引入额外控制条件 $c$ 的嵌入表示 $\tau_\theta(c)$。此时逆向**生成过程（Generation process）**变为：

$$dx_t = -\left[\frac{1}{2}\beta(t) x_t - \frac{\beta(t)\epsilon_\theta\bigl(x_t, \tau_\theta(c), t\bigr)}{\sigma_t}\right] dt + \sqrt{\beta(t)}\, dW_t$$

- **噪声预测网络（Noise prediction）**：从无条件模型升级为以 $(x_t, \tau_\theta(c), t)$ 为输入的条件去噪网络 $\epsilon_\theta(x_t, \tau_\theta(c), t)$。
- **$\tau_\theta(c)$**：额外条件的嵌入表示（Embedding of extra condition）。
- **文本控制实践**：对于文本到图像生成任务，**直接使用 CLIP 嵌入作为文本输入条件（Use CLIP embedding for text input!）**，从而将预训练语言-视觉语义无缝嫁接到扩散生成模型中。

---

### Slide 09 · 潜在空间扩散模型（Latent Space Diffusion Models）

![Slide 09：潜在空间扩散模型（LDM / Stable Diffusion）架构图，展示像素空间自编码器、潜空间 U-Net 去噪与跨模态条件注入机制](/assets/slides/lec22/slide-09.jpg)

> 参考文献：Rombach et al., *"High-Resolution Image Synthesis with Latent Diffusion Models"*, CVPR 2022

直接在高分辨率像素空间运行扩散过程的计算与显存开销极高。**潜在空间扩散模型（Latent Space Diffusion Models, LDM，即 Stable Diffusion 的核心架构）**采用两阶段解耦设计（如图所示）：

1. **像素空间（Pixel Space，左侧粉色区域）**：通过感知压缩编码器 $\mathcal{E}$ 将高维输入图像 $x$ 压缩至低维潜空间表示 $z = \mathcal{E}(x)$；生成阶段结束后再通过解码器 $\mathcal{D}$ 将去噪后的潜变量 $z$ 重建为高分辨率输出图像 $\tilde{x}$。
2. **潜在空间（Latent Space，中部绿色区域）**：
   - 前向**扩散过程（Diffusion Process）**在低维潜变量上将 $z$ 加噪为 $z_T$；
   - 逆向过程从 $z_T$ 开始，经过 $\times(T-1)$ 次**去噪步骤（denoising step）**，由带**跳跃连接（skip connection）**的**去噪 U-Net（Denoising U-Net $\epsilon_\theta$）**逐步预测噪声并恢复出 $z_{T-1} \dots z$。
3. **条件控制（Conditioning，右侧灰色区域）**：支持语义分割图（Semantic Map）、文本（Text）、表征向量（Representations）、图像（Images）等多类条件，经编码器 $\tau_\theta$ 投影后，通过**开关（switch）**选择以**拼接（concat）**或基于 `Q`/`K`/`V` 的**交叉注意力（crossattention）**机制注入到 U-Net 各层中。

---

### Slide 10 · ControlNet 核心结构与零卷积初始化（Control Net）

![Slide 10：ControlNet 基本模块对比图，展示锁定原网络与带零卷积的可训练副本](/assets/slides/lec22/slide-10.jpg)

> 参考文献：Lvmin Zhang, Anyi Rao, Maneesh Agrawala, *Adding Conditional Control to Text-to-Image Diffusion Models*

仅靠文本提示词难以精确指定生成图像的边缘轮廓、人体姿态或深度结构。**ControlNet** 提出了一种在不破坏大型预训练扩散模型原有生成能力的前提下，为其注入额外空间控制条件的定制架构：

- **（a）改造前（Before）**：输入特征 $x$ 经原始神经网络模块（`neural network block`）直接输出 $y$。
- **（b）改造后（After）**：
  - 将原始神经网络模块冻结为**锁定副本（`neural network block (locked)`）**，完整保留从海量数据学到的通用生成能力；
  - 并行复制一份相同权重作为**可训练副本（`trainable copy`）**；
  - 额外空间控制条件 $c$ 先通过一个**零卷积层（`zero convolution`，权重与偏置均初始化为 0 的 $1\times 1$ 卷积）**，与主干输入 $x$ 相加后送入可训练副本；可训练副本的输出再经过另一个**零卷积层**，以残差形式加回到锁定模块的输出上，得到受控输出 $y_c$。
- **关键初始化性质**：由于两个零卷积层在训练起点处的权重与偏置全为 0，ControlNet 分支的初始输出恒等于 0，因此**模型在初始化时刻与原始预训练模型完全等价（Initialized as original model due to zero weight convolution）**，从而避免了随机初始化适配器在训练初期向主干注入破坏性噪声梯度。

---

### Slide 11 · 将 ControlNet 应用于 Stable Diffusion（Control Net applied to Stable Diffusion）

![Slide 11：ControlNet 接入 Stable Diffusion U-Net 编码器、中间块与解码器跳跃连接的完整系统结构图](/assets/slides/lec22/slide-11.jpg)

> 参考文献：Lvmin Zhang, Anyi Rao, Maneesh Agrawala, *Adding Conditional Control to Text-to-Image Diffusion Models*

本页进一步展示 ControlNet 如何具体挂载到 Stable Diffusion 的 U-Net 主干上：

- **（a）Stable Diffusion 主干（全部锁定）**：
  - 文本提示词 $\text{Prompt } c_t$ 与时间步 $\text{Time } t$ 分别经过锁定的 `Text Encoder` 与 `Time Encoder`；
  - 潜变量输入 $\text{Input } z_t$ 依次流经锁定的编码器块 `SD Encoder Block A (64×64)`（$\times 3$）、`B (32×32)`（$\times 3$）、`C (16×16)`（$\times 3$）、`D (8×8)`（$\times 3$）以及 `SD Middle Block (8×8)`，随后通过对称的解码器块 `SD Decoder Block D`、`C`、`B`、`A`（每组 $\times 3$）输出预测噪声 $\epsilon_\theta(z_t, t, c_t, c_f)$。
- **（b）ControlNet 可训练分支**：
  - 空间控制条件 $\text{Condition } c_f$ 经 `zero convolution` 变换后与 $\text{Input } z_t$ 相加，并结合 $\text{Prompt\&Time}$ 信息，送入由 `SD Encoder Block A–D` 与 `SD Middle Block` 复制而来的**可训练副本（trainable copy）**；
  - 中间块及四个尺度的编码器副本输出各自经过 `zero convolution`（编码器侧各对应 $\times 3$），通过残差连接逐层注入到 Stable Diffusion 锁定解码器块 D、C、B、A 对应的跳跃连接（Skip connections）中。

---

### Slide 12 · ControlNet 多样化空间控制效果展示

![Slide 12：ControlNet 基于 Canny 边缘与人体姿态骨架的多样化可控生成示例](/assets/slides/lec22/slide-12.jpg)

> 参考文献：Lvmin Zhang, Anyi Rao, Maneesh Agrawala, *Adding Conditional Control to Text-to-Image Diffusion Models*

借助上述挂载方式，同一套冻结的 Stable Diffusion 基座可以结合不同文本提示词实现高精度的空间结构控制（图中给出两组典型对照实验）：

- **第一行：Canny 边缘图控制（Input Canny edge，鹿轮廓线稿）**：
  - `Default`：生成不同季节与光影下的写实鹿群图像，轮廓与输入边缘严丝合缝；
  - `"masterpiece of fairy tale, giant deer, golden antlers"`：在保持构图轮廓不变的前提下，将风格迁移为带有金色鹿角的奇幻童话场景；
  - `"..., quaint city Galic"`：在背景中融入古朴城市建筑群的同时严格保留前景鹿的几何结构。
- **第二行：人体姿态控制（Input human pose，骨骼关键点图）**：
  - `Default`：生成与输入姿态完全一致的西装男子或休闲少年；
  - `"chef in kitchen"`：精准控制厨房中两位厨师的站姿与手臂动作；
  - `"Lincoln statue"`：将同一人体姿态转化为公园草丛前的林肯雕像。

---

## 第二部分：大语言模型的定制（Slides 13–17）

### Slide 13 · 第二部分导引：语言模型

![Slide 13：大纲高亮第二部分——语言模型（Language models）](/assets/slides/lec22/slide-13.jpg)

幻灯片高亮第二部分主题**语言模型（Language models）**（第一部分“Image generation models”置灰），正式转入大语言模型（LLM）定制的系统挑战与核心方法。

---

### Slide 14 · 大语言模型的参数规模挑战（LLMs comes with a lot of parameters）

![Slide 14：WebGPU 本地聊天演示界面与“如何交付领域定制模型变体”核心问题](/assets/slides/lec22/slide-14.jpg)

大语言模型（LLM）的一个显著系统特征是其**参数规模极其庞大（LLMs come with a lot of parameters）**。幻灯片左侧展示了基于浏览器端侧推理（`WebGPU - Apple M1 Pro`）的 `Chat Demo` 界面，其中运行单个模型实例即需在本地 GPU 上加载庞大权重。由此引出核心工程与系统问题：

> **我们应当如何构建并交付面向不同垂直领域的定制模型变体？（How do we ship domain specific model variants?）**

如果为每一个客户或每一个业务领域都执行全参数微调并独立存储、分发和加载一整份数十亿乃至数百亿参数的权重副本，存储成本、网络分发代价、显存占用与多租户服务开销都将变得难以承受。

---

### Slide 15 · 语言模型全链路中的可定制位置（Language Models: Places that are Customizable）

![Slide 15：LLM 推理链路四个可定制组件示意图——prompts/context、token embeddings、weights 与 logits](/assets/slides/lec22/slide-15.jpg)

从系统数据流的视角观察一个大语言模型的完整推理链路，可以看到四个以蓝色标注的清晰可干预节点：

```text
prompts/context ──▶ token embeddings ──▶ [ LLM (weights) ] ──▶ logits ──▶ outputs ...
```

- **提示词与上下文（`prompts/context`）**：通过上下文学习（In-Context Learning）、系统提示词工程或检索增强生成（RAG）改变输入文本序列。
- **Token 嵌入（`token embeddings`）**：在连续嵌入向量空间进行定制（例如软提示 Soft Prompts，或将图像等其他模态特征投影为“视觉 Token 嵌入”直接拼入输入序列）。
- **模型权重（`weights`）**：通过全参数微调或参数高效微调（如 LoRA）调整模型内部线性层变换。
- **输出对数几率（`logits`）**：在词表分布采样前对原始 Logits 施加后处理（如重复惩罚或语法受限掩码），进而精确控制最终输出 `outputs ...`。

本页的核心结论在于：**图中每一个着色组件都可以被定制或后处理（Each colored components can be customized/post-processed）**。

---

### Slide 16 · LoRA：低秩适配（LoRA: Low-Rank Adaptation）

![Slide 16：LoRA 低秩适配结构图，展示冻结的预训练权重 W 与并行低秩分支 A、B 的残差相加结构](/assets/slides/lec22/slide-16.jpg)

> 参考文献：Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*

针对模型权重（`weights`）层面的高效定制，**LoRA（Low-Rank Adaptation）**是最具代表性的参数高效微调方法：

- **核心机制**：
  - **冻结预训练权重（Fix pretrained weight）**：原始大权重矩阵 $W$（图中顶部主分支 `pretrained W`）在微调过程中保持固定不变，不计算其梯度也不存储其优化器状态；
  - **并行低秩旁路（`A` and `B` are low rank matrices）**：引入两个低秩可训练矩阵 $A$ 和 $B$（图中呈沙漏状先降维再升维），输入 $X$ 同时经过主分支 $W$ 和低秩旁路 $A \to B$，两者输出相加（`+`）得到最终输出 $Y$：

$$Y = WX + BAX$$

  - 数学上等价于将权重更新量 $\Delta W = BA$ 约束在低秩子空间内进行因式分解，极大减少了需要训练、存储和分发的增量参数量，使得多个领域适配器可以共享同一份冻结基座权重。
- **跨领域通用性**：页底特别指出，**LoRA 同样适用于扩散模型（Also applies to diffusion models）**，广泛用于定制图像生成模型的特定画风、人物或物体概念。

---

### Slide 17 · 多模态与嵌入空间映射（Multi-Modality and Embedding Mapping）

![Slide 17：多模态嵌入映射架构（LLaVA / MiniGPT-4）与“极限熨烫”图像视觉理解示例](/assets/slides/lec22/slide-17.jpg)

> 参考文献：
> - Liu and Li et al., *Visual Instruction Tuning: LLaVA (Large Language-and-Vision Assistant) built towards GPT-4V level capabilities*
> - Zhu and Chen et al., *MiniGPT-4: Enhancing Vision-language Understanding with Advanced Large Language Models*

针对 `token embeddings` 层面的定制，代表性应用是将纯文本预训练大语言模型扩展为能够理解图像的多模态大模型（VLM）：

- **嵌入映射架构（左图）**：
  - 输入图像（`image`）首先经过预训练的**图像编码器（Image encoder）**及投影映射层，被转换为一组与语言模型词嵌入维度对齐的**“视觉 Token”嵌入（`"visual tokens" as embeddings`）**；
  - 这些视觉 Token 嵌入直接与常规的**文本嵌入（`Text embeddings`）**在序列维度拼接，共同组成完整的 `token embeddings` 输入序列送入 `LLM`；
  - 借此无需重写语言模型主体架构，即可赋予预训练 LLM 强大的视觉推理与对话能力。
- **幻灯片视觉输入示例（右图，`Visual input example, Extreme Ironing:`）**：
  - **输入图像**：城市街道上，一名男子站在一辆黄色旅行车/面包车尾部的简易熨衣板旁熨衣服，旁边驶过一辆黄色出租车。
  - **用户提问（`User`）**：*“What is unusual about this image?”（这张图片有什么不寻常的地方？）*
  - **LLaVA 输出（`LLaVA`）**：模型准确识别出一名男子正在一辆小型货车或面包车后部熨衣服，并指出这并非通常的熨衣场景（通常人们会在家中使用常规熨衣板，在更静止、安全的环境中熨衣）；这种架在车辆后部的临时熨衣装置既不安全也非常规，且在如此不稳定的环境中难以保持平衡与稳定。

---

## 第三部分：Logits 后处理与结构化受限解码（Slides 18–22）

### Slide 18 · Logits 后处理（Postprocessing Logits）

![Slide 18：LLM 解码阶段对原始 logits 施加后处理得到 Processed logits 的示意图](/assets/slides/lec22/slide-18.jpg)

除了定制输入上下文、嵌入空间和内部权重之外，还可以直接在模型解码阶段对输出的原始 `logits` 进行后处理（右图展示 `LLM` $\rightarrow$ `logits` $\rightarrow$ `Processed logits` 的数据流）：

- **添加重复惩罚（Adding penalties for repetitions）**：对已生成过的 Token 降低其 Logits 分数，抑制模型陷入复读循环。
- **强制输出遵循特定语法（Forcing output to follow a grammar, e.g. JSON）**：通过将不符合当前语法状态的非法 Token 的 Logits 置为 $-\infty$（使其采样概率为 0），保证 LLM 生成严格合法的 JSON、SQL、函数调用参数或代码结构。

---

### Slide 19 · 基于受限解码生成结构化输出的挑战（Generating Structured Outputs via Constraint Decoding）

![Slide 19：JSON Schema 受限解码逐 Token 掩码过滤流程与生产系统三大挑战](/assets/slides/lec22/slide-19.jpg)

幻灯片左侧以一个具体的 `JSON Schema`（Pydantic 模型定义）为例，演示了**受限解码（Constraint Decoding）**在每一步如何通过 `Token Mask` 约束生成结果：

- **目标模式（`JSON Schema`）与合法示例（`Example Valid JSONs`）**：

```python
class Task(BaseModel):
    done: bool
    name: str
    steps: List[int]
```

对应的合法输出示例包括 `{"done": true, "name": "Clean kitchen", "steps": [1, 2, 3, 4]}` 与 `{"done": false, "name": "Presentation", "steps": [1, 2]}`。

- **逐 Token 掩码过滤流程**：
  - 当已生成前缀为 `{\n  "done":` 时，`Token Mask` 仅放行 `true`（✓）、`false`（✓），而屏蔽 `apple`（✗）、`task`（✗）等非法 Token；
  - 采样得到 `true` 后，前缀变为 `{\n  "done": true`，此时下一步的 `Token Mask` 仅放行 `,`（✓）、`,\n`（✓），而屏蔽 `.`（✗）、`abcd`（✗）等非法 Token，以此逐步推进直到生成完整合法 JSON。

幻灯片右侧总结了在生产级推理系统中实现受限解码的三大**挑战（Challenges）**：

1. **超大词表规模（Large vocabulary size）**：现代 LLM 词表通常包含数万至十余万个 Token（如 32K–128K+），在每一步解码时逐一检查所有 Token 是否合法的计算开销巨大。
2. **复杂语法的无限可能状态（Infinite possible grammar state for complex grammars）**：相比简单正则表达式，嵌套 JSON、编程语言等复杂结构需要更强的语法表达能力，其运行时解析状态可能无限增长，无法预先枚举所有状态。
3. **GPU 越来越快且 CPU 上的掩码生成跟不上速度（GPUs getting faster, and mask generation on CPU cannot keep up with them）**：随着 GPU 硬件与底层推理内核不断提速，单步 Token 生成延迟持续降低；若 CPU 端语法解析与掩码构建过慢，将直接拖慢 GPU 吞吐，成为系统瓶颈。

---

### Slide 20 · 上下文无关文法与下推自动机（Context-free Grammar）

![Slide 20：上下文无关文法（CFG）、下推自动机（PDA）状态转移与输入匹配栈结构图](/assets/slides/lec22/slide-20.jpg)

为了描述带任意层级嵌套的结构化输出（如嵌套 JSON 数组与字符串），系统采用**上下文无关文法（Context-Free Grammar, CFG）**并将其编译为**下推自动机（Pushdown Automata, PDA）**，在每一步为 `Processed logits` 提供精确的合法 Token 掩码。幻灯片详细展示了以下示例：

- **上下文无关文法规则（`Context-free Grammar`）**：

```text
root ::= <array> | <str>

array ::=
  '[' (<str> | <array> ',')*
  <str> | <array> ']'

str ::= '"' [^"\]* '"'
```

- **合法接受字符串示例（`Example Accepted Strings`）**：
  - `"abc"`
  - `["abc", ["def", "ghi"]]`
  - `["func1",[["func2"],"func3"]]`
- **下推自动机（`Pushdown Automata`）**：将上述三条规则分别编译为带编号转移边 `[0]`–`[10]` 的状态机（`root`: 状态 `a` $\to$ `b`；`array`: 状态 `c` $\to$ `d` $\leftrightarrow$ `e` $\to$ `f` $\to$ `g`；`str`: 状态 `h` $\to$ `1` $\to$ `m`）。
- **输入前缀 `["a` 对应的匹配栈（`Matching Stack for Input ["a`）**：
  - 栈底 `[0]<array>`：正在展开边 `[0] <array>`；
  - 栈中 `[3]<str>`：正在展开边 `[3] <str>`；
  - **栈顶（`Stack Top`）`Node ①`**：当前正处于规则 `<str>` 的节点 1（Now at node 1 of rule `<str>`），等待匹配后续字符或结束引号 `"`。

---

### Slide 21 · XGrammar：高效灵活的语法引擎（XGrammar: Efficient and Flexible Grammar Engine）

![Slide 21：XGrammar 自适应 Token 掩码缓存与上下文无关/相关 Token 分层校验架构图](/assets/slides/lec22/slide-21.jpg)

针对 Slide 19 提出的三大系统挑战，**XGrammar** 提出了一套高效且灵活的受限解码语法引擎设计，其**核心洞察（Key insight）**如下：

- **上下文无关 Token（Context-independent tokens）**：词表中绝大多数 Token（**超过 99%**）的合法性可以**仅通过查看当前解析栈顶（only looking at top of the stack）提前确定（ahead of time）**，因此可以在预处理阶段预先计算：
  - 图中绿色区域：**上下文无关且接受（Context-independent (Accepted)）**，例如在字符串状态下直接合法的 `a`、`ab"`；
  - 图中红色区域：**上下文无关且拒绝（Context-independent (Rejected)）**，例如在当前节点下非法的 `\`、`\ab`；
  - 两者均属于**预处理阶段即可确定（Determined during preprocessing）**的掩码部分，存储在对应栈顶状态的**自适应 Token 掩码缓存（Adaptive Token Mask Cache）**中。
- **上下文相关 Token（Context-dependent tokens）**：对于剩下的极少数例外 Token（图中黄色区域，如 `"ab`、`a"b` 等跨越多层栈边界才能判定合法性的字符序列），系统仍在**运行时（at runtime）**进行检查，以确保对任意复杂 CFG 的完整语义覆盖（full coverage）。
- **运行时高效执行流程**：在解码每一步，引擎首先根据当前解析栈顶状态直接检索**预计算好的 Token 掩码（pre-computed token mask）**，随后仅对极少数上下文相关 Token 执行高效的运行时校验并合并更新掩码，从而将掩码生成延迟降至微秒级，与高速 GPU 推理流水线完美匹配。

---

### Slide 22 · 全讲总结（Outline）

![Slide 22：本讲结束回顾大纲——Image generation models 与 Language models](/assets/slides/lec22/slide-22.jpg)

本讲以课程大纲收尾，从系统与算法双重视角串联了预训练模型定制的两大核心方向：

| 预训练模型家族 | 核心定制技术 | 干预位置 | 典型代表工作 |
| :--- | :--- | :--- | :--- |
| **图像生成模型** | 跨模态条件嵌入（CLIP）、潜空间扩散、ControlNet 零卷积 | 条件输入 / 冻结主干 + 零初始化并行分支 | CLIP、LDM / Stable Diffusion、ControlNet |
| **大语言模型** | Prompt/Context、多模态视觉 Token 投影、LoRA 低秩适配、Logits 后处理与 CFG 受限解码 | 上下文 / 嵌入层 / 权重旁路 / Logits 掩码 | LoRA、MiniGPT-4、LLaVA、XGrammar |

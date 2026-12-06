本讲为 CMU 10-414/714（Fall 2026）第 22 讲，由 Tianqi Chen 主讲，主题为**预训练模型定制**（Customizing Pretrained models）。全讲围绕**图像生成模型**（CLIP 图文嵌入、条件扩散、潜空间扩散、ControlNet）与**语言模型**（推理链路可定制节点、LoRA 低秩适配、多模态嵌入映射、Logits 后处理与 XGrammar 结构化受限解码）两条主线，系统拆解如何在不从零重训的前提下，将大规模预训练基础模型高效适配至具体领域与任务。

---

## 课程导论与预训练范式（Slides 1–5）

### Slide 01 · 课程信息与本讲主题

![Slide 01：10-414/714 第 22 讲封面——Customizing Pretrained models](/assets/slides/lec22/slide-01.jpg)

- **课程编号与名称**：10-414/714 – Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Customizing Pretrained models（预训练模型的定制）
- **学期**：Fall 2026
- **授课教师**：Tianqi Chen（本讲主讲，this time）与 Tim Dettmers
- **所属院校**：Carnegie Mellon University（卡内基梅隆大学）

---

### Slide 02 · 课程大纲

![Slide 02：本讲内容大纲，包含图像生成模型与语言模型两部分](/assets/slides/lec22/slide-02.jpg)

**大纲**（Outline）：

1. **图像生成模型**（Image generation models）
2. **语言模型**（Language models）

---

### Slide 03 · 第一部分导引：图像生成模型

![Slide 03：大纲高亮第一部分——图像生成模型](/assets/slides/lec22/slide-03.jpg)

**大纲**（Outline）：本页高亮第一部分主题**图像生成模型**（Image generation models），同时将第二部分“Language models”置灰，标志课程正式进入预训练定制范式回顾与视觉生成定制部分。

---

### Slide 04 · 回顾：机器学习的构成要素

![Slide 04：机器学习三要素回顾——假设空间、损失函数与优化方法](/assets/slides/lec22/slide-04.jpg)

**回顾：机器学习的构成要素**（Recap: Element of Machine Learning）：

1. **假设空间**（The hypothesis class）：图示以一张在草地上衔球奔跑的小猎犬图像作为输入 $x$，经由多层卷积神经网络（蓝色特征图与红色局部感受野示意）映射输出预测向量 $h_\theta(x)$。
2. **损失函数**（The loss function）：以多分类 Softmax 交叉熵损失为例，度量预测向量 $h_\theta(x)$ 与真实类别标签 $y$ 之间的误差：

$$l\bigl(h_\theta(x), y\bigr) = -h_y(x) + \log \sum_{j=1}^{k} \exp\bigl(h_j(x)\bigr)$$

3. **优化方法**（An optimization method）：通过小批量随机梯度下降（Minibatch SGD）迭代更新模型参数 $\theta$：

$$\theta := \theta - \frac{\alpha}{B} \sum_{i=1}^{B} \nabla_\theta \ell\bigl(h_\theta(x^{(i)}), y^{(i)}\bigr)$$

其中 $\alpha$ 为学习率，$B$ 为批大小（batch size）。

---

### Slide 05 · 利用预训练模型

![Slide 05：分领域独立训练与利用大规模预训练再做领域定制的流程对比](/assets/slides/lec22/slide-05.jpg)

**利用预训练模型**（Making use of pretrained model）一页通过两组流程对比，引出从“单领域从零训练”向“大规模预训练 + 下游定制”的范式迁移：

- **分领域独立方法**（Per domain approach）：每个业务领域独立采集数据并从头训练专属模型（整条流水线被虚线框包裹，表示完全局限于单一领域）：

$$\text{领域 A 的数据（Data in Domain A）} \longrightarrow \text{领域 A 的模型（Model for Domain A）} \longrightarrow \text{领域 A 的预测（Prediction in domain A）}$$

- **利用预训练的方法**（Leveraging pretraining）：先基于通用大数据完成基础模型预训练，再在右侧虚线框标注的**领域/任务特定定制**（Domain/task specific customization）阶段完成适配与预测：

$$\text{大规模数据集（Big dataset）} \longrightarrow \text{预训练模型（Pretrained model）} \longrightarrow \underbrace{\text{微调/定制模型（Fine-tuned/customized model）} \longrightarrow \text{领域特定预测（Domain specific predictions）}}_{\text{领域/任务特定定制（Domain/task specific customization）}}$$

页底由此提出本讲的核心问题：**利用预训练模型有哪些典型方式？**（What are typical ways to leverage a pretrained model?）

---

## 第一部分：图像生成模型的定制（Slides 6–12）

### Slide 06 · CLIP：图像与文本嵌入

![Slide 06：CLIP 图文对比学习双塔架构与对齐目标矩阵](/assets/slides/lec22/slide-06.jpg)

> 参考文献：Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*

**CLIP：图像与文本嵌入**（CLIP: Image and Text Embedding）通过双塔编码器与对比对齐目标，将自然语言与视觉图像映射到同一个共享语义向量空间：

- **文本嵌入**（Text embeddings）：上方分支将成批文本描述（例如 `"Pepper the aussie pup"` 等）输入紫色**文本编码器**（Text Encoder），输出一组文本向量 $T_1, T_2, T_3, \dots, T_N$。
- **图像嵌入**（Image embeddings）：下方分支将对应成批图像（例如小狗照片）输入绿色**图像编码器**（Image Encoder），输出一组图像向量 $I_1, I_2, I_3, \dots, I_N$。
- **对齐目标**（Alignment objective）：计算所有文本向量与图像向量的两两点积，构成 $N \times N$ 相似度矩阵 $(I_i \cdot T_j)$。对比训练目标最大化主对角线上配对样本（$I_1 \cdot T_1, I_2 \cdot T_2, I_3 \cdot T_3, \dots, I_N \cdot T_N$，图中蓝色高亮单元）的内积相似度，同时压低非对角线上不配对图文对的相似度。
- **下游复用价值**：页右结论指出，**这些嵌入可用于众多下游任务**（These embeddings can be used in many downstream tasks），包括零样本图像分类、跨模态检索，以及作为条件信号驱动后续的文本到图像生成模型。

---

### Slide 07 · 回顾：扩散模型

![Slide 07：扩散模型逆向去噪生成过程与连续时间随机微分方程](/assets/slides/lec22/slide-07.jpg)

> 图源参考：https://cvpr2022-tutorial-diffusion-models.github.io/

**回顾：扩散模型**（Recap: Diffusion Model）：

- **图示说明**：上方展示了 7 帧由左至右逐渐加噪的猫咪图像，最左侧为真实数据分布 $q(x_0)$，最右侧为纯高斯噪声先验分布 $q(x_T)$；图像下方一条由右指向左的长箭头表示逆向去噪生成方向（从 $q(x_T)$ 逐步恢复至 $q(x_0)$）。
- **生成过程**（Generation process）：以连续时间逆向随机微分方程（Reverse SDE）刻画去噪轨迹：

$$dx_t = -\left[\frac{1}{2}\beta(t) x_t - \frac{\beta(t)\epsilon_\theta(x_t, t)}{\sigma_t}\right] dt + \sqrt{\beta(t)}\, dW_t$$

  - 图中箭头特别指向 $\epsilon_\theta(x_t, t)$ 所在项，标注为**噪声预测**（Noise prediction）——即以参数化神经网络根据当前含噪状态 $x_t$ 与时间步 $t$ 估计噪声。
  - $\beta(t)$ 为噪声调度函数，$\sigma_t$ 为对应时刻噪声标准差，$dW_t$ 为标准维纳过程增量。
- **定制问题引出**：页左下角发问——**如果我们希望根据输入文本来生成图像呢？**（What if we want to generate Image from input texts?）

---

### Slide 08 · 为生成过程添加控制条件

![Slide 08：在扩散模型噪声预测网络中引入条件嵌入 tau_theta(c)](/assets/slides/lec22/slide-08.jpg)

> 图源参考：https://cvpr2022-tutorial-diffusion-models.github.io/

**为生成过程添加控制条件**（Adding Control Condition to Generation）：

在 Slide 07 的无条件逆向生成框架基础上，只需将外部控制条件 $c$ 编码为条件向量 $\tau_\theta(c)$ 并输入噪声预测网络，即可得到条件化的**生成过程**（Generation process）：

$$dx_t = -\left[\frac{1}{2}\beta(t) x_t - \frac{\beta(t)\epsilon_\theta\bigl(x_t, \tau_\theta(c), t\bigr)}{\sigma_t}\right] dt + \sqrt{\beta(t)}\, dW_t$$

- **噪声预测**（Noise prediction）：条件去噪网络 $\epsilon_\theta\bigl(x_t, \tau_\theta(c), t\bigr)$ 同时接收当前含噪状态 $x_t$、条件嵌入 $\tau_\theta(c)$ 与时间步 $t$。
- **$\tau_\theta(c)$**：**额外条件的嵌入表示**（Embedding of extra condition）。
- **与 CLIP 的结合**：页右下角点明实践做法——**将 CLIP 嵌入用于文本输入！**（Use CLIP embedding for text input!）直接复用预训练 CLIP 文本编码器的语义表征来引导扩散采样，无需让扩散模型从零学习自然语言语义。

---

### Slide 09 · 潜在空间扩散模型

![Slide 09：潜在空间扩散模型架构——像素空间自编码器、潜空间去噪 U-Net 与多模态条件注入](/assets/slides/lec22/slide-09.jpg)

> 参考文献：Rombach et al., *"High-Resolution Image Synthesis with Latent Diffusion Models"*, CVPR 2022

**潜在空间扩散模型**（Latent Space Diffusion Models, LDM）通过将扩散过程从高维像素空间迁移到低维潜空间，大幅降低高分辨率图像生成的训练与推理代价。架构图分为三大模块与底部图例：

1. **像素空间**（Pixel Space，左侧粉色框）：
   - 感知压缩编码器 $\mathcal{E}$ 将输入图像 $x$ 映射为紧凑的潜表示 $z = \mathcal{E}(x)$；
   - 生成完成后，解码器 $\mathcal{D}$ 将去噪得到的潜表示 $z$ 重建为输出图像 $\tilde{x}$。
2. **潜在空间**（Latent Space，中部绿色框）：
   - 上方前向**扩散过程**（Diffusion Process）将 $z$ 逐步加噪至纯噪声潜变量 $z_T$；
   - 下方逆向过程以 $z_T$ 为起点，输入带虚线**跳跃连接**（skip connection）与 4 组 `Q / K V` 交叉注意力模块的**去噪 U-Net**（Denoising U-Net $\epsilon_\theta$），得到 $z_{T-1}$，随后经 $\times (T-1)$ 次**去噪步骤**（denoising step）迭代还原出 $z$。
3. **条件控制**（Conditioning，右侧灰色框）：
   - 支持**语义分割图**（Semantic Map）、**文本**（Text）、**表征向量**（Representations）与**图像**（Images）多种条件模态；
   - 条件经特定领域编码器 $\tau_\theta$ 映射后，由**开关**（switch）决定注入方式：既可通过 `Q`/`K`/`V` **交叉注意力**（crossattention）注入 U-Net 各中间层，也可直接通过**拼接**（concat）与潜变量 $z_T$ 及去噪步输入合并。
4. **底部图例**：依次标示了 `denoising step`（去噪步骤）、`crossattention`（`Q / K V` 交叉注意力）、`switch`（路由开关）、`skip connection`（虚线跳跃连接）以及 `concat`（通道拼接）。

---

### Slide 10 · ControlNet 架构与零卷积初始化

![Slide 10：ControlNet 模块改造前后对比与零卷积初始化机制](/assets/slides/lec22/slide-10.jpg)

> 参考文献：Lvmin Zhang, Anyi Rao, Maneesh Agrawala. *Adding Conditional Control to Text-to-Image Diffusion Models.*

**ControlNet**（幻灯片标题写为 Control Net）解决的核心问题是：如何在不破坏已有预训练扩散模型生成质量的前提下，接入额外的精细空间控制条件（如边缘图、骨架姿态等）。

- **（a）改造前**（Before）：输入特征 $x$ 经原始**神经网络模块**（`neural network block`）直接输出 $y$。
- **（b）改造后**（After）：
  - **锁定原模块**：原始主干权重完全冻结，标记为**锁定的神经网络模块**（`neural network block (locked)`，图中带挂锁图标），完整保留大规模预训练获得的通用先验。
  - **ControlNet 并行可训练分支**（蓝色虚线框）：
    1. 复制一份与原模块完全一致的权重作为**可训练副本**（`trainable copy`）；
    2. 额外条件 $c$ 先通过一个**零卷积层**（`zero convolution`，权重与偏置均初始化为 0 的 $1\times 1$ 卷积），与输入 $x$ 相加（`+`）后送入 `trainable copy`；
    3. `trainable copy` 的输出再经过第二个**零卷积层**（`zero convolution`），以残差相加（`+`）的方式并入锁定模块的输出，产生受控输出 $y_c$。
- **核心初始化性质**：页右注明——**初始化时等价于原始模型（得益于零权重卷积）**（Initialized as original model, due to zero weight convolution）。训练起点处，前后两个零卷积层输出恒为 0，ControlNet 旁路不会向冻结主干注入随机噪声，从而保证微调初期的数值稳定性并加快条件控制收敛。

---

### Slide 11 · 将 ControlNet 应用于 Stable Diffusion

![Slide 11：ControlNet 挂载到 Stable Diffusion U-Net 主干的完整架构图](/assets/slides/lec22/slide-11.jpg)

> 参考文献：Lvmin Zhang, Anyi Rao, Maneesh Agrawala. *Adding Conditional Control to Text-to-Image Diffusion Models.*

**将 ControlNet 应用于 Stable Diffusion**（Control Net applied to Stable Diffusion）在左侧保留 Slide 10 的单块对比图作为对照，在右侧展开了完整的 U-Net 系统集成架构：

- **（a）Stable Diffusion 主干（全部锁定）**：
  - 文本提示词 `Prompt` $c_t$ 与时间步 `Time` $t$ 分别送入锁定的 `Text Encoder` 与 `Time Encoder`；
  - 含噪潜变量 `Input` $z_t$ 依次流经 4 个尺度的锁定编码器块——`SD Encoder Block A (64×64)`（$\times 3$）、`SD Encoder Block B (32×32)`（$\times 3$）、`SD Encoder Block C (16×16)`（$\times 3$）、`SD Encoder Block D (8×8)`（$\times 3$）——以及 `SD Middle Block (8×8)`；
  - 随后经过对称的锁定解码器块 `SD Decoder Block D (8×8)`（$\times 3$）、`C (16×16)`（$\times 3$）、`B (32×32)`（$\times 3$）、`A (64×64)`（$\times 3$），结合编码器到解码器的原跳跃连接，最终输出预测噪声 `Output` $\epsilon_\theta(z_t, t, c_t, c_f)$。
- **（b）ControlNet 可训练分支（右侧蓝色虚线框）**：
  - 空间条件 `Condition` $c_f$ 经由顶部的 `zero convolution` 变换后与 `Input` $z_t$ 相加（`+`），同时接收 `Prompt&Time` 信息，输入由 U-Net 编码器与中间块复制而来的 5 组**可训练副本**（`trainable copy`）：`SD Encoder Block A (64×64)`（$\times 3$）、`B (32×32)`（$\times 3$）、`C (16×16)`（$\times 3$）、`D (8×8)`（$\times 3$）及 `SD Middle Block (8×8)`；
  - 中间块输出经 1 个 `zero convolution`、编码器 D/C/B/A 各组输出分别经 $\times 3$ 个 `zero convolution`，逐尺度残差注入到 Stable Diffusion 锁定解码器块 D、C、B、A 对应的跳跃连接通路中。

---

### Slide 12 · ControlNet 条件控制生成示例

![Slide 12：ControlNet 基于 Canny 边缘与人体姿态骨架的可控生成结果对比](/assets/slides/lec22/slide-12.jpg)

> 参考文献：Lvmin Zhang, Anyi Rao, Maneesh Agrawala. *Adding Conditional Control to Text-to-Image Diffusion Models.*

本页通过两组跨提示词实验展示 ControlNet 在冻结 Stable Diffusion 基座上实现的空间可控生成效果：

- **第一行：输入 Canny 边缘图**（`Input Canny edge`，一只站立雄鹿的边缘线稿）：
  - **默认提示**（`Default`，2 张图）：分别生成林间棕色梅花鹿与雪地白鹿，鹿角分叉、身体朝向与山坡轮廓均与输入 Canny 边缘高度贴合。
  - **奇幻风格提示**（`"masterpiece of fairy tale, giant deer, golden antlers"`，2 张图）：在锁定构图与轮廓的前提下，将画面风格转换为光影绚丽（含圆月背光）的金色鹿角童话巨鹿。
  - **场景融合提示**（`"..., quaint city Galic"`，1 张图）：将背景替换为古朴的加利克风格城市建筑群，同时保持前景雄鹿的几何姿态不变。
- **第二行：输入人体姿态**（`Input human pose`，彩色骨骼关键点图）：
  - **默认提示**（`Default`，2 张图）：分别生成身着灰色西装的留须男士与身着休闲衬衫的少年，双臂弯曲角度与站姿与骨架图一致。
  - **职业与场景提示**（`"chef in kitchen"`，2 张图）：生成两位位于不同厨房场景中的厨师，人物动作与构图严格遵循输入姿态。
  - **材质与主体替换提示**（`"Lincoln statue"`，1 张图）：将同一人体骨架转化为户外绿植前的金属林肯雕像。

---

## 第二部分：大语言模型的定制（Slides 13–17）

### Slide 13 · 第二部分导引：语言模型

![Slide 13：大纲高亮第二部分——语言模型](/assets/slides/lec22/slide-13.jpg)

**大纲**（Outline）：本页将第一部分“Image generation models”置灰，高亮第二部分**语言模型**（Language models），正式转向大语言模型（LLM）定制的系统约束与核心方法。

---

### Slide 14 · 大语言模型的参数规模挑战

![Slide 14：端侧 WebGPU 本地聊天演示与大语言模型交付定制变体的核心问题](/assets/slides/lec22/slide-14.jpg)

**大语言模型伴随着海量参数**（LLMs comes with a lot of parameters）：

- **左侧演示截图**：展示了一个在本地浏览器内通过 WebGPU 运行的 `Chat Demo` 界面，系统日志显示：
  - `[System Initialize] Initialize GPU device: WebGPU - Apple M1 Pro`
  - `[System Initialize] All initialization finished.`
  - 底部输入框预填提示词 `Briefly introduce Pittsburgh`（简要介绍匹兹堡）与 `Send` 按钮。
- **右侧核心系统问题**：**我们该如何交付面向特定领域的模型变体？**（How do we ship domain specific model variants?）

当基础模型本身已占用数 GB 至数十 GB 的存储与显存时，为每个领域单独保存、分发并加载一套全量微调权重在端侧与云端服务中均代价过高，因此必须寻找更轻量、可组合的定制机制。

---

### Slide 15 · 语言模型中的可定制组件

![Slide 15：大语言模型推理链路中的四个蓝色可定制组件示意图](/assets/slides/lec22/slide-15.jpg)

**语言模型：可定制的位置**（Language Models: Places that are Customizable）从数据流视角拆解了一个 LLM 的推理过程，并以蓝色文字标出全部四个可干预节点：

```text
  prompts/context ──▶ token embeddings ──▶ [ LLM (weights) ] ──▶ logits ──▶ outputs ...
  （提示词/上下文）     （Token 嵌入）         （模型权重）       （对数几率）  （生成输出）
```

1. **提示词与上下文**（`prompts/context`）：位于输入序列下方括号标注处，可通过提示词工程、少样本上下文学习或检索增强来动态定制模型行为。
2. **Token 嵌入**（`token embeddings`）：位于输入 Token 方框序列左侧，可在连续嵌入空间直接注入可学习前缀或跨模态特征向量。
3. **模型权重**（`weights`）：位于 `LLM` 主体右侧方框，可通过微调或低秩适配器调整内部参数变换。
4. **输出对数几率**（`logits`）：位于 `LLM` 输出端上方方框，在采样生成 `outputs ...` 之前对词表分数进行后处理干预。

页右给出核心结论：**图中每一个着色组件都可以被定制或后处理**（Each colored components can be customized/post-processed）。

---

### Slide 16 · LoRA：低秩适配

![Slide 16：LoRA 低秩适配结构图——冻结预训练权重 W 与并行低秩矩阵 A、B](/assets/slides/lec22/slide-16.jpg)

> 参考文献：Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*

**LoRA：低秩适配**（LoRA: Low-Rank Adaptation）是针对模型**权重**（`weights`）层面的代表性参数高效微调方法：

- **结构图解析**：输入 $X$ 同时进入两条并行支路，最终在输出端逐元素相加（`+`）得到输出 $Y$：
  - **上方主支路**：原始**预训练权重**（`pretrained` $W$），在定制训练期间保持完全冻结；
  - **下方低秩旁路**：由绿色沙漏状的两个低秩矩阵 $A$（降维投影）与 $B$（升维还原）串联构成，其前向计算等价于：

$$Y = WX + BAX$$

- **幻灯片要点**：
  - **固定预训练权重**（Fix pretrained weight）：基础模型权重 $W$ 无需更新梯度或保存副本，多个下游任务可共享同一份基座权重；
  - **$A$ 和 $B$ 为低秩矩阵**（A and B are low rank matrices）：只需训练、存储与分发体积极小的低秩增量矩阵 $(A, B)$，即可高效交付大量领域定制变体；
  - **跨模型通用性**：页底强调——**同样适用于扩散模型**（Also applies to diffusion models），在图像生成模型的风格与概念定制中同样广泛使用。

---

### Slide 17 · 多模态与嵌入映射

![Slide 17：多模态视觉 Token 嵌入映射架构与 LLaVA 极限熨烫视觉理解示例](/assets/slides/lec22/slide-17.jpg)

> 参考文献：
> - Liu and Li et al., *Visual Instruction Tuning: LLaVA (Large Language-and-Vision Assistant) built towards GPT-4V level capabilities*
> - Zhu and Chen et al., *MiniGPT-4: Enhancing Vision-language Understanding with Advanced Large Language Models*

**多模态与嵌入映射**（Multi-Modality and Embedding Mapping）展示了针对 `token embeddings` 节点的典型定制方式——将纯文本 LLM 扩展为视觉-语言多模态模型：

- **左侧架构图**：
  - 输入图像（`image`）经由**图像编码器**（`Image encoder`）及映射层编码为一组与语言模型词嵌入维度一致的向量，即**作为嵌入的“视觉 Token”**（`"visual tokens" as embeddings`，图中左侧 3 个方框）；
  - 这些视觉 Token 嵌入与常规**文本嵌入**（`Text embeddings`，图中右侧 3 个方框）拼接为统一的 `token embeddings` 序列，直接输入 `LLM` 完成跨模态理解与生成。
- **右侧视觉输入示例**（`Visual input example, Extreme Ironing:`）：
  - **图像内容**：城市街道上，一名身着黄色上衣的男子站在黄色旅行车/面包车尾部的便携熨衣板前熨衣服，旁边驶过一辆黄色出租车。
  - **用户提问**（`User`）：“这张图片有什么不寻常的地方？”（*What is unusual about this image?*）
  - **LLaVA 完整回答**（`LLaVA`）：“这张图片不寻常之处在于，一名男子正在一辆小型货车或面包车的车尾熨衣服。这并不是进行这项活动的典型场所，因为人们通常会在家里等更静止、安全的地点使用常规熨衣板来熨衣服。图中展示的场景显得奇特，因为它涉及架设在车辆上的临时熨衣装置，这既不安全又非常规。此外，目前也不清楚该男子如何在如此不稳定的环境中保持平衡与稳定地熨衣服。”

---

## 第三部分：Logits 后处理与结构化受限解码（Slides 18–22）

### Slide 18 · Logits 后处理

![Slide 18：LLM 解码阶段将原始 logits 加工为 Processed logits 的流程示意图](/assets/slides/lec22/slide-18.jpg)

**Logits 后处理**（Postprocessing Logits）直接作用于解码器输出的词表分数（右图展示 `LLM` $\to$ `logits` $\to$ `Processed logits` 的后处理环节），无需修改模型权重即可改变生成分布：

- **添加重复惩罚**（Adding penalties for repetitions）：压低上下文中已出现 Token 的 Logits 分数，缓解自回归生成中的重复循环问题。
- **强制输出遵循特定语法，例如 JSON**（Forcing output to follow a grammar, e.g. JSON）：在每一步解码中，屏蔽所有违反当前语法状态的非法候选 Token，确保输出严格满足结构化格式要求。

---

### Slide 19 · 通过受限解码生成结构化输出

![Slide 19：JSON Schema 受限解码逐 Token 掩码过滤示例与三大系统挑战](/assets/slides/lec22/slide-19.jpg)

**通过受限解码生成结构化输出**（Generating Structured Outputs via Constraint Decoding）：

- **左侧受限解码流程示例**：
  - **JSON 模式定义**（`JSON Schema`）：

```python
class Task(BaseModel):
    done: bool
    name: str
    steps: List[int]
```

  - **合法 JSON 输出示例**（`Example Valid JSONs`）：

```json
{
  "done": true,
  "name": "Clean kitchen",
  "steps": [1, 2, 3, 4]
}
```

```json
{
  "done": false,
  "name": "Presentation",
  "steps": [1, 2]
}
```

  - **带掩码的逐 Token 解码**（`LLM Decoding w/ mask`）：
    1. 当当前 `LLM Output` 前缀为 `{\n  "done":` 时，语法引擎生成的 `Token Mask` 放行 `true`（✓）、`false`（✓），同时拒绝 `apple`（✗）、`task`（✗）；
    2. 采样得到 `true` 后，前缀更新为 `{\n  "done": true`，下一步的 `Token Mask` 放行 `,`（✓）、`,\n`（✓），同时拒绝 `.`（✗）、`abcd`（✗），如此循环（`...`）直至输出完整闭合。
- **右侧系统挑战**（`Challenges`）：
  1. **庞大的词表规模**（Large vocabulary size）：现代大语言模型词表动辄数万至十余万个 Token，每步解码全量校验每个 Token 是否合法的计算代价极高；
  2. **复杂语法对应的无限可能语法状态**（Infinite possible grammar state for complex grammars）：支持任意层级嵌套的结构化语法无法像有限正则那样将所有解析状态完全静态枚举；
  3. **GPU 速度越来越快，而 CPU 上的掩码生成跟不上其速度**（GPUs getting faster, and mask generation on CPU cannot keep up with them）：当 GPU 单步前向延迟不断缩短时，串行运行在 CPU 端的语法掩码构建会成为整个推理流水线的显著瓶颈。

---

### Slide 20 · 上下文无关文法与下推自动机

![Slide 20：上下文无关文法规则、下推自动机状态转移图与输入前缀匹配栈](/assets/slides/lec22/slide-20.jpg)

**上下文无关文法**（Context-free Grammar）一页用两条虚线将右侧的 `Processed logits` 展开，展示了如何借助**上下文无关文法**（CFG）与**下推自动机**（Pushdown Automata, PDA）精确追踪嵌套结构化输出的解析状态：

- **上下文无关文法规则**（`Context-free Grammar`）：

```text
root ::= <array> | <str>

array ::=
  '[' (<str> | <array> ',')*
  <str> | <array> ']'

str ::= '"' [^"\]* '"'
```

- **合法接受字符串示例**（`Example Accepted Strings`）：
  - `"abc"`
  - `["abc", ["def", "ghi"]]`
  - `["func1",[["func2"],"func3"]]`
- **下推自动机状态转移**（`Pushdown Automata`）：三条文法规则分别编译为带编号转移边 `[0]`–`[10]` 的子状态机（双圆圈表示接受态）：
  - `root`：初始节点 `a` 经边 `[0] Array` 或 `[1] <str>` 转移至接受态 `b`；
  - `array`：节点 `c` 经 `[2] '['` 至 `d`；`d` 可经 `[3] <str>` 或 `[4] <array>` 至 `e` 再经 `','` 回到 `d`（循环匹配前置元素）；也可由 `d` 经 `[5] <str>` 或 `[6] <array>` 至 `f`，再经 `[7] ']'` 至接受态 `g`；
  - `str`：节点 `h` 经 `[8] '"'` 至节点 `1`（在 `1` 上通过自环边 `[9] [^"\]` 匹配非引号与非反斜杠字符），最终经 `[10] '"'` 至接受态 `m`。
- **输入 `["a` 对应的匹配栈**（`Matching Stack for Input ["a`）：
  - 栈底 `[0]<array>` $\cdots\to$ 正在展开边 `[0] <array>`（Expanding edge `[0] <array>`）；
  - 栈中 `[3]<str>` $\cdots\to$ 正在展开边 `[3] <str>`（Expanding edge `[3] <str>`）；
  - **栈顶**（`Stack Top`）`Node 1` $\cdots\to$ 当前位于规则 `<str>` 的节点 1（Now at node 1 of rule `<str>`）。

---

### Slide 21 · XGrammar：高效灵活的语法引擎

![Slide 21：XGrammar 核心洞察与自适应 Token 掩码缓存的分层判定架构](/assets/slides/lec22/slide-21.jpg)

**XGrammar：高效灵活的语法引擎**（XGrammar: Efficient and Flexible Grammar Engine）针对 Slide 19 的 CPU 掩码生成瓶颈提出分层预计算方案：

- **核心洞察**（Key insight）：
  - **上下文无关 Token**（Context-independent tokens）：绝大多数 Token（**超过 99%**）的合法性可以**仅通过查看栈顶状态提前确定**（can be determined ahead of time by only looking at top of the stack）。
  - **上下文相关 Token**（Context-dependent tokens）：对于其余少数例外 Token，系统仍在运行时检查以确保完整的语法覆盖（we still check outlier tokens at runtime to ensure full coverage）。
  - **运行时两阶段查表与校验**：在运行时，引擎首先根据当前解析状态直接读取预计算好的 Token 掩码，再高效检查极少数上下文相关 Token（At runtime, we first retrieve the pre-computed token mask from the parsing state, then check the context-dependent tokens efficiently）。
- **右侧自适应 Token 掩码缓存架构解析**：
  - 以**栈顶**（`Stack Top`）节点 `1`（即 `<str>` 内部状态）为例，对应的**自适应 Token 掩码缓存**（`Adaptive Token Mask Cache`）覆盖整个**词表**（`Vocabulary`），将全部 Token 划分为三类：
    1. **绿色——上下文无关且接受**（`Context-independent (Accepted)`）：如 `a`、`ab"`。其中 `a` 停留在节点 `1` 内，`ab"` 恰好闭合当前 `<str>` 规则到达接受态 `m` 而未越过规则边界，因此无需查看栈下层上下文即可直接判定合法；
    2. **红色——上下文无关且拒绝**（`Context-independent (Rejected)`）：如 `\`、`\ab`，在节点 `1` 处即违反字符集约束 `[^"\]`，可直接判定非法；
       - 上述绿、红两类合占词表 99% 以上，均**在预处理阶段确定**（`Determined during preprocessing`）并缓存；
    3. **黄色——上下文相关**（`Context-dependent`）：如 `"ab`、`a"b` 等跨过结束引号 `"` 的多字符 Token，引号之后的字符（`ab` 或 `b`）是否合法取决于调用栈下层父规则对 `<str>` 后续字符的要求，因此仅对这部分极少数例外 Token **在运行时确定**（`Determined at runtime`）。

---

### Slide 22 · 全讲回顾

![Slide 22：本讲结束大纲回顾——图像生成模型与语言模型](/assets/slides/lec22/slide-22.jpg)

**大纲**（Outline）：

1. **图像生成模型**（Image generation models）
2. **语言模型**（Language models）

本讲系统梳理了两大类大规模预训练模型的定制路径与关键技术对照：

| 预训练模型类别 | 核心定制方法 | 系统干预位置 | 典型代表工作 |
| :--- | :--- | :--- | :--- |
| **图像生成模型** | 图文联合嵌入、条件去噪、潜空间扩散、零卷积并行控制分支 | 条件嵌入 / 潜空间 U-Net / 冻结主干 + 可训练副本 | CLIP、LDM（Stable Diffusion）、ControlNet |
| **大语言模型** | 上下文提示、视觉 Token 嵌入映射、LoRA 低秩旁路、Logits 后处理与 CFG 受限解码 | `prompts/context`、`token embeddings`、`weights`、`logits` | LoRA、MiniGPT-4、LLaVA、XGrammar |

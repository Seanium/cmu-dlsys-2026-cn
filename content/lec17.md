本讲（CMU 10-414 / 10-714，主讲人 Tim Dettmers）系统讲授 **Transformers 与自注意力机制**（Transformers and Attention）。内容从时间序列预测的两种基本范式（循环隐状态与直接预测）切入，完整推导自注意力算子、Transformer 模块、位置编码与因果掩码，结合卷积视角阐释注意力与多头机制的直觉，进而剖析大语言模型在参数规模跨过临界点后涌现的 $6\sigma$ **离群特征**（Emergent Outliers）如何充当跨层临时存储与信息擦除总线，最后概括 Transformer 向视觉与图结构等非时序模态迁移时的共性系统挑战。

---

## 一、课程引入与大纲

### Slide 01 · 课程标题：Transformers 与注意力机制

![Slide 01：Deep Learning Systems - Transformers and Attention](/assets/slides/lec17/slide-01.jpg)

- **课程名称**：《深度学习系统：算法与实现》（*Deep Learning Systems: Algorithms and Implementation*）
- **本讲主题**：Transformers 与注意力机制（*Transformers and Attention*）
- **授课教师**：Tim Dettmers（本讲主讲）与 Tianqi Chen，卡内基梅隆大学（Carnegie Mellon University）

### Slide 02 · 课程大纲总览

![Slide 02：课程大纲总览](/assets/slides/lec17/slide-02.jpg)

本讲大纲（**Outline**）包含以下三个部分：

1. **时间序列建模的两种方法**（The two approaches to time series modeling）
2. **自注意力机制与 Transformer**（Self-attention and Transformers）
3. **超越时间序列的 Transformer**（Transformers beyond time series，非常简略）

### Slide 03 · 第一部分导览：时间序列建模的两种方法

![Slide 03：第一部分导览——时间序列建模的两种方法](/assets/slides/lec17/slide-03.jpg)

大纲高亮进入第一部分：**时间序列建模的两种方法**（The two approaches to time series modeling）。本节先抽象出序列预测的统一数学定义，再对比循环隐状态模型与直接预测模型在计算路径、记忆容量和工程并行度上的权衡。

---

## 二、时间序列建模的两种范式

### Slide 04 · 时间序列预测的形式化定义

![Slide 04：时间序列预测的形式化定义](/assets/slides/lec17/slide-04.jpg)

回顾前序课程中的基础时间序列预测任务（*Let's recall our basic time series prediction task from the previous lectures*）：上方序列流图展示输入序列 $x_1 \to x_2 \to x_3 \to \dots$ 沿时间步依次推进，并在每个时间步 $t$ 垂直输出对应预测 $y_1, y_2, y_3, \dots$。

从更本质的角度来看，时间序列预测即预测如下映射（*More fundamentally, a time series prediction task is the task of predicting*）：

$$
y_{1:T} = f_\theta(x_{1:T})
$$

其核心约束在于**因果性**（Causality）：时刻 $t$ 的输出 $y_t$ **只能依赖于截至该时刻的输入 $x_{1:t}$**（*where $y_t$ can depend only on $x_{1:t}$*），而不得访问任何未来输入 $x_{t+1:T}$。

实现这一因果映射存在多种方法，它们**既可以依赖，也可以完全不依赖**循环神经网络（RNN）的隐状态表示（*There are multiple methods for doing so, which may or may not involve the latent state representation of RNNs*）。

### Slide 05 · 范式一：RNN 的“隐状态”方法

![Slide 05：范式一——RNN 的隐状态方法](/assets/slides/lec17/slide-05.jpg)

此前已介绍过 RNN 处理时间序列的思路：维护一个**隐状态**（latent state）$h_t$，用以总结截至当前时刻的**全部**历史信息（*We have already seen the RNN approach to time series: maintain "latent state" $h_t$ that summarizes all information up until that point*）。

右侧展开计算图展示了标准 RNN 的前向递推结构：初始隐状态 $h_0$ 沿横向依次结合输入 $x_1, x_2, x_3, \dots$ 更新为 $h_1, h_2, h_3, \dots$，并由每一步的隐状态向上输出预测 $y_1, y_2, y_3, \dots$。

- **优点**（Pros）：理论上具备“无限长”的历史记忆能力，且表示形式紧凑（*Potentially "infinite" history, compact representation*）。
- **缺点**（Cons）：历史输入与当前时刻之间存在漫长的“计算路径” $\Longrightarrow$ 引发**梯度消失 / 梯度爆炸**，导致长程依赖难以学习（*Long "compute path" between history and current time $\Longrightarrow$ vanishing / exploding gradients, hard to learn*）。

### Slide 06 · 范式二：“直接预测”方法

![Slide 06：范式二——直接预测方法](/assets/slides/lec17/slide-06.jpg)

与之相对，我们也可以**直接**预测每个时刻的输出 $y_t$（*In contrast, can also directly predict output $y_t$*）：

$$
y_t = f_\theta(x_{1:t})
$$

这只需要构造一个能够对不同长度输入进行预测的函数 $f_\theta$（*just need a function that can make predictions of differently-sized inputs*）。右侧嵌套框示意图直观刻画了各时间步的因果依赖范围：

- $y_1$ 直接从 $x_1$ 预测；
- $y_2$ 从蓝色区域包裹的 $\{x_1, x_2\}$ 预测；
- $y_3$ 从绿色区域包裹的 $\{x_1, x_2, x_3\}$ 预测；
- $y_4$ 从橙色区域包裹的 $\{x_1, x_2, x_3, x_4\}$ 预测。

- **优点**（Pros）：通常能够以**更短的计算路径**将历史信息直接映射到当前状态（*Often can map from past to current state with shorter compute path*）。
- **缺点**（Cons）：不存在紧凑的定长状态表示，且在实践中只能处理**有限长度的历史窗口**（*No compact state representation, finite history in practice*）。

### Slide 07 · 用 CNN 实现直接预测：时序卷积网络（TCN）

![Slide 07：用 CNN 实现直接预测——时序卷积网络（TCN）](/assets/slides/lec17/slide-07.jpg)

定义函数 $f_\theta$ 最直接的方式之一是使用（全）卷积网络，亦称**时序卷积网络**（*One of the most straightforward ways to specify the function $f_\theta$: (fully) convolutional networks, a.k.a. temporal convolutional networks (TCNs)*）。

其核心约束在于卷积必须满足**因果性**（*The main constraint is that the convolutions be causal*）：第 $i+1$ 层在时刻 $t$ 的激活 $z_t^{(i+1)}$ 只能依赖于第 $i$ 层过去 $k$ 步窗口内的激活 $z_{t-k:t}^{(i)}$：

$$
z_t^{(i+1)} \text{ 仅依赖于 } z_{t-k:t}^{(i)}
$$

右侧多层网格图展示了卷积核宽度为 2 的因果一维卷积结构：底层输入 $x_1, \dots, x_5$ 经由竖直向上与向右上倾斜的箭头逐层汇聚至 $z^{(1)}_{1:5}$、$z^{(2)}_{1:5}$ 以及更高隐藏层，最终生成顶部输出 $y_1, \dots, y_5$（注：原幻灯片最右上角节点存在轻微印刷笔误，重复标注为 $y_4$，对应第 5 个时间步的输出 $y_5$）。没有任何箭头指向左侧，从而严格阻断未来信息泄漏。

该方法在实践中已有诸多成功应用，例如用于语音波形生成的 **WaveNet**（van den Oord et al., 2016）（*Many successful applications: e.g. WaveNet for speech generation (van den Oord et al., 2016)*）。

### Slide 08 · CNN 在密集预测中的挑战

![Slide 08：CNN 在密集预测中的挑战](/assets/slides/lec17/slide-08.jpg)

尽管结构简洁，CNN 在时间序列预测中存在一个显著缺陷：单层卷积的**感受野**（*receptive field*）通常相对较小 $\Longrightarrow$ 必须堆叠很深的网络，才能真正将较远的历史信息纳入计算（*Despite their simplicity, CNNs have a notable disadvantage for time series prediction: the receptive field of each convolution is usually relatively small $\Longrightarrow$ need deep networks to actually incorporate past information*）。

幻灯片列出了三种潜在改进方向及其对应代价（*Potential solutions*）：

- **增大卷积核尺寸**（Increase kernel size）：会同步增加网络参数量（*also increases the parameters of the network*）。
- **引入池化层**（Pooling layers）：不太适用于需要预测完整序列 $y_{1:T}$ 的**密集预测**任务（*not as well suited to dense prediction, where we want to predict all of $y_{1:T}$*），因为下采样会破坏逐时间步分辨率。
- **空洞卷积**（Dilated convolutions）：在采样时会“跳过”部分历史状态或输入（*"Skips over" some past state / inputs*）。

---

## 三、自注意力机制与 Transformer 架构

### Slide 09 · 第二部分导览：自注意力机制与 Transformer

![Slide 09：第二部分导览——自注意力机制与 Transformer](/assets/slides/lec17/slide-09.jpg)

大纲高亮进入第二部分：**自注意力机制与 Transformer**（Self-attention and Transformers）。本节从广义注意力概念出发，严格定义缩放点积自注意力、Transformer 模块、位置编码与因果掩码。

### Slide 10 · 深度学习中的“注意力”机制

![Slide 10：深度学习中的注意力机制](/assets/slides/lec17/slide-10.jpg)

在深度网络中，**注意力**（Attention）泛指任何对各个状态**先加权再组合**的机制（*"Attention" in deep networks generally refers to any mechanism where individual states are weighted and then combined*）：

$$
\begin{aligned}
z_t &= \theta^T h_t^{(k)} \\
w &= \mathrm{softmax}(z) \\
\bar{h} &= \sum_{t=1}^{T} w_t h_t^{(k)}
\end{aligned}
$$

该机制最早用于 RNN 中：当模型希望以比“仅仅查看最后一个时间步隐状态”更通用的方式整合所有时间步的隐状态时，便通过可学习打分向量 $\theta$ 对顶层隐状态 $h_t^{(k)}$ 计算归一化权重 $w_t$ 并加权求和（*Used originally in RNNs when one wanted to combine latent states over all times in a more general manner than "just" looking at the last state*）。

右侧计算图展示了一个 $k$ 层堆叠的 RNN：输入 $x_1, x_2, x_3$ 经由底层 $h^{(1)}_t$ 逐层传递至顶层 $h^{(k)}_t$，各步顶层隐状态既生成对应权重 $w_1, w_2, w_3$，又与权重一起通过绿色箭头汇总至右上角绿色节点 $\bar{h}$。

### Slide 11 · 自注意力算子的数学定义

![Slide 11：自注意力算子的数学定义](/assets/slides/lec17/slide-11.jpg)

**自注意力**（Self-attention）是一种特定形式的注意力机制（*Self-attention refers to a particular form of attention mechanism*）。

给定三个输入矩阵 $K, Q, V \in \mathbb{R}^{T \times d}$——分别称为“键”（keys）、“查询”（queries）和“值”（values），作者幽默地将其吐槽为“深度学习中语义最缺乏实质含义的命名之一”（*in one of the least-meaningful semantic designations we have in deep learning*）——将各时间步的向量按行堆叠：

$$
K = \begin{bmatrix} — & k_1^\top & — \\ — & k_2^\top & — \\ & \vdots & \\ — & k_T^\top & — \end{bmatrix}, \qquad
Q = \begin{bmatrix} — & q_1^\top & — \\ — & q_2^\top & — \\ & \vdots & \\ — & q_T^\top & — \end{bmatrix}, \qquad
V = \begin{bmatrix} — & v_1^\top & — \\ — & v_2^\top & — \\ & \vdots & \\ — & v_T^\top & — \end{bmatrix}
$$

则**自注意力算子**定义为（*we define the self attention operation as*）：

$$
\mathrm{SelfAttention}(K, Q, V) = \mathrm{softmax}\left(\frac{KQ^T}{d^{1/2}}\right) V
$$

（注：本课程沿用 $\mathrm{softmax}(KQ^T / d^{1/2}) V$ 记号，与 Vaswani et al. 2017 的 $QK^T$ 仅在 $K, Q$ 角色命名上互换，代数本质完全等价；除以 $d^{1/2}$ 用于在特征维度 $d$ 增大时稳定点积方差，防止 softmax 梯度饱和。）

### Slide 12 · 从卷积视角理解自注意力：特征检测器与分组卷积

![Slide 12：从卷积视角理解自注意力——特征检测器与分组卷积](/assets/slides/lec17/slide-12.jpg)

本页借助经典卷积神经网络的两个核心概念，为自注意力与多头机制建立直观解释（*Interpretation of self-attention: insights from convolution*）：

1. **左图：特征检测器**（Feature detectors）
   - 展示三幅灰度图：经过零填充的输入图像（`Padded input`，乔治·华盛顿肖像）、经过零填充的局部卷积核（`Padded kernel`，截取的眼部纹理模板）以及二维互相关输出（`Cross-correlated result`，在原图眼睛对应的精确坐标处产生最亮的白色响应峰值）。
   - **与自注意力的类比**：卷积通过固定模板与输入做内积来定位特征出现的位置；而自注意力中的 $k_i^\top q_j$ 内积同样充当特征检测器，只不过用于匹配的“核模板”并非训练后冻结的静态参数，而是由当前上下文动态生成的查询 / 键向量，能够在全局任意位置间检索相关特征。
   - 底部来源链接：`https://timdettmers.com/2015/03/26/convolution-deep-learning/`

2. **右图：分组卷积**（Grouped convolution）
   - 引用 AlexNet 原论文 *ImageNet Classification with Deep Convolutional Neural Networks*（Krizhevsky et al.）中的 Figure 3：展示在 $224 \times 224 \times 3$ 输入图像上由第一层卷积学到的 96 个尺寸为 $11 \times 11 \times 3$ 的卷积核（*Figure 3: 96 convolutional kernels of size $11 \times 11 \times 3$ learned by the first convolutional layer on the $224 \times 224 \times 3$ input images. The top 48 kernels were learned on GPU 1 while the bottom 48 kernels were learned on GPU 2. See Section 6.1 for details.*）。
   - 图中可清晰观察到天然的功能分化：上方在 GPU 1 学到的 48 个卷积核高度专注于无色高频方向 / 边缘纹理，而下方在 GPU 2 学到的 48 个卷积核则专注于色彩块与低频模式。
   - **与自注意力的类比**：将通道划分为独立子空间的分组卷积会促使不同组自发分化为互补的特化特征检测器；Transformer 中的**多头自注意力**（Multi-Head Self-Attention）遵循相同机制——将 $d$ 维表示拆分为多个低维头并行计算注意力，使各注意力头分别专精于局部句法、远距指代或位置偏移等不同关系模式。

### Slide 13 · 自注意力的细节与核心性质

![Slide 13：自注意力的细节与核心性质](/assets/slides/lec17/slide-13.jpg)

进一步拆解核心公式：

$$
\mathrm{softmax}\left(\frac{KQ^T}{d^{1/2}}\right) V
$$

图中红色标注指出两个关键结构细节：
- $\mathrm{softmax}$ **按行施加**（Applied rowwise），保证每一行对应时刻对所有位置的注意力权重之和为 1；
- 括号内的 $KQ^T / d^{1/2}$ 构成一个 $T \times T$ 的“权重”矩阵（$T \times T$ "weight" matrix）。

幻灯片总结了自注意力的三条核心性质（*Properties of self-attention*）：

1. **置换等变性**：对 $K, Q, V$ 矩阵的行置换保持不变，更严格地说满足**置换等变**（*Invariant (really, equivariant) to permutations of the $K, Q, V$ matrices*）。即若对输入序列的时间步重新排列，输出序列也会按完全相同的置换重排，算子本身不包含任何顺序先验。
2. **全时域全局交互**：允许任意时刻的 $k_t, q_t, v_t$ 在**所有时间步**之间直接产生相互影响（*Allows influence between $k_t, q_t, v_t$ over all times*），任意两位置间计算路径长度恒为 $O(1)$，彻底突破 CNN 局部感受野瓶颈。
3. **二次复杂度瓶颈**：幻灯片标注开销为 $O(T^2 + Td)$，且由于非线性 $\mathrm{softmax}$ 作用在完整的 $T \times T$ 矩阵上，无法轻易化简（*Compute cost is $O(T^2 + Td)$ (cannot be easily reduced due to nonlinearity applied to full $T \times T$ matrix)*）。

（注：更精确地，显式物化注意力矩阵的**显存复杂度**为 $O(T^2 + Td)$，而矩阵乘法 $KQ^T$ 与加权求和的**浮点计算量**为 $O(T^2 d)$。若没有中间的逐行非线性 $\mathrm{softmax}$，则可通过结合律改写为 $K(Q^T V)$ 将复杂度降至 $O(Td^2)$；正是 $\mathrm{softmax}$ 阻断了结合律重排。）

### Slide 14 · Transformer 模块（Transformer Block）

![Slide 14：Transformer 模块数学定义与结构流图](/assets/slides/lec17/slide-14.jpg)

更详细地，单个 **Transformer 模块**（Transformer block）具有如下形式（*In more detail, the Transformer block has the following form*）：

$$
\begin{aligned}
\tilde{Z} &:= \mathrm{SelfAttention}(Z^{(i)} W_K, Z^{(i)} W_Q, Z^{(i)} W_V) \\
&= \mathrm{softmax}\left(\frac{Z^{(i)} W_K W_V^T Z^{(i)^T}}{d^{1/2}}\right) Z^{(i)} W_V \\
\tilde{Z} &:= \mathrm{LayerNorm}(Z^{(i)} + \tilde{Z}) \\
Z^{(i+1)} &:= \mathrm{LayerNorm}\left(\mathrm{ReLU}(\tilde{Z} W_1) W_2 + \tilde{Z}\right)
\end{aligned}
$$

（注：原幻灯片第二行展开式分子中的 $W_V^T$ 为排版笔误，对照第一行参数表，此处应为查询投影矩阵转置 $W_Q^T$，即 $Z^{(i)} W_K W_Q^T Z^{(i)^T}$。）

页面底部给出极具工程洞察的点评：公式表面略显繁复，但实质上仅仅是“**自注意力层，紧接两层带 ReLU 激活的线性前馈网络**”，并辅以若干位置相对经验化的残差连接与归一化层——在实际架构演化中，残差与归一化的精确安放位置经常会被调整（*A bit complex, but really just self-attention, followed by a linear layer + ReLU, with residual connections and normalization thrown in somewhat arbitrarily (and precisely where these go are often adjusted)*，例如 Post-LN 与现代 LLM 普遍采用的 Pre-LN 差异）。

右侧自底向上的结构流图展示了标准 Post-LN 模块的数据流：
1. `Input` 兵分两路：主干进入虚线框 `Self-attention`，分别投影为 `Q`、`K`、`V`，经 `Multiply`（缩放点积）、`Softmax`、再与 `V` 做 `Multiply`；残差支路直接绕过虚线框汇入其上方。
2. 汇合后经过第一层 `Normalize`（LayerNorm）。
3. 随后进入 `Feed Forward`（两层全连接 + ReLU）及其并联的残差连接，再经第二层 `Normalize` 输出 `Output`。

### Slide 15 · 用于时间序列的 Transformer 堆叠架构

![Slide 15：用于时间序列的 Transformer 堆叠架构](/assets/slides/lec17/slide-15.jpg)

Transformer 架构通过串联一系列注意力机制与前馈层来处理时间序列（*The Transformer architecture uses a series of attention mechanisms (and feedforward layers) to process a time series*）：

$$
Z^{(i+1)} = \mathrm{Transformer}(Z^{(i)})
$$

（幻灯片括号注有 *described in detail on next slide*，因本讲重新调整了页面顺序，该模块的完整展开定义已前置到上一页 Slide 14。）

关键系统优势在于：**所有时间步**（在实践中指给定上下文切片窗口内的所有位置）**均以并行方式同步处理**，完全避免了 RNN 所需的逐时间步串行递推（*All time steps (in practice, within a given time slice) are processed in parallel, avoids the need for sequential processing as in RNNs*）。

右侧堆叠架构图展示了张量级的并行前向流：完整序列输入矩阵 $X = [x_1, x_2, x_3, \dots, x_T]$ 整体作为一个块送入，经由 $Z^{(1)} = [z_1^{(1)}, \dots, z_T^{(1)}]$、$Z^{(2)} = [z_1^{(2)}, \dots, z_T^{(2)}]$ 逐层向上整体变换，最终一步输出完整序列 $Y = [y_1, y_2, y_3, \dots, y_T]$。

### Slide 16 · 位置编码（Positional Encodings）

![Slide 16：位置编码](/assets/slides/lec17/slide-16.jpg)

为了解决自注意力算子固有的“顺序不变性”（置换等变性）问题，我们可以向输入叠加一个**位置编码**（positional encoding），从而将每个输入元素与其在序列中的精确位置绑定（*To solve the problem of "order invariance", we can add a positional encoding to the input, which associates each input with its position in the sequence*）：

$$
X \in \mathbb{R}^{n} =
\begin{bmatrix}
— & x_1^\top & — \\
— & x_2^\top & — \\
& \vdots & \\
— & x_T^\top & —
\end{bmatrix}
+
\begin{bmatrix}
\sin(\omega_1 \cdot 1) & \cdots & \sin(\omega_n \cdot 1) \\
\sin(\omega_1 \cdot 2) & \cdots & \sin(\omega_n \cdot 2) \\
\vdots & \ddots & \vdots \\
\sin(\omega_1 \cdot T) & \cdots & \sin(\omega_n \cdot T)
\end{bmatrix}
$$

（注：原式左侧记号 $X \in \mathbb{R}^n$ 为维度简写，实际完整矩阵形状为 $\mathbb{R}^{T \times n}$。）

其中各通道角频率 $\omega_i$（$i = 1, \dots, n$）通常按**对数刻度**（logarithmic schedule）选取（*and where $\omega_i, i = 1, \dots, n$ is typically chosen according to a logarithmic schedule*），使不同维度分别编码从高频短距离到低频长距离的多尺度位置信息。

底部补充说明：在实际工程中，位置编码通常叠加在将 $X$ 映射后的 **$d$ 维投影空间**上，而非直接加在原始输入空间上（*Really, add positional encoding to $d$-dimensional projection of $X$*）。

### Slide 17 · 掩码自注意力（Masked Self-Attention）

![Slide 17：掩码自注意力](/assets/slides/lec17/slide-17.jpg)

由于标准自注意力允许所有时间步两两交互，直接用于时间序列预测会引入“非因果”（acausal）的未来信息泄漏。为解决这一问题，我们可以对 softmax 算子施加**掩码**（mask），强制为所有“未来”时间步分配零权重（*To solve the problem of "acausal" dependencies, we can mask the softmax operator to assign zero weight to any "future" time steps*）：

$$
\mathrm{softmax}\left(\frac{KQ^T}{d^{1/2}} - M\right) V, \qquad
M_{ij} = \begin{cases} 0, & j \le i \\ +\infty, & j > i \end{cases}
$$

右侧矩阵示意图直观画出了掩码 $M$ 的分块结构：主对角线及其下方灰色下三角区域全为 $0$（保持原得分不变），严格上三角橙色区域全为 $\infty$（相减后变为 $-\infty$，经 $\exp(-\infty) = 0$ 在 softmax 后严格归零）。

底部给出一条关键的系统实现提示：尽管从数学上看，因果掩码意味着我们理论上可以一开始就“避免”构造注意力矩阵的上三角元素，但在现代 GPU 上，**先完整计算稠密矩阵乘法再执行掩码**在实践中往往更快（*Note that even though technically this means we can "avoid" creating those entries in the attention matrix to begin with, in practice it's often faster to just form them then mask them out (more on Monday)*；原幻灯片将 begin 笔误作 being，此处“周一详述”衔接下一讲 [第 18 讲：Transformer 实现与 FlashAttention](../lec18/) 中的分块因果加速实现）。

---

## 四、大模型中的 $6\sigma$ 离群特征与跨层暂存机制

从第 18 页起，Tim Dettmers 结合其标志性研究 `LLM.int8()` 及后续关于 Attention Sinks 与 ViT Registers 的系统观察，用一组逐层演化的可视化序列揭示大规模 Transformer 内部涌现出的奇特结构现象。

### Slide 18 · 离群特征跨层存储临时信息

![Slide 18：离群特征跨层存储临时信息与三项代表工作](/assets/slides/lec17/slide-18.jpg)

标题直指核心机制：**离群特征跨层存储临时信息**（*Outliers store temporary information across layers*）。本页将三项里程碑工作与四幅关键实验图景串联在一起：

- **左侧四篇核心文献与技术文章**：
  1. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale* — Tim Dettmers, Mike Lewis, Younes Belkada, Luke Zettlemoyer
  2. *LLM.int8() and Emergent Features*（2022-08-17，Tim Dettmers 技术博客）
  3. *Efficient Streaming Language Models with Attention Sinks* — Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis
  4. *Vision Transformers Need Registers* — Timothée Darcet, Maxime Oquab, Julien Mairal, Piotr Bojanowski

- **右上角相变曲线图**：
  - 横轴为 `C4 perplexity`（从左至右由 35 递减至约 13，困惑度越低对应模型规模越大、拟合能力越强）；纵轴为受影响比例（`Percentage of layers or tokens affected`，0% 至 100%）。
  - 蓝色曲线代表受离群值影响的**层数比例**（`% layers affected`），橙色曲线代表受影响的 **token 比例**（`% tokens affected`）。
  - 当 C4 困惑度降至约 13–14 的虚线临界点（对应约 6.7B 参数规模）时，出现陡峭相变——图中箭头标注为**离群特征的涌现**（`emergence of outlier features`）：受影响层数瞬间跃升至接近 100%，受影响 token 比例也陡增至 75% 以上。

- **中下方视觉特征图**（`Without registers`）：
  - 对比未引入 register token 的三种视觉 Transformer 模型（`DeiT-III`、`OpenCLIP`、`DINOv2`）在三张图像上的特征范数热力图。
  - 背景低信息区域出现大量孤立高亮噪点（尤其在 OpenCLIP 与 DINOv2 中极为明显）：因为模型被迫征用冗余的背景图像块作为“临时寄存器”来跨层暂存全局特征。显式添加可学习的 Register token 后，这些背景伪影便完全消失。

- **右下角流式推理示意图**（`(d) StreamingLLM (ours)`）：
  - 展示保留初始若干个黄色 **Attention Sink**（注意力汇聚点）token 与最近 $L$ 个缓存 token（蓝色滑动窗口 + 红色当前 token）、同时丢弃中间旧 token（`evicted tokens`）的因果注意力矩阵。
  - 由于 softmax 强制权重和为 1，当模型无需关注任何语义 token 时，会将多余注意力质量倾倒在初始 sink token 上；只要永久保留这些 sink token 的 KV 缓存，即可实现无限长度的稳定流式生成。

### Slide 19 · 小规模神经网络中的离群模式（350M 参数）：干净基线网络

![Slide 19：350M 参数小模型中的离群模式——基线网络结构](/assets/slides/lec17/slide-19.jpg)

标题为**小规模神经网络中的离群模式（350M 参数）**（*Outlier patterns in small neural networks (350M parameters)*），右上角图例定义红色实心圆代表**达到 $6\sigma$ 的离群激活**（`Outlier at 6 sigma`，即激活绝对值超过分布标准差 6 倍的极端数值）。

下方展示一个由 12 层（从左至右 12 列）× 每层 5 个隐藏特征维度（从上至下 5 行）构成的简化全连接层间网络示意图。本页作为动画序列的初始基线帧：所有节点均为白色空心圆，尚未出现任何 $6\sigma$ 离群节点。

### Slide 20 · 小规模神经网络（350M 参数）：输入样本 1 的孤立离群点

![Slide 20：350M 参数小模型——输入样本 1 的孤立离群点](/assets/slides/lec17/slide-20.jpg)

在 350M 参数规模下输入第一个 token / 样本，整个 12 层网络中仅在第 10 层、第 3 个特征维度出现 **1 个孤立的红色 $6\sigma$ 离群节点**。其余各层、各维度均保持在正常数值范围内。

### Slide 21 · 小规模神经网络（350M 参数）：输入样本 2 的随机跳变离群点

![Slide 21：350M 参数小模型——输入样本 2 的随机跳变离群点](/assets/slides/lec17/slide-21.jpg)

切换至第二个输入样本后，原本位于第 10 层第 3 维的离群点消失，新的 2 个孤立离群点随机出现在完全不同的位置——第 3 层第 5 维与第 11 层第 1 维。这表明在 350M 规模下，离群激活是**偶发、无结构、强依赖具体输入**的随机现象。

### Slide 22 · 小规模神经网络（350M 参数）：输入样本 3 的随机孤立离群点

![Slide 22：350M 参数小模型——输入样本 3 的随机孤立离群点](/assets/slides/lec17/slide-22.jpg)

切换至第三个输入样本后，离群点再次随机跳变至第 2 层第 1 维，仅出现单个红点。三帧对比证实：350M 模型中既没有跨层连续传播的离群通道，也没有跨样本稳定的固定离群维度。

### Slide 23 · 1.3B 参数模型中的离群模式：输入样本 1（局部跨层链初现）

![Slide 23：1.3B 参数模型——输入样本 1，局部跨层离群链初现](/assets/slides/lec17/slide-23.jpg)

模型规模增大至 **1.3B 参数**（*Outlier patterns in small neural networks (1.3B parameters)*）。在样本 1 上，图中出现 6 个红色 $6\sigma$ 节点：除了零散分布在第 2 层第 5 维、第 3 层第 5 维和第 12 层第 1 维的偶发离群点外，**第 2 个特征维度在第 6、7、8 连续三层中形成了一段水平贯通的离群短链**。

### Slide 24 · 1.3B 参数模型：输入样本 2（局部跨层链开始固定）

![Slide 24：1.3B 参数模型——输入样本 2，局部跨层链保持稳定](/assets/slides/lec17/slide-24.jpg)

在 1.3B 模型上切换至第二个输入样本：外围的偶发红点重新漂移至第 2 层第 5 维、第 3 层第 3 维和第 10 层第 5 维；但**第 2 个特征维度上第 6、7、8 层的三连红点原封不动地持续存在**。离群特征开始显现跨样本的维度对齐倾向。

### Slide 25 · 1.3B 参数模型：输入样本 3（同一局部通道持续触发）

![Slide 25：1.3B 参数模型——输入样本 3，同一局部通道持续触发](/assets/slides/lec17/slide-25.jpg)

切换至第三个输入样本：偶发红点变动为第 3 层第 5 维和第 6 层第 4 维，而**第 2 维第 6、7、8 层的水平离群链依然稳定复现**。这说明 1.3B 模型已经开始在中段少数几层形成半稳定的离群子通道，但覆盖深度仍然非常有限。

### Slide 26 · 2.7B 参数模型中的离群模式：输入样本 1（离群区段向首尾扩展）

![Slide 26：2.7B 参数模型——输入样本 1，离群区段扩展](/assets/slides/lec17/slide-26.jpg)

规模进一步提升至 **2.7B 参数**（*Outlier patterns in small neural networks (2.7B parameters)*）。在样本 1 上，**第 2 个特征维度**已在大半个网络深度上点亮——覆盖第 1、2 层以及第 8、9、10、11 层两段连续区间；同时第 4 维的第 4、5 层出现两个红点。

### Slide 27 · 2.7B 参数模型：输入样本 2（多段主通道持续保持）

![Slide 27：2.7B 参数模型——输入样本 2，主通道区段稳定复现](/assets/slides/lec17/slide-27.jpg)

切换至样本 2：第 4 维上的零星离群点移动到第 3 层与第 12 层，而**第 2 维上的第 1、2 层与第 8、9、10、11 层共 6 个红点完全维持不变**。离群特征沿固定通道的纵向贯通趋势已逼近临界点。

### Slide 28 · 2.7B 参数模型：输入样本 3（高密度但仍未全层贯通）

![Slide 28：2.7B 参数模型——输入样本 3，高密度局部通道](/assets/slides/lec17/slide-28.jpg)

切换至样本 3：第 2 维点亮了第 1、2、4 以及第 9、10、11 层，第 4 维则仅在第 7 层出现单个偶发红点。整体来看，2.7B 仍处于相变前夜：固定维度上已出现高频、长区段的离群激活，但在不同输入下仍会在部分中间层中断。

### Slide 29 · 大规模神经网络（6.7B 参数）：全层贯通离群通道的相变涌现（样本 1）

![Slide 29：6.7B 参数大模型——全层贯通离群通道相变涌现（样本 1）](/assets/slides/lec17/slide-29.jpg)

标题措辞正式从“small”切换为**大规模神经网络（6.7B 参数）**（*Outlier patterns in large neural networks (6.7B parameters)*）。一旦参数量跨过约 6.7B 的临界阈值，离群模式发生质变相变：图中**第 4 个特征维度从第 1 层到第 12 层全部 12 个节点无一例外亮起红色**，形成一条贯穿整个网络深度的系统性离群通道，而其他维度的偶发噪声完全退居次要。

### Slide 30 · 大规模神经网络（6.7B 参数）：样本 2 下的完全不变性

![Slide 30：6.7B 参数大模型——样本 2 下的全层离群通道不变性](/assets/slides/lec17/slide-30.jpg)

切换至第二个输入样本，**第 4 维从第 1 层到第 12 层的整条红点链分毫不差地保持激活**。与小模型中随输入四处漂移的偶发离群值截然不同，6.7B 模型的离群维度对输入序列呈现出极强的系统不变性。

### Slide 31 · 大规模神经网络（6.7B 参数）：样本 3 下的完全不变性

![Slide 31：6.7B 参数大模型——样本 3 下的全层离群通道不变性](/assets/slides/lec17/slide-31.jpg)

切换至第三个输入样本，**第 4 维全 12 层依然全部处于 $6\sigma$ 离群状态**。连续三帧几乎完全重合的画面直观印证了 Slide 18 右上角相变曲线的实验结果：跨过 6.7B 门槛后，极少数固定隐藏维度会在几乎所有层、绝大多数 token 上持续保持极大激活幅值（这也正是普通 INT8 整张量量化在 6.7B 以上突然崩塌、必须借助 `LLM.int8()` 混合精度分解的直接原因）。

### Slide 32 · 大规模神经网络（6.7B 参数）：另一条全层贯通的固定离群维度

![Slide 32：6.7B 参数大模型——另一条全层贯通离群维度（第 1 维）](/assets/slides/lec17/slide-32.jpg)

在 6.7B 规模下，全层贯通的离群通道并不仅限于单一维度：本页展示**第 1 个特征维度从第 1 层至第 12 层同样整行亮红**。在真实 6.7B Transformer 中，虽然离群维度仅占全部隐藏维度极小比例（约 0.1%），但每一条都会像高速干道一样自底向上贯穿全部网络层。

### Slide 33 · 13B 参数大模型中的离群模式：更大规模下的持续强化

![Slide 33：13B 参数大模型——全层贯通离群维度（第 2 维）](/assets/slides/lec17/slide-33.jpg)

规模进一步扩展至 **13B 参数**（*Outlier patterns in large neural networks (13B parameters)*），图中展示**第 2 个特征维度贯穿全部 12 层亮起 $6\sigma$ 红色离群节点**。随着模型规模持续扩大，这种全层对齐、输入无关的系统性离群结构不仅不会消失，反而更加稳固与显著。

---

## 五、离群通道的信息擦除与全局路由机制

既然全层离群特征会导致低比特量化困难，为什么大模型在标准交叉熵训练下仍会自发演化出这种结构？第 34 至 40 页以**擦除信息**（*Removing information*）为具体任务，一步步揭示其背后的深层优化动机。

### Slide 34 · 擦除信息：目标特征节点与局部离群拓扑

![Slide 34：擦除信息——引入第 10 层第 3 维的品红色目标节点](/assets/slides/lec17/slide-34.jpg)

本页标题切换为**擦除信息**（*Removing information*）。网络底层仍采用 1.3B 模型的离群分布（红点位于第 2、3 层的第 5 维，第 6、7、8 层的第 2 维，以及第 12 层的第 1 维），但在**第 10 层第 3 维**新增了一个**品红色节点**，代表网络在该层需要主动抵消、清零或抑制的某项过时 / 无关特征激活。

注意图中已隐约凸显出一条由细黑线标示的三跳连接路径：`(第 7 层, 第 2 维) -> (第 8 层, 第 3 维) -> (第 9 层, 第 1 维) -> (第 10 层, 第 3 维)`，预示网络试图借用大信号去抵消目标节点的激活。

### Slide 35 · 小模型中的多跳抑制路径：借道局部离群点

![Slide 35：小模型中的三跳品红色抑制路径](/assets/slides/lec17/slide-35.jpg)

右上角恢复 `Outlier at 6 sigma` 图例。为了在残差流中干净地抵消第 10 层第 3 维（品红色节点）的信息，网络需要一个足够强的反相信号源。在当前输入下，由于第 7 层第 2 维恰好存在一个 $6\sigma$ 红色离群节点，网络学出一条由**三条粗品红色连线构成的三跳路由路径**：

$$
(\text{第 7 层, 第 2 维}) \longrightarrow (\text{第 8 层, 第 3 维}) \longrightarrow (\text{第 9 层, 第 1 维}) \longrightarrow (\text{第 10 层, 第 3 维})
$$

通过这三级权重接力，将强离群幅值搬运并投射到目标节点，以完成信息擦除。

### Slide 36 · 输入变化导致多跳路径源头断连

![Slide 36：输入变化后第 7 层第 2 维离群点消失导致路径断连](/assets/slides/lec17/slide-36.jpg)

然而当输入切换到另一个 token 时，小模型不稳定的离群格局发生改变（偶发红点移至第 2 层第 5 维、第 3 层第 3 维、第 10 层第 5 维；第 2 维仅剩第 6 层与第 8 层亮红）。

最致命的问题在于：**原本作为信号源的第 7 层第 2 维变回白色，不再是离群点**。于是那条已经学好的三跳品红色路径失去了输入激励，对第 10 层第 3 维的信息擦除机制随之失效。

### Slide 37 · 被迫增加冗余旁路以修补断连

![Slide 37：小模型被迫增加第 8 层第 2 维到第 9 层第 1 维的冗余旁路](/assets/slides/lec17/slide-37.jpg)

为了在源头失效时仍能抑制品红色目标节点，小模型不得不耗费额外参数容量，学习一条**新的粗品红色旁路边** `(第 8 层, 第 2 维) -> (第 9 层, 第 1 维)`，借用此时恰好亮红的第 8 层第 2 维重新接通 `(第 9 层, 第 1 维) -> (第 10 层, 第 3 维)`。此时仅为了服务单个目标节点，网络就必须同时维护 4 条多跳权重边。

### Slide 38 · 再次切换输入：冗余多跳回路双双失效

![Slide 38：再次切换输入后两条多跳旁路源头同时失效](/assets/slides/lec17/slide-38.jpg)

再次切换输入样本：红点转移至第 3 层第 5 维、第 5 层第 2 维、第 6 层第 2 维以及第 6 层第 4 维。此时**第 7 层第 2 维与第 8 层第 2 维双双变为白色**！两条煞费苦心学出的品红色支路源头同时熄灭，目标节点的擦除机制再次落空。

第 34–38 页完整揭示了小模型的结构性困境：只要离群点仅存在于局部少数层且随输入漂移，网络就需要消耗大量权重搭建脆弱、冗长的多跳电路，却依然难以稳定地跨层操控信息。

### Slide 39 · 大模型的单跳直达擦除：全层离群通道即全局总线

![Slide 39：大模型通过全层第 1 维离群通道实现单跳直达擦除](/assets/slides/lec17/slide-39.jpg)

镜头切换到 **6.7B 以上规模的大模型**：**第 1 个特征维度贯穿全部 12 层稳定维持 $6\sigma$ 红色离群状态**。

此时，若要擦除第 10 层第 3 维（品红色节点）上的信息，网络不再需要任何迂回的多跳接力，也无需担心上游离群点随输入消失——只需从上一层相邻的离群节点引出**唯一一条单跳粗品红色权重边**：

$$
(\text{第 9 层, 第 1 维}) \longrightarrow (\text{第 10 层, 第 3 维})
$$

因为第 1 维在**每一层、几乎每一个 token** 上都恒定提供高信噪比的巨大基准信号，任意深度的任意目标神经元都只需一步线性加权即可精准完成信息抑制或重置。

### Slide 40 · 共享全层离群总线同时服务多个网络层

![Slide 40：单条全层第 4 维离群总线通过单跳边同时服务多层多个目标节点](/assets/slides/lec17/slide-40.jpg)

全层离群通道的参数效率优势在全网尺度上进一步放大。本页展示**第 4 个特征维度贯穿全部 12 层亮红**，同时全网不同深度、不同维度的 **4 个品红色目标节点**——`(第 4 层, 第 1 维)`、`(第 4 层, 第 3 维)`、`(第 8 层, 第 3 维)` 以及 `(第 10 层, 第 3 维)`——分别只需借助 **1 条单跳粗品红色连线**直接接入这条共享离群干道：

- `(第 3 层, 第 4 维) -> (第 4 层, 第 1 维)`
- `(第 3 层, 第 4 维) -> (第 4 层, 第 3 维)`
- `(第 7 层, 第 4 维) -> (第 8 层, 第 3 维)`
- `(第 9 层, 第 4 维) -> (第 10 层, 第 3 维)`

从系统与优化视角看，全层涌现离群维度本质上是深度 Transformer 在梯度下降压力下自发演化出的**全局跨层控制总线与临时读写寄存器**：仅牺牲极少数几个隐藏通道，便换取全网所有层以 $O(1)$ 单跳代价随时注入强偏置、路由全局状态或擦除过期特征的能力。

---

## 六、超越时间序列的 Transformer

### Slide 41 · 第三部分导览：超越时间序列的 Transformer

![Slide 41：第三部分导览——超越时间序列的 Transformer](/assets/slides/lec17/slide-41.jpg)

大纲高亮进入最后一部分：**超越时间序列的 Transformer**（Transformers beyond time series, very briefly），简要总结 Transformer 架构脱离一维时序数据后的泛化形态与共性瓶颈。

### Slide 42 · 超越时间序列的 Transformer：视觉、图结构与共性挑战

![Slide 42：超越时间序列的 Transformer——视觉、图结构与三大共性挑战](/assets/slides/lec17/slide-42.jpg)

近期研究表明，Transformer 模块在时间序列之外的诸多领域同样极其强大（*Recent work has observed that transformer blocks are extremely powerful beyond just time series*）：

- **视觉 Transformer**（Vision Transformers, ViT）：将图像表示为一组**图像块嵌入**（patch embeddings）集合并输入 Transformer 处理，在大规模数据集上性能超越 CNN（*Apply transformer to image (represented by a collection of patch embeddings), works better than CNNs for large data sets*）。
- **图 Transformer**（Graph Transformers）：将图的拓扑连接结构编码进注意力矩阵之中（*Capture graph structure in the attention matrix*）。

无论应用于何种模态，将 Transformer 迁移至新领域时普遍面临以下三项核心设计与系统挑战（*In all cases, some challenges are*）：

1. **序列切分与计算可行性**：如何表示原始数据，使得 $O(T^2)$ 复杂度的注意力运算在计算与显存上切实可行（*How to represent data such that $O(T^2)$ operations are feasible*，例如 ViT 采用图像块而非逐像素作为 token）。
2. **位置编码设计**：如何为非一维序列构造合适的位置嵌入（*How to form positional embeddings*，例如二维空间坐标或图拉普拉斯特征向量）。
3. **掩码矩阵设计**：如何构造契合任务结构与因果 / 拓扑约束的注意力掩码矩阵（*How to form the mask matrix*）。

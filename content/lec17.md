本讲由 **Tim Dettmers** 主讲（CMU 10-414 / 10-714 Fall 2026，授课日期：10/27），主题为 **Transformers 与自注意力机制（Transformers and Attention）**。讲义从时间序列建模的两大基本范式（隐状态循环 vs 直接预测）出发，系统引出自注意力算子与 Transformer 模块的数学定义、卷积视角下的直觉解释、位置编码与因果掩码设计，随后深入剖析大语言模型在规模扩张过程中涌现的 **$6\sigma$ 离群特征（Emergent Outliers）**、跨层暂存与信息擦除机制（串联 `LLM.int8()`、Attention Sinks 与 ViT Registers 三项代表性工作），最后简要展望 Transformer 在视觉与图结构等非时序模态上的扩展与共性挑战。

---

## 一、课程引入与大纲（Slides 1–3）

### Slide 01 · 课程标题：Transformers 与注意力机制

![Slide 01：Deep Learning Systems - Transformers and Attention](/assets/slides/lec17/slide-01.jpg)

本讲为卡内基梅隆大学（Carnegie Mellon University）《深度学习系统：算法与实现（Deep Learning Systems: Algorithms and Implementation）》课程的第 17 讲，主题为 **Transformers 与注意力机制（Transformers and Attention）**，由 **Tim Dettmers**（本讲主讲）与 **Tianqi Chen** 共同授课。

### Slide 02 · 课程大纲总览

![Slide 02：课程大纲总览](/assets/slides/lec17/slide-02.jpg)

本讲围绕以下三个核心部分展开：

1. **时间序列建模的两种范式**（The two approaches to time series modeling）
2. **自注意力机制与 Transformer**（Self-attention and Transformers）
3. **超越时间序列的 Transformer（非常简略）**（Transformers beyond time series, very briefly）

### Slide 03 · 第一部分导览：时间序列建模的两种范式

![Slide 03：第一部分导览——时间序列建模的两种范式](/assets/slides/lec17/slide-03.jpg)

首先进入第一部分：**时间序列建模的两种范式**（The two approaches to time series modeling），从系统与计算图的视角重新审视序列预测问题，为引出 Transformer 奠定基础。

---

## 二、时间序列建模的两种范式（Slides 4–8）

### Slide 04 · 时间序列预测任务的形式化定义

![Slide 04：时间序列预测任务的形式化定义](/assets/slides/lec17/slide-04.jpg)

回顾前序课程中的基础时间序列预测问题：如上方序列图示，给定按时间步展开的输入序列 $x_1 \to x_2 \to x_3 \to \dots$，模型需要在每个时间步对应输出预测 $y_1, y_2, y_3, \dots$。

更本质地，时间序列预测任务可形式化为学习一个带参映射函数 $f_\theta$：

$$
y_{1:T} = f_\theta(x_{1:T})
$$

其核心约束是**因果性（Causality）**：第 $t$ 步的输出 $y_t$ **只能依赖于截至当前时刻的输入 $x_{1:t}$**，而不能访问任何未来时刻 $x_{t+1:T}$ 的信息。实现这一因果映射存在多种架构方法，它们并不一定需要依赖循环神经网络（RNN）的隐状态表示。

### Slide 05 · 范式一：RNN 的“隐状态”方法

![Slide 05：范式一——RNN 的隐状态方法](/assets/slides/lec17/slide-05.jpg)

我们已经见过 RNN 对时间序列采用的**“隐状态（Latent State）”**建模思路（如右侧展开图所示，初始状态 $h_0$ 与各步输入 $x_1, x_2, x_3, \dots$ 沿横向递推生成 $h_1, h_2, h_3, \dots$，再分别输出 $y_1, y_2, y_3, \dots$）：在每个时间步 $t$ 维护一个定长隐状态向量 $h_t$，用以压缩并总结截至该时刻的**全部历史信息**：

$$
h_0 \xrightarrow{x_1} h_1 \xrightarrow{x_2} h_2 \xrightarrow{x_3} h_3 \to \cdots, \qquad y_t = g(h_t)
$$

- **优点（Pros）**：理论上拥有“无限长度（infinite）”的历史记忆能力，且历史信息被压缩为紧凑的定长表示（Compact Representation）。
- **缺点（Cons）**：早期历史信息与当前时刻之间存在极长的“计算路径（Compute Path）”，导致反向传播时出现严重的**梯度消失 / 梯度爆炸（Vanishing / Exploding Gradients）**问题，极难学习长程依赖；同时时间步之间存在强串行依赖，难以并行训练。

### Slide 06 · 范式二：“直接预测”方法

![Slide 06：范式二——直接预测方法](/assets/slides/lec17/slide-06.jpg)

与维护递归隐状态相对，**“直接预测（Direct Prediction）”**方法直接将截至时刻 $t$ 的全部历史输入映射为当前输出 $y_t$：

$$
y_t = f_\theta(x_{1:t})
$$

如右侧嵌套框示意图所示：这只需要构造一个能够接受变长输入序列的函数 $f_\theta$（例如 $y_1$ 仅读取 $x_1$，$y_2$ 读取蓝色框内的 $\{x_1, x_2\}$，$y_3$ 读取绿色框内的 $\{x_1, x_2, x_3\}$，$y_4$ 读取橙色框内的 $\{x_1, x_2, x_3, x_4\}$）。

- **优点（Pros）**：通常能以**更短的计算路径**直接从历史输入映射到当前状态，缓解梯度消失问题，且各时刻的预测结构更利于并行计算。
- **缺点（Cons）**：不存在紧凑的定长状态表示；在实践中受限于计算与显存预算，只能处理**有限长度的历史窗口（Finite History）**。

### Slide 07 · 用 CNN 实现直接预测：时序卷积网络（TCN）

![Slide 07：用 CNN 实现直接预测——时序卷积网络（TCN）](/assets/slides/lec17/slide-07.jpg)

构造直接预测函数 $f_\theta$ 最直观的方式之一是使用（全）卷积网络，即**时序卷积网络（Temporal Convolutional Networks, TCNs）**。

右侧多层网格图展示了因果一维卷积的逐层信息汇聚过程（底层输入 $x_1, \dots, x_5$ 经过 $z^{(1)}_{1:5}$、$z^{(2)}_{1:5}$ 等中间层直至输出 $y_1, \dots, y_T$；注：原图最右上方输出节点印刷微瑕重复标为 $y_4$，语义上对应 $y_5$）。其核心结构约束在于卷积必须是**因果的（Causal）**：第 $i+1$ 层在时刻 $t$ 的隐藏表示 $z_t^{(i+1)}$ 只能依赖于第 $i$ 层在过去 $k$ 个时间步内的表示：

$$
z_t^{(i+1)} \text{ 仅依赖于 } z_{t-k:t}^{(i)}
$$

此类架构已有诸多成功应用，代表作包括用于语音波形生成的 **WaveNet**（van den Oord et al., 2016）。

### Slide 08 · CNN 在密集预测任务中的局限与缓解方案

![Slide 08：CNN 在密集预测任务中的挑战](/assets/slides/lec17/slide-08.jpg)

尽管因果卷积结构简洁，但 CNN 在时间序列**密集预测（Dense Prediction）**中存在显著短板：**单层卷积的感受野（Receptive Field）通常相对较小** $\Longrightarrow$ 必须堆叠非常深的网络，才能真正将较远的历史信息融合进来。

幻灯片列举了三种潜在改进方案及其核心代价：

| 潜在改进方案 | 核心局限与代价 |
| :--- | :--- |
| **增大卷积核尺寸（Increase kernel size）** | 会同步显著增加网络的参数量与计算开销 |
| **引入池化层（Pooling layers）** | 下采样会压缩时间分辨率，不适用于需要逐时间步输出完整 $y_{1:T}$ 的密集预测任务 |
| **空洞 / 膨胀卷积（Dilated convolutions）** | 通过跨步采样扩大感受野，但会“跳过（skips over）”部分历史状态与输入细节 |

---

## 三、自注意力机制与 Transformer 架构（Slides 9–17）

### Slide 09 · 第二部分导览：自注意力与 Transformer

![Slide 09：第二部分导览——自注意力机制与 Transformer](/assets/slides/lec17/slide-09.jpg)

进入本讲第二部分：**自注意力机制与 Transformer**（Self-attention and Transformers），正式介绍如何用自注意力克服 RNN 的长路径缺陷与 CNN 的局部感受野瓶颈。

### Slide 10 · 深度学习中的“注意力”机制起源

![Slide 10：深度学习中的注意力机制](/assets/slides/lec17/slide-10.jpg)

在深度神经网络中，**“注意力（Attention）”**泛指任何“先对各个独立状态赋予权重，再进行加权组合（weighted and then combined）”的机制。如右侧多层 RNN 图示，顶层各时间步隐状态 $h_1^{(k)}, h_2^{(k)}, h_3^{(k)}, \dots$ 分别计算标量权重 $w_1, w_2, w_3, \dots$，再通过绿色连线汇总为全局表示 $\bar{h}$：

$$
z_t = \theta^\top h_t^{(k)}, \qquad w = \operatorname{softmax}(z), \qquad \bar{h} = \sum_{t=1}^{T} w_t h_t^{(k)}
$$

该机制最早用于 RNN 之中，目的是当模型需要汇总序列信息时，不再“仅仅（just）”依赖最后一个时间步的隐状态 $h_T^{(k)}$，而是以一种更通用的方式动态组合全部时间步的隐状态。

### Slide 11 · 自注意力算子的数学定义

![Slide 11：自注意力算子的数学定义](/assets/slides/lec17/slide-11.jpg)

**自注意力（Self-Attention）**是注意力机制的一种特定且高度矩阵化的形式。给定三个输入矩阵 $K, Q, V \in \mathbb{R}^{T \times d}$——分别称为“键（keys）”、“查询（queries）”与“值（values）”（讲义幽默地吐槽：这是深度学习领域中“语义最缺乏直观意义的命名之一”），其每一行分别对应一个时间步的 $d$ 维向量：

$$
K = \begin{bmatrix} - & k_1^\top & - \\ - & k_2^\top & - \\ & \vdots & \\ - & k_T^\top & - \end{bmatrix}, \qquad
Q = \begin{bmatrix} - & q_1^\top & - \\ - & q_2^\top & - \\ & \vdots & \\ - & q_T^\top & - \end{bmatrix}, \qquad
V = \begin{bmatrix} - & v_1^\top & - \\ - & v_2^\top & - \\ & \vdots & \\ - & v_T^\top & - \end{bmatrix}
$$

本讲将自注意力算子定义为：

$$
\operatorname{SelfAttention}(K, Q, V) = \operatorname{softmax}\!\left(\frac{KQ^\top}{d^{1/2}}\right) V
$$

> **记号对照说明**：本讲幻灯片（Slides 11, 13, 14, 17）沿用 $KQ^\top$ 写法（将 $K$ 与 $Q$ 的左右角色记号与 Vaswani et al. 原论文中的 $\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$ 对调）；由于二者在 $K, Q$ 均为输入线性投影时完全对称，只要明确按行施加 $\operatorname{softmax}$ 即可保持数学等价。

### Slide 12 · 从卷积视角理解自注意力：特征检测器与分组卷积

![Slide 12：从卷积视角理解自注意力——特征检测器与分组卷积](/assets/slides/lec17/slide-12.jpg)

Tim Dettmers 在本页借用卷积神经网络中的两个经典概念，为自注意力与多头机制提供特征层面的深刻直觉：

1. **特征检测器（Feature Detectors，左图）**：引自 Tim Dettmers 2015 年博客（`https://timdettmers.com/2015/03/26/convolution-deep-learning/`）。将人像原图（`Padded input`）与局部纹理卷积核（`Padded kernel`，截取了原图眼部与卷发局部块）做互相关运算，输出的响应图（`Cross-correlated result`）会在模板精确匹配的位置出现极其明亮的尖锐峰值。同理，自注意力中的点积相似度（如 $k_i^\top q_j$）本质上是在序列维度上执行的**动态互相关特征检测**——只不过“卷积核”不再是固定的静态权重，而是由当前输入序列动态生成的查询/键向量。
2. **分组卷积（Grouped Convolution，右图）**：引自 AlexNet 论文（Krizhevsky et al., *ImageNet Classification with Deep Convolutional Neural Networks*, Figure 3）。该图展示了第一层卷积在 $224 \times 224 \times 3$ 输入图像上学习到的 96 个 $11 \times 11 \times 3$ 卷积核：当年受限于单卡显存将卷积拆分到两张 GPU 上做分组卷积后，GPU 1 上的前 48 个卷积核自发演化为对颜色不敏感的**频率与方向边缘检测器**，而 GPU 2 上的后 48 个卷积核则自发演化为**颜色与色块检测器**。这正是**多头自注意力（Multi-Head Attention）**的核心洞见：将隐藏维切分为多个独立子空间（头），能够促使不同注意力头各司其职，捕捉正交的句法、位置与语义特征，而无需彼此相互干扰。

### Slide 13 · 自注意力的详细结构与三大核心性质

![Slide 13：自注意力的详细结构与三大核心性质](/assets/slides/lec17/slide-13.jpg)

如幻灯片顶部标注的公式 $\operatorname{softmax}\!\left(\frac{KQ^\top}{d^{1/2}}\right)V$ 所示：

- 括号内的 $\frac{KQ^\top}{d^{1/2}}$ 生成一个 $T \times T$ 的注意力分数 / “权重（weight）”矩阵；
- $\operatorname{softmax}$ **按行施加（Applied rowwise）**，使每一行成为总和为 1 的概率分布，再右乘值矩阵 $V$ 完成对所有时间步值的加权聚合。

自注意力具备以下三条核心性质（Properties of self-attention）：

1. **置换等变性（Permutation Equivariance）**：对 $K, Q, V$ 矩阵的行施加任意相同的置换（即打乱时间步顺序），输出结果仅发生完全相同的行置换（幻灯片注明：常被口语化地称为“置换不变 Invariant”，但更严谨的数学表述是**置换等变 Equivariant**）。这说明纯自注意力本身**不感知序列顺序**。
2. **全时域直接交互（Global Interaction）**：允许任意两个时刻的 $k_t, q_t, v_t$ 之间直接产生影响（over *all* times），计算路径长度为 $O(1)$，彻底克服了 RNN 的长路径梯度衰减与 CNN 的局部感受野瓶颈。
3. **二次复杂度瓶颈**：幻灯片指出其计算/存储代价为 $O(T^2 + Td)$，且由于非线性算子 $\operatorname{softmax}$ 直接作用在完整的 $T \times T$ 矩阵上，无法像纯线性连乘那样通过改变矩阵乘法结合律（先算 $Q^\top V$）来轻易降阶。

> **系统复杂度精确注记**：若严格区分显存与算力开销，显式构造 $T \times T$ 注意力矩阵的**空间复杂度**为 $O(T^2 + Td)$，而完成 $KQ^\top$ 与 $PV$ 两次矩阵乘法的**计算复杂度（FLOPs）**为 $O(T^2 d)$。无论从算力还是显存看，随序列长度 $T$ 的二次增长都是长上下文推理的核心系统瓶颈。

### Slide 14 · Transformer 模块（Transformer Block）

![Slide 14：Transformer 模块数学定义与结构图](/assets/slides/lec17/slide-14.jpg)

一个标准的 Transformer 模块（幻灯片采用原始 Post-LN 形式）将输入序列表示 $Z^{(i)} \in \mathbb{R}^{T \times d}$ 通过线性投影矩阵 $W_K, W_Q, W_V$ 映射为键、查询、值，再结合残差连接（Residual Connection）、层归一化（LayerNorm）与逐位置前馈网络（Feed-Forward Network, FFN）完成一次变换：

$$
\tilde{Z} := \operatorname{SelfAttention}\!\left(Z^{(i)}W_K,\; Z^{(i)}W_Q,\; Z^{(i)}W_V\right) = \operatorname{softmax}\!\left(\frac{Z^{(i)}W_K W_Q^\top {Z^{(i)}}^\top}{d^{1/2}}\right) Z^{(i)}W_V
$$

$$
\tilde{Z} := \operatorname{LayerNorm}\!\left(Z^{(i)} + \tilde{Z}\right)
$$

$$
Z^{(i+1)} := \operatorname{LayerNorm}\!\left(\operatorname{ReLU}(\tilde{Z}W_1)W_2 + \tilde{Z}\right)
$$

> **原讲义勘误**：Slide 14 第二行展开式分子中印刷为 $Z^{(i)}W_K W_V^\top {Z^{(i)}}^\top$，属于笔误；根据上一行 $\operatorname{SelfAttention}(Z^{(i)}W_K, Z^{(i)}W_Q, Z^{(i)}W_V)$ 的定义，应为 $W_Q^\top$，上式已予以修正。

模块内部数据流如下（对应 Slide 14 右侧垂直结构图）：
- `Input` 分支进入虚线框 `Self-attention` 子模块（分别经 $Q, K, V$ 投影 $\to$ `Multiply` $\to$ `Softmax` $\to$ `Multiply`），并与 `Input` 跳跃残差相加后经过绿色 `Normalize` 层；
- 随后进入粉色 `Feed Forward` 模块（两层线性变换夹 `ReLU` 非线性），再与前级输出跳跃残差相加并经过第二个 `Normalize` 层得到 `Output`。

讲义指出：Transformer Block 表面上略显复杂，但本质上只是**自注意力 + 线性层与 ReLU，再在关键位置略显随意地加入残差连接与归一化**；而且残差与归一化的具体安放位置在实践中经常被调整（例如现代大语言模型普遍改用 Pre-LN、RMSNorm 与 SwiGLU/GELU）。

### Slide 15 · 用于时间序列的 Transformer 堆叠结构

![Slide 15：用于时间序列的 Transformer 堆叠架构](/assets/slides/lec17/slide-15.jpg)

如右侧层叠框图所示，Transformer 架构通过堆叠一系列包含注意力机制与前馈层的模块来处理时间序列（注：幻灯片文字沿用前序讲义结构，括号内写了 `described in detail on next slide`，实际细节已在上一页 Slide 14 展开）：

$$
Z^{(i+1)} = \operatorname{Transformer}\!\left(Z^{(i)}\right)
$$

输入序列矩阵 $X = [x_1, x_2, x_3, \dots, x_T]^\top$ 逐层经过 $Z^{(1)}, Z^{(2)}, \dots$ 直至输出 $Y = [y_1, y_2, y_3, \dots, y_T]^\top$。其核心系统优势在于：**在给定的时间窗口（Time Slice）内，所有时间步都可以完全并行处理**，彻底消除了 RNN 训练阶段按时间步串行递归的瓶颈，从而能够充分压榨现代 GPU 的并行矩阵算力。

### Slide 16 · 位置编码（Positional Encodings）

![Slide 16：正弦位置编码（Positional Encodings）](/assets/slides/lec17/slide-16.jpg)

由于自注意力算子对序列顺序具有“顺序无关性 / 置换等变性（order invariance）”，为了解决位置感知缺失的问题，需在输入中叠加**位置编码（Positional Encoding）**，将每个输入元素与其在序列中的位置索引关联起来：

$$
X \in \mathbb{R}^{T \times n} =
\begin{bmatrix}
- & x_1^\top & - \\
- & x_2^\top & - \\
& \vdots & \\
- & x_T^\top & -
\end{bmatrix}
+
\begin{bmatrix}
\sin(\omega_1 \cdot 1) & \cdots & \sin(\omega_n \cdot 1) \\
\sin(\omega_1 \cdot 2) & \cdots & \sin(\omega_n \cdot 2) \\
\vdots & \ddots & \vdots \\
\sin(\omega_1 \cdot T) & \cdots & \sin(\omega_n \cdot T)
\end{bmatrix}
$$

（注：幻灯片左侧矩阵维数简记为 $X \in \mathbb{R}^n$，意指每个时间步为 $n$ 维向量、整体为 $T \times n$ 矩阵）。其中角频率 $\omega_i\;(i = 1, \dots, n)$ 通常按**对数调度（Logarithmic Schedule）**选取，使高频与低频跨越多个数量级，形成类似连续二进制计数器的多尺度位置签名。

> **实现注记**：正如幻灯片底部补充说明的（*Really, add positional encoding to $d$-dimensional projection of $X$*），实际工程中并不是直接加在原始低维输入 $X$ 上，而是加在 $X$ 经过词嵌入或线性投影得到的 **$d$ 维表示**上（且原始 Transformer 论文交替使用 $\sin$ 与 $\cos$ 成对编码）。

### Slide 17 · 掩码自注意力（Masked Self-Attention）

![Slide 17：掩码自注意力与因果掩码矩阵 M](/assets/slides/lec17/slide-17.jpg)

在自回归时间序列预测或语言建模中，全连接自注意力会导致第 $t$ 步看到未来时刻 $t+1, \dots, T$ 的信息，即产生**非因果依赖（Acausal Dependencies）**。为解决这一问题，需要对 $\operatorname{softmax}$ 算子施加**掩码（Mask）**，强制所有“未来”时间步的注意力权重严格为零：

$$
\operatorname{softmax}\!\left(\frac{KQ^\top}{d^{1/2}} - M\right) V, \qquad
M_{ij} = \begin{cases}
0, & i \ge j \text{（当前与历史位置，灰色下三角含对角线）} \\
+\infty, & i < j \text{（未来位置，橙色严格上三角）}
\end{cases}
$$

当注意力分数减去 $+\infty$ 后，$\exp(-\infty) = 0$，从而在数学上彻底切断未来信息泄漏。

**关键系统实现洞见**：尽管从理论上讲，既然上三角元素最终都会被置零，我们似乎可以在构造注意力矩阵时就“避免（avoid）”计算这些无效项；但在实际 GPU 硬件执行中，**直接调用高度优化的稠密矩阵乘法（GEMM）完整算出 $T \times T$ 矩阵后再施加掩码，往往比不规则的半三角计算更快**（幻灯片注明“more on Monday”，指下一讲将结合 FlashAttention 分块算子深入分析如何在不物化全矩阵的前提下跳过全掩码分块）。

---

## 四、大模型中的涌现离群特征：跨层信息暂存与擦除（Slides 18–40）

从 Slide 18 开始，主讲人 Tim Dettmers 结合其标志性的系统与可解释性研究，深入剖析大规模 Transformer 内部的表征动力学。本部分的核心命题是：**Transformer 中的大尺度离群激活值（Outliers）并非无意义的数值噪声，而是模型自发演化出的“跨层临时信息存储器”与“信息擦除通道”。**

### Slide 18 · 离群特征跨层暂存信息：三项前沿研究的统一图景

![Slide 18：离群特征跨层暂存信息——串联 LLM.int8()、Attention Sinks 与 ViT Registers](/assets/slides/lec17/slide-18.jpg)

本页标题为 **Outliers store temporary information across layers（离群特征在网络各层之间暂存临时信息）**，将三个看似独立的大语言模型与视觉 Transformer 现象统一起来：

1. **LLM.int8() 与涌现特征（左上文献与右上相变曲线）**
   - 论文：*LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*（Tim Dettmers, Mike Lewis, Younes Belkada, Luke Zettlemoyer）及技术博客 *LLM.int8() and Emergent Features*（2022-08-17）。
   - **相变曲线（右上图）**：横轴为 `C4 perplexity`（验证集困惑度，从 35 向右递减至约 12，代表模型规模增大、能力增强），纵轴为 `Percentage of layers or tokens affected`（蓝线表示受离群特征影响的层数百分比，黄线表示受影响的 Token 百分比）。当 C4 困惑度跨越约 $13\text{--}14$ 的临界阈值（对应约 **6.7B 参数**规模）时，发生陡峭相变（`emergence of outlier features`）——受离群特征影响的层数骤增至 **100%**，受影响的 Token 比例跃升至 **75% 以上**。
2. **StreamingLLM 与注意力汇聚（左下第一篇文献与右下图）**
   - 论文：*Efficient Streaming Language Models with Attention Sinks*（Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis）。
   - **机制（右下图 `(d) StreamingLLM (ours)`）**：在滑动窗口流式推理中，若简单逐出（`evicted tokens`）序列最开头的几个 Token，语言模型困惑度会瞬间崩溃；但如果永久保留序列最初的少数几个 Token 作为 **Attention Sink（黄色列）**，再搭配最近 $L$ 个缓存 Token 的滑动窗口（`L cached tokens`，蓝/红色块），模型即可稳定处理无限长流式输入。这是因为 $\operatorname{softmax}$ 强制每行权重之和为 1，当注意力头不需要关注任何当前语义 Token 时，便把多余的概率质量倾倒至起始的“注意力汇聚”Token 上。
3. **Vision Transformers 需要寄存器（左下第二篇文献与中下热力图）**
   - 论文：*Vision Transformers Need Registers*（Timothée Darcet, Maxime Oquab, Julien Mairal, Piotr Bojanowski）。
   - **现象（中下图 `Without registers`）**：在未添加寄存器的 DeiT-III、OpenCLIP 与 DINOv2 中，特征范数热力图上会出现大量孤立的高范数亮点（离群 Patch），且它们普遍分布在几乎不含语义信息的**纯色背景区域**——ViT 实际上在“征用”这些低信息背景 Patch 作为全局临时草稿本（Scratchpad）；若在输入序列中显式加入若干可学习的 **Register Tokens**，这些背景离群伪影便会彻底消失，同时下游视觉任务性能显著提升。

### Slide 19 · 小模型（350M 参数）离群特征分布：样本 1（无离群点）

![Slide 19：350M 参数小模型中的离群特征模式（样本 1）](/assets/slides/lec17/slide-19.jpg)

Slides 19–33 使用统一的 **12 层（从左到右 12 列）$\times$ 5 个隐藏特征维度（从上到下 5 行）**全连接网络示意图，对比不同参数规模下**超过 $6\sigma$（6 倍标准差）的离群激活节点（红色圆点，`Outlier at 6 sigma`）**在不同输入样本下的分布规律。

在 **350M 参数小模型**的第一个输入样本（Slide 19）中，全网所有 12 层、所有 5 个维度均为白色空节点——**未出现任何超过 $6\sigma$ 的离群激活值**。

### Slide 20 · 小模型（350M 参数）离群特征分布：样本 2（孤立单点）

![Slide 20：350M 参数小模型中的离群特征模式（样本 2）](/assets/slides/lec17/slide-20.jpg)

切换至 **350M 参数小模型**的第二个输入样本：仅在**第 10 层、第 3 维**（从左数第 10 列、从上数第 3 行）零星闪现出 **1 个孤立的 $6\sigma$ 红色离群节点**，前后层在同一维度上均无延续。

### Slide 21 · 小模型（350M 参数）离群特征分布：样本 3（随机双散点）

![Slide 21：350M 参数小模型中的离群特征模式（样本 3）](/assets/slides/lec17/slide-21.jpg)

在 **350M 参数小模型**的第三个输入样本中，离群激活出现在完全不同的位置：**第 3 层、第 5 维**（最底行）与 **第 11 层、第 1 维**（最顶行）各出现 1 个孤立红点。可见在 350M 小模型中，离群值极为稀疏、孤立且随输入随机跳动，毫无跨层固定维度规律。

### Slide 22 · 小模型（350M 参数）离群特征分布：样本 4（浅层孤立点）

![Slide 22：350M 参数小模型中的离群特征模式（样本 4）](/assets/slides/lec17/slide-22.jpg)

在 **350M 参数小模型**的第四个输入样本中，仅在浅层的**第 2 层、第 1 维**（第 2 列最顶行）出现 1 个孤立的 $6\sigma$ 红点，进一步印证小模型中极值特征的偶发性与不稳定性。

### Slide 23 · 小模型（1.3B 参数）离群特征分布：样本 1（局部 3 层连贯初现）

![Slide 23：1.3B 参数小模型中的离群特征模式（样本 1）](/assets/slides/lec17/slide-23.jpg)

当模型参数规模提升至 **1.3B 参数**（Slides 23–25），网络内部开始浮现出**局部跨层连贯性**：
- 在**第 2 维**的**第 6、7、8 层**，连续三个相邻层同时亮起红色离群节点，形成局部的短跨层通道；
- 同时在**第 5 维**的**第 2、3 层**（连续 2 层）以及**第 1 维**的**第 12 层**（末端孤立点）也存在零星离群激活。

### Slide 24 · 小模型（1.3B 参数）离群特征分布：样本 2（跨输入局部稳态与离散散点）

![Slide 24：1.3B 参数小模型中的离群特征模式（样本 2）](/assets/slides/lec17/slide-24.jpg)

更换输入样本后，观察 **1.3B 参数模型**的变化：
- **第 2 维的第 6、7、8 层**这组连续 3 层的离群段依然稳定存在；
- 但其余散点发生了明显漂移——出现在**第 5 维的第 2 层与第 10 层**，以及**第 3 维的第 3 层**（原本第 12 层第 1 维的红点消失）。

### Slide 25 · 小模型（1.3B 参数）离群特征分布：样本 3（局部连贯段保持）

![Slide 25：1.3B 参数小模型中的离群特征模式（样本 3）](/assets/slides/lec17/slide-25.jpg)

在 **1.3B 参数模型**的第三个输入样本下：
- **第 2 维的第 6、7、8 层**继续稳定亮起；
- 其余随机散点则切换至**第 5 维的第 3 层**与**第 4 维的第 6 层**。

这组对比表明，1.3B 规模的模型已经开始尝试在特定维度（如第 2 维）的少数中间层稳定维持离群通道，但远未覆盖全网。

### Slide 26 · 中小模型（2.7B 参数）离群特征分布：样本 1（纵向通道链条拉长）

![Slide 26：2.7B 参数模型中的离群特征模式（样本 1）](/assets/slides/lec17/slide-26.jpg)

当参数规模翻倍至 **2.7B 参数**（Slides 26–28），跨层离群链条显著拉长，呈现出半持久化的纵向特征通道雏形：
- **第 2 维**在浅层的**第 1、2 层**以及深层的**第 8、9、10、11 层**（连续 4 层）亮起红点；
- **第 4 维**则在中间层的**第 4、5 层**出现相邻离群节点。

### Slide 27 · 中小模型（2.7B 参数）离群特征分布：样本 2（主干分段延续与末端散点）

![Slide 27：2.7B 参数模型中的离群特征模式（样本 2）](/assets/slides/lec17/slide-27.jpg)

在 **2.7B 参数模型**的第二个输入样本中：
- **第 2 维**的**第 1、2 层**与**第 8、9、10、11 层**两段长链保持稳定；
- 辅以**第 4 维**的**第 3 层**与**第 12 层**零散红点。

### Slide 28 · 中小模型（2.7B 参数）离群特征分布：样本 3（通道间断与跨度扩展）

![Slide 28：2.7B 参数模型中的离群特征模式（样本 3）](/assets/slides/lec17/slide-28.jpg)

在 **2.7B 参数模型**的第三个输入样本中：
- **第 2 维**的**第 1、2、4 层**与**第 9、10、11 层**均有离群激活（外加**第 4 维的第 7 层**单点）；
- 整体上第 2 维已经高度集中了绝大多数离群活动，但在中间层（如第 3、5、6、7、8 层）仍存在间断，尚未形成贯穿始终的稳定通路。

### Slide 29 · 大模型（6.7B 参数）离群特征分布：模型 A 样本 1（全层贯穿相变涌现）

![Slide 29：6.7B 参数大模型中的离群特征模式（模型 A 样本 1）](/assets/slides/lec17/slide-29.jpg)

跨越 **6.7B 参数**临界相变点（Slides 29–32），网络表征发生质变——**系统性全层离群通道涌现！**

如 Slide 29 所示，**第 4 隐藏维度（第 4 行）从第 1 层到第 12 层的每一个层级全部持续出现 $6\sigma$ 离群值**，在全网内部形成一条横贯始末的稳定“特征高速公路”，而其余维度上则几乎没有任何杂散离群点。

### Slide 30 · 大模型（6.7B 参数）离群特征分布：模型 A 样本 2（跨样本稳定保持）

![Slide 30：6.7B 参数大模型中的离群特征模式（模型 A 样本 2）](/assets/slides/lec17/slide-30.jpg)

更换输入样本后，同一个 **6.7B 模型**在**第 4 维（第 1–12 层）**依然 100% 稳定触发全层贯穿的 $6\sigma$ 离群通道，几乎不随具体输入文本内容的变化而消失或迁移。

### Slide 31 · 大模型（6.7B 参数）离群特征分布：模型 A 样本 3（全层固定维度不变性）

![Slide 31：6.7B 参数大模型中的离群特征模式（模型 A 样本 3）](/assets/slides/lec17/slide-31.jpg)

在第三个输入样本下，该 **6.7B 模型**依然精确维持着**第 4 维全 12 层**的连续离群点亮状态，验证了 `LLM.int8()` 中观察到的“少数固定特征维度在所有层、绝大多数 Token 上稳定呈现极大离群值”的相变特征。

### Slide 32 · 大模型（6.7B 参数）离群特征分布：模型 B（第 1 维全层贯穿示例）

![Slide 32：6.7B 参数大模型中的离群特征模式（模型 B，第 1 维全层贯穿）](/assets/slides/lec17/slide-32.jpg)

在另一个独立训练的 **6.7B 参数模型**（或另一组特征维度示例）中，全层贯穿的 $6\sigma$ 离群通道则落在了**第 1 隐藏维度（第 1 行，第 1–12 层全红）**。这说明具体哪一个特征索引成为离群通道是由训练初始化与优化动力学随机对称破缺决定的，但一旦在训练后期固化，该维度就会成为跨层持久通道。

### Slide 33 · 大模型（13B 参数）离群特征分布：第 2 维全层稳定贯穿

![Slide 33：13B 参数大模型中的离群特征模式（第 2 维全层贯穿）](/assets/slides/lec17/slide-33.jpg)

当模型进一步扩大到 **13B 参数**（Slide 33），这种系统性的全层离群通道继续稳定存在（图中示为**第 2 维从第 1 层到第 12 层全层点亮**），成为所有大规模 Transformer 模型的普遍结构特性。

### Slide 34 · 功能解析：在深层目标节点执行“信息移除”

![Slide 34：离群特征的功能解析——移除信息（Removing information）](/assets/slides/lec17/slide-34.jpg)

为什么大模型要花费宝贵的表示动态范围，在固定隐藏维度上维持贯穿全部网络层的 $6\sigma$ 离群值？Slides 34–40 以**“移除 / 擦除信息（Removing information）”**为核心任务给出了清晰解答。

以 Slide 34（沿用 1.3B 小模型的样本 1 红点分布）为例：假设网络需要在深层的**第 10 层、第 3 维（品红色节点）**处抵消、抑制或移除先前层累积的某项信息。为了在残差流或激活值中一步覆盖掉原有信息，目标神经元需要接收一个幅值极大的反向偏置信号——这正需要利用 $6\sigma$ 离群节点所提供的超高动态范围。

### Slide 35 · 小模型的困境：依赖多跳折线路径中继离群信号

![Slide 35：小模型通过多跳折线路径借用离群信号擦除信息](/assets/slides/lec17/slide-35.jpg)

在缺乏固定全层离群通道的小模型里，由于高幅值离群节点只断续分布在少数层与维度上（距离第 10 层品红目标节点最近的稳定红点只延续到第 7、8 层的第 2 维），网络被迫花费多条跨越中间层的**折线多跳路径（Multi-hop Zigzag Paths，图中粗品红色连线）**来接力传递与放大信号：

- 从 **第 7 层、第 2 维（红点）** $\to$ **第 8 层、第 3 维** $\to$ **第 9 层、第 1 维** $\to$ **第 10 层、第 3 维（品红目标节点）**。

这种 3 跳中继不仅路径冗长，而且高度依赖第 7 层第 2 维处恰好出现离群激活。

### Slide 36 · 小模型脆弱性 1：输入变更导致原多跳起点离群点消失

![Slide 36：输入样本切换后原第 7 层离群点消失，多跳通路失效](/assets/slides/lec17/slide-36.jpg)

当切换为另一个输入样本时（如图中第 2 维的红点仅出现在第 6 层与第 8 层，而**第 7 层、第 2 维原本的红点消失了**），Slide 35 中那条预先连接在“第 7 层第 2 维 $\to$ 第 8 层第 3 维”上的固定权重路径便不再拥有 $6\sigma$ 高幅值信号输入，整条信息擦除链路瞬间失效！

### Slide 37 · 小模型脆弱性 2：被迫追加冗余旁路以捕获相邻层离群点

![Slide 37：小模型被迫增加额外旁路连接以兜底离群点位置漂移](/assets/slides/lec17/slide-37.jpg)

为了补救第 7 层第 2 维红点消失的问题，小模型不得不在已有折线路径之外，再额外学出一条补充连接——从当前样本仍然亮起的**第 8 层、第 2 维（红点）**连向**第 9 层、第 1 维**，再汇入**第 10 层、第 3 维（品红目标节点）**。这意味着网络必须为同一项擦除功能分配多组冗余权重路径。

### Slide 38 · 小模型脆弱性 3：离群点大幅漂移导致既有通路整体失效

![Slide 38：离群点进一步漂移至第 5–6 层，既有全部中继链路落空](/assets/slides/lec17/slide-38.jpg)

然而当再换第三个输入样本时（此时第 2 维的红点进一步提前到**第 5 层与第 6 层**，而第 7、8 层的第 2 维均为空白节点），网络在 Slides 35–37 中费尽心思搭建的两条品红色多跳通路**同时落空**！

在小模型中，由于缺乏稳定的全层离群特征通道，模型只能用大量参数与层间连接容量去“绕路、拼接与容错”，严重限制了信息清除与跨层暂存的效率。

### Slide 39 · 大模型的高效机制：通过全层离群通道实现一跳直接擦除

![Slide 39：大模型利用全层 6σ 离群通道实现单跳直接信息擦除](/assets/slides/lec17/slide-39.jpg)

反观大模型（Slide 39，以第 1 维全 12 层贯穿的 $6\sigma$ 离群通道为例）：由于这条高幅值离群通道在**每一层**都稳定可用，位于**第 10 层、第 3 维**的品红色目标节点只需要从**第 9 层、第 1 维（红点）**拉出**一条直接的单跳（1-hop）品红色连接**，即可精确引入大尺度偏置信号，一步完成对指定特征的抑制或擦除——既无需多跳中继，也不会因输入样本切换而失效。

### Slide 40 · 全层离群通道作为通用跨层信息总线：任意层的单跳读写与擦除

![Slide 40：全层离群通道作为跨层总线支持任意层的单跳读写与擦除](/assets/slides/lec17/slide-40.jpg)

Slide 40 进一步揭示了这一机制的全局普适性：当大模型在某个固定隐藏维度（图中第 4 维，第 1–12 层全红）建立起稳定的 $6\sigma$ 离群通道后，网络中**任意一层**的任意目标神经元——例如图中标出的 **第 4 层第 1 维**、**第 4 层第 3 维**（均由第 3 层第 4 维单跳连入）、**第 8 层第 3 维**（由第 7 层第 4 维单跳连入）以及 **第 10 层第 3 维**（由第 9 层第 4 维单跳连入）——都能随时通过极短的**单跳强连接**从该离群维度读取信息、暂存跨层状态或执行特征擦除。

这一机制直接解释了为何在 INT8 量化中若直接截断这不足 0.1% 的离群特征维度会导致模型困惑度崩塌（`LLM.int8()` 因此提出混合精度矩阵分解：将离群维度单独留在 FP16 计算，其余 99.9% 维度做 INT8 量化），也揭示了 `Attention Sinks`（注意力汇聚 Token）与 `ViT Registers`（视觉寄存器）背后的共同信息论本质：模型在主动开辟或征用高幅值/高权重“草稿通道”来跨层暂存与擦除全局信息。

---

## 五、超越时间序列的 Transformer（Slides 41–42）

### Slide 41 · 第三部分导览：超越时间序列的 Transformer

![Slide 41：第三部分导览——超越时间序列的 Transformer](/assets/slides/lec17/slide-41.jpg)

最后进入本讲第三部分：**超越时间序列的 Transformer（非常简略）**（Transformers beyond time series, very briefly）。

### Slide 42 · 视觉与图结构上的 Transformer 及三大共性挑战

![Slide 42：超越时间序列的 Transformer 应用与三大共性挑战](/assets/slides/lec17/slide-42.jpg)

近年研究表明，Transformer 模块不仅在时间序列与自然语言处理中威力巨大，在超越一维序列的其他模态上同样表现极其出色：

- **视觉 Transformer（Vision Transformers, ViT）**：将二维图像切分为一系列图像块并映射为 Patch Embeddings 序列输入 Transformer；在**大规模数据集（large data sets）**上，其表现超越了具备强平移不变归纳偏置的传统卷积神经网络（CNN）。
- **图 Transformer（Graph Transformers）**：将图拓扑结构（如邻接关系、最短路径距离等）直接编码进注意力矩阵之中，实现全局图节点消息传递。

无论应用在何种模态，将 Transformer 迁移到新领域都面临三个共同的核心设计挑战：

1. **序列表示与二次复杂度控制**：如何切分或表示原始数据（如像素分块 Patching、子词切分 Tokenization），使 $O(T^2)$ 的自注意力运算在计算与显存上切实可行；
2. **位置编码设计**：如何为二维网格、三维空间或非欧几里得图结构构造有效的位置嵌入（Positional Embeddings）；
3. **掩码矩阵设计**：如何根据任务因果性、局部稀疏先验或图连通性构造合适的掩码矩阵 $M$。

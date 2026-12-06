本讲由 **Tim Dettmers** 主讲（CMU 10-414 / 10-714 Fall 2026，日期：10/27），主题为 **Transformers 与自注意力机制（Transformers and Attention）**。讲义从时间序列建模的两大基本范式（隐状态循环 vs 直接预测）出发，系统引出自注意力算子与 Transformer 模块的数学定义、卷积视角下的直觉解释、位置编码与因果掩码设计，随后深入剖析大语言模型在规模扩张过程中涌现的 **$6\sigma$ 离群特征（Emergent Outliers）**、跨层暂存与信息擦除机制（串联 LLM.int8()、Attention Sinks 与 ViT Registers 三项代表性工作），最后简要展望 Transformer 在视觉与图结构等非时序模态上的扩展与共性挑战。

---

## 课程大纲（Slides 1–3）

本讲围绕以下三个核心部分展开：

1. **时间序列建模的两种范式**（The two approaches to time series modeling）
2. **自注意力机制与 Transformer**（Self-attention and Transformers）
3. **超越时间序列的 Transformer（简介）**（Transformers beyond time series, very briefly）

---

## 一、时间序列建模的两种范式（Slides 4–8）

### 1.1 时间序列预测任务定义（Slide 4）

回顾前序课程中的基础时间序列预测问题：给定输入序列 $x_1, x_2, x_3, \dots, x_T$，模型需要逐时间步输出预测 $y_1, y_2, y_3, \dots, y_T$。更本质地，时间序列预测任务可形式化为学习一个带参函数 $f_\theta$：

$$
y_{1:T} = f_\theta(x_{1:T})
$$

其核心约束是**因果性（Causality）**：第 $t$ 步的输出 $y_t$ **只能依赖于截至当前时刻的输入 $x_{1:t}$**，而不能访问任何未来时刻 $x_{t+1:T}$ 的信息。实现这一因果映射存在多种方法，它们并不一定需要依赖循环神经网络（RNN）的隐状态表示。

### 1.2 范式一：RNN 的“隐状态”方法（Slide 5）

RNN 对时间序列采用**隐状态（Latent State）**建模思路：在每个时间步 $t$ 维护一个定长隐状态向量 $h_t$，用以压缩并总结截至时刻 $t$ 的**全部历史信息**：

$$
h_0 \xrightarrow{x_1} h_1 \xrightarrow{x_2} h_2 \xrightarrow{x_3} h_3 \to \cdots, \qquad y_t = g(h_t)
$$

- **优点（Pros）**：理论上拥有“无限长度”的历史记忆能力，且历史信息被压缩为紧凑的定长表示（Compact Representation）。
- **缺点（Cons）**：早期历史状态到当前时刻之间存在极长的“计算路径（Compute Path）”，导致反向传播时出现严重的**梯度消失 / 梯度爆炸（Vanishing / Exploding Gradients）**问题，难以有效学习长程依赖；同时时间步之间存在强串行依赖。

### 1.3 范式二：“直接预测”方法（Slide 6）

与维护递归隐状态相对，**直接预测（Direct Prediction）**方法直接将截至时刻 $t$ 的所有历史输入映射为输出 $y_t$：

$$
y_t = f_\theta(x_{1:t})
$$

这只需要函数 $f_\theta$ 能够处理变长输入序列（例如 $y_1$ 仅看 $\{x_1\}$，$y_2$ 看 $\{x_1, x_2\}$，$y_3$ 看 $\{x_1, x_2, x_3\}$，$y_4$ 看 $\{x_1, x_2, x_3, x_4\}$）。

- **优点（Pros）**：通常能以**更短的计算路径**直接从历史输入映射到当前状态，缓解梯度消失并利于并行计算。
- **缺点（Cons）**：不存在紧凑的定长状态表示；在实践中受限于计算与显存预算，只能处理**有限长度的历史窗口（Finite History）**。

### 1.4 用 CNN 实现直接预测：时序卷积网络（Slide 7）

构造直接预测函数 $f_\theta$ 最直观的方式之一是使用全卷积网络，即**时序卷积网络（Temporal Convolutional Networks, TCNs）**。

核心结构约束在于卷积必须是**因果卷积（Causal Convolution）**：第 $i+1$ 层在时刻 $t$ 的隐藏表示 $z_t^{(i+1)}$ 只能依赖于第 $i$ 层在过去 $k$ 个时间步内的表示：

$$
z_t^{(i+1)} \text{ 仅依赖于 } z_{t-k:t}^{(i)}
$$

通过逐层堆叠因果一维卷积（$x_{1:T} \to z^{(1)}_{1:T} \to z^{(2)}_{1:T} \to \cdots \to y_{1:T}$），高层神经元的感受野随层数线性扩展。此类架构已有诸多成功应用，代表作包括用于语音波形生成的 **WaveNet**（van den Oord et al., 2016）。

### 1.5 CNN 在密集预测任务中的局限（Slide 8）

尽管因果卷积结构简洁，但 CNN 在时间序列密集预测（Dense Prediction）中存在显著短板：**单层卷积的感受野（Receptive Field）通常较小** $\Longrightarrow$ 必须堆叠很深的网络才能融合较远的历史信息。

常见的缓解手段各有明显代价：

| 潜在改进方案 | 核心局限与代价 |
| :--- | :--- |
| **增大卷积核尺寸（Increase kernel size）** | 会同步显著增加网络参数量与计算开销 |
| **引入池化层（Pooling layers）** | 下采样会压缩时间分辨率，不适用于需要逐时间步输出完整 $y_{1:T}$ 的密集预测任务 |
| **空洞 / 膨胀卷积（Dilated convolutions）** | 通过跨步采样扩大感受野，但会“跳过（skip over）”部分历史状态与输入细节 |

---

## 二、自注意力机制与 Transformer（Slides 9–40）

### 2.1 深度学习中的“注意力”机制起源（Slide 10）

在深度神经网络中，**注意力（Attention）**泛指任何“先对各个状态赋予权重，再进行加权组合（weighted and then combined）”的机制。以多层 RNN 的顶层隐状态 $h_1^{(k)}, \dots, h_T^{(k)}$ 为例，经典加权汇聚形式为：

$$
z_t = \theta^\top h_t^{(k)}, \qquad w = \operatorname{softmax}(z), \qquad \bar{h} = \sum_{t=1}^{T} w_t h_t^{(k)}
$$

该机制最早引入 RNN 中，目的是在解码或分类时不再“仅仅”依赖最后一个时间步的隐状态 $h_T^{(k)}$，而是以一种更通用的方式动态汇总全部时间步的隐状态。

### 2.2 自注意力算子的数学定义（Slide 11）

**自注意力（Self-Attention）**是注意力机制的一种特定且高度矩阵化的形式。给定三个输入矩阵 $K, Q, V \in \mathbb{R}^{T \times d}$——分别称为“键（Keys）”、“查询（Queries）”与“值（Values）”（讲义幽默地指出，这是深度学习领域中“语义直观性最差的命名之一”）：

$$
K = \begin{bmatrix} - & k_1^\top & - \\ - & k_2^\top & - \\ & \vdots & \\ - & k_T^\top & - \end{bmatrix}, \qquad
Q = \begin{bmatrix} - & q_1^\top & - \\ - & q_2^\top & - \\ & \vdots & \\ - & q_T^\top & - \end{bmatrix}, \qquad
V = \begin{bmatrix} - & v_1^\top & - \\ - & v_2^\top & - \\ & \vdots & \\ - & v_T^\top & - \end{bmatrix}
$$

本讲将自注意力算子定义为：

$$
\operatorname{SelfAttention}(K, Q, V) = \operatorname{softmax}\!\left(\frac{KQ^\top}{d^{1/2}}\right) V
$$

> **记号对照说明**：本讲幻灯片（Slides 11, 13, 14, 17）沿用 $KQ^\top$ 写法（将 $K$ 与 $Q$ 的角色记号与 Vaswani et al. 原论文中的 $\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$ 对调）；由于二者在 $K, Q$ 均为输入线性投影时完全对称，只要明确按行施加 $\operatorname{softmax}$ 即可保持数学等价。

### 2.3 从卷积视角理解自注意力（Slide 12）

Tim Dettmers 在本页借用卷积神经网络中的两个经典概念，为自注意力与多头机制提供特征层面的深刻直觉：

1. **特征检测器（Feature Detectors）**：引自 Tim Dettmers 2015 年博客（`https://timdettmers.com/2015/03/26/convolution-deep-learning/`）。将人像图（Padded Input）与局部眼耳纹理卷积核（Padded Kernel）做互相关（Cross-Correlation）运算，输出响应图会在模板精确匹配的位置出现尖锐峰值。同理，自注意力中的点积相似度（如 $k_i^\top q_j$）本质上是在序列维度上执行的**动态互相关特征检测**——只不过“卷积核”不再是静态权重，而是由当前输入动态生成的向量。
2. **分组卷积（Grouped Convolution）**：引自 AlexNet 论文（Krizhevsky et al., *ImageNet Classification with Deep Convolutional Neural Networks*, Figure 3）。该图展示了第一层在 $224 \times 224 \times 3$ 图像上学习到的 96 个 $11 \times 11 \times 3$ 卷积核：当年受限于显存将卷积拆分到两张 GPU 上做分组卷积后，GPU 1 上的前 48 个卷积核自发演化为对颜色不敏感的**频率/方向边缘检测器**，而 GPU 2 上的后 48 个卷积核则自发演化为**颜色与色块检测器**。这正是**多头自注意力（Multi-Head Attention）**的核心洞见：将隐藏维切分为多个独立子空间（头），能够促使不同注意力头各司其职，捕捉正交的句法、位置与语义特征，而无需相互干扰。

### 2.4 自注意力的详细结构与核心性质（Slide 13）

![Lecture 17 Slide 13：自注意力算子的行级 Softmax 结构、T×T 权重矩阵及三大核心性质](/assets/images/lec17_s13.png)

如 Slide 13 所示，在 $\operatorname{softmax}\!\left(\frac{KQ^\top}{d^{1/2}}\right)V$ 中：
- 括号内的 $\frac{KQ^\top}{d^{1/2}}$ 生成一个 $T \times T$ 的注意力分数/“权重”矩阵；
- $\operatorname{softmax}$ **按行施加（Applied rowwise）**，使每一行成为概率分布，再右乘值矩阵 $V$ 完成对所有时间步值的加权聚合。

自注意力具备以下三条关键性质：

1. **置换等变性（Permutation Equivariance）**：对 $K, Q, V$ 的行施加任意相同的置换（即打乱时间步顺序），输出结果仅发生完全相同的行置换（讲义注明：常被称为“置换不变”，更严谨地说是**置换等变**）。这说明纯自注意力本身**不感知序列顺序**。
2. **全时域直接交互（Global Interaction）**：允许任意两个时刻的 $k_t, q_t, v_t$ 之间直接产生影响，计算路径长度为 $O(1)$，彻底克服了 RNN 的长路径梯度衰减与 CNN 的局部感受野瓶颈。
3. **二次复杂度瓶颈**：幻灯片指出其代价为 $O(T^2 + Td)$，且由于非线性算子 $\operatorname{softmax}$ 直接作用在完整的 $T \times T$ 矩阵上，无法像纯线性连乘那样通过改变矩阵乘法结合律（先算 $Q^\top V$）来轻易降阶。

> **系统复杂度精确注记**：若严格区分显存与算力开销，显式构造 $T \times T$ 注意力矩阵的**空间复杂度**为 $O(T^2 + Td)$，而完成 $KQ^\top$ 与 $P V$ 两次矩阵乘法的**计算复杂度（FLOPs）**为 $O(T^2 d)$。无论从算力还是显存看，随序列长度 $T$ 的二次增长都是长上下文推理的核心系统瓶颈。

### 2.5 Transformer 模块（Transformer Block，Slide 14）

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

模块内部数据流如下（对应 Slide 14 右侧结构图）：
- `Input` 分支进入 `Self-attention` 子模块（分别经 $Q, K, V$ 投影 $\to$ `Multiply` $\to$ `Softmax` $\to$ `Multiply`），并与 `Input` 残差相加后经过 `Normalize`；
- 随后进入 `Feed Forward`（两层线性变换夹 `ReLU` 非线性），再与前级输出残差相加并经过 `Normalize` 得到 `Output`。

讲义指出：Transformer Block 表面上略显复杂，但本质上只是**自注意力 + 线性层与 ReLU，再在关键位置加入残差连接与归一化**；而且残差与归一化的具体安放位置在实践中经常被调整（例如现代大模型普遍改用 Pre-LN、RMSNorm 与 SwiGLU/GELU）。

### 2.6 用于时间序列的 Transformer（Slide 15）

Transformer 架构通过堆叠一系列包含自注意力与前馈层的模块来处理时间序列：

$$
Z^{(i+1)} = \operatorname{Transformer}\!\left(Z^{(i)}\right)
$$

输入序列矩阵 $X = [x_1, x_2, x_3, \dots, x_T]^\top$ 逐层经过 $Z^{(1)}, Z^{(2)}, \dots$ 直至输出 $Y = [y_1, y_2, y_3, \dots, y_T]^\top$。其核心系统优势在于：**在给定的时间窗口（Time Slice）内，所有时间步可以完全并行处理**，彻底消除了 RNN 训练阶段按时间步串行递归的瓶颈，从而能充分压榨现代 GPU 的矩阵并行算力。

### 2.7 位置编码（Positional Encodings，Slide 16）

由于自注意力算子对序列顺序具有置换等变性（缺乏固有位置感知），为了解决“顺序无关性（Order Invariance）”问题，需在输入中叠加**位置编码（Positional Encoding）**，将每个元素与其在序列中的位置索引关联起来：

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

其中角频率 $\omega_i\;(i = 1, \dots, n)$ 通常按**对数调度（Logarithmic Schedule）**选取（即高频与低频跨越多个数量级，形成类似二进制计数器的多尺度位置签名）。

> **实现注记**：正如 Slide 16 底部补充的，实际工程中并不是直接加在原始低维输入 $X$ 上，而是加在 $X$ 经过词嵌入或线性投影得到的 **$d$ 维表示**上（且原始 Transformer 交替使用 $\sin$ 与 $\cos$ 成对编码）。

### 2.8 掩码自注意力（Masked Self-Attention，Slide 17）

![Lecture 17 Slide 17：通过上三角无穷大掩码矩阵 M 阻断未来时间步的非因果信息泄漏](/assets/images/lec17_s17.png)

在自回归时间序列预测或语言建模中，全连接自注意力会导致第 $t$ 步看到未来时刻 $t+1, \dots, T$ 的信息，即产生**非因果依赖（Acausal Dependencies）**。为解决这一问题，需要对 $\operatorname{softmax}$ 算子施加**因果掩码（Causal Mask）**，强制所有“未来”时间步的注意力权重严格为零：

$$
\operatorname{softmax}\!\left(\frac{KQ^\top}{d^{1/2}} - M\right) V, \qquad
M_{ij} = \begin{cases}
0, & i \ge j \text{（当前与历史位置，下三角含对角线）} \\
+\infty, & i < j \text{（未来位置，严格上三角）}
\end{cases}
$$

当分数减去 $+\infty$ 后，$\exp(-\infty) = 0$，从而在数学上彻底切断未来信息流。

**关键系统实现洞见（Slide 17）**：尽管从理论上讲，既然上三角元素最终都会被置零，我们似乎可以“避免”计算这些无效项；但在实际 GPU 硬件执行中，**直接调用高度优化的稠密矩阵乘法（GEMM）完整算出 $T \times T$ 矩阵后再施加掩码，往往比手写不规则三角矩阵乘法更快**（后续课程将进一步介绍在分块内核层面如何结合 FlashAttention 跳过全掩码块）。

---

## 三、大模型中的涌现离群特征：跨层信息暂存与擦除机制（Slides 18–40）

本讲后半部分是主讲人 Tim Dettmers 结合其标志性系统研究，深入揭示大规模 Transformer 内部表征动力学的一组专题。核心命题是：**Transformer 中的大尺度离群激活值（Outliers）并非噪声，而是模型自发演化出的“跨层临时信息存储器”与“信息擦除通道”。**

### 3.1 三项前沿研究的统一图景（Slide 18）

![Lecture 17 Slide 18：离群特征跨层暂存信息——串联 LLM.int8() 涌现相变曲线、ViT 无 Register 时的背景伪影与 StreamingLLM 的 Attention Sink 机制](/assets/images/lec17_s18.png)

Slide 18 将三个看似独立的大模型与视觉 Transformer 现象统一起来：

1. **LLM.int8() 与涌现特征（Emergent Features）**
   - 论文：*LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*（Tim Dettmers, Mike Lewis, Younes Belkada, Luke Zettlemoyer, 2022）及博客 *LLM.int8() and Emergent Features*（2022-08-17）。
   - **相变曲线（Slide 18 右上图）**：横轴为 C4 验证集困惑度（Perplexity，从 35 递减至约 12，代表模型规模增大与能力增强），纵轴为“受离群特征影响的层数百分比（蓝线）”与“受影响的 Token 百分比（黄线）”。当 C4 困惑度跨越约 $13\text{--}14$ 的临界阈值（对应约 **6.7B 参数**规模）时，发生陡峭相变——受离群特征影响的层数骤增至 **100%**，受影响的 Token 比例跃升至 **75% 以上**。
2. **StreamingLLM 与注意力汇聚（Attention Sinks）**
   - 论文：*Efficient Streaming Language Models with Attention Sinks*（Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis）。
   - **机制（Slide 18 右下图）**：在滑动窗口流式推理中，若简单丢弃序列最开头的几个 Token，语言模型困惑度会瞬间崩溃；但如果永久保留序列最初的少数几个 Token 作为 **Attention Sink（黄色列）**，再搭配最近 $L$ 个缓存 Token 的滑动窗口（蓝/红色块）并驱逐中间历史 Token，模型即可稳定处理无限长流式输入。这是因为 $\operatorname{softmax}$ 强制每行权重之和为 1，当注意力头不需要关注任何语义 Token 时，便将多余概率质量倾倒至起始 Token。
3. **Vision Transformers 需要寄存器（ViT Registers）**
   - 论文：*Vision Transformers Need Registers*（Timothée Darcet, Maxime Oquab, Julien Mairal, Piotr Bojanowski）。
   - **现象（Slide 18 中下图）**：在未添加寄存器的 DeiT-III、OpenCLIP 与 DINOv2 中，特征范数热力图上会出现大量孤立的高范数亮点（离群 Patch），且它们普遍分布在几乎不含语义信息的**纯色背景区域**——ViT 实际上在“征用”这些低信息背景 Patch 当作全局临时草稿本（Scratchpad）；若在输入序列中显式加入若干可学习的 **Register Tokens**，这些背景离群伪影便会彻底消失，同时下游性能提升。

### 3.2 跨模型规模的 $6\sigma$ 离群特征演化规律（Slides 19–33）

Slides 19–33 通过一组由 12 层（横轴）$\times$ 5 个隐藏特征维度（纵轴）构成的网络示意图，直观对比了不同参数规模下超过 $6\sigma$（6 倍标准差）的离群激活节点（红色圆点）在不同输入样本下的分布规律：

| 模型参数规模 | 对应幻灯片 | $6\sigma$ 离群特征的空间与跨层分布形态 |
| :--- | :--- | :--- |
| **350M 参数（小模型）** | Slides 19–22 | 离群值极为稀疏、孤立且随机：有时全网无离群点（Slide 19），有时仅在零星单个层、随机单个维度闪现 1–2 个红点（Slides 20–22），在不同输入间毫无固定位置规律。 |
| **1.3B 参数（小模型）** | Slides 23–25 | 开始出现局部跨层连贯性：例如在第 6–8 层的第 2 特征维度上，三个相邻层稳定地连续出现红点，但其余维度与层位仍以随机散点为主。 |
| **2.7B 参数（中小模型）** | Slides 26–28 | 跨层离群链条显著拉长：特定隐藏维度（如第 2 维）在较长区段（如第 1–2 层与第 8–11 层）反复亮起，呈现出半持久化的纵向通道雏形，但仍未贯穿全部网络层。 |
| **6.7B 参数（大模型相变点）** | Slides 29–32 | **系统性全层离群通道涌现！** 某一个固定的隐藏维度（如 Slides 29–31 中的第 4 维，或 Slide 32 中的第 1 维）在**从第 1 层到第 12 层的每一层**全部持续出现 $6\sigma$ 离群值，形成贯穿全网的稳定“纵向特征高速公路”。 |
| **13B 参数（大模型）** | Slide 33 | 系统性贯穿全层的离群特征通道继续稳定存在于极少数固定隐藏维度（如第 2 维全层点亮），成为大规模 Transformer 的普遍结构特性。 |

### 3.3 离群通道的功能解释：信息擦除与一跳读写（Slides 34–40）

为什么大模型要花费宝贵的表示动态范围，在固定隐藏维度上维持贯穿全部网络层的 $6\sigma$ 离群值？Slides 34–40 以**“移除 / 擦除信息（Removing Information）”**为核心任务给出了清晰解答：

- **小模型中的困境（Slides 34–38）**：假设网络需要在深层某个神经元（品红色节点）处抵消或移除先前层累积的冗余信息。在缺乏固定全层离群通道的小模型里，由于高幅值离群节点位置飘忽不定且不连续，网络被迫借助多条跨越 3–4 个中间层的**折线多跳路径（Multi-hop Zigzag Paths）**来拼凑大权重信号以抵消目标激活；一旦换一个输入样本导致原本的红点消失或移位（Slides 36–38），整条信息擦除通路就会失效或必须重新绕路，极大浪费网络容量。
- **大模型中的高效机制（Slides 39–40）**：

![Lecture 17 Slide 40：固定隐藏维度上的全层 6σ 离群通道使任意网络层均可通过单跳强连接高效写入或擦除信息](/assets/images/lec17_s40.png)

如图（Slide 40）所示，当大模型在某一固定隐藏维度（红点贯穿整行）建立起全层稳定的 $6\sigma$ 离群通道后，网络中**任意一层**的任意目标神经元（品红色节点，如第 4、8、10 层）都只需要**一条直接的单跳连接（1-hop Connection）**，即可从该高幅值离群维度精确读取大尺度偏置信号，一步完成对特定特征的抑制、擦除或跨层暂存信息提取。

这一机制直接解释了为何在 INT8 量化中若直接截断这不足 0.1% 的离群特征维度会导致模型困惑度崩塌（`LLM.int8()` 因此提出混合精度矩阵分解：将离群维度单独留在 FP16 计算，其余 99.9% 维度做 INT8 量化），也揭示了 Attention Sinks 与 ViT Registers 背后的共同信息论本质。

---

## 四、超越时间序列的 Transformer（Slides 41–42）

本讲最后简要概述了 Transformer 模块向非时间序列模态的推广（Slide 42）。近年研究表明，Transformer 的通用计算范式远不止适用于一维时间序列或自然语言：

- **视觉 Transformer（Vision Transformers, ViT）**：将二维图像切分为一系列图像块并映射为 Patch Embeddings 序列输入 Transformer；在**大规模数据集**上，其表现超越了具备强平移不变归纳偏置的传统卷积神经网络（CNN）。
- **图 Transformer（Graph Transformers）**：将图拓扑结构（如邻接关系、最短路径距离等）编码进注意力矩阵之中，实现全局图节点消息传递。

无论应用在何种模态，将 Transformer 迁移到新领域都面临三个共同的核心设计挑战：

1. **序列表示与二次复杂度控制**：如何切分或表示原始数据（如像素分块 Patching、子词切分 Tokenization），使 $O(T^2)$ 的自注意力运算在计算与显存上切实可行；
2. **位置编码设计**：如何为二维网格、三维空间或非欧几里得图结构构造有效的位置嵌入（Positional Embeddings）；
3. **掩码矩阵设计**：如何根据任务因果性、稀疏先验或图连通性构造合适的掩码矩阵 $M$。

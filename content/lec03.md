本讲为 CMU 10-414 / 10-714 *Deep Learning Systems: Algorithms and Implementation*（Fall 2026）第 3 讲完整讲义逐页译注，由 Tim Dettmers 主讲（共同讲师 Tianqi Chen）。本讲承接 [Lecture 02](../lec02/) 的线性 Softmax 回归，系统展开三个核心主题：从线性假设类到非线性特征映射的演进、多层全连接神经网络的定义与逼近能力，以及矩阵批量形式下的手动反向传播与向量-雅可比积（VJP），为 [Lecture 04](../lec04/) 的自动微分奠定基础。

---

## 课程导引与大纲（Slides 1–3）

### Slide 01 · 课程标题：“手动”神经网络

![Slide 01：Deep Learning Systems 第 3 讲封面——“Manual” Neural Networks](/assets/slides/lec03/slide-01.jpg)

- **课程名称**：*Deep Learning Systems: Algorithms and Implementation*（深度学习系统：算法与实现）
- **本讲主题**：“Manual” Neural Networks（“手动”神经网络）
- **授课教师**：Tim Dettmers（本讲主讲，*this time*）与 Tianqi Chen（陈天奇）
- **开课院校**：Carnegie Mellon University（卡内基梅隆大学）

### Slide 02 · 课程大纲（总览）

![Slide 02：本讲内容大纲——非线性假设类、神经网络与反向传播](/assets/slides/lec03/slide-02.jpg)

本讲内容分为三个核心部分：

1. **从线性假设类到非线性假设类**（From linear to nonlinear hypothesis classes）
2. **神经网络**（Neural networks）
3. **反向传播，即梯度计算**（Backpropagation, i.e., computing gradients；原版幻灯片此处拼作 `computiing`）

### Slide 03 · 章节导引：从线性假设类到非线性假设类

![Slide 03：大纲高亮第一部分——从线性假设类到非线性假设类](/assets/slides/lec03/slide-03.jpg)

进入第一部分：**从线性假设类到非线性假设类**（From linear to nonlinear hypothesis classes）。大纲其余两项（Neural networks 与 Backpropagation）置灰待讲。

---

## 一、从线性假设类到非线性假设类（Slides 4–7）

### Slide 04 · 线性假设类的局限性

![Slide 04：线性假设类的形式化定义与二维输入空间线性划分示意图](/assets/slides/lec03/slide-04.jpg)

回顾上一讲（[Lecture 02](../lec02/)）：我们需要一个假设函数（hypothesis function），将输入空间 $\mathbb{R}^n$ 中的样本映射到输出空间 $\mathbb{R}^k$（各类别的 logits）。为此，我们最初采用的是**线性假设类**（linear hypothesis class）：

$$
h_\theta(x) = \theta^T x, \qquad \theta \in \mathbb{R}^{n \times k}
$$

该分类器的本质是对输入构造 $k$ 个线性函数，并预测得分最大的那一类：在几何上，这等价于将整个输入空间划分为 $k$ 个分别对应各个类别的**线性区域**（linear regions）。

- **右侧示意图解析**：二维特征平面 $(x_1, x_2)$ 被黑色点虚线切分为三个凸多边形线性区域——上方淡蓝色区域对应蓝色圆点类，左下淡橙色区域对应橙色五角星类，右下淡绿色区域对应绿色方块类。线性假设类只能产生此类直线边界划分。

### Slide 05 · 非线性分类边界与特征映射

![Slide 05：同心嵌套分布的非线性分类问题与特征映射思路](/assets/slides/lec03/slide-05.jpg)

如果面对的数据**无法**通过一组线性区域加以分隔，该如何处理？我们需要一种方法，能够借助一组**非线性分类边界**（nonlinear set of class boundaries）来区分这些数据点。

- **一个思路**（One idea）：先将原始数据映射到某些（可能维度更高的）**特征**（*features*）空间，再在这些特征上应用线性分类器：

$$
h_\theta(x) = \theta^T \phi(x)
$$

$$
\theta \in \mathbb{R}^{d \times k}, \qquad \phi : \mathbb{R}^n \to \mathbb{R}^d
$$

- **右侧示意图解析**：二维平面 $(x_1, x_2)$ 中三类样本呈同心环状嵌套分布——中心聚集绿色方块，中层为蓝色圆点环，外层为橙色五角星环。任何直线决策边界的组合都无法将这三类样本分开，必须先经过非线性特征映射 $\phi(x)$。

### Slide 06 · 如何构造特征函数

![Slide 06：特征函数构造的两条路径以及线性特征映射失效的证明](/assets/slides/lec03/slide-06.jpg)

如何构造特征函数 $\phi$？主要有两条途径：

1. **手工特征工程**：针对具体任务人工设计相关特征（机器学习的“传统”做法，the "old" way of doing machine learning）。
2. **从数据中自动学习**：令特征函数本身直接从数据中学习得到（机器学习的“现代”做法，the "new" way of doing ML）。

**初步尝试**（First take）：如果我们对 $\phi$ 再次选用线性函数，即令

$$
\phi(x) = W^T x
$$

这能否带来非线性边界？答案是**行不通**（Doesn't work），因为它最终只等价于另一个单一的线性分类器：

$$
h_\theta(x) = \theta^T \phi(x) = \theta^T W^T x = \tilde{\theta} x
$$

（注：若按参数列矩阵记作 $\tilde{\theta} = W\theta$，则写作 $\tilde{\theta}^T x$；原版幻灯片中将 $\theta^T W^T$ 合并简记为 $\tilde{\theta}$。）线性变换的复合仍是线性变换，无法扩展假设类的表达能力。

### Slide 07 · 非线性特征

![Slide 07：线性变换叠加非线性函数构造非线性特征与随机傅里叶特征示例](/assets/slides/lec03/slide-07.jpg)

那么什么方法才真正有效？答案是：对线性特征施加**几乎任意**（*any*）非线性函数：

$$
\phi(x) = \sigma(W^T x)
$$

其中 $W \in \mathbb{R}^{n \times d}$，而 $\sigma : \mathbb{R}^d \to \mathbb{R}^d$ 几乎可以是**任意**非线性函数。

- **示例**：令 $W$ 为一个（固定的）随机高斯采样矩阵，并令 $\sigma$ 为余弦函数 $\cos(\cdot)$ $\implies$ 即得到**随机傅里叶特征**（random Fourier features），它在许多机器学习问题上都表现非常出色。
- **进一步引申**：但也许我们希望**同时训练矩阵 $W$** 来最小化损失函数？或者我们希望将**多层特征复合**（compose multiple features together）在一起？这便直接引出了神经网络。

---

## 二、神经网络（Slides 8–14）

### Slide 08 · 章节导引：神经网络

![Slide 08：大纲高亮第二部分——神经网络](/assets/slides/lec03/slide-08.jpg)

进入第二部分：**神经网络**（Neural networks）。其余两项置灰。

### Slide 09 · 神经网络与深度学习的定义

![Slide 09：神经网络、深度网络与深度学习的现代工程定义](/assets/slides/lec03/slide-09.jpg)

- **神经网络**（*neural network*）指代一类特定的假设类，它由**多个带参数的可微函数（亦称“层”，layers）以任意方式复合而成，以产生最终输出**（multiple, parameterized differentiable functions composed together in any manner to form the output）。
- 该术语源于生物学启发，但在当下，几乎任何符合上述定义的假设函数都被称为神经网络。
- “深度网络”（Deep network）只是“神经网络”的同义词，而“深度学习”（deep learning）仅表示“使用神经网络作为假设类的机器学习”——我们不妨停止假装“深度”除了“不只是线性”之外还有什么硬性门槛。
  - 不过不可否认的是，现代神经网络确实会将**大量**（a *lot* of）函数复合在一起，因此用“深度”来修饰通常也非常贴切。

### Slide 10 · “两层”神经网络

![Slide 10：两层神经网络的单样本形式、批量矩阵形式与层间拓扑示意图](/assets/slides/lec03/slide-10.jpg)

我们从最简单形式的神经网络入手——本质上就是前文提出的非线性特征，只不过现在**两组权重都作为可学习参数**：

$$
h_\theta(x) = W_2^T \sigma(W_1^T x)
$$

$$
\theta = \{W_1 \in \mathbb{R}^{n \times d},\; W_2 \in \mathbb{R}^{d \times k}\}
$$

其中 $\sigma : \mathbb{R} \to \mathbb{R}$ 是一个**逐元素**（*elementwise*）作用于向量的非线性激活函数（例如 sigmoid、ReLU）。

写成**批量矩阵形式**（batch matrix form，其中 $X \in \mathbb{R}^{m \times n}$ 按行堆叠 $m$ 个样本）：

$$
h_\theta(X) = \sigma(X W_1) W_2
$$

- **右侧结构图解析**：三个竖直圆角矩形自左向右依次连接——左侧输入向量 $x$ 经由权重矩阵 $W_1$ 映射到中间更高的隐藏层表示（对应 $d$ 维非线性特征），再经由权重矩阵 $W_2$ 映射到右侧较短的输出向量 $h_\theta$（对应 $k$ 维类别 logits）。

### Slide 11 · 通用函数逼近定理（一维情形）

![Slide 11：一维情形下的通用函数逼近定理陈述与分段线性构造证明思路](/assets/slides/lec03/slide-11.jpg)

**定理（一维情形）**（Theorem, 1D case）：给定任意光滑函数 $f : \mathbb{R} \to \mathbb{R}$、闭区间 $\mathcal{D} \subset \mathbb{R}$ 以及任意精度 $\epsilon > 0$，我们都可以构造一个**单隐藏层神经网络** $\hat{f}$，使得：

$$
\max_{x \in \mathcal{D}} \left| f(x) - \hat{f}(x) \right| \le \epsilon
$$

**证明思路**（Proof）：在区域 $\mathcal{D}$ 上选取一组稠密采样点 $\left(x^{(i)}, f(x^{(i)})\right)$，并构造一个精确穿过这些采样点的神经网络（见下一页）。由于该神经网络所表示的函数是**分段线性**（piecewise linear）的，而目标函数 $f$ 是光滑的，只要将采样点 $x^{(i)}$ 选得足够密集，就能以任意高的精度逼近目标函数 $f$。

### Slide 12 · 通用函数逼近的 ReLU 构造示意图

![Slide 12：单隐藏层 ReLU 网络带偏置表达式与待逼近一维光滑函数曲线](/assets/slides/lec03/slide-12.jpg)

假设采用带偏置项（w/ bias）的单隐藏层 ReLU 神经网络：

$$
\hat{f}(x) = \sum_{i=1}^{d} \pm \max\{0, w_i x + b_i\}
$$

**逼近函数的可视化构造**（Visual construction of approximating function）：

- **下方示意图解析**：横轴为 $x$，纵轴为 $f(x)$，图中绘制了一条具有多个波峰与波谷的蓝色光滑曲线。在课堂演示中，通过依次叠加带符号的 ReLU 折线基函数 $\pm \max\{0, w_i x + b_i\}$：每个神经元在拐点 $x^{(i)} = -b_i / w_i$ 处由零开始激活并引入新的斜率增量 $\pm w_i$，从而从左到右逐段精确折线插值经过所有采样点 $\left(x^{(i)}, f(x^{(i)})\right)$。当采样间隔趋于零时，该分段线性折线在闭区间上一致收敛于蓝色光滑曲线。

### Slide 13 · 全连接深度网络（MLP）

![Slide 13：L 层全连接深度网络（MLP）链式结构图与批量矩阵递推公式](/assets/slides/lec03/slide-13.jpg)

更一般形式的 $L$ 层神经网络——亦称**多层感知机**（Multi-layer perceptron, MLP）、**前馈网络**（feedforward network）或**全连接网络**（fully-connected network）——其批量矩阵递推形式如下：

$$
Z_{i+1} = \sigma_i(Z_i W_i), \qquad i = 1, \dots, L
$$

$$
Z_1 = X, \qquad h_\theta(X) = Z_{L+1}
$$

$$
\left[ Z_i \in \mathbb{R}^{m \times n_i}, \quad W_i \in \mathbb{R}^{n_i \times n_{i+1}} \right]
$$

其中非线性激活函数 $\sigma_i : \mathbb{R} \to \mathbb{R}$ 逐元素作用（通常输出层 $\sigma_L$ 取恒等映射以直接输出 logits），全部可学习参数为：

$$
\theta = \{W_1, \dots, W_L\}
$$

（也可以根据需要选择性地加上偏置项，*Can also optionally add bias term*。）

- **左侧结构图解析**：从左至右依次串联的圆角矩形表示各层激活矩阵 $Z_1 \xrightarrow{W_1} Z_2 \xrightarrow{W_2} \cdots \xrightarrow{W_L} Z_{L+1}$，每一步经由对应层的权重矩阵 $W_i$ 与逐元素非线性 $\sigma_i$ 完成前向变换。

### Slide 14 · 为什么使用深度网络？

![Slide 14：关于“为何需要深度网络”的三种常见论点与犀利反驳对比](/assets/slides/lec03/slide-14.jpg)

本页以三列图标对照的形式，点评了关于“为什么使用深度网络”的三种经典说法：

| 示意图 | 常见论点 | 讲义犀利回应 |
| :--- | :--- | :--- |
| 大脑剪影图标 | “它们像人脑一样工作！”（They work like the brain!） | “……其实并不是！”（… no they don’t!） |
| 多层树状电路图标（5 节点 $\to$ 3 节点 $\to$ 1 节点） | “深层电路已被证明更高效！”（Deep circuits are provably more efficient!） | “……那是在表示神经网络实际上根本学不会的函数（例如奇偶校验函数 parity）时！”（… at representing functions neural networks cannot actually learn (e.g. parity)!） |
| 问号图标 `?` | “从经验上看，在固定参数量下深层网络似乎表现更好！”（Empirically it seems like they work better for a fixed parameter count!） | “……好吧，这个可以接受！”（… okay!） |

---

## 三、反向传播与梯度计算（Slides 15–22）

### Slide 15 · 章节导引：反向传播

![Slide 15：大纲高亮第三部分——反向传播（梯度计算）](/assets/slides/lec03/slide-15.jpg)

进入第三部分：**反向传播，即梯度计算**（Backpropagation, i.e., computing gradients；原版幻灯片拼作 `computiing`）。前两项置灰。

### Slide 16 · 机器学习框架下的神经网络优化

![Slide 16：神经网络作为假设类接入交叉熵损失与 SGD 优化框架](/assets/slides/lec03/slide-16.jpg)

回顾 [Lecture 02](../lec02/) 中机器学习算法的“三大要素”（原版幻灯片引号略多，写作 `"three" ingredients"`）：神经网络只确定了其中的**假设类**这一项，我们仍然需要：

- **损失函数**（Loss function）：依然采用交叉熵损失（cross entropy loss），与上一讲相同。
- **优化过程**（Optimization procedure）：依然采用随机梯度下降（SGD），与上一讲相同。

换言之，我们依然求解同一个优化问题：

$$
\operatorname*{minimize}_{\theta} \; \frac{1}{m} \sum_{i=1}^{m} \ell_{ce}\!\left(h_\theta(x^{(i)}), y^{(i)}\right)
$$

优化方法仍然是 SGD，唯一的区别在于 $h_\theta(x)$ 现在是一个神经网络。为此，我们必须能够对参数集合 $\theta$ 中的每一个元素高效计算梯度 $\nabla_\theta \ell_{ce}\!\left(h_\theta(x^{(i)}), y^{(i)}\right)$。

### Slide 17 · 两层神经网络的梯度推导：输出层权重

![Slide 17：两层神经网络批量矩阵形式下输出层权重 W2 的梯度推导](/assets/slides/lec03/slide-17.jpg)

下面我们完整推导一个简单两层神经网络在批量矩阵形式下的梯度，即计算：

$$
\nabla_{\{W_1, W_2\}} \, \ell_{ce}\!\left(\sigma(X W_1) W_2, y\right)
$$

关于输出层权重 $W_2$ 的梯度形式与上一讲的 Softmax 回归完全一致：

$$
\begin{aligned}
\frac{\partial \ell_{ce}(\sigma(X W_1) W_2, y)}{\partial W_2}
&= \frac{\partial \ell_{ce}(\sigma(X W_1) W_2, y)}{\partial \sigma(X W_1) W_2} \cdot \frac{\partial \sigma(X W_1) W_2}{\partial W_2} \\
&= (S - I_y) \cdot (\sigma(X W_1))
\end{aligned}
$$

其中概率矩阵定义为：

$$
\left[ S = \operatorname{normalize}\!\left(\exp(\sigma(X W_1) W_2)\right) \right]
$$

根据矩阵维度匹配规则（$S - I_y \in \mathbb{R}^{m \times k}$，$\sigma(X W_1) \in \mathbb{R}^{m \times d}$，而 $W_2 \in \mathbb{R}^{d \times k}$），可得 $W_2$ 的真实矩阵梯度为：

$$
\nabla_{W_2} \ell_{ce}\!\left(\sigma(X W_1) W_2, y\right) = \sigma(X W_1)^T (S - I_y)
$$

### Slide 18 · 两层神经网络的梯度推导：隐藏层权重

![Slide 18：两层神经网络隐藏层权重 W1 的链式法则展开与 Hadamard 积矩阵梯度](/assets/slides/lec03/slide-18.jpg)

深吸一口气，接下来推导关于第一层权重 $W_1$ 的梯度（*Deep breath and let's do the gradient w.r.t. $W_1$...*）：

$$
\begin{aligned}
\frac{\partial \ell_{ce}(\sigma(X W_1) W_2, y)}{\partial W_1}
&= \frac{\partial \ell_{ce}(\sigma(X W_1) W_2, y)}{\partial \sigma(X W_1) W_2} \cdot \frac{\partial \sigma(X W_1) W_2}{\partial \sigma(X W_1)} \cdot \frac{\partial \sigma(X W_1)}{\partial X W_1} \cdot \frac{\partial X W_1}{\partial W_1} \\
&= (S - I_y) \cdot (W_2) \cdot \left(\sigma'(X W_1)\right) \cdot (X)
\end{aligned}
$$

同样依据矩阵维度对齐（$(S - I_y) \in \mathbb{R}^{m \times k}$、$W_2^T \in \mathbb{R}^{k \times d}$ 相乘得 $\mathbb{R}^{m \times d}$，与 $\sigma'(X W_1) \in \mathbb{R}^{m \times d}$ 逐元素相乘后再左乘 $X^T \in \mathbb{R}^{n \times m}$，最终得到 $\mathbb{R}^{n \times d}$ 与 $W_1$ 同形），可得 $W_1$ 的梯度为：

$$
\nabla_{W_1} \ell_{ce}\!\left(\sigma(X W_1) W_2, y\right) = X^T \left( (S - I_y) W_2^T \circ \sigma'(X W_1) \right)
$$

其中符号 $\circ$ 表示**逐元素乘法**（elementwise multiplication，即 Hadamard 积）。

幻灯片底部调侃道：“……觉得好玩了吗？”（*... having fun yet?*）——面对更深的网络，逐层手写完整展开显然会迅速失控，因此我们需要系统的递推结构。

### Slide 19 · 一般形式下的反向传播

![Slide 19：L 层全连接网络的链式法则分解、伴随梯度 Gi+1 定义与反向递推式](/assets/slides/lec03/slide-19.jpg)

这种看似繁杂的求导背后其实**有章可循**（*There is a method to this madness*）。考虑前述 $L$ 层全连接网络：

$$
Z_{i+1} = \sigma_i(Z_i W_i), \qquad i = 1, \dots, L
$$

采用更紧凑的记号，损失函数对第 $i$ 层权重 $W_i$ 的链式法则可写为：

$$
\frac{\partial \ell(Z_{L+1}, y)}{\partial W_i} = \underbrace{\frac{\partial \ell}{\partial Z_{L+1}} \cdot \frac{\partial Z_{L+1}}{\partial Z_L} \cdot \frac{\partial Z_L}{\partial Z_{L-1}} \cdot \ldots \cdot \frac{\partial Z_{i+2}}{\partial Z_{i+1}}}_{G_{i+1} = \frac{\partial \ell(Z_{L+1}, y)}{\partial Z_{i+1}}} \cdot \frac{\partial Z_{i+1}}{\partial W_i}
$$

- **原图标注与勘误说明**：图中用红色大括号将前一段连乘前缀打包记作 $G_{i+1} = \frac{\partial \ell(Z_{L+1}, y)}{\partial Z_{i+1}}$，即损失函数关于第 $i+1$ 层激活矩阵 $Z_{i+1}$ 的梯度。（注：原版幻灯片第三项存在一处印刷笔误，误写为 $\frac{\partial Z_{L-1}}{\partial Z_{L-2}}$，上式已按正确链式索引 $\frac{\partial Z_L}{\partial Z_{L-1}}$ 补正。）

由此，我们可以得到一条简洁的**反向**（backward）递推式来依次计算所有的 $G_i$：

$$
G_i = G_{i+1} \cdot \frac{\partial Z_{i+1}}{\partial Z_i} = G_{i+1} \cdot \frac{\partial \sigma_i(Z_i W_i)}{\partial Z_i W_i} \cdot \frac{\partial Z_i W_i}{\partial Z_i} = G_{i+1} \cdot \sigma'(Z_i W_i) \cdot W_i
$$

（注：原版幻灯片在最后一步省略了 $\sigma'$ 的下标 $i$，实际对应第 $i$ 层激活函数的导数 $\sigma'_i(Z_i W_i)$。）

### Slide 20 · 计算矩阵形式的真实梯度

![Slide 20：利用矩阵维度匹配将符号导数转化为真实矩阵运算公式](/assets/slides/lec03/slide-20.jpg)

为了把上述形式化导数转化为可执行的**真实**矩阵梯度运算，只需核对各矩阵的维度：

$$
G_i = \frac{\partial \ell(Z_{L+1}, y)}{\partial Z_i} = \nabla_{Z_i} \ell(Z_{L+1}, y) \in \mathbb{R}^{m \times n_i}
$$

鉴于 $G_{i+1} \in \mathbb{R}^{m \times n_{i+1}}$、$\sigma'_i(Z_i W_i) \in \mathbb{R}^{m \times n_{i+1}}$、$W_i \in \mathbb{R}^{n_i \times n_{i+1}}$，以“真实”矩阵运算写出的 $G_i$ 递推公式为：

$$
G_i = G_{i+1} \cdot \sigma'(Z_i W_i) \cdot W_i = \left( G_{i+1} \circ \sigma'(Z_i W_i) \right) W_i^T
$$

同理，针对实际参数梯度 $\nabla_{W_i} \ell(Z_{L+1}, y) \in \mathbb{R}^{n_i \times n_{i+1}}$，先按链式法则展开，再依据 $Z_i \in \mathbb{R}^{m \times n_i}$ 进行维度对齐：

$$
\frac{\partial \ell(Z_{L+1}, y)}{\partial W_i} = G_{i+1} \cdot \frac{\partial \sigma_i(Z_i W_i)}{\partial Z_i W_i} \cdot \frac{\partial Z_i W_i}{\partial W_i} = G_{i+1} \cdot \sigma'(Z_i W_i) \cdot Z_i
$$

$$
\implies \nabla_{W_i} \ell(Z_{L+1}, y) = Z_i^T \left( G_{i+1} \circ \sigma'(Z_i W_i) \right)
$$

### Slide 21 · 反向传播算法：前向传播与反向传播

![Slide 21：反向传播完整两阶段算法——前向传播与反向传播以及中间结果缓存思想](/assets/slides/lec03/slide-21.jpg)

将上述所有步骤汇总，我们只需按如下两阶段流程，即可高效计算出神经网络所需的**全部**（*all*）参数梯度（原图右侧以两个红色大括号分别标出了 **Forward pass** 与 **Backward pass**）：

1. **前向传播**（Forward pass）：
   - 初始化：$Z_1 = X$
   - 顺序迭代：$Z_{i+1} = \sigma_i(Z_i W_i), \quad i = 1, \dots, L$
2. **反向传播**（Backward pass）：
   - 初始化：$G_{L+1} = \nabla_{Z_{L+1}} \ell(Z_{L+1}, y) = S - I_y$
   - 逆序迭代：$G_i = \left( G_{i+1} \circ \sigma'_i(Z_i W_i) \right) W_i^T, \quad i = L, \dots, 1$

在反向遍历的同时，顺带即可算出每一层权重的梯度：

$$
\nabla_{W_i} \ell(Z_{L+1}, y) = Z_i^T \left( G_{i+1} \circ \sigma'_i(Z_i W_i) \right)
$$

（注：原版幻灯片此处将损失参数误印为 $Z_{k+1}$，实际应为网络最终输出 $Z_{L+1}$。）

本页底部的核心论断一语道破本质：

> **“反向传播”本质上就是链式法则 + 对中间计算结果的智能缓存。**
> （"Backpropagation" is just chain rule + intelligent caching of intermediate results.）

### Slide 22 · 深入剖析：向量-雅可比积与自动微分预告

![Slide 22：反向迭代中的局部导数、向量-雅可比积（VJP）概念与自动微分预告](/assets/slides/lec03/slide-22.jpg)

反向迭代过程中究竟发生了什么？再次审视链式法则公式：

$$
\frac{\partial \ell(Z_{L+1}, y)}{\partial W_i} = \underbrace{\frac{\partial \ell}{\partial Z_{L+1}} \cdot \frac{\partial Z_{L+1}}{\partial Z_L} \cdots \cdot \frac{\partial Z_{i+2}}{\partial Z_{i+1}}}_{G_{i+1}} \cdot \frac{\partial Z_{i+1}}{\partial W_i}
$$

- **图解标注**：图中红色大括号将前半部分标记为上游传入梯度 $G_{i+1}$；红色圆圈将最末一项 $\frac{\partial Z_{i+1}}{\partial W_i}$ 圈出，并在右下方标注为**第 $i$ 层的导数**（Derivative of the $i$th layer）。

由此可以抽象出模块化的计算接口：

- 每一层只需要能够将“反向传入的”梯度 $G_{i+1}$ 乘以自身对参数（以及对输入）的局部导数 $\frac{\partial Z_{i+1}}{\partial W_i}$ ——这一核心运算被称为**向量-雅可比积**（vector Jacobian product, VJP）。
- 这一过程可以自然推广到**任意计算图**（arbitrary computation graphs）：这正是我们将在下一讲（[Lecture 04](../lec04/)）中深入讨论的**自动微分**（automatic differentiation，原版幻灯片句末将 *the next lecture* 误拼为 *then next lecture*）。

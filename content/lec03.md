本讲对应 CMU 10-414 / 10-714 *Deep Learning Systems: Algorithms and Implementation*（Fall 2026，9 月 1 日）第三讲 **“Manual” Neural Networks（手动构建神经网络与反向传播）**，由 Tim Dettmers 主讲（课程共同讲师 Tianqi Chen），原版讲义共 22 页（`L03_pdf.pdf`）。本讲承接上一讲（[Lecture 02](../lec02/)）的线性 Softmax 回归，系统阐述为何需要非线性假设类、多层神经网络的数学形式与表达能力，以及如何通过矩阵形式的反向传播高效计算全部参数梯度，并最终自然引出下一讲（[Lecture 04](../lec04/)）的自动微分（Automatic Differentiation）。

---

## 课程导入与大纲（Slides 1–3）

### Slide 01 · 课程标题：“手动”神经网络

![Slide 01](/assets/slides/lec03/slide-01.jpg)

- **课程名称**：Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：“Manual” Neural Networks（“手动”神经网络）
- **主讲教师**：Tim Dettmers（本讲主讲）与 Tianqi Chen（陈天奇）
- **所属院校**：Carnegie Mellon University（卡内基梅隆大学）

### Slide 02 · 课程大纲（总览）

![Slide 02](/assets/slides/lec03/slide-02.jpg)

本讲围绕以下三个核心部分展开：

1. **从线性假设类到非线性假设类**（From linear to nonlinear hypothesis classes）
2. **神经网络**（Neural networks）
3. **反向传播，即梯度计算**（Backpropagation, i.e., computing gradients；原版幻灯片此处拼作 `computiing`）

### Slide 03 · 第一部分：从线性假设类到非线性假设类

![Slide 03](/assets/slides/lec03/slide-03.jpg)

大纲导航页：高亮本讲第一部分 **From linear to nonlinear hypothesis classes**（从线性假设类到非线性假设类），其余两部分（Neural networks 与 Backpropagation）置灰待讲。

---

## 一、从线性假设类到非线性假设类（Slides 4–7）

### Slide 04 · 线性假设类的局限性

![Slide 04](/assets/slides/lec03/slide-04.jpg)

回顾上一讲（[Lecture 02](../lec02/)）：我们需要一个假设函数（hypothesis function），将输入向量 $x \in \mathbb{R}^n$ 映射到输出（类别 logits）$\mathbb{R}^k$。为此，我们最初采用了**线性假设类**（linear hypothesis class）：

$$
h_\theta(x) = \theta^T x, \qquad \theta \in \mathbb{R}^{n \times k}
$$

这一分类器的本质是对输入构造 $k$ 个线性函数，并预测得分（logit）最大的那一类：从几何视角看，这等价于将整个输入空间划分为 $k$ 个对应于各个类别的**线性区域**（linear regions）。

- **右侧示意图说明**：在二维特征平面 $(x_1, x_2)$ 中，黑色虚线表示各类之间的线性决策边界，将平面划分为三个凸线性区域，分别对应蓝色圆点、橙色星形与绿色方块三类样本。

### Slide 05 · 非线性分类边界与特征映射

![Slide 05](/assets/slides/lec03/slide-05.jpg)

如果面对的数据**无法**被一组线性区域分隔（例如右侧散点图所示的同心分布：内层为绿色方块、中层为蓝色圆点、外层为橙色星形），线性假设类就会失效。我们希望找到一种方法，能够通过一组**非线性分类边界**（nonlinear class boundaries）来分隔这些数据点。

- **一个思路**（One idea）：先将数据映射到某些（可能维度更高的）**特征**（features）空间，再在这些特征上应用线性分类器：

$$
h_\theta(x) = \theta^T \phi(x), \qquad \theta \in \mathbb{R}^{d \times k},\quad \phi : \mathbb{R}^n \to \mathbb{R}^d
$$

- **右侧示意图说明**：二维特征平面 $(x_1, x_2)$ 中的三类样本呈现同心环状嵌套分布，任何直线边界组合都无法将其分开，必须借助非线性特征映射 $\phi(x)$。

### Slide 06 · 如何构造特征函数 $\phi$？

![Slide 06](/assets/slides/lec03/slide-06.jpg)

特征函数 $\phi : \mathbb{R}^n \to \mathbb{R}^d$ 有两条构造路径：

1. **人工特征工程**（Manual engineering）：针对具体问题手工设计相关特征（机器学习的“传统”做法，the "old" way of doing machine learning）。
2. **从数据中自动学习**（Learned from data）：以可学习的方式直接从数据中习得特征表示（机器学习的“现代”做法，the "new" way of doing ML）。

**初步尝试**（First take）：如果我们再次为 $\phi$ 选择一个线性函数，即令

$$
\phi(x) = W^T x
$$

这能否解决问题？答案是**行不通**（Doesn't work），因为它只等价于另一个单一的线性分类器：

$$
h_\theta(x) = \theta^T \phi(x) = \theta^T W^T x = \tilde{\theta} x
$$

（注：按向量转置规范记 $\tilde{\theta} = W \theta$，即 $\tilde{\theta}^T x$；原版幻灯片简写为 $\tilde{\theta} x$。）连续叠加多个线性变换不会带来任何非线性表达能力。

### Slide 07 · 非线性特征

![Slide 07](/assets/slides/lec03/slide-07.jpg)

那么真正有效的方法是什么？答案是：对线性特征施加**几乎任意的非线性函数**（essentially any nonlinear function of linear features）：

$$
\phi(x) = \sigma(W^T x)
$$

其中 $W \in \mathbb{R}^{n \times d}$，而 $\sigma : \mathbb{R}^d \to \mathbb{R}^d$ 几乎可以是任意非线性函数。

- **示例——随机傅里叶特征**（Random Fourier features）：令 $W$ 为一个（固定的）独立同分布随机高斯采样矩阵，令 $\sigma$ 为余弦函数 $\cos(\cdot)$，由此得到的 $\phi(x) = \cos(W^T x)$ 即为随机傅里叶特征，在许多问题上都表现出色。
- **进一步追问**：但也许我们希望**同时训练矩阵 $W$** 来最小化损失函数？或者我们希望将**多层特征复合**（compose multiple features together）在一起？这便直接引出了神经网络。

---

## 二、神经网络与深度网络（Slides 8–14）

### Slide 08 · 第二部分：神经网络

![Slide 08](/assets/slides/lec03/slide-08.jpg)

大纲导航页：高亮本讲第二部分 **Neural networks**（神经网络），其余两部分置灰。

### Slide 09 · 神经网络与深度学习的现代定义

![Slide 09](/assets/slides/lec03/slide-09.jpg)

**神经网络**（neural network）指的是一类特定的假设类，它由**多个参数化的可微函数（又称“层”，layers）以任意方式复合在一起**（composed together in any manner）以构成最终输出。

- 尽管“神经网络”一词源自生物学启发（biological inspiration），但在现代机器学习语境下，几乎**任何**满足上述“多层参数化可微函数复合”形式的假设函数都被称为神经网络。
- **“深度网络”**（deep network）只是“神经网络”的同义词，而“深度学习”（deep learning）就是“使用神经网络假设类的机器学习”——让我们停止假装所谓“深度”在“不仅仅是线性”之外还存在什么额外的门槛要求。
  - 不过确实如此：现代神经网络往往将**大量**（a *lot* of）函数复合在一起，因此用“深度”（deep）作为修饰词通常是恰当的。

### Slide 10 · “两层”神经网络

![Slide 10](/assets/slides/lec03/slide-10.jpg)

我们从最简单形式的神经网络起步：本质上就是前文提出的非线性特征模型，但此时**两组权重参数均可学习**（both sets of weights are learnable parameters）：

$$
h_\theta(x) = W_2^T \sigma(W_1^T x)
$$

$$
\theta = \left\{ W_1 \in \mathbb{R}^{n \times d},\; W_2 \in \mathbb{R}^{d \times k} \right\}
$$

其中 $\sigma : \mathbb{R} \to \mathbb{R}$ 是一个**逐元素**（elementwise）作用于向量的非线性激活函数（例如 sigmoid、ReLU）。

- **右侧结构图说明**：展示从输入向量 $x$ 经权重矩阵 $W_1$ 映射到中间隐藏层（更高维度的矩形框），再经权重矩阵 $W_2$ 映射到输出 $h_\theta$ 的两层前馈结构：

```text
  x ∈ R^n  ──( W₁ )──▶  σ(W₁ᵀ x) ∈ R^d  ──( W₂ )──▶  h_θ(x) ∈ R^k
```

**批处理矩阵形式**（Written in batch matrix form）：按惯例，将包含 $m$ 个样本的小批量输入组织为行矩阵 $X \in \mathbb{R}^{m \times n}$（每一行对应一个样本 $x^{(i)T}$），则两层神经网络写作：

$$
h_\theta(X) = \sigma(X W_1) W_2
$$

其中 $X W_1 \in \mathbb{R}^{m \times d}$，$\sigma(X W_1) \in \mathbb{R}^{m \times d}$，最终输出 logits $h_\theta(X) \in \mathbb{R}^{m \times k}$。

### Slide 11 · 万能函数逼近定理（理论表述与证明思路）

![Slide 11](/assets/slides/lec03/slide-11.jpg)

单隐藏层（两层）神经网络的表达能力究竟有多强？下面的经典定理给出了一维情形下的直观回答：

**定理（1D 情形，Theorem (1D case)）**：给定任意光滑函数 $f : \mathbb{R} \to \mathbb{R}$、有界闭区域 $\mathcal{D} \subset \mathbb{R}$ 以及任意精度 $\epsilon > 0$，我们总可以构造一个单隐藏层神经网络 $\hat{f}$，使得

$$
\max_{x \in \mathcal{D}} \left| f(x) - \hat{f}(x) \right| \le \epsilon
$$

**证明思路**（Proof）：在区域 $\mathcal{D}$ 上选取一组足够稠密的采样点 $\left(x^{(i)}, f(x^{(i)})\right)$，构造一个精确穿过所有这些点的神经网络（见下一页 Slide 12）。由于该神经网络构成的函数是**分段线性**（piecewise linear）的，而目标函数 $f$ 是光滑的，只要将采样点 $x^{(i)}$ 选得足够彼此接近，就能在区域 $\mathcal{D}$ 上以任意高的精度一致逼近目标函数。

### Slide 12 · 万能函数逼近定理（ReLU 网络的视觉构造）

![Slide 12](/assets/slides/lec03/slide-12.jpg)

假设采用带偏置项的单隐藏层 ReLU 网络（one-hidden-layer ReLU network with bias）：

$$
\hat{f}(x) = \sum_{i=1}^d \pm \max\!\left\{0,\; w_i x + b_i\right\}
$$

**逼近函数的视觉构造**（Visual construction of approximating function）：

- 下方曲线图展示了横轴 $x$ 上的一条一般光滑一维函数曲线 $f(x)$。
- 由于每个带符号的 ReLU 神经元 $\pm \max\{0, w_i x + b_i\}$ 在折点 $x_i^* = -b_i / w_i$ 左侧恒为 $0$、右侧为斜率 $\pm w_i$ 的射线，因此沿着 $x$ 轴从左向右依次在各个采样点处放置一个 ReLU 单元并调节其斜率增量，就能精确拼出穿过全部采样点的分段线性折线，从而紧贴任意光滑曲线 $f(x)$。

### Slide 13 · 全连接深度网络

![Slide 13](/assets/slides/lec03/slide-13.jpg)

将两层结构推广到任意深度，即可得到更一般的 **$L$ 层神经网络**——也称为**多层感知机**（Multi-layer perceptron, MLP）、**前馈网络**（feedforward network）或**全连接网络**（fully-connected network）。其批处理矩阵形式（in batch form）定义为：

$$
Z_{i+1} = \sigma_i(Z_i W_i), \qquad i = 1, \dots, L
$$

$$
Z_1 = X, \qquad h_\theta(X) = Z_{L+1}
$$

$$
\left[ Z_i \in \mathbb{R}^{m \times n_i},\; W_i \in \mathbb{R}^{n_i \times n_{i+1}} \right]
$$

其中非线性激活函数 $\sigma_i : \mathbb{R} \to \mathbb{R}$ 逐元素（elementwise）作用（对于分类任务的输出层，$\sigma_L$ 通常取恒等映射），模型参数集合为：

$$
\theta = \{W_1, \dots, W_L\}
$$

（实际网络中还可以按需为每一层加上可选的偏置项：*Can also optionally add bias term*。）

- **左侧结构图说明**：展示了从输入激活矩阵 $Z_1$ 出发，依次经过 $W_1 \to Z_2 \to W_2 \to \cdots \to W_L \to Z_{L+1}$ 的多层链式传递过程：

```text
  Z₁ (= X) ──( W₁ )──▶ Z₂ ──( W₂ )──▶ ··· ──( W_L )──▶ Z_{L+1} (= h_θ(X))
```

### Slide 14 · 为什么使用深层网络？

![Slide 14](/assets/slides/lec03/slide-14.jpg)

既然单隐藏层网络在理论上已经满足万能函数逼近定理，为什么实践中我们还要构建深层网络？讲义用三栏图示与极其直白的评析辨明了三种常见说法：

| 图示与常见论点 | 讲义评析 |
| :--- | :--- |
| **大脑图标**：它们像人脑一样工作！（They work like the brain!） | **……并不像！**（… no they don't!）生物神经系统的信号传递机制与反向传播矩阵乘法截然不同。 |
| **多层电路图标**：深层电路在理论上可证明更高效！（Deep circuits are provably more efficient!） | **……仅在表示神经网络实际上根本学不会的函数（例如奇偶校验 parity）时成立！**（… at representing functions neural networks cannot actually learn (e.g. parity)!） |
| **问号图标**：在固定参数量下，经验上似乎深层网络表现更好！（Empirically it seems like they work better for a fixed parameter count!） | **……好吧，这点成立！**（… okay!）归根结底，在相同参数预算下深层架构具有更优的经验拟合与泛化表现，这是采用深层网络最诚实、最扎实的理由。 |

---

## 三、反向传播：高效计算梯度（Slides 15–22）

### Slide 15 · 第三部分：反向传播（梯度计算）

![Slide 15](/assets/slides/lec03/slide-15.jpg)

大纲导航页：高亮本讲第三部分 **Backpropagation (i.e., computiing gradients)**（反向传播，即梯度计算），前两部分置灰。

### Slide 16 · 机器学习中的神经网络

![Slide 16](/assets/slides/lec03/slide-16.jpg)

回顾 [Lecture 02](../lec02/) 提出的机器学习算法“三要素”（three ingredients）：神经网络仅仅指定了其中的**假设类**（hypothesis class），我们仍然需要另外两个要素：

- **损失函数**（Loss function）：与上一讲相同，仍然使用交叉熵损失（cross entropy loss）$\ell_{\text{ce}}$；
- **优化过程**（Optimization procedure）：与上一讲相同，仍然使用随机梯度下降（SGD）。

换言之，我们依然求解如下优化问题：

$$
\underset{\theta}{\text{minimize}}\; \frac{1}{m} \sum_{i=1}^m \ell_{\text{ce}}\!\left(h_\theta(x^{(i)}),\, y^{(i)}\right)
$$

仍然使用 SGD 求解，只不过此时的 $h_\theta(x)$ 不再是线性函数，而是一个神经网络。要运行 SGD，关键需求就是对参数集合 $\theta$ 中的**每一个元素**计算梯度 $\nabla_\theta \ell_{\text{ce}}\!\left(h_\theta(x^{(i)}),\, y^{(i)}\right)$。

### Slide 17 · 两层网络的梯度推导（对 $W_2$ 求导）

![Slide 17](/assets/slides/lec03/slide-17.jpg)

下面以批处理矩阵形式，逐步推导简单两层神经网络的梯度：

$$
\nabla_{\{W_1, W_2\}} \ell_{\text{ce}}\!\left(\sigma(X W_1) W_2,\, y\right)
$$

（注：讲义为书写简洁，推导过程中先略去批平均系数 $\frac{1}{m}$，等价于对批次内样本损失求和；实际实现平均损失时只需将最终梯度除以 $m$。）

关于第二层权重 $W_2$ 的梯度与上一讲的 Softmax 回归情形完全一致：将 $\sigma(X W_1)$ 视作第二层的输入特征，应用链式法则：

$$
\begin{aligned}
\frac{\partial \ell_{\text{ce}}(\sigma(X W_1) W_2, y)}{\partial W_2} &= \frac{\partial \ell_{\text{ce}}(\sigma(X W_1) W_2, y)}{\partial (\sigma(X W_1) W_2)} \cdot \frac{\partial (\sigma(X W_1) W_2)}{\partial W_2} \\
&= (S - I_y) \cdot \big(\sigma(X W_1)\big)
\end{aligned}
$$

其中 $\left[S = \operatorname{normalize}\!\left(\exp(\sigma(X W_1) W_2)\right)\right] \in \mathbb{R}^{m \times k}$ 为按行归一化的 Softmax 概率矩阵，$I_y \in \mathbb{R}^{m \times k}$ 为标签对应的 one-hot 指示矩阵。

根据矩阵维度匹配原则（matching sizes：$\nabla_{W_2} \ell \in \mathbb{R}^{d \times k}$，$\sigma(X W_1) \in \mathbb{R}^{m \times d}$，$S - I_y \in \mathbb{R}^{m \times k}$），得到真实的矩阵梯度：

$$
\nabla_{W_2} \ell_{\text{ce}}\!\left(\sigma(X W_1) W_2,\, y\right) = \sigma(X W_1)^T (S - I_y)
$$

### Slide 18 · 两层网络的梯度推导（对 $W_1$ 求导）

![Slide 18](/assets/slides/lec03/slide-18.jpg)

深吸一口气，继续利用链式法则推导关于第一层权重 $W_1$ 的梯度（*Deep breath and let's do the gradient w.r.t. $W_1$…*）：

$$
\begin{aligned}
\frac{\partial \ell_{\text{ce}}(\sigma(X W_1) W_2, y)}{\partial W_1} &= \frac{\partial \ell_{\text{ce}}(\sigma(X W_1) W_2, y)}{\partial (\sigma(X W_1) W_2)} \cdot \frac{\partial (\sigma(X W_1) W_2)}{\partial \sigma(X W_1)} \cdot \frac{\partial \sigma(X W_1)}{\partial (X W_1)} \cdot \frac{\partial (X W_1)}{\partial W_1} \\
&= (S - I_y) \cdot (W_2) \cdot \big(\sigma'(X W_1)\big) \cdot (X)
\end{aligned}
$$

将上述符号化乘积按矩阵维度配对转化为真实矩阵运算（$\nabla_{W_1} \ell \in \mathbb{R}^{n \times d}$，$X \in \mathbb{R}^{m \times n}$，$(S - I_y) W_2^T \in \mathbb{R}^{m \times d}$，$\sigma'(X W_1) \in \mathbb{R}^{m \times d}$），得到梯度：

$$
\nabla_{W_1} \ell_{\text{ce}}\!\left(\sigma(X W_1) W_2,\, y\right) = X^T \Big( \big((S - I_y) W_2^T\big) \circ \sigma'(X W_1) \Big)
$$

其中 $\circ$ 表示**逐元素乘法**（elementwise multiplication / Hadamard 积）。

讲义末尾幽默地发问：**……开始觉得好玩了吗？（… having fun yet?）**——当网络更深时，手写一长串链式连乘显然不可持续，我们必须提炼出一般化的递推规律。

### Slide 19 · 一般情形的反向传播

![Slide 19](/assets/slides/lec03/slide-19.jpg)

这团看似疯狂的链式推导背后其实大有章法（*There is a method to this madness …*）。考虑前文定义的一般 $L$ 层全连接网络：

$$
Z_{i+1} = \sigma_i(Z_i W_i), \qquad i = 1, \dots, L
$$

采用更紧凑的记号写出损失对第 $i$ 层权重 $W_i$ 的链式法则展开：

$$
\frac{\partial \ell(Z_{L+1}, y)}{\partial W_i} = \underbrace{\frac{\partial \ell}{\partial Z_{L+1}} \cdot \frac{\partial Z_{L+1}}{\partial Z_L} \cdot \frac{\partial Z_L}{\partial Z_{L-1}} \cdots \frac{\partial Z_{i+2}}{\partial Z_{i+1}}}_{G_{i+1} \,=\, \frac{\partial \ell(Z_{L+1}, y)}{\partial Z_{i+1}}} \cdot \frac{\partial Z_{i+1}}{\partial W_i}
$$

（注：原版 Slide 19 排版中第三项存在笔误印作 $\frac{\partial Z_{L-1}}{\partial Z_{L-2}}$，此处已按标准链式索引修正为 $\frac{\partial Z_L}{\partial Z_{L-1}}$。）

定义红色大括号标出的前缀乘积为中间梯度张量 $G_{i+1} = \frac{\partial \ell(Z_{L+1}, y)}{\partial Z_{i+1}}$ 后，各层之间的 $G_i$ 满足一个极为简洁的**反向递推关系**（"backward" iteration）：

$$
G_i = G_{i+1} \cdot \frac{\partial Z_{i+1}}{\partial Z_i} = G_{i+1} \cdot \frac{\partial \sigma_i(Z_i W_i)}{\partial (Z_i W_i)} \cdot \frac{\partial (Z_i W_i)}{\partial Z_i} = G_{i+1} \cdot \sigma_i'(Z_i W_i) \cdot W_i
$$

### Slide 20 · 计算“真实”的矩阵梯度

![Slide 20](/assets/slides/lec03/slide-20.jpg)

要将上述符号递推式转化为可执行的“真实”梯度运算，只需考察各矩阵的形状：

$$
G_i = \frac{\partial \ell(Z_{L+1}, y)}{\partial Z_i} = \nabla_{Z_i} \ell(Z_{L+1}, y) \in \mathbb{R}^{m \times n_i}
$$

由于 $G_{i+1} \in \mathbb{R}^{m \times n_{i+1}}$、$\sigma_i'(Z_i W_i) \in \mathbb{R}^{m \times n_{i+1}}$ 且 $W_i \in \mathbb{R}^{n_i \times n_{i+1}}$，采用“真实”矩阵乘法与逐元素乘法即可写出：

$$
G_i = G_{i+1} \cdot \sigma_i'(Z_i W_i) \cdot W_i = \big(G_{i+1} \circ \sigma_i'(Z_i W_i)\big) W_i^T
$$

类似的公式也适用于第 $i$ 层的实际参数梯度 $\nabla_{W_i} \ell(Z_{L+1}, y) \in \mathbb{R}^{n_i \times n_{i+1}}$：

$$
\frac{\partial \ell(Z_{L+1}, y)}{\partial W_i} = G_{i+1} \cdot \frac{\partial \sigma_i(Z_i W_i)}{\partial (Z_i W_i)} \cdot \frac{\partial (Z_i W_i)}{\partial W_i} = G_{i+1} \cdot \sigma_i'(Z_i W_i) \cdot Z_i
$$

结合 $Z_i \in \mathbb{R}^{m \times n_i}$ 的维度配对，立即推得真实的权重梯度公式：

$$
\implies \nabla_{W_i} \ell(Z_{L+1}, y) = Z_i^T \big(G_{i+1} \circ \sigma_i'(Z_i W_i)\big)
$$

### Slide 21 · 反向传播完整流程：前向传播与反向传播

![Slide 21](/assets/slides/lec03/slide-21.jpg)

将上述步骤整合起来，我们只需按照以下两阶段流程，即可一次性高效地求出神经网络所需的**全部**（all）梯度：

**1. 前向传播**（Forward pass，讲义右侧第一个红色大括号标出）：

- 初始化（Initialize）：$Z_1 = X$
- 迭代计算（Iterate，$i = 1, \dots, L$）：

$$
Z_{i+1} = \sigma_i(Z_i W_i)
$$

**2. 反向传播**（Backward pass，讲义右侧第二个红色大括号标出）：

- 初始化（Initialize）：

$$
G_{L+1} = \nabla_{Z_{L+1}} \ell(Z_{L+1}, y) = S - I_y
$$

- 反向迭代计算（Iterate，$i = L, \dots, 1$）：

$$
G_i = \big(G_{i+1} \circ \sigma_i'(Z_i W_i)\big) W_i^T
$$

**3. 顺路计算各层权重梯度**：在反向迭代第 $i$ 步中，直接复用已算出的 $G_{i+1}$ 与前向缓存的 $Z_i$，即可算出所有所需的参数梯度：

$$
\nabla_{W_i} \ell(Z_{L+1}, y) = Z_i^T \big(G_{i+1} \circ \sigma_i'(Z_i W_i)\big)
$$

（注：原版 Slide 21 公式左侧下标笔误写作 $Z_{k+1}$，实为输出层 $Z_{L+1}$。）

讲义用一句话高度概括了反向传播的实质：

> **“反向传播”本质上就是链式法则加上对中间结果的智能缓存（“Backpropagation” is just chain rule + intelligent caching of intermediate results）。**

### Slide 22 · 深入审视这些操作：向量-雅可比积（VJP）

![Slide 22](/assets/slides/lec03/slide-22.jpg)

在反向迭代中，究竟发生了什么（*What is really happening with the backward iteration?*）？回顾链式分解式：

$$
\frac{\partial \ell(Z_{L+1}, y)}{\partial W_i} = \underbrace{\frac{\partial \ell}{\partial Z_{L+1}} \cdot \frac{\partial Z_{L+1}}{\partial Z_L} \cdots \frac{\partial Z_{i+2}}{\partial Z_{i+1}}}_{G_{i+1}} \cdot \frac{\partial Z_{i+1}}{\partial W_i}
$$

- **公式标注说明**：左侧红色大括号标出上游传来的反向梯度 $G_{i+1}$；右侧红色圆圈圈出 $\frac{\partial Z_{i+1}}{\partial W_i}$，并标注为**第 $i$ 层的导数**（Derivative of the $i$th layer）。
- 每一层所需要完成的核心职责高度模块化：只需能够将**上游传入的反向梯度**（"incoming backward" gradient）$G_{i+1}$ 与**本层的导数**（$\frac{\partial Z_{i+1}}{\partial W_i}$ 以及 $\frac{\partial Z_{i+1}}{\partial Z_i}$）相乘即可。这一运算被称为**向量-雅可比积**（vector Jacobian product, VJP）。
- 这一过程可以推广到**任意计算图**（arbitrary computation graphs）：这正是我们将在下一讲（[Lecture 04](../lec04/)）系统讨论的**自动微分**（automatic differentiation）过程。（注：原版幻灯片末句 `in then next lecture` 为 `in the next lecture` 之笔误。）

---

## 本讲核心符号与公式速查表

| 符号 | 维度 / 类型 | 含义 |
| :--- | :--- | :--- |
| $X = Z_1$ | $\mathbb{R}^{m \times n}$ | 批大小为 $m$、输入特征维度为 $n$ 的输入矩阵 |
| $W_i$ | $\mathbb{R}^{n_i \times n_{i+1}}$ | 第 $i$ 层线性变换权重矩阵（两层网络中 $n_1=n, n_2=d, n_3=k$） |
| $Z_i$ | $\mathbb{R}^{m \times n_i}$ | 第 $i$ 层输入激活矩阵（前向递推 $Z_{i+1} = \sigma_i(Z_i W_i)$） |
| $\sigma_i, \sigma_i'$ | $\mathbb{R} \to \mathbb{R}$ | 第 $i$ 层逐元素非线性激活函数及其一阶导数 |
| $S$ | $\mathbb{R}^{m \times k}$ | 输出层 logits 经按行 Softmax 归一化后的概率矩阵 |
| $I_y$ | $\mathbb{R}^{m \times k}$ | 样本真实标签对应的 one-hot 编码矩阵 |
| $G_i$ | $\mathbb{R}^{m \times n_i}$ | 损失函数关于激活矩阵 $Z_i$ 的梯度 $\nabla_{Z_i}\ell(Z_{L+1}, y)$ |
| $\circ$ | 逐元素运算 | Hadamard 积（两同形矩阵对应元素相乘） |

本讲由 Tim Dettmers（联合课程主讲 Tianqi Chen）讲授（CMU 10-414 / 10-714，共 28 页幻灯片），系统介绍了深度神经网络中的卷积算子。课程从全连接网络处理高维图像的参数量与不变性瓶颈切入，逐步建立单通道与多通道卷积的数学定义与矩阵-向量视角，梳理填充（Padding）、步幅与池化（Stride / Pooling）、分组卷积（Grouped Convolutions）及膨胀卷积（Dilations）等核心工程要素，最终通过两种等价的矩阵乘法展开形式推导出卷积对输入和权重的伴随（Adjoint）反向传播规则，为后续基于 `im2col` 的高性能卷积实现奠定理论基础。

## 课程提纲（Slides 1–2）

### Slide 01 · 课程封面：卷积神经网络（Convolutional Networks）

![Slide 01：Deep Learning Systems - Convolutional Networks](/assets/slides/lec11/slide-01.jpg)

本讲为卡内基梅隆大学（Carnegie Mellon University）《深度学习系统：算法与实现（Deep Learning Systems: Algorithms and Implementation）》2022 年秋季学期第 11 讲，主题为 **卷积神经网络（Convolutional Networks）**，由 Tim Dettmers（本讲主讲）与 Tianqi Chen 联合讲授。

### Slide 02 · 课程提纲（Outline）

![Slide 02：Outline](/assets/slides/lec11/slide-02.jpg)

本讲内容分为以下三个核心部分：

1. **深度网络中的卷积算子**（Convolutional operators in deep networks）
2. **实用卷积的核心要素**（Elements of practical convolutions）
3. **卷积求导**（Differentiating convolutions）

---

## 一、深度网络中的卷积算子（Slides 3–17）

### Slide 03 · 第一部分提纲：深度网络中的卷积算子

![Slide 03：Outline - Convolutional operators in deep networks](/assets/slides/lec11/slide-03.jpg)

进入第一部分 **深度网络中的卷积算子（Convolutional operators in deep networks）**。我们将从全连接网络处理图像时面临的困境入手，逐步引出局部连接、权重共享、单通道滑窗卷积、经典图像处理滤波器以及多通道卷积的张量与矩阵-向量形式。

### Slide 04 · 全连接网络的问题（The problem with fully connected networks）

![Slide 04：The problem with fully connected networks](/assets/slides/lec11/slide-04.jpg)

本页阐述将图像直接输入全连接神经网络（MLP）的两大根本瓶颈：

- **迄今为止的网络把输入图像视为一维向量**：此前讨论的神经网络均先将图像展平为向量 $x$，再通过权重矩阵执行线性变换 $z = W^T x$。
- **处理高分辨率图像时引发参数爆炸**：一幅 $256 \times 256$ 的 RGB 图像对应约 $200\text{K}$ 维的输入向量（精确为 $256 \times 256 \times 3 = 196{,}608$）$\implies$ 仅将其映射到一个 $1000$ 维的隐藏向量，**单个网络层**就需要约 $200\text{M}$（2 亿）个参数。
- **无法捕获图像中“直观”的空间不变性（invariances）**：全连接层对像素位置高度敏感，例如仅将输入图像平移一个像素，就会导致下一层所有隐藏单元的激活值发生剧烈变化。
- **图示解析**：页底左右两张图分别展示了输出向量 $z = W^T x$ 的第 1 个与第 2 个隐藏单元。每个隐藏单元都与输入平面 $x$ 中的全部像素建立稠密连接（分别对应权重矩阵的列向量 $W_{:,1}$ 与 $W_{:,2}$），没有任何空间局部性或参数复用。

### Slide 05 · 卷积如何“简化”深度网络（How convolutions "simplify" deep networks）

![Slide 05：How convolutions "simplify" deep networks](/assets/slides/lec11/slide-05.jpg)

卷积结合了两个非常适合处理图像的核心思想，从而彻底简化了网络结构：

1. **局部连接与空间表征**：要求层与层之间的激活连接仅以“局部（local）”方式发生，并将隐藏层本身同样视为具有空间二维结构的图像（特征图）。
2. **空间权重共享**：在所有空间位置上共享同一组滤波器权重（Share weights across all spatial locations）。

**图示解析**：下方左右两张图展示了从 $5 \times 5$ 输入特征图 $x$ 映射到 $3 \times 3$ 输出特征图 $z$ 的过程。输出左上角单元仅连接输入左上角 $3 \times 3$ 局部窗口；当输出窗口向右移动一格时，对应的输入感受野也同步向右平移一格，且两次计算复用完全相同的局部权重 $W$。

### Slide 06 · 卷积的优势（Advantages of convolutions）

![Slide 06：Advantages of convolutions](/assets/slides/lec11/slide-06.jpg)

承接上一页的局部连接与权重共享示意图，卷积网络具备以下两项决定性优势：

- **大幅削减参数数量（Drastically reduces the parameter count）**：
  - 将一幅 $256 \times 256$ 灰度图像映射到同尺寸的 $256 \times 256$ 单通道隐藏层：全连接网络需要高达 **40 亿（4 billion）个参数**（$(256 \times 256)^2 \approx 4.29 \times 10^9$），而在 $3 \times 3$ 卷积中仅需 **9 个参数**。
- **捕获（部分）“自然”不变性（Captures (some) "natural" invariances）**：
  - 将输入图像向右平移一个像素，会直接使隐藏单元构成的“图像”也同步向右平移一个像素（注：幻灯片原句中 `shifts creates a hidden shifts the hidden unit "image"` 为口语排版重复，语义即“使隐藏单元特征图随之平移”；严格而言这体现了**平移等变性 translation equivariance**）。

### Slide 07 · 卷积计算细节：基本定义（Convolutions in detail）

![Slide 07：Convolutions in detail - Definition](/assets/slides/lec11/slide-07.jpg)

- 卷积是许多计算机视觉与图像处理算法中的基础原语（basic primitive）。
- 其核心思想是将尺寸为 $k \times k$ 的权重 $w$（称为**滤波器 filter**，其卷积核大小为 $k$）在输入图像 $z$ 上逐步“滑动（slide）”以生成一幅新图像，记作 $y = z * w$。
- **图示解析**：下方以 $5 \times 5$ 输入图像 $z$ 与 $3 \times 3$ 卷积核 $w$（无填充、步幅为 1）为例，得到 $3 \times 3$ 输出图像 $y$：

$$
\begin{bmatrix}
z_{11} & z_{12} & z_{13} & z_{14} & z_{15} \\
z_{21} & z_{22} & z_{23} & z_{24} & z_{25} \\
z_{31} & z_{32} & z_{33} & z_{34} & z_{35} \\
z_{41} & z_{42} & z_{43} & z_{44} & z_{45} \\
z_{51} & z_{52} & z_{53} & z_{54} & z_{55}
\end{bmatrix}
*
\begin{bmatrix}
w_{11} & w_{12} & w_{13} \\
w_{21} & w_{22} & w_{23} \\
w_{31} & w_{32} & w_{33}
\end{bmatrix}
=
\begin{bmatrix}
y_{11} & y_{12} & y_{13} \\
y_{21} & y_{22} & y_{23} \\
y_{31} & y_{32} & y_{33}
\end{bmatrix}
$$

（注：在深度学习框架中，习惯上将这种不翻转卷积核、直接滑窗做内积的**互相关 cross-correlation** 运算直接称为卷积 $*$。）

### Slide 08 · 卷积滑窗细节：位置 $(1, 1)$ 的输出 $y_{11}$

![Slide 08：Convolutions in detail - y11](/assets/slides/lec11/slide-08.jpg)

将 $3 \times 3$ 滤波器 $w$ 放置在输入 $z$ 的左上角 $3 \times 3$ 区域（第 1–3 行、第 1–3 列，图中蓝色高亮），把对应网格内的元素两两相乘并求和，即得到输出矩阵的 $(1,1)$ 元素 $y_{11}$：

$$
y_{11} = z_{11}w_{11} + z_{12}w_{12} + z_{13}w_{13} + z_{21}w_{21} + \dots + z_{33}w_{33}
$$

（注：第 8–13 页输出网格右下角原图误印为 `33`，实际代表 $y_{33}$。）

### Slide 09 · 卷积滑窗细节：位置 $(1, 2)$ 的输出 $y_{12}$

![Slide 09：Convolutions in detail - y12](/assets/slides/lec11/slide-09.jpg)

将滤波器窗口向右滑动 1 个像素，覆盖输入 $z$ 的第 1–3 行、第 2–4 列，计算对应元素乘积之和得到输出元素 $y_{12}$：

$$
y_{12} = z_{12}w_{11} + z_{13}w_{12} + z_{14}w_{13} + z_{22}w_{21} + \dots + z_{34}w_{33}
$$

### Slide 10 · 卷积滑窗细节：位置 $(1, 3)$ 的输出 $y_{13}$

![Slide 10：Convolutions in detail - y13](/assets/slides/lec11/slide-10.jpg)

将滤波器窗口继续向右滑动 1 个像素至第 1 行的最右端，覆盖输入 $z$ 的第 1–3 行、第 3–5 列，计算得到输出元素 $y_{13}$：

$$
y_{13} = z_{13}w_{11} + z_{14}w_{12} + z_{15}w_{13} + z_{23}w_{21} + \dots + z_{35}w_{33}
$$

### Slide 11 · 卷积滑窗细节：位置 $(2, 1)$ 的输出 $y_{21}$

![Slide 11：Convolutions in detail - y21](/assets/slides/lec11/slide-11.jpg)

第一行扫描完毕后，滤波器窗口向下滑动 1 行并回到最左侧，覆盖输入 $z$ 的第 2–4 行、第 1–3 列，计算得到输出元素 $y_{21}$：

$$
y_{21} = z_{21}w_{11} + z_{22}w_{12} + z_{23}w_{13} + z_{31}w_{21} + \dots + z_{43}w_{33}
$$

### Slide 12 · 卷积滑窗细节：位置 $(2, 2)$ 的输出 $y_{22}$

![Slide 12：Convolutions in detail - y22](/assets/slides/lec11/slide-12.jpg)

滤波器窗口向右滑动 1 格，覆盖输入 $z$ 正中心的 $3 \times 3$ 局部区域（第 2–4 行、第 2–4 列），计算得到输出中心元素 $y_{22}$：

$$
y_{22} = z_{22}w_{11} + z_{23}w_{12} + z_{24}w_{13} + z_{32}w_{21} + \dots + z_{44}w_{33}
$$

### Slide 13 · 卷积滑窗细节：位置 $(2, 3)$ 的输出 $y_{23}$ 与一般公式

![Slide 13：Convolutions in detail - y23](/assets/slides/lec11/slide-13.jpg)

滤波器窗口再次向右滑动 1 格至第 2 行最右边界，覆盖输入 $z$ 的第 2–4 行、第 3–5 列，计算得到输出元素 $y_{23}$：

$$
y_{23} = z_{23}w_{11} + z_{24}w_{12} + z_{25}w_{13} + z_{33}w_{21} + \dots + z_{45}w_{33}
$$

同理继续向下滑动第 3 行即可完成 $y_{31}, y_{32}, y_{33}$ 的计算。一般地，单通道无填充二维卷积（数学上严格为互相关）可统一写作：

$$
y_{i,j} = \sum_{a=1}^{k} \sum_{b=1}^{k} z_{i+a-1,\; j+b-1}\, w_{a,b}
$$

### Slide 14 · 图像处理中的卷积：预定义滤波器示例

![Slide 14：Convolutions in image processing - Gaussian blur and Sobel gradient](/assets/slides/lec11/slide-14.jpg)

在传统计算机视觉与图像处理应用中，卷积（通常采用人工 **预先指定（prespecified）** 的滤波器）已经是非常普遍的基础操作；而卷积神经网络本质上只是从预定义滤波器转向了由数据驱动 **自动学习（learned）** 滤波器。

本页以经典的摄影师灰度图（Original image $z$）展示了两个预定义卷积算子的效果：

1. **高斯模糊（Gaussian blur）**：
   $$
   z * \frac{1}{273}
   \begin{bmatrix}
   1 & 4 & 7 & 4 & 1 \\
   4 & 16 & 26 & 16 & 4 \\
   7 & 26 & 41 & 26 & 7 \\
   4 & 16 & 26 & 16 & 4 \\
   1 & 4 & 4 & 4 & 1
   \end{bmatrix}
   $$
   （注：幻灯片原图最末行中间印作 `4`，标准对称 $5\times 5$ 高斯整数核最末行为 `1 4 7 4 1` 且全体元素之和恰为 $273$。）
2. **图像梯度 / 边缘检测（Image gradient，Sobel 算子）**：分别与水平和垂直差分核卷积后再取欧氏范数：
   $$
   \left(
   \left(z * \begin{bmatrix}-1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1\end{bmatrix}\right)^2
   +
   \left(z * \begin{bmatrix}-1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1\end{bmatrix}\right)^2
   \right)^{\frac{1}{2}}
   $$

### Slide 15 · 图像处理中的卷积：通过卷积实现互相关

![Slide 15：Convolutions in image processing - Cross-correlation via convolution](/assets/slides/lec11/slide-15.jpg)

本页引用了 Tim Dettmers 的技术博客（`https://timdettmers.com/2015/03/26/convolution-deep-learning/`）以及 Steven Smith 免费的在线数字信号处理教材中的图示，展示 **通过卷积实现互相关（Cross-correlation via convolution）** 的物理直观：

- **左图（Padded input）与中图（Padded kernel）**：将输入人像与目标模板核（此处为人像右眼区域的局部图像块）均进行零填充，并将卷积核旋转 $180^\circ$ 后再执行标准数学卷积。
- **右图（Cross-correlated result）**：白色亮点标示出图像与模板核之间逐像素相关性最强的空间区域（精准定位到眼睛所在坐标）。需要说明的是，该结果图像位于空间域中——因为已在频域相乘后应用了逆傅里叶变换（inverse Fourier transform）。

### Slide 16 · 深度网络中的多通道卷积（Convolutions in deep networks）

![Slide 16：Convolutions in deep networks - Multi-channel convolutions](/assets/slides/lec11/slide-16.jpg)

深度网络中的卷积几乎总是 **多通道卷积（multi-channel convolutions）**，用于将多通道输入（例如 RGB 图像）映射到多通道隐藏单元：

- $x \in \mathbb{R}^{h \times w \times c_{in}}$ 表示通道数为 $c_{in}$、空间尺寸为 $h \times w$ 的输入图像；
- $z \in \mathbb{R}^{h \times w \times c_{out}}$ 表示通道数为 $c_{out}$、空间尺寸为 $h \times w$ 的输出特征图（注：幻灯片第二条沿用了 `image input` 字样，实际指输出特征图）；
- $W \in \mathbb{R}^{c_{in} \times c_{out} \times k \times k}$（四阶张量，order 4 tensor）表示卷积滤波器。

多通道卷积为 **每一对输入-输出通道 $(r, s)$** 都配备了一个独立的卷积核；单个输出通道 $s$ 等于所有输入通道分别执行卷积后的求和：

$$
z[:, :, s] = \sum_{r=1}^{c_{in}} x[:, :, r] * W[r, s, :, :]
$$

**图示解析**：右下角张量示意图展示了 $c_{in} = 3$ 个输入通道同时与权重切片 $W[:, 1, :, :]$（共有 3 个 $k \times k$ 卷积核）在对应局部蓝色窗口做卷积并相加，最终生成输出特征图第 1 个通道 $z[:,:,1]$ 上的一个紫色像素。

### Slide 17 · 矩阵-向量形式的多通道卷积（Multi-channel convolutions in matrix-vector form）

![Slide 17：Multi-channel convolutions in matrix-vector form](/assets/slides/lec11/slide-17.jpg)

主讲人提出了一种理解多通道卷积更直观的视角：**多通道卷积本质上是传统单通道卷积的自然推广——只需将标量乘法替换为矩阵-向量乘法（matrix-vector products）**。

结合图中三处橙色标注，这一矩阵-向量视角可精确解读如下：

- **输入中的每个像素是一个向量**：输入网格中的每个位置 $x_{ij} \in \mathbb{R}^{c_{in}}$ 都是一个 $c_{in}$ 维向量（*These are each vectors in $\mathbb{R}^{c_{in}}$*）；
- **卷积核中的每个位置是一个矩阵**：卷积核网格中的每个位置 $W_{ab} \in \mathbb{R}^{c_{out} \times c_{in}}$ 都是一个 $c_{out} \times c_{in}$ 矩阵（*These are each $\mathbb{R}^{c_{out} \times c_{in}}$ matrices*）；
- **输出中的每个像素由矩阵-向量乘积累加而成**：例如输出中心元素 $z_{22} \in \mathbb{R}^{c_{out}}$ 的计算公式为：

$$
z_{22} = W_{11} x_{22} + W_{12} x_{23} + W_{13} x_{24} + W_{21} x_{32} + \dots + W_{33} x_{44}
$$

其中每一项 $W_{ab} x_{ij}$ 均为一次矩阵-向量乘积（*These are matrix-vector products*）。这种视角与 `NHWC` 内存布局以及后续基于 GEMM 的工程实现完全契合。

---

## 二、实用卷积的核心要素（Slides 18–22）

### Slide 18 · 第二部分提纲：实用卷积的核心要素

![Slide 18：Outline - Elements of practical convolutions](/assets/slides/lec11/slide-18.jpg)

进入第二部分 **实用卷积的核心要素（Elements of practical convolutions）**。在构建现代深度卷积网络时，除了基本的滑窗定义，还必须引入填充、步幅/池化、分组卷积和膨胀卷积这四类实用机制。

### Slide 19 · 填充（Padding）

![Slide 19：Padding](/assets/slides/lec11/slide-19.jpg)

- **挑战（Challenge）**："朴素（Naïve）"卷积会产生比输入图像空间尺寸更小的输出。
- **解决方案（Solution）**：对于（奇数）卷积核大小 $k$，在输入图像的四周各填充 $(k - 1)/2$ 圈零（zero padding），即可使输出特征图保持与输入完全相同的空间尺寸。
- **其他变体（Variants）**：除零填充外，还包括循环填充（circular padding）、使用均值填充（padding with mean values）等边界处理策略。
- **图示解析**：左侧无填充时，$4 \times 4$ 输入经 $3 \times 3$ 卷积核计算后缩小为 $2 \times 2$ 输出；右侧在 $4 \times 4$ 输入四周各填充 $(3-1)/2 = 1$ 圈灰色零值像素，扩展为 $6 \times 6$ 后再与 $3 \times 3$ 卷积核运算，从而恢复出与原输入同尺寸的 $4 \times 4$ 输出。

### Slide 20 · 步幅卷积与池化（Strided Convolutions / Pooling）

![Slide 20：Strided Convolutions / Pooling](/assets/slides/lec11/slide-20.jpg)

- **挑战（Challenge）**：带 Same Padding 的标准卷积在每一层都保持与输入相同的空间分辨率，无法原生在不同“分辨率（resolutions）”尺度下提取层次化特征表示。
- **解决方案 #1（池化）**：引入最大池化（max pooling）或平均池化（average pooling）层来聚合局部区域信息并降低空间分辨率。
- **解决方案 #2（步幅卷积）**：让卷积滤波器以大于 $1$ 的增量（即 **步幅 stride**）在图像上滑动，在完成特征变换的同时直接执行下采样。
- **图示解析**：
  - 左图 **最大池化（Max pooling）**：对 $4 \times 4$ 特征图以不重叠的 $2 \times 2$ 窗口取最大值，直接降维为 $2 \times 2$ 输出；
  - 右图 **步幅卷积（Strided convolution）**：对四周填充 1 圈零后的 $6 \times 6$ 输入特征图，使用 $3 \times 3$ 卷积核以步幅 $2$ 滑动（图中高亮展示了从左上角窗口向右跳跃 2 格后计算输出右上角元素的过程），输出尺寸同样降为 $2 \times 2$。

### Slide 21 · 分组卷积（Grouped Convolutions）

![Slide 21：Grouped Convolutions](/assets/slides/lec11/slide-21.jpg)

- **挑战（Challenge）**：当输入/输出通道数很大时，卷积滤波器仍然会包含大量权重参数，这既容易导致过拟合，又会拖慢计算速度。
- **解决方案（Solution）**：将通道划分成若干组（group），使得输出中的每组通道**仅依赖于输入中对应编号的那组通道**。从矩阵-向量形式的视角来看，这等价于强制卷积核在通道维度上的权重矩阵 $W_{ab} \in \mathbb{R}^{c_{out} \times c_{in}}$ 为**块对角矩阵（block-diagonal matrix）**。
- **图示解析**：左侧为标准多通道卷积，输出特征图中的某个通道会与输入的所有 3 个通道全连接；右侧以分组卷积为例（设分为多组），输出的第一组通道仅与输入的前两个对应通道连接，显著减少了参数量与计算复杂度。

### Slide 22 · 膨胀卷积 / 空洞卷积（Dilations）

![Slide 22：Dilations](/assets/slides/lec11/slide-22.jpg)

- **挑战（Challenge）**：每个标准卷积核（如 $3 \times 3$）的感受野（receptive field）尺寸相对较小。
- **解决方案（Solution）**：对卷积滤波器进行**膨胀（dilate / spread out）**，即在核采样点之间拉开间隔，使其覆盖更大范围的图像区域（另见：我们后续将讨论的自注意力层 self-attention layers 等全局建模架构）。同时需要注意，膨胀后若希望得到与输入相同尺寸的输出图像，必须**添加更多的填充（padding）**。
- **图示解析**：左侧为标准 $3 \times 3$ 卷积，在四周零填充 1 圈后的 $6 \times 6$ 输入上得到 $4 \times 4$ 输出；右侧为膨胀率（dilation factor）等于 $2$ 的 $3 \times 3$ 卷积，其 9 个采样点在输入上跨越 $5 \times 5$ 的空间范围，因此在同样仅填充 1 圈零的 $6 \times 6$ 输入上，输出尺寸缩小为 $2 \times 2$。

---

## 三、卷积求导（Slides 23–28）

### Slide 23 · 第三部分提纲：卷积求导

![Slide 23：Outline - Differentiating convolutions](/assets/slides/lec11/slide-23.jpg)

进入第三部分 **卷积求导（Differentiating convolutions）**。为了将卷积算子纳入反向模式自动微分框架，我们需要推导其前向映射对应的伴随（adjoint）算子，分别求出关于权重与输入的梯度回传形式。

### Slide 24 · 对卷积求导需要什么？（What is needed to differentiate convolution?）

![Slide 24：What is needed to differentiate convolution?](/assets/slides/lec11/slide-24.jpg)

回顾自动微分的原理：为了将任意算子集成到深度网络中，我们必须能够将其偏导数与上游传来的伴随量（adjoint）$\bar{v}$ 相乘（即执行伴随运算 / 向量-雅可比乘积）。

如果将卷积运算定义为：

$$
z = \operatorname{conv}(x, W)
$$

那么我们必须解决的核心问题是如何高效计算以下两个伴随乘积：

$$
\bar{v}\,\frac{\partial \operatorname{conv}(x, W)}{\partial W}, \qquad \bar{v}\,\frac{\partial \operatorname{conv}(x, W)}{\partial x}
$$

### Slide 25 · 矩阵乘法求导回顾（Refresher on differentiating matrix multiplication）

![Slide 25：Refresher on differentiating matrix multiplication](/assets/slides/lec11/slide-25.jpg)

先回顾一个更简单的情形——矩阵-向量乘法算子：

$$
z = Wx
$$

此时有 $\frac{\partial z}{\partial x} = W$，因此我们需要计算的伴随乘积为：

$$
\bar{v}^T W \iff W^T \bar{v}
$$

换句话说，对于矩阵-向量乘法运算 $Wx$，计算反向传播（backwards pass）只需乘以矩阵的**转置（transpose）** $W^T$。

由此自然引出核心问题：**卷积算子的“转置”究竟是什么？**

### Slide 26 · 卷积作为矩阵乘法：版本 1（Convolutions as matrix multiplication: Version 1）

![Slide 26：Convolutions as matrix multiplication: Version 1](/assets/slides/lec11/slide-26.jpg)

为了回答上述问题并使推导保持简洁，先考虑带单圈零填充的一维卷积 $[0, x_1, x_2, x_3, x_4, x_5, 0] * [w_1, w_2, w_3] = [z_1, z_2, z_3, z_4, z_5]$（图中蓝色高亮展示了 $[x_1, x_2, x_3]$ 与滤波器卷积生成 $z_2$ 的过程）。

由于卷积对输入 $x$ 是线性运算，我们可以将带零填充的 1D 卷积 $x * w$ 写作矩阵乘法 $\widehat{W} x$，其中矩阵 $\widehat{W}$ 完全由滤波器 $w$ 构造而成：

$$
\begin{bmatrix} z_1 \\ z_2 \\ z_3 \\ z_4 \\ z_5 \end{bmatrix}
= x * w =
\underbrace{
\begin{bmatrix}
w_2 & w_3 & 0 & 0 & 0 \\
w_1 & w_2 & w_3 & 0 & 0 \\
0 & w_1 & w_2 & w_3 & 0 \\
0 & 0 & w_1 & w_2 & w_3 \\
0 & 0 & 0 & w_1 & w_2
\end{bmatrix}
}_{\widehat{W}}
\begin{bmatrix} x_1 \\ x_2 \\ x_3 \\ x_4 \\ x_5 \end{bmatrix}
$$

### Slide 27 · 卷积的伴随算子（The adjoint of a convolution）

![Slide 27：The adjoint of a convolution](/assets/slides/lec11/slide-27.jpg)

既然卷积可以写作 $\widehat{W} x$，那么如何乘以转置矩阵 $\widehat{W}^T$？像上一页那样把 $\widehat{W}$ 的转置显式写出后，结论就变得非常直观：

$$
\widehat{W}^T =
\begin{bmatrix}
w_2 & w_1 & 0 & 0 & 0 \\
w_3 & w_2 & w_1 & 0 & 0 \\
0 & w_3 & w_2 & w_1 & 0 \\
0 & 0 & w_3 & w_2 & w_1 \\
0 & 0 & 0 & w_3 & w_2
\end{bmatrix}
$$

观察 $\widehat{W}^T v$（或写作 $\widehat{W}^T \bar{v}$）的结构就会发现：**它本身仍然是一次卷积运算，只不过使用的是“翻转（flipped）”后的滤波器 $[w_3,\; w_2,\; w_1]$**！

因此，计算对输入 $x$ 的伴随算子 $\bar{v}\frac{\partial \operatorname{conv}(x, W)}{\partial x}$，只需将上游梯度 $\bar{v}$ 与空间翻转后的卷积核 $W$ 执行卷积即可。

### Slide 28 · 卷积作为矩阵乘法：版本 2（Convolutions as matrix multiplication: Version 2）

![Slide 28：Convolutions as matrix multiplication: Version 2](/assets/slides/lec11/slide-28.jpg)

那么另一个伴随量 $\bar{v}\frac{\partial \operatorname{conv}(x, W)}{\partial W}$ 又该如何计算？

关键观察在于：由于卷积对滤波器同样是线性的，我们**也可以将滤波器 $w$ 视为向量**，把同一次 1D 卷积改写为由输入 $x$ 构成的矩阵与滤波器向量的乘积：

$$
\begin{bmatrix} z_1 \\ z_2 \\ z_3 \\ z_4 \\ z_5 \end{bmatrix}
= x * w =
\begin{bmatrix}
0 & x_1 & x_2 \\
x_1 & x_2 & x_3 \\
x_2 & x_3 & x_4 \\
x_3 & x_4 & x_5 \\
x_4 & x_5 & 0
\end{bmatrix}
\begin{bmatrix} w_1 \\ w_2 \\ w_3 \end{bmatrix}
$$

因此，计算对权重 $W$ 的伴随量只需要乘以这个基于输入 $x$ 构造的矩阵的转置。主讲人在最后指出：**这种将输入局部滑窗重排为矩阵行的表示方式，在工程上其实是一种相当实用的卷积实现路径**——我们将在后续课程（见 [Lecture 14：卷积算子与 Im2col Strided 现场实现](../lec14/)）中深入剖析并亲手实现这一被称为 **`im2col`** 的核心操作。

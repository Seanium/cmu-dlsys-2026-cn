本讲为卡内基梅隆大学（Carnegie Mellon University）**10-414 / 10-714：深度学习系统——算法与实现**（Deep Learning Systems: Algorithms and Implementation）第 11 讲：**卷积神经网络**（Convolutional Networks），由 Tim Dettmers 主讲（联合主讲 Tianqi Chen）。本讲从全连接网络处理高分辨率图像时的参数爆炸与空间不变性缺失切入，系统建立单通道与多通道卷积的数学定义与矩阵-向量视角，梳理填充、步幅与池化、分组卷积和膨胀卷积四类工程核心要素，并通过两种等价的矩阵乘法展开形式推导卷积对输入与权重的伴随（adjoint）反向传播规则，为后续基于 `im2col` 的高性能卷积实现奠定基础。

## 课程封面与大纲（Slides 1–2）

### Slide 01 · 课程封面：卷积神经网络

![Slide 01：Deep Learning Systems - Convolutional Networks](/assets/slides/lec11/slide-01.jpg)

- **课程名称**：深度学习系统：算法与实现（Deep Learning Systems: Algorithms and Implementation）
- **本讲主题**：**卷积神经网络**（Convolutional Networks）
- **学期**：2022 年秋季（Fall 2022）
- **授课教师**：Tim Dettmers（本讲主讲，标注 `this time`）与 Tianqi Chen（陈天奇）
- **院校**：卡内基梅隆大学（Carnegie Mellon University）

### Slide 02 · 课程大纲

![Slide 02：Outline](/assets/slides/lec11/slide-02.jpg)

**标题**：大纲（Outline）

本讲包含三个核心部分：

1. **深度网络中的卷积算子**（Convolutional operators in deep networks）
2. **实用卷积的核心要素**（Elements of practical convolutions）
3. **卷积求导**（Differentiating convolutions）

---

## 一、深度网络中的卷积算子（Slides 3–17）

### Slide 03 · 第一部分导航：深度网络中的卷积算子

![Slide 03：Outline - Convolutional operators in deep networks](/assets/slides/lec11/slide-03.jpg)

本页为章节切换导航页（Outline）：

- **当前部分**（黑色高亮）：**深度网络中的卷积算子**（Convolutional operators in deep networks）
- **后续部分**（灰色置灰）：实用卷积的核心要素（Elements of practical convolutions）、卷积求导（Differentiating convolutions）

### Slide 04 · 全连接网络的问题

![Slide 04：The problem with fully connected networks](/assets/slides/lec11/slide-04.jpg)

**标题**：全连接网络的问题（The problem with fully connected networks）

- 迄今为止，我们讨论的网络均将输入图像视为一维向量（treat input images as vectors）。
- 当尝试处理更大尺寸的图像时，这会引发严重问题：一幅 $256 \times 256$ 的 RGB 图像 $\implies$ 约 $200\text{K}$ 维输入（精确为 $256 \times 256 \times 3 = 196{,}608$）$\implies$ 仅映射到 $1000$ 维隐藏向量，**单层**（*single layer*）就需要高达 $200\text{M}$（2 亿）个参数。
- 无法捕获图像中符合直觉的不变性（"intuitive" invariances）：例如，将输入图像平移一个像素，就会导致下一层激活值发生极大变化。

**图示解析**：页面下方左右两图展示了全连接线性映射 $z = W^T x$ 的计算方式。左侧 $5 \times 5$ 紫色输入平面 $x$ 的全部 $25$ 个像素均通过稠密连线接入输出列向量 $z$ 的第 $1$ 个单元（权重列为 $W_{:,1}$）；右侧则同样将 $x$ 的全部像素稠密接入 $z$ 的第 $2$ 个单元（权重列为 $W_{:,2}$）。每个输出单元各自拥有一套覆盖整幅图像的独立权重，缺乏局部性与参数共享。

### Slide 05 · 卷积如何“简化”深度网络

![Slide 05：How convolutions "simplify" deep networks](/assets/slides/lec11/slide-05.jpg)

**标题**：卷积如何“简化”深度网络（How convolutions "simplify" deep networks）

卷积结合了两种非常适合处理图像的核心思想：

1. 要求层与层之间的激活连接仅以**局部**（"local"）方式发生，并将隐藏层本身同样视为具有空间结构的图像（spatial images）。
2. 在所有空间位置上**共享权重**（Share weights across all spatial locations）。

**图示解析**：下方左右两图演示了从 $5 \times 5$ 输入特征图 $x$ 到 $3 \times 3$ 输出特征图 $z$ 的局部映射。左图中，输入左上角 $3 \times 3$ 紫色局部区域通过 $9$ 条连线映射到输出 $z$ 左上角的紫色单元，权重记为 $W$；右图中，局部感受野向右平移 $1$ 格（覆盖输入第 1–3 行、第 2–4 列），映射到输出 $z$ 第 1 行第 2 列的紫色单元，且复用完全相同的权重 $W$。

### Slide 06 · 卷积的优势

![Slide 06：Advantages of convolutions](/assets/slides/lec11/slide-06.jpg)

**标题**：卷积的优势（Advantages of convolutions）

页顶复用了 Slide 05 的局部连接与共享权重 $W$ 示意图，归纳出卷积的两大核心优势：

- **大幅减少**（*Drastically*）参数数量：
  - 将一幅 $256 \times 256$ 灰度图像 $\implies$ 映射到同尺寸的 $256 \times 256$ 单通道隐藏层：参数量从全连接网络中的 **40 亿个参数**（*4 billion parameters*，精确为 $65{,}536^2 \approx 4.29 \times 10^9$）骤降至 $3 \times 3$ 卷积中的 **9 个参数**（*9 parameters*）。
- 捕获（部分）“自然”不变性（Captures (some) "natural" invariances）：
  - 将输入图像向右平移一个像素，会直接使隐藏单元构成的“图像”随之平移（注：原幻灯片英文排版存在笔误 `shifts creates a hidden shifts the hidden unit "image"`，其表达的正是输入平移导致特征图同步平移的性质，数学上严格称为**平移等变性**，translation equivariance）。

### Slide 07 · 卷积计算细节：定义与网格展开

![Slide 07：Convolutions in detail - Definition](/assets/slides/lec11/slide-07.jpg)

**标题**：卷积计算细节（Convolutions in detail）

- 卷积是众多计算机视觉与图像处理算法中的基础原语（basic primitive）。
- 其核心思想是将尺寸为 $k \times k$ 的权重 $w$（称为**滤波器**，filter，其卷积核大小为 $k$，kernel size $k$）在输入图像 $z$ 上“滑动”（"slide"），从而生成一幅新图像，记作 $y = z * w$。

**图示解析**：页面下方以无填充、步幅为 $1$ 的 $5 \times 5$ 输入图像 $z$ 与 $3 \times 3$ 滤波器 $w$ 为例，展示生成的 $3 \times 3$ 输出图像 $y$：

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

注：在信号处理中，这种不翻转卷积核、直接滑窗求内积的运算严格称为**互相关**（cross-correlation）；深度学习领域惯例将其直接记为卷积 $*$。

### Slide 08 · 卷积滑窗动画（第 1 步）：计算 $y_{11}$

![Slide 08：Convolutions in detail - y11](/assets/slides/lec11/slide-08.jpg)

**标题**：卷积计算细节（Convolutions in detail）

页顶文字沿用 Slide 07 的卷积定义。本页展示滑窗第 1 步：将蓝色高亮的 $3 \times 3$ 滤波器 $w$ 对齐到输入 $z$ 左上角的 $3 \times 3$ 区域（第 1–3 行、第 1–3 列，$z_{11}$ 至 $z_{33}$），逐元素相乘并求和，得到输出网格左上角元素 $y_{11}$。

幻灯片给出的计算式（展开前 4 项）与完整 9 项和分别为：

$$
y_{11} = z_{11}w_{11} + z_{12}w_{12} + z_{13}w_{13} + z_{21}w_{21} + \dots
$$

$$
y_{11} = z_{11}w_{11} + z_{12}w_{12} + z_{13}w_{13} + z_{21}w_{21} + z_{22}w_{22} + z_{23}w_{23} + z_{31}w_{31} + z_{32}w_{32} + z_{33}w_{33}
$$

注：Slide 08–13 右侧输出网格右下角原图漏印了字母 $y$（印作 `33`），实际表示 $y_{33}$。

### Slide 09 · 卷积滑窗动画（第 2 步）：计算 $y_{12}$

![Slide 09：Convolutions in detail - y12](/assets/slides/lec11/slide-09.jpg)

**标题**：卷积计算细节（Convolutions in detail）

页顶文字与 Slide 07 相同。本页将 $3 \times 3$ 滤波器窗口向右滑动 $1$ 列，覆盖输入 $z$ 的第 1–3 行、第 2–4 列（$z_{12}$ 至 $z_{34}$ 高亮），对应元素相乘求和得到输出元素 $y_{12}$：

$$
y_{12} = z_{12}w_{11} + z_{13}w_{12} + z_{14}w_{13} + z_{22}w_{21} + \dots
$$

完整 9 项展开为：

$$
y_{12} = z_{12}w_{11} + z_{13}w_{12} + z_{14}w_{13} + z_{22}w_{21} + z_{23}w_{22} + z_{24}w_{23} + z_{32}w_{31} + z_{33}w_{32} + z_{34}w_{33}
$$

### Slide 10 · 卷积滑窗动画（第 3 步）：计算 $y_{13}$

![Slide 10：Convolutions in detail - y13](/assets/slides/lec11/slide-10.jpg)

**标题**：卷积计算细节（Convolutions in detail）

页顶文字与 Slide 07 相同。滤波器窗口继续向右滑动 $1$ 列到达第 1 行右边界，覆盖输入 $z$ 的第 1–3 行、第 3–5 列（$z_{13}$ 至 $z_{35}$ 高亮），计算得到输出元素 $y_{13}$：

$$
y_{13} = z_{13}w_{11} + z_{14}w_{12} + z_{15}w_{13} + z_{23}w_{21} + \dots
$$

完整 9 项展开为：

$$
y_{13} = z_{13}w_{11} + z_{14}w_{12} + z_{15}w_{13} + z_{23}w_{21} + z_{24}w_{22} + z_{25}w_{23} + z_{33}w_{31} + z_{34}w_{32} + z_{35}w_{33}
$$

### Slide 11 · 卷积滑窗动画（第 4 步）：计算 $y_{21}$

![Slide 11：Convolutions in detail - y21](/assets/slides/lec11/slide-11.jpg)

**标题**：卷积计算细节（Convolutions in detail）

页顶文字与 Slide 07 相同。第 1 行滑窗结束后，滤波器窗口向下移动 $1$ 行并回到最左端，覆盖输入 $z$ 的第 2–4 行、第 1–3 列（$z_{21}$ 至 $z_{43}$ 高亮），计算得到输出元素 $y_{21}$：

$$
y_{21} = z_{21}w_{11} + z_{22}w_{12} + z_{23}w_{13} + z_{31}w_{21} + \dots
$$

完整 9 项展开为：

$$
y_{21} = z_{21}w_{11} + z_{22}w_{12} + z_{23}w_{13} + z_{31}w_{21} + z_{32}w_{22} + z_{33}w_{23} + z_{41}w_{31} + z_{42}w_{32} + z_{43}w_{33}
$$

### Slide 12 · 卷积滑窗动画（第 5 步）：计算 $y_{22}$

![Slide 12：Convolutions in detail - y22](/assets/slides/lec11/slide-12.jpg)

**标题**：卷积计算细节（Convolutions in detail）

页顶文字与 Slide 07 相同。滤波器窗口向右滑动 $1$ 列，覆盖输入 $z$ 正中心的 $3 \times 3$ 区域（第 2–4 行、第 2–4 列，$z_{22}$ 至 $z_{44}$ 高亮），计算得到输出中心元素 $y_{22}$：

$$
y_{22} = z_{22}w_{11} + z_{23}w_{12} + z_{24}w_{13} + z_{32}w_{21} + \dots
$$

完整 9 项展开为：

$$
y_{22} = z_{22}w_{11} + z_{23}w_{12} + z_{24}w_{13} + z_{32}w_{21} + z_{33}w_{22} + z_{34}w_{23} + z_{42}w_{31} + z_{43}w_{32} + z_{44}w_{33}
$$

### Slide 13 · 卷积滑窗动画（第 6 步）：计算 $y_{23}$ 与一般形式

![Slide 13：Convolutions in detail - y23](/assets/slides/lec11/slide-13.jpg)

**标题**：卷积计算细节（Convolutions in detail）

页顶文字与 Slide 07 相同。滤波器窗口再向右滑动 $1$ 列至第 2 行右边界，覆盖输入 $z$ 的第 2–4 行、第 3–5 列（$z_{23}$ 至 $z_{45}$ 高亮），计算得到输出元素 $y_{23}$：

$$
y_{23} = z_{23}w_{11} + z_{24}w_{12} + z_{25}w_{13} + z_{33}w_{21} + \dots
$$

完整 9 项展开为：

$$
y_{23} = z_{23}w_{11} + z_{24}w_{12} + z_{25}w_{13} + z_{33}w_{21} + z_{34}w_{22} + z_{35}w_{23} + z_{43}w_{31} + z_{44}w_{32} + z_{45}w_{33}
$$

按相同方式继续下移扫描第 3 行，即可依次求得 $y_{31}, y_{32}, y_{33}$。归纳 Slides 07–13，单通道无填充二维卷积（1-indexed 记号）的一般通式为：

$$
y_{i,j} = \sum_{a=1}^{k} \sum_{b=1}^{k} z_{i+a-1,\, j+b-1}\, w_{a,b}
$$

### Slide 14 · 图像处理中的卷积：预定义滤波器示例

![Slide 14：Convolutions in image processing - Gaussian blur and image gradient](/assets/slides/lec11/slide-14.jpg)

**标题**：图像处理中的卷积（Convolutions in image processing）

在许多计算机视觉应用中，卷积（通常使用人工**预先指定**的滤波器，*prespecified* filters）本就是一种常见操作；卷积神经网络所做的，只是从预定义滤波器转向了**可学习**的滤波器（*learned* filters）。

**图示与公式解析**：页面并列展示了经典的摄影师灰度图（Original image $z$）经过两种预定义卷积滤波器处理后的结果：

1. **原始图像**（Original image $z$）：左侧清晰的灰度原图。
2. **高斯模糊**（Gaussian blur）：中间变得平滑模糊的图像，对应下方 $5 \times 5$ 高斯滤波核公式：
   $$
   z *
   \begin{bmatrix}
   1 & 4 & 7 & 4 & 1 \\
   4 & 16 & 26 & 16 & 4 \\
   7 & 26 & 41 & 26 & 7 \\
   4 & 16 & 26 & 16 & 4 \\
   1 & 4 & 4 & 4 & 1
   \end{bmatrix}
   / 273
   $$
   （注：原幻灯片矩阵第 5 行第 3 列误印为 `4`；标准对称 $5 \times 5$ 整数高斯核第 5 行为 `1 4 7 4 1`，此时 25 个元素之和恰好等于分母 $273$。）
3. **图像梯度**（Image gradient）：右侧黑底亮边的轮廓提取结果，采用水平与垂直两个 $3 \times 3$ Sobel 差分核分别卷积后再求梯度幅值（欧氏范数）：
   $$
   \left(
   \left(z * \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}\right)^2
   +
   \left(z * \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}\right)^2
   \right)^{\frac{1}{2}}
   $$

### Slide 15 · 图像处理中的卷积：通过卷积实现互相关

![Slide 15：Convolutions in image processing - Cross-correlation via convolution](/assets/slides/lec11/slide-15.jpg)

**标题**：图像处理中的卷积（Convolutions in image processing）

本页展示了一组包含三幅图像的可视化示例，并附完整图注与来源链接：

- **左图——零填充输入**（Padded input）：乔治·华盛顿（George Washington）的灰度肖像置于左上角，右侧与底部以零值填充（呈均匀灰色背景）。
- **中图——零填充卷积核**（Padded kernel）：截取人像局部眼部模板块并旋转 $180^\circ$ 后置于左上角，其余区域同样零填充至与输入相同尺寸。
- **右图——互相关结果**（Cross-correlated result）：相关性响应图，其中一处极亮的白色亮点精准落在人像眼部位置。

**原图说明完整译文**：

> 通过卷积实现互相关（Cross-correlation via convolution）：将输入图像与卷积核均进行零填充，并将卷积核旋转 180 度。结果图中的白色亮点标记出图像与卷积核之间逐像素相关性最强的区域。请注意，输出图像位于空间域（spatial domain）中——因为已经施加了逆傅里叶变换（inverse Fourier transform）。图示取自 Steven Smith 优秀的免费数字信号处理在线教材（Steven Smith's excellent free online book about digital signal processing）。

**页底参考链接**：[https://timdettmers.com/2015/03/26/convolution-deep-learning/](https://timdettmers.com/2015/03/26/convolution-deep-learning/)

### Slide 16 · 深度网络中的多通道卷积

![Slide 16：Convolutions in deep networks - Multi-channel convolutions](/assets/slides/lec11/slide-16.jpg)

**标题**：深度网络中的卷积（Convolutions in deep networks）

深度网络中的卷积几乎全部是**多通道卷积**（*multi-channel* convolutions），用于将多通道输入（例如 RGB 图像）映射为多通道隐藏单元：

- $x \in \mathbb{R}^{h \times w \times c_{in}}$ 表示通道数为 $c_{in}$、空间尺寸为 $h \times w$ 的图像输入；
- $z \in \mathbb{R}^{h \times w \times c_{out}}$ 表示通道数为 $c_{out}$、空间尺寸为 $h \times w$ 的输出特征图（注：原幻灯片此处沿用了 `image input` 字样，语义上指输出特征图）；
- $W \in \mathbb{R}^{c_{in} \times c_{out} \times k \times k}$（四阶张量，order 4 tensor）表示卷积滤波器。

多通道卷积为**每一对输入-输出通道**（*each input-output channel pair*）都包含一个卷积核；单个输出通道等于所有输入通道对应卷积结果之和：

$$
z[:, :, s] = \sum_{r=1}^{c_{in}} x[:, :, r] * W[r, s, :, :]
$$

**图示解析**：右下角三维张量图展示了 $3$ 通道输入 $x$ 到 $4$ 通道输出 $z$ 的计算过程。输入 $x$ 的全部 $3$ 个通道在相同空间位置的紫色局部窗口，分别与权重切片 $W[:, 1, :, :]$ 中的 $3$ 个 $k \times k$ 卷积核做卷积并求和，汇聚生成输出张量 $z$ 第 $1$ 个通道对应位置上的单个紫色单元。

### Slide 17 · 矩阵-向量形式的多通道卷积

![Slide 17：Multi-channel convolutions in matrix-vector form](/assets/slides/lec11/slide-17.jpg)

**标题**：矩阵-向量形式的多通道卷积（Multi-channel convolutions in matrix-vector form）

主讲人指出：在我看来，有一种更直观的方式来理解多通道卷积——**它们是传统卷积的推广，只需将标量乘法替换为矩阵-向量乘积**（matrix-vector products）。

**图示与三处橙色标注解析**：

- **左侧橙色标注**（指向 $5 \times 5$ 输入网格 $x_{11}$ 至 $x_{55}$）：每个元素都是 $\mathbb{R}^{c_{in}}$ 中的向量（*These are each vectors in $\mathbb{R}^{c_{in}}$*）。图中中心 $3 \times 3$ 区域（$x_{22}$ 至 $x_{44}$）高亮为紫色。
- **右上橙色标注**（指向 $3 \times 3$ 紫色滤波器网格 $W_{11}$ 至 $W_{33}$）：每个元素都是 $\mathbb{R}^{c_{out} \times c_{in}}$ 的矩阵（*These are each $\mathbb{R}^{c_{out} \times c_{in}}$ matrices*）。
- **右侧输出网格**（$3 \times 3$ 网格 $z_{11}$ 至 $z_{33}$）：中心紫色元素 $z_{22} \in \mathbb{R}^{c_{out}}$ 的计算公式如下（底部橙色标注指向 $W_{11}x_{22}$，强调“**这些都是矩阵-向量乘积**”，*These are matrix-vector products*）：

$$
z_{22} = W_{11}x_{22} + W_{12}x_{23} + W_{13}x_{24} + W_{21}x_{32} + \dots
$$

完整 9 项矩阵-向量乘积累加为：

$$
z_{22} = W_{11}x_{22} + W_{12}x_{23} + W_{13}x_{24} + W_{21}x_{32} + W_{22}x_{33} + W_{23}x_{34} + W_{31}x_{42} + W_{32}x_{43} + W_{33}x_{44}
$$

这一视角直接把空间维度的滑窗与通道维度的线性变换解耦，与 `NHWC` 内存布局和基于矩阵乘法（GEMM）的底层实现高度一致。

---

## 二、实用卷积的核心要素（Slides 18–22）

### Slide 18 · 第二部分导航：实用卷积的核心要素

![Slide 18：Outline - Elements of practical convolutions](/assets/slides/lec11/slide-18.jpg)

本页为章节切换导航页（Outline）：

- **已完成部分**（灰色置灰）：深度网络中的卷积算子（Convolutional operators in deep networks）
- **当前部分**（黑色高亮）：**实用卷积的核心要素**（Elements of practical convolutions）
- **后续部分**（灰色置灰）：卷积求导（Differentiating convolutions）

### Slide 19 · 填充

![Slide 19：Padding](/assets/slides/lec11/slide-19.jpg)

**标题**：填充（Padding）

- **挑战**（Challenge）：“朴素”（"Naïve"）卷积生成的输出尺寸小于输入图像。
- **解决方案**（Solution）：对于（奇数）卷积核大小 $k$，在输入图像的四周各填充 $(k - 1)/2$ 圈零，即可得到与输入尺寸完全相同的输出。
  - 其他变体：例如循环填充（circular padding）、使用均值填充（padding with mean values）等。

**图示解析**（左图 $\to$ 橙色箭头 $\to$ 右图）：

- **左侧（无填充）**：$4 \times 4$ 输入特征图（左上角 $3 \times 3$ 区域高亮）与 $3 \times 3$ 卷积核运算，空间尺寸缩减为 $2 \times 2$ 输出（左上角单元格高亮）。
- **右侧（四周零填充 $1$ 圈）**：在原始 $4 \times 4$ 白色输入四周各添加 $(3 - 1)/2 = 1$ 圈灰色零值边框，扩展为 $6 \times 6$ 网格；图中紫色 $3 \times 3$ 窗口覆盖扩展后网格的第 2–4 行、第 2–4 列，与 $3 \times 3$ 卷积核运算后得到尺寸恢复为 $4 \times 4$ 的输出特征图，并对应其中第 $(2, 2)$ 位置的紫色输出单元。

### Slide 20 · 步幅卷积与池化

![Slide 20：Strided Convolutions / Pooling](/assets/slides/lec11/slide-20.jpg)

**标题**：步幅卷积与池化（Strided Convolutions / Pooling）

- **挑战**（Challenge）：带等尺寸填充的卷积在每一层都维持输入的原始分辨率，无法自然地在不同“分辨率”（"resolutions"）尺度上构造特征表示。
- **解决方案 #1**（Solution #1）：引入最大池化（max pooling）或平均池化（average *pooling*）层来聚合局部信息。
- **解决方案 #2**（Solution #2）：以大于 $1$ 的增量（即**步幅**，stride）在图像上滑动卷积滤波器。

**图示解析**：

- **左图——最大池化**（Max pooling）：在 $4 \times 4$ 输入上以 $2 \times 2$ 窗口（图中高亮左上角 $2 \times 2$ 区域）执行 $\max \implies$ 聚合，将特征图降采样为 $2 \times 2$ 输出（左上角单元高亮）。
- **右图——步幅卷积**（Strided convolution）：在四周零填充 $1$ 圈的 $6 \times 6$ 输入特征图上使用 $3 \times 3$ 卷积核并以步幅 $s = 2$ 滑动。图中高亮的 $3 \times 3$ 窗口位于第 1–3 行、第 3–5 列（即从左上角第 1–3 列向右跨步 $2$ 格后的位置），与 $3 \times 3$ 卷积核计算得到 $2 \times 2$ 输出中的右上角单元 $(1, 2)$。

### Slide 21 · 分组卷积

![Slide 21：Grouped Convolutions](/assets/slides/lec11/slide-21.jpg)

**标题**：分组卷积（Grouped Convolutions）

- **挑战**（Challenge）：当输入/输出通道数很大时，卷积滤波器仍会包含海量权重参数，容易导致过拟合（overfitting）并拖慢计算速度（slow computation）。
- **解决方案**（Solution）：将通道划分为若干组，使得输出中的各组通道**仅依赖于输入中对应的通道组**（等价地，强制滤波器权重矩阵呈**块对角结构**，block-diagonal）。

**图示解析**（左图 $\to$ 橙色箭头 $\to$ 右图）：

- **左侧（标准多通道卷积）**：输入张量的全部 $4$ 个通道（紫色局部窗口）均与输出张量的全部 $4$ 个通道（紫色单元）建立全连接依赖。
- **右侧（分组卷积，分为 $2$ 组）**：输入张量的前 $2$ 个通道（紫色）仅连接到输出张量的前 $2$ 个通道（紫色），后 $2$ 个输入通道与后 $2$ 个输出通道（白色）构成相互独立的第二组，从而按组数成比例削减权重参数量与计算量。

### Slide 22 · 膨胀卷积

![Slide 22：Dilations](/assets/slides/lec11/slide-22.jpg)

**标题**：膨胀卷积 / 空洞卷积（Dilations）

- **挑战**（Challenge）：单个标准卷积核的感受野（receptive field）尺寸相对较小。
- **解决方案**（Solution）：对卷积滤波器执行**膨胀**（*Dilate*，即向外展开 spread out），使其覆盖更大范围的图像区域（另见：后续课程将讨论的自注意力层 self-attention layers 等架构）；需要注意的是，膨胀后若希望再次得到与原输入相同尺寸的输出图像，必须**添加更多的填充**（adding more padding）。

**图示解析**（左图 $\to$ 橙色箭头 $\to$ 右图）：

- **左侧（标准 $3 \times 3$ 卷积，膨胀率 $d = 1$）**：四周填充 $1$ 圈灰色零值的 $6 \times 6$ 输入上，连续 $3 \times 3$ 紫色窗口（第 2–4 行、第 2–4 列）与 $3 \times 3$ 卷积核运算，产生 $4 \times 4$ 输出（单元 $(2, 2)$ 高亮）。
- **右侧（膨胀 $3 \times 3$ 卷积，膨胀率 $d = 2$）**：在同样仅填充 $1$ 圈零的 $6 \times 6$ 输入上，卷积核的 $9$ 个紫色采样点隔行隔列分布于第 $\{1, 3, 5\}$ 行与第 $\{1, 3, 5\}$ 列交叉处，等效感受野扩大至 $5 \times 5$；与 $3 \times 3$ 核运算后输出尺寸缩小为 $2 \times 2$（左上角单元 $(1, 1)$ 高亮）。这直观说明，在膨胀率为 $d$ 时，要保持输出空间尺寸不变，单侧填充需从 $(k-1)/2$ 增至 $d(k-1)/2$。

---

## 三、卷积求导（Slides 23–28）

### Slide 23 · 第三部分导航：卷积求导

![Slide 23：Outline - Differentiating convolutions](/assets/slides/lec11/slide-23.jpg)

本页为章节切换导航页（Outline）：

- **已完成部分**（灰色置灰）：深度网络中的卷积算子（Convolutional operators in deep networks）、实用卷积的核心要素（Elements of practical convolutions）
- **当前部分**（黑色高亮）：**卷积求导**（Differentiating convolutions）

### Slide 24 · 对卷积求导需要什么？

![Slide 24：What is needed to differentiate convolution?](/assets/slides/lec11/slide-24.jpg)

**标题**：对卷积求导需要什么？（What is needed to differentiate convolution?）

回顾反向模式自动微分的原理：为了将任意算子集成到深度网络中，我们必须能够将其偏导数与上游伴随量相乘，即实现**伴随运算**（adjoint operation）。

因此，如果我们将卷积算子定义为：

$$
z = \operatorname{conv}(x, W)
$$

那么需要解决的核心问题是：如何计算以下两个伴随乘积？

$$
\bar{v}\,\frac{\partial \operatorname{conv}(x, W)}{\partial W}, \qquad \bar{v}\,\frac{\partial \operatorname{conv}(x, W)}{\partial x}
$$

### Slide 25 · 矩阵乘法求导回顾

![Slide 25：Refresher on differentiating matrix multiplication](/assets/slides/lec11/slide-25.jpg)

**标题**：矩阵乘法求导回顾（Refresher on differentiating matrix multiplication）

先考虑一个更简单的情形——矩阵-向量乘积算子：

$$
z = Wx
$$

此时雅可比矩阵为 $\frac{\partial z}{\partial x} = W$，因此需要计算的伴随乘积为：

$$
\bar{v}^T W \iff W^T \bar{v}
$$

换言之，对于矩阵-向量乘法运算 $Wx$，计算反向传播（backwards pass）只需乘以权重矩阵的**转置**（*transpose*）$W^T$。

由此自然引出核心问题：**卷积的“转置”究竟是什么？**（So what is the "transpose" of a convolution?）

### Slide 26 · 卷积作为矩阵乘法：版本 1

![Slide 26：Convolutions as matrix multiplication: Version 1](/assets/slides/lec11/slide-26.jpg)

**标题**：卷积作为矩阵乘法：版本 1（Convolutions as matrix multiplication: Version 1）

为了回答上述问题并让推导更简洁，先考虑一维（1D）卷积。

**1D 卷积图示**：带单侧 $1$ 个灰色零填充的 1D 输入 $[0, x_1, x_2, x_3, x_4, x_5, 0]$ 与紫色滤波器 $[w_1, w_2, w_3]$ 卷积，生成输出 $[z_1, z_2, z_3, z_4, z_5]$；图中高亮展示了输入窗口 $[x_1, x_2, x_3]$ 与 $[w_1, w_2, w_3]$ 做内积生成紫色输出 $z_2$ 的位置。

我们可以将 1D 卷积 $x * w$（例如带零填充的情形）写作矩阵乘法 $\widehat{W}x$，其中矩阵 $\widehat{W}$ 由滤波器 $w$ 按托普利茨（Toeplitz）带状结构构造而成：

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

### Slide 27 · 卷积的伴随算子

![Slide 27：The adjoint of a convolution](/assets/slides/lec11/slide-27.jpg)

**标题**：卷积的伴随算子（The adjoint of a convolution）

那么如何乘以转置矩阵 $\widehat{W}^T$？按照上一页的形式将其显式写出后，规律一目了然：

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

仔细观察就会发现：运算 $\widehat{W}^T v$ 本身恰恰就是一次卷积，只不过使用的是**翻转**（"flipped"）后的滤波器 $\begin{bmatrix} w_3 & w_2 & w_1 \end{bmatrix}$！

$$\implies \text{对输入的伴随算子 } \bar{v}\,\frac{\partial \operatorname{conv}(x, W)}{\partial x} \text{ 只需将 } \bar{v} \text{ 与空间翻转后的 } W \text{ 执行卷积即可！}$$

### Slide 28 · 卷积作为矩阵乘法：版本 2

![Slide 28：Convolutions as matrix multiplication: Version 2](/assets/slides/lec11/slide-28.jpg)

**标题**：卷积作为矩阵乘法：版本 2（Convolutions as matrix multiplication: Version 2）

那么另一个伴随量 $\bar{v}\,\frac{\partial \operatorname{conv}(x, W)}{\partial W}$ 又该如何计算？

对于这一项，注意我们**同样**（*also*）可以把卷积写成矩阵-向量乘积，只不过这次将**滤波器**（*filter*）视为列向量：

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

因此，计算对滤波器权重的伴随量只需乘以这个由输入 $x$ 构造的矩阵的转置。实际上，这种把输入局部滑窗展开为矩阵行/列的做法是一种非常实用的工程实现路径（参见后续关于 `im2col` 操作的课程：[Lecture 14：卷积算子与 Im2col Strided 现场实现](../lec14/)）。

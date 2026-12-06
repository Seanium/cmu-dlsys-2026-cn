本讲为卡内基梅隆大学（CMU）10-414 / 10-714 *Deep Learning Systems: Algorithms and Implementation* 第 8 讲的完整中文讲义翻译（原讲义为 Fall 2022 版本，由 Tim Dettmers 主讲，Tianqi Chen 联合授课）。课程围绕深度神经网络训练中的数值稳定性与泛化机理展开，依次剖析初始化与优化的尺度耦合、层归一化与批归一化、分布式特征演化与显式/隐式正则化，以及各项训练机制之间的相互作用。

---

## 一、课程导入与大纲（Slides 1–4）

### Slide 01 · 课程标题：归一化与正则化

![Slide 01：Deep Learning Systems: Algorithms and Implementation — Normalization and Regularization](/assets/slides/lec08/slide-01.jpg)

- **课程名称**：Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Normalization and Regularization（归一化与正则化）
- **学期**：Fall 2022（2022 年秋季学期）
- **主讲教师**：Tim Dettmers（本讲主讲）与 Tianqi Chen（原文标注：`Tim Dettmers (this time) and Tianqi Chen`）
- **授课机构**：Carnegie Mellon University（卡内基梅隆大学）

---

### Slide 02 · 课程大纲（Outline）

![Slide 02：Outline——本讲四大核心模块总览](/assets/slides/lec08/slide-02.jpg)

本讲大纲包含四个核心部分：

1. **特征演化**（Feature evolution）
2. **归一化**（Normalization）
3. **正则化**（Regularization）
4. **优化、初始化、归一化与正则化的相互作用**（Interaction of optimization, initialization, normalization, regularization）

---

### Slide 03 · 大纲导引：特征演化

![Slide 03：Outline——高亮特征演化（Feature evolution）](/assets/slides/lec08/slide-03.jpg)

本页大纲将第一项 **特征演化**（Feature evolution）高亮为黑色，其余三项灰显，引出网络训练过程中激活尺度与内部特征表示如何随优化演化的讨论。（注：讲义在接下来的 Slides 5–6 中先从初始化与优化的动力学切入，随后在 Slides 16–20 与 Slides 23–29 中通过神经网络通路图详细展开分布式特征演化过程。）

---

### Slide 04 · 大纲导引：归一化

![Slide 04：Outline——高亮归一化（Normalization）](/assets/slides/lec08/slide-04.jpg)

本页大纲将第二项 **归一化**（Normalization）高亮为黑色，其余三项灰显，正式进入初始化尺度失效问题及显式归一化层设计的讨论。

---

## 二、初始化与优化（Slides 5–6）

### Slide 05 · 初始化与优化：不良初始化无法被标准 SGD 修复

![Slide 05：Initialization vs. optimization——50 层 ReLU 网络在三种初始化方差下的激活范数与梯度范数对比](/assets/slides/lec08/slide-05.jpg)

假设我们按如下高斯分布初始化深度网络的权重：

$$
W_i \sim \mathcal{N}\!\left(0, \frac{c}{n}\right), \quad \text{其中（对于 ReLU 网络）}\; c \neq 2\dots
$$

**核心问题**：经过几轮优化迭代之后，初始权重的尺度难道不会被“自动修复”吗？（原文：`Won't the [the] scale of the initial weights be "fixed" after a few iterations of optimization?`）

- **不会！** 一个权重初始化选择不当的深度网络**永远**无法训练起来（至少在使用标准 Vanilla SGD 时如此）。

下方两幅实验曲线图展示了 50 层 ReLU 网络（横轴 `Layer` 为 $0\text{–}50$）在三种初始化方差下的前向激活范数（左图：`Activation norm`，对数纵轴 $10^{-2}$ 至 $10^3$）与反向梯度范数（右图：`Gradient norm`，对数纵轴 $10^{-8}$ 至 $10^4$），并在右侧给出训练结果结论：

- **绿色曲线**（$\sigma^2 = 3/n \implies \text{NaN}$）：前向激活范数随层深呈锯齿状指数增长并突破 $10^3$，各层梯度范数维持在 $10^4$ 以上，训练直接数值溢出为 `NaN`。
- **橙色曲线**（$\sigma^2 = 2/n \implies \text{Works}$）：Kaiming 初始化使各层激活范数稳定在 $10^1\text{–}10^2$ 之间，各层梯度范数平稳维持在 $10^0$ 附近，网络可以正常训练。
- **蓝色曲线**（$\sigma^2 = 1/n \implies \text{No progress}$）：前向激活范数随层深指数衰减并在第 50 层跌破 $10^{-2}$，各层梯度范数塌缩至 $10^{-8}$ 量级，训练几乎毫无进展。

---

### Slide 06 · 初始化与优化：初始尺度效应贯穿整个训练过程

![Slide 06：Initialization vs. optimization——50 层网络训练至 MNIST 5% 误差前后的激活范数、梯度范数与权重方差对比](/assets/slides/lec08/slide-06.jpg)

然而，问题比“能否启动训练”更加根本：**即使网络成功完成训练，初始化时存在的效应与尺度也会在整个训练过程中持续存在**（原文强调 *persist*）。

本页通过上下两排共 6 幅子图（右侧橙色弯箭头标注 `Train to 5% error on MNIST`，即在 MNIST 上训练至 5% 误差），对比了三种较接近的初始化方差 $\sigma^2 = 1.7/n$（蓝线）、$\sigma^2 = 2/n$（橙线）与 $\sigma^2 = 2.3/n$（绿线）在 50 层网络训练前后的统计量变化：

| 纵轴指标 | 训练前（上排：初始化时刻） | 训练后（下排：训练至 MNIST 5% 误差） |
| :--- | :--- | :--- |
| **激活范数**（`Activation norm`） | 绿线（$2.3/n$）随层深上升超过 $10^2$，橙线（$2/n$）近似水平，蓝线（$1.7/n$）随层深持续下降 | 三条曲线均随层深呈锯齿状上升，但 $2.3/n > 2/n > 1.7/n$ 的相对排序依然清晰保留 |
| **梯度范数**（`Gradient norm`） | 三条曲线跨层近似水平，绿线高于 $10^1$，橙线位于 $10^{-1}$ 与 $10^1$ 之间，蓝线低于 $10^{-1}$ | 三条曲线在浅层高于 $10^0$、向深层回落，蓝线（$1.7/n$）在中间层（第 20–40 层）仍明显低于橙线与绿线 |
| **权重方差**（`Weight variance`，纵轴刻度 $1.7 / 2.0 / 2.3$） | 三条曲线分别围绕 $2.3$、$2.0$、$1.7$ 做微小水平波动 | 三条曲线几乎原封不动地停留在 $2.3$、$2.0$、$1.7$ 三条水平线上 |

实验表明，标准优化过程并不会抹平不同初始化留下的权重方差与尺度差异；初始化的尺度烙印会一直延续到训练收敛之后。

---

## 三、归一化（Slides 7–13）

### Slide 07 · 归一化的动机：直接用计算层固定激活统计量

![Slide 07：Normalization——添加计算层以固定激活归一化的核心动机](/assets/slides/lec08/slide-07.jpg)

- 初始化对训练至关重要，**并且**它还可能在训练过程中发生变化，从而不再在各层之间或不同网络之间保持“一致”。
- 但请记住，深度网络中的一个“层”可以是**任意计算操作**……
- ……那我们干脆直接添加专门的计算层，把激活值的归一化形态“固定”成我们想要的任何样子！

---

### Slide 08 · 批归一化与层归一化：按行与按列的矩阵视图

![Slide 08：Batch and layer normalization——激活矩阵按行归一化（LayerNorm）与按列归一化（BatchNorm）示意图](/assets/slides/lec08/slide-08.jpg)

图中给出两个相同的 $6 \times 6$ 批处理激活矩阵 $\hat{Z}_{(i+1)}$（行对应小批量中的不同样本，列对应不同的特征维度），直观对比两种归一化轴向：

- **左图**：首行以橙色高亮并配有向右的水平箭头，标注 `Normalize (layer norm)`——对矩阵的**每一行**（单个样本的全部特征）执行归一化，即**层归一化**（Layer Normalization）。
- **右图**：最右列以橙色高亮并配有向下的垂直箭头，标注 `Normalize (batch norm)`——对矩阵的**每一列**（同一特征维度跨整个小批量所有样本）执行归一化，即**批归一化**（Batch Normalization）。

---

### Slide 09 · 饱和非线性激活函数：Logistic Sigmoid

![Slide 09：Saturating nonlinearity: the logistic sigmoid——Sigmoid 函数与导数曲线的响应区与饱和区分布](/assets/slides/lec08/slide-09.jpg)

**标题**：Saturating nonlinearity: the logistic sigmoid（饱和非线性函数：Logistic Sigmoid）

**副标题**：较大的 $|x|$ 会将输出推向 $0$ 或 $1$，在这些区域斜率消失，梯度停止流动。

图像横轴为前激活值 `pre-activation x`（范围 $-10$ 至 $10$），纵轴范围为 $0.00$ 至 $1.00$（在 $0.00$ 与 $1.00$ 处绘有水平渐近虚线，在 $x=0$ 处绘有垂直参考线），展示了 Sigmoid 函数（蓝色实线）及其导数（橙色虚线）：

$$
\sigma(x) = \frac{1}{1 + e^{-x}}, \qquad \sigma'(x) = \sigma(x)\bigl(1 - \sigma(x)\bigr)
$$

图中明确标出两个关键工作区域：

- **响应区**（`Responsive region`，中间白色区域，约 $-4 < x < 4$）：函数输出随 $x$ 显著变化，导数 $\sigma'(x)$ 明显非零，并在 $x = 0$ 处取得橙色圆点标注的峰值 `max gradient = 0.25`。
- **饱和区**（`Saturated`，左右两侧浅红阴影区域，$x < -4$ 与 $x > 4$）：两侧均标注 `output flat, gradient ≈ 0`（输出平坦，梯度近似为零），激活进入该区域后反向传播梯度几乎完全中断。

因此，借助归一化将前激活值稳定在零均值、单位方差附近，对避免神经元落入饱和区至关重要。

---

### Slide 10 · 层归一化（Layer Normalization）数学形式

![Slide 10：Layer normalization——LayerNorm 前向公式与可学习仿射参数说明](/assets/slides/lec08/slide-10.jpg)

**第一个思路**：在每一层将激活值归一化为零均值和单位方差（mean zero and variance one）；这被称为**层归一化**（layer normalization）：

$$
\hat{z}_{i+1} = \sigma_i\!\left(W_i^T z_i + b_i\right)
$$

$$
z_{i+1} = \frac{\hat{z}_{i+1} - \mathbf{E}[\hat{z}_{i+1}]}{\left(\mathbf{Var}[\hat{z}_{i+1}] + \epsilon\right)^{1/2}}
$$

其中 $\mathbf{E}[\hat{z}_{i+1}]$ 和 $\mathbf{Var}[\hat{z}_{i+1}]$ 在单个样本激活向量 $\hat{z}_{i+1}$ 的全部特征维度上计算，$\epsilon > 0$ 用于避免除零并保证数值稳定。

- **附加标量权重与偏置**：实践中通常还会为每一维额外引入一个可学习的标量缩放权重与偏置项（需要注意的是，只有在某些结构位置下这才会真正改变网络的表征能力，例如当我们将归一化放在非线性激活函数**之前**而不是之后时）。

---

### Slide 11 · LayerNorm 实证效果与标准全连接网络的局限

![Slide 11：LayerNorm illustration——50 层网络加入 LayerNorm 后的激活范数与梯度范数曲线及实践局限](/assets/slides/lec08/slide-11.jpg)

- （显而易见地）LayerNorm“修复”了各层激活范数剧烈变化的问题。

中部两幅曲线图对比了 50 层网络在 $\sigma^2 = 1/n$（蓝线）、$\sigma^2 = 2/n$（橙线）与 $\sigma^2 = 3/n$（绿线）三种初始化下加入 LayerNorm 后的表现：

- **左图**（`Activation norm (before norm layer)` vs. `Layer` $0\text{–}50$）：尽管前几层存在短暂回落，且归一化层之前的激活范数随层深呈现规则的锯齿状周期波动，但三条曲线都被稳定约束在 $10^2$ 附近的有限区间内，彻底消除了随深度指数爆炸或衰减的现象。
- **右图**（`Gradient norm` vs. `Layer` $0\text{–}50$）：三种不同初始化方差对应的梯度范数曲线几乎重合，均从浅层略高于 $10^1$ 平滑下降至第 50 层的 $10^0$ 附近。

- **实践中的局限**：对于标准全连接网络（standard FCN），加入 LayerNorm 后在实践中反而**更难**将网络训练到很低的损失值——原因是**不同样本之间的相对范数本身就是一个很有用的判别特征**（relative norms of examples are a useful discriminative feature），而逐样本归一化会直接抹除各样本激活向量的幅值差异。

---

### Slide 12 · 批归一化（Batch Normalization）矩阵视角

![Slide 12：Batch normalization——批处理矩阵前向方程与按行/按列归一化对比](/assets/slides/lec08/slide-12.jpg)

**一个看似古怪的想法**：考虑网络更新的批处理矩阵形式：

$$
\hat{Z}_{i+1} = \sigma_i\!\left(Z_i W_i + b_i^T\right)
$$

（其中 $Z_i$ 的每一行对应一个小批量样本，偏置行向量 $b_i^T$ 广播加到所有行上）。在此矩阵表示下，层归一化等价于对该矩阵的**行**（rows）执行归一化。

**如果我们改为对它的列（columns）执行归一化呢？** 这就称为**批归一化**（batch normalization），因为我们是在**整个小批量**（over the minibatch）维度上对每个特征通道的激活值执行归一化。

页底再次并排给出矩阵 $\hat{Z}_{(i+1)}$ 的归一化示意图：左侧橙色高亮首行并标注 `Normalize (layer norm)`，右侧橙色高亮最右列并标注 `Normalize (batch norm)`。

---

### Slide 13 · 小批量依赖（Minibatch Dependence）与推理期统计量

![Slide 13：Minibatch dependence——BatchNorm 的小批量依赖问题与测试阶段滑动平均公式](/assets/slides/lec08/slide-13.jpg)

- BatchNorm 的一个古怪之处在于，它使得网络对**每个样本的预测结果都依赖于其所在的整个批次**（dependent on the entire batch）。
- 常见解决方案是在训练阶段为每一层的所有特征计算均值和方差的**滑动平均**（running average），记作 $\hat{\mu}_{i+1}$ 与 $\hat{\sigma}_{i+1}^2$，并在测试（推理）阶段使用这两组固定统计量对第 $j$ 维特征执行归一化：

$$
(z_{i+1})_j = \frac{(\hat{z}_{i+1})_j - (\hat{\mu}_{i+1})_j}{\bigl((\hat{\sigma}_{i+1}^2)_j + \epsilon\bigr)^{1/2}}
$$

---

## 四、正则化与特征演化（Slides 14–29）

### Slide 14 · 大纲导引：正则化

![Slide 14：Outline——高亮正则化（Regularization）](/assets/slides/lec08/slide-14.jpg)

本页大纲将第三项 **正则化**（Regularization）高亮为黑色，其余三项灰显，引出过参数化深度网络的泛化问题、分布式特征演化直觉以及各类显式与隐式正则化方法。

---

### Slide 15 · 深度网络的正则化与过参数化现象

![Slide 15：Regularization of deep networks——过参数化模型与传统统计泛化直觉的张力](/assets/slides/lec08/slide-15.jpg)

- 通常而言，深度网络（甚至包括你在作业中编写的简单两层网络）都是**过参数化模型**（overparameterized models）：它们包含的参数（权重）数量多于训练样本的数量。
  - 这在形式上（在若干假设条件下）意味着它们有能力**精确拟合**（fit *exactly*）全部训练数据。
- 按照“传统”机器学习/统计学习思维（当然伴随一系列重要前提），这理应意味着模型会过拟合训练集，而无法良好泛化：
  - ……但在现实中，它们在测试样本上确实能泛化得很好；
  - ……但也并非总是如此（许多规模更大的模型往往仍然会过拟合）。

---

### Slide 16 · 什么是分布式特征表征？

![Slide 16：What are distributed feature representations?——Cat、Dog、Car 的四神经元分布式激活模式](/assets/slides/lec08/slide-16.jpg)

本页用三组各含 4 个神经元节点（纵向排列的圆圈）的示意图展示**分布式特征表征**（distributed feature representations）的含义，涂色圆圈表示该神经元被激活，空白圆圈表示未激活：

- **`“Cat”`**（左列）：第 2、4 个神经元激活（蓝色），第 1、3 个保持未激活。
- **`“Dog”`**（中列）：第 1、2、4 个神经元激活（黄色），第 3 个保持未激活。
- **`“Car”`**（右列）：第 1、3 个神经元激活（洋红色），第 2、4 个保持未激活。

与“一个神经元专职代表一个类别”的局部表示不同，分布式表征通过跨神经元共享与组合子特征来编码概念——例如第 2、4 个神经元同时参与编码 Cat 和 Dog，第 1 个神经元同时参与编码 Dog 和 Car。

---

### Slide 17 · 神经网络如何开始学习：初始特征（初始空网与双向分辨率）

![Slide 17：How neural networks start to learn: Initial features——4×7 神经元网格与输入分辨率、误差分辨率方向示意图](/assets/slides/lec08/slide-17.jpg)

图中构建了一个 $4 \times 7$ 的多层神经元网格（7 列代表从输入层到输出层的 7 个层级，每层 4 个神经元圆圈），左侧标注 `Inputs`（输入），右侧第 2 行输出节点旁标注目标类别 `Dog`，最右侧标注 `Error/Loss`（误差/损失）。网络两端存在两个方向相反的分辨率梯度：

- **输入分辨率**（`Input resolution`，顶部向右箭头）：从左至右由 `High`（高）$\to$ `Medium`（中）$\to$ `Low`（低）递减，表示靠近输入端的浅层保留高分辨率原始输入细节，越向深层信息越抽象。
- **误差分辨率**（`Error resolution`，底部向左箭头）：从右至左由 `High`（高）$\to$ `Medium`（中）$\to$ `Low`（低）递减，表示靠近损失函数的深层接收到高分辨率的明确误差信号，而误差反向传回浅层时变得模糊。
- **图例**（`Error size`，右上角）：橙色方框代表 `High`（高误差幅值），蓝色方框代表 `Low`（低误差幅值）。

此时为训练起始状态，网络中尚未形成任何特征通路。

---

### Slide 18 · 神经网络如何开始学习：初始特征（首条 Dog 通路形成）

![Slide 18：How neural networks start to learn: Initial features——Dog 类别首条端到端特征通路的形成与误差幅值分布](/assets/slides/lec08/slide-18.jpg)

在相同 $4 \times 7$ 网格与双分辨率坐标系下，网络率先为 `Dog` 类别建立起第一条端到端的初始特征通路，从输入端第 2 行第 1 列出发，贯通至右侧 `Dog` 输出节点（第 2 行第 7 列）：

- **左半段（蓝色，`Low` 误差幅值）**：从（第 2 行，第 1 列）经（第 2 行，第 2 列）、（第 2 行，第 3 列）向下延伸至（第 3 行，第 4 列）。靠近输入端时误差幅值较小、误差分辨率较低。
- **右半段（橙色，`High` 误差幅值）**：从（第 3 行，第 4 列）经（第 3 行，第 5 列）向上升至（第 2 行，第 6 列）并抵达（第 2 行，第 7 列）的 `Dog` 输出节点。靠近 `Error/Loss` 端承受高强度的误差信号，驱动深层特征快速成型并与浅层对接。

---

### Slide 19 · 每个类别建立一条初始特征

![Slide 19：One initial feature for each class——Cat、Dog、Car、Rug 四类各自建立初始特征通路](/assets/slides/lec08/slide-19.jpg)

随着训练推进，右侧 4 个输出节点分别对应四个类别：`Cat`（第 1 行）、`Dog`（第 2 行）、`Car`（第 3 行）与 `Rug`（第 4 行）。右上角图例切换为：紫红色方框代表 **新特征**（`New feature`），蓝色方框代表 **旧特征**（`Old feature`）。

此时每个类别都建立起一条贯通全网的初始特征路径，且不同路径已在隐藏层节点处出现共享交汇：

- **`Dog`（蓝色旧特征）**：沿用上一页已形成的路径，依次经过 `(2,1) → (2,2) → (2,3) → (3,4) → (3,5) → (2,6) → (2,7)`。
- **`Cat`（紫红色新特征）**：沿 `(1,1) → (1,2) → (2,3) → (2,4) → (1,5) → (1,6) → (1,7)` 通向 `Cat`，在 `(2,3)` 处与 `Dog` 共享节点。
- **`Car`（紫红色新特征）**：沿 `(3,1) → (2,2) → (3,3) → (4,4) → (3,5) → (3,6) → (3,7)` 通向 `Car`，分别在 `(2,2)`、`(3,5)` 与 `Dog` 交汇，在 `(4,4)` 与 `Rug` 交汇。
- **`Rug`（紫红色新特征）**：沿 `(4,1) → (3,2) → (4,3) → (4,4) → (4,5) → (4,6) → (4,7)` 通向 `Rug`。

---

### Slide 20 · 克服特征竞争（Overcoming Feature Competition）

![Slide 20：Overcoming feature competition——从蓝色旧特征中间节点分叉出三条紫红色新特征路径](/assets/slides/lec08/slide-20.jpg)

当上述四条初始路径都转化为**蓝色旧特征**（`Old feature`）后，由于多个类别在隐藏层共用节点，类别之间会产生**特征竞争**（feature competition）。为缓解混淆并进一步降低损失，网络从已有蓝色路径的中间节点处分叉生长出三条**紫红色新特征**（`New feature`）分支：

1. 从 `(2,2)` 分叉向上经 `(1,3) → (2,4) → (2,5) → (2,6)`，最终汇入第 1 行的 `Cat`；
2. 从 `(3,3)` 分叉向上经 `(1,4) → (2,5) → (1,6)`，最终汇入第 2 行的 `Dog`；
3. 从 `(4,4)` 分叉向上经 `(3,5) → (3,6)`，最终汇入第 4 行的 `Rug`。

通过在中高层生长出额外的判别支路，网络在共享底层表征的同时逐步区分开相互竞争的类别。

---

### Slide 21 · 正则化：隐式正则化与显式正则化

![Slide 21：Regularization——正则化定义、隐式正则化与显式正则化](/assets/slides/lec08/slide-21.jpg)

**正则化**（Regularization）是指为了确保网络能更好地泛化到新数据，而“限制函数类复杂度”（limiting the complexity of the function class）的过程；在深度学习中，它通常通过以下两种方式发生：

- **隐式正则化**（Implicit regularization）：指我们现有的优化算法（尤其是 SGD）或网络架构本身就已经限制了所考虑的函数范围。
  - 例如：我们实际上并不是在“所有神经网络”上做优化，而是在**给定权重初始化的前提下、由 SGD 所能搜索到的所有神经网络**上做优化。
- **显式正则化**（Explicit regularization）：指为了明确对网络施加正则化，而对网络结构或训练过程做出的主动修改。

---

### Slide 22 · $\ell_2$ 正则化，亦即权重衰减（Weight Decay）

![Slide 22：l2 Regularization a.k.a. weight decay——l2 正则化优化目标与梯度下降权重收缩公式](/assets/slides/lec08/slide-22.jpg)

在经典机器学习中，模型参数的幅值大小通常是衡量模型复杂度的合理代理指标（proxy），因此我们可以在最小化损失的同时让参数保持较小：

$$
\underset{W_{1:L}}{\operatorname{minimize}} \;\; \frac{1}{m}\sum_{i=1}^{m} \ell\!\left(h_{W_{1:L}}\!\left(x^{(i)}\right), y^{(i)}\right) + \frac{\lambda}{2}\sum_{i=1}^{L} \|W_i\|_2^2
$$

这对应如下的梯度下降参数更新规则：

$$
W_i := W_i - \alpha \nabla_{W_i}\ell(h(X), y) - \alpha \lambda W_i = (1 - \alpha \lambda) W_i - \alpha \nabla_{W_i}\ell(h(X), y)
$$

也就是说，在每一次迭代迈出梯度步长之前，我们先将权重按因子 $(1 - \alpha \lambda)$ 进行**收缩**（*shrink*）——这正是它被称为**权重衰减**（weight decay）的原因。

---

### Slide 23 · 克服特征饱和：饱和状态的旧特征网络

![Slide 23：Overcoming feature saturation——全部通路固化为蓝色旧特征的饱和状态](/assets/slides/lec08/slide-23.jpg)

继续沿用特征演化的视角：随着训练持续进行，Slide 20 中新长出的分支也全部固化为**蓝色旧特征**（`Old feature`），整个 $4 \times 7$ 网络网格中密布着连接 `Inputs` 与 `Cat`、`Dog`、`Car`、`Rug` 的既有蓝色通路。网络由此进入**特征饱和**（feature saturation）状态——旧特征占满表征容量，难以自发腾出空间学习更优的新特征。

---

### Slide 24 · 克服特征饱和：权重衰减淘汰旧特征并促生新特征

![Slide 24：Overcoming feature saturation——权重衰减淡化 Car 的旧特征路径并催生紫红色新特征路径](/assets/slides/lec08/slide-24.jpg)

引入权重衰减后，特征演化出现关键转机：

- **旧特征淡化萎缩**：原先通往 `Car` 的整条蓝色旧特征路径 `(3,1) → (2,2) → (3,3) → (4,4) → (3,5) → (3,6) → Car (3,7)` 变为**浅淡蓝色**，直观表示该通路权重在衰减项作用下持续收缩、逐步退化。
- **新特征顺势生长**：随着旧通路衰减并释放容量，一条新的**紫红色特征路径**（`New feature`）从 `(4,4)` 出发，经 `(4,5)` 向上穿过 `(3,6)` 接入 `Car (3,7)`。

从特征演化角度看，权重衰减通过不断削弱低效或过时的旧特征，使网络得以克服特征饱和并生长出更好的替代特征。

---

### Slide 25 · $\ell_2$ 正则化的警示（Caveats of $\ell_2$ Regularization）

![Slide 25：Caveats of l2 regularization——不同初始化训练至相同误差后权重方差仍截然不同的实证警示](/assets/slides/lec08/slide-25.jpg)

- $\ell_2$ 正则化在深度学习中极其常见，往往直接作为“权重衰减”（weight decay）项被整合进优化过程之中。
- 然而，请回想我们此前用不同初始化方差训练并优化得到的网络（本页再次嵌入 Slide 6 中训练至 MNIST 5% 误差后的三幅曲线图：`Activation norm`、`Gradient norm` 与 `Weight variance`）：
  - 尽管三个网络达到了相同的训练/泛化误差水平，它们的**权重方差**依然分别停留在 $2.3$（绿线）、$2.0$（橙线）与 $1.7$（蓝线）三条互不重合的水平线上。
- ……由此可见：**在深度网络中，参数幅值（parameter magnitude）可能并不是衡量模型复杂度的良好代理指标。**

---

### Slide 26 · Dropout 原理与公式

![Slide 26：Dropout——Inverted Dropout 数学公式与直观疑问](/assets/slides/lec08/slide-26.jpg)

另一种常见的正则化策略是 **Dropout**：在每一层中随机将一定比例的激活值置为零：

$$
\hat{z}_{i+1} = \sigma_i\!\left(W_i^T z_i + b_i\right)
$$

$$
(z_{i+1})_j = \begin{cases}
(\hat{z}_{i+1})_j / (1 - p), & \text{以概率 } 1 - p \\[4pt]
0, & \text{以概率 } p
\end{cases}
$$

（其中除以 $1 - p$ 的缩放形式即 Inverted Dropout，使训练期激活的期望值与推理期保持一致。）

- **直观疑问**：（与 BatchNorm 类似）这种方法乍看之下非常古怪——随机把一部分神经元置零并缩放其余神经元，难道不会剧烈改变网络正在逼近的函数吗？

---

### Slide 27 · 克服特征饱和：Dropout 介入前的基线状态

![Slide 27：Overcoming feature saturation——Dropout 介入前被蓝色旧特征占满的网络网格](/assets/slides/lec08/slide-27.jpg)

本页以 `Inputs`（左）到 `Error/Loss`（右）的 $4 \times 7$ 网络网格呈现 Dropout 介入前的**特征饱和**基线：所有连接路径均已固化为**蓝色旧特征**（`Old feature`），信息高度依赖既有的固定通道流向输出端。

---

### Slide 28 · 克服特征饱和：Dropout 随机失活阻断旧通路

![Slide 28：Overcoming feature saturation——红色叉号随机失活第 2 行第 4 列神经元并切断下游旧路径](/assets/slides/lec08/slide-28.jpg)

在一次训练迭代中，Dropout 对中间层 `(第 2 行，第 4 列)` 的神经元执行随机失活（图中以醒目的**红色叉号** $\times$ 标出，将其激活置零）：

- 原先经过 `(2,4)` 向右延伸的蓝色旧特征下游通路随之被切断，原本通向第 1 行输出端的两条上部旧路径中断，导致 `(1,5)` 与 `(1,6)` 等上层深部节点被空出，当前前向预测产生显著误差信号。

---

### Slide 29 · 克服特征饱和：绕过失活节点生长新特征通路

![Slide 29：Overcoming feature saturation——绕过被失活节点从上下相邻神经元生长出两条紫红色新特征路径](/assets/slides/lec08/slide-29.jpg)

在 `(2,4)` 被红色 $\times$ 阻断而产生较大误差的压力下，反向传播迫使网络利用第 4 列上方与下方的存活神经元开辟绕行通道，生长出两条新的**紫红色特征路径**（`New feature`）通向第 1 行输出节点 `(1,7)`：

1. 一条从 `(1,4)` 水平延伸，穿过此前空出的 `(1,5) → (1,6)` 直达 `(1,7)`；
2. 另一条从 `(3,4)` 向上汇入 `(1,5)`，再经 `(2,6)` 上扬汇入 `(1,7)`。

通过在不同迭代中反复随机阻断旧通路，Dropout 迫使网络持续开发备用特征路径并构建冗余、去耦合的分布式表征，从而有效克服特征饱和。

---

## 五、优化、初始化、归一化与正则化的相互作用（Slides 30–36）

### Slide 30 · 大纲导引：四大机制的相互作用

![Slide 30：Outline——高亮优化、初始化、归一化与正则化的相互作用](/assets/slides/lec08/slide-30.jpg)

本页大纲将第四项 **优化、初始化、归一化与正则化的相互作用**（Interaction of optimization, initialization, normalization, regularization）高亮为黑色，其余三项灰显，进入本讲最后一部分的反思与案例剖析。

---

### Slide 31 · 诸多方案……以及更多疑问

![Slide 31：Many solutions ... many more questions——深度学习中相互耦合的多项设计选择](/assets/slides/lec08/slide-31.jpg)

旨在提升深度网络可优化性的设计选择有**许多**（原文强调 *Many*）：

- 优化器学习率与动量的选择（Choice of optimizer learning rate / momentum）
- 权重初始化的选择（Choice of weight initialization）
- 归一化层（Normalization layer）
- 正则化（Regularization；幻灯片原图拼写为 `Reguarlization`）

幻灯片右侧用红色大括号将上述四项括起，并配以红色批注：**这些因素（理所当然）全都会彼此相互作用**（`These factors all (of course) interact with each other`）。

- 而且，上述内容甚至还不包括我们在后续课程中将讲到的许多其他“技巧”：残差连接（residual connections）、学习率调度（learning rate schedules），以及许多我眼下可能漏提的方法。
- ……因此，如果你觉得深度学习的实践看起来全都是在“拿着一堆 GPU 到处胡乱折腾”（flailing around randomly with lots of GPUs），那完全情有可原。

---

### Slide 32 · BatchNorm 案例研究（一）：内部协变量偏移假说（2015）

![Slide 32：BatchNorm: An illustrative example——Ioffe 与 Szegedy（2015）Batch Normalization 论文摘要与引言截图](/assets/slides/lec08/slide-32.jpg)

本页以 **BatchNorm** 为典型案例，截取了 Sergey Ioffe 与 Christian Szegedy（Google Inc.）发表的奠基论文 *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*（2015）的首页摘要（左栏）与引言片段（右栏）。

**左栏 · 摘要（Abstract）**（其中前四句以黄色高亮标出）：

> **【原文黄色高亮部分】** 训练深度神经网络之所以复杂，是因为随着前面各层参数的变化，每一层输入的分布也会在训练过程中不断变化。这迫使训练必须使用更低的学习率与谨慎的参数初始化，并使得带有饱和非线性激活函数的模型臭名昭著地难以训练。我们将这一现象称为*内部协变量偏移*（internal covariate shift），并通过对层输入进行归一化来解决这一问题。我们的方法通过将归一化作为模型架构的一部分，并对*每个训练小批量*（for each training mini-batch）执行归一化而获得威力。
>
> Batch Normalization 允许我们使用高得多的学习率，并降低对初始化的苛刻要求。它同时还起到正则化器的作用，在某些情况下甚至可以省去 Dropout。

**右栏 · 引言片段**：

> 相比每次只使用单个样本，使用样本小批量（mini-batches）在多个方面都有益处。首先，小批量上的损失梯度是对整个训练集梯度的估计，其估计质量会随着批大小增大而提升。其次，得益于现代计算平台提供的并行性，在一个批次上执行计算可以比对单个样本分别执行 $m$ 次计算高效得多。
>
> 尽管随机梯度下降简单且有效，但它需要对模型超参数进行细致调优，尤其是优化所用的学习率以及模型参数的初始值。训练之所以复杂，是因为每一层的输入都会受到前面所有层参数的影响——因此随着网络变深，网络参数的微小变化会被逐层放大。

---

### Slide 33 · BatchNorm 案例研究（二）：Ali Rahimi 的质疑（2017）

![Slide 33：BatchNorm: An illustrative example——Ali Rahimi 在 NeurIPS 2017 Test of Time 演讲中的著名质疑](/assets/slides/lec08/slide-33.jpg)

左侧为 Ali Rahimi 登台演讲的现场照片，右侧引述了他在 NeurIPS 2017 时间检验奖演讲（Test of Time Talk）中的著名发问：

> “这就是我们整个领域对 BatchNorm 所了解的一切。它有效，是因为它减少了内部协变量偏移（原文作 internal covariant shift）。难道你不想知道为什么减少内部协变量偏移就能加速梯度下降吗？难道你不想看到一个定理或一个实验吗？难道你不想知道、难道你不想看到 BatchNorm 确实减少了内部协变量偏移的证据吗？难道你不想知道内部协变量偏移究竟是什么吗？难道你不想看到它的一个定义吗？”
>
> —— Ali Rahimi（NeurIPS 2017 Test of Time Talk）

---

### Slide 34 · BatchNorm 案例研究（三）：损失地形平滑性假说（2018）

![Slide 34：BatchNorm: An illustrative example——Santurkar 等人（2018）论文摘要截图](/assets/slides/lec08/slide-34.jpg)

本页截取了 MIT 研究团队 Shibani Santurkar\*、Dimitris Tsipras\*、Andrew Ilyas\* 与 Aleksander Mądry 发表的论文 *How Does Batch Normalization Help Optimization?*（2018）的标题与摘要（核心结论以黄色高亮标出）：

> Batch Normalization（BatchNorm）是一项被广泛采用、能够实现更快且更稳定深度神经网络（DNN）训练的技术。尽管它已无处不在，但 BatchNorm 有效的确切原因仍鲜为人知。**【原文黄色高亮部分】** 流行的看法认为，这种有效性源于在训练期间控制层输入分布的变化，以减少所谓的“内部协变量偏移”。在这项工作中，我们证明了层输入分布的这种稳定性与 BatchNorm 的成功几乎毫无关系。相反，我们揭示了 BatchNorm 对训练过程更为根本的影响：它使优化地形（optimization landscape）变得显著更加平滑。**【高亮结束】** 这种平滑性带来了更具可预测性和稳定性的梯度行为，从而允许更快的训练。

---

### Slide 35 · BatchNorm 案例研究（四）：稳定性边缘的反驳（2021）

![Slide 35：BatchNorm: An illustrative example——Cohen 等人（2021）稳定性边缘论文附录 K.1 截图](/assets/slides/lec08/slide-35.jpg)

本页截取了 Jeremy Cohen、Simran Kaur、Yuanzhi Li、J. Zico Kolter（Carnegie Mellon University / Bosch AI）与 Ameet Talwalkar（Carnegie Mellon University / Determined AI）发表的论文 *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability*（2021）的标题及附录 K.1 片段（以省略号连接前后段落）：

**K.1 与 Santurkar 等人（2018）工作的关系（RELATION TO SANTURKAR ET AL. (2018)）**

> 我们已经证明，当带 BN 的网络和不带 BN 的网络都以合理步长通过梯度下降训练时，两者的锐度（sharpness）都会刚好悬停在 $2/\eta$ 处（或略高于 $2/\eta$）。因此，至少在全批量梯度下降（full-batch gradient descent）的情形下，不能说批归一化降低了优化轨迹上的锐度（即改善了局部 $L$-平滑性）。

（第 56 页续段，末尾核心结论以黄色高亮标出）：

> ……无论是有 BN 的网络还是没有 BN 的网络，有效平滑性（effective smoothness）都刚好悬停在 $2/\eta$ 处。因此，**【原文黄色高亮部分】** 我们得出结论：没有任何证据表明使用批归一化改善了优化轨迹上的平滑性（smoothness）或有效平滑性（effective smoothness）。**【高亮结束】**（话虽如此，该实验或许解释了为什么批归一化网络允许使用更大的步长进行训练。）

---

### Slide 36 · 终极启示（The Ultimate Takeaway Message）

![Slide 36：The ultimate takeaway message——深度学习系统设计的三条最终启示](/assets/slides/lec08/slide-36.jpg)

- 我并不想给人留下“深度学习全靠随机拼凑技巧（random hacks）”的印象：围绕上述所有问题，学术界与工程界已经开展了大量极其出色的科学实验。
- 但同样真实的是，对于人们日常使用的各种经验性技巧究竟如何工作、又如何彼此相互作用，我们至今仍缺乏一幅完整的理论图景。
- “好”消息在于，在许多场景下，即便采用截然不同的架构与方法论选择（wildly different architectural and methodological choices），似乎也完全有可能取得同样出色的结果。

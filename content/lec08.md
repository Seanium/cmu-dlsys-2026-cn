本讲为 CMU 10-414 / 10-714 *Deep Learning Systems: Algorithms and Implementation*（Fall 2022 / Fall 2026 课程体系，主讲：Tim Dettmers 与 Tianqi Chen）第 8 讲的完整中文讲义翻译。本讲围绕深度神经网络训练中的数值稳定性与泛化机制展开，涵盖四大核心主题：**特征演化（Feature Evolution）**、**归一化（Normalization）**、**正则化（Regularization）**，以及**优化、初始化、归一化与正则化之间的相互作用（Interaction of Optimization, Initialization, Normalization, Regularization）**。

---

## 一、课程导入与大纲（Slides 1–4）

### Slide 01 · 课程标题：归一化与正则化

![Slide 01：Deep Learning Systems: Algorithms and Implementation — Normalization and Regularization](/assets/slides/lec08/slide-01.jpg)

- **课程名称**：Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Normalization and Regularization（归一化与正则化）
- **授课信息**：Fall 2022（沿用至 Fall 2026 课程体系）· Tim Dettmers（本讲主讲）与 Tianqi Chen · 卡内基梅隆大学（Carnegie Mellon University）

---

### Slide 02 · 课程大纲总览

![Slide 02：Outline——课程四大核心模块总览](/assets/slides/lec08/slide-02.jpg)

本讲共 36 页幻灯片，围绕以下四条核心主线层层展开：

1. **特征演化（Feature evolution）**：从初始化与优化的相互作用出发，揭示网络训练过程中激活尺度与内部分布式特征路径的演化规律。
2. **归一化（Normalization）**：引入 Layer Normalization 与 Batch Normalization，解决激活与梯度尺度失控及饱和非线性函数的梯度消失问题，并分析小批量依赖等工程细节。
3. **正则化（Regularization）**：从过参数化模型的泛化谜题出发，区分隐式正则化与显式正则化，从特征演化视角剖析 $\ell_2$ 正则化（权重衰减）与 Dropout 的机理及局限。
4. **优化、初始化、归一化与正则化的相互作用（Interaction of optimization, initialization, normalization, regularization）**：以 BatchNorm 为典型案例，回溯学术界对其底层机理的数次认知反转，总结深度学习系统工程的科学方法论。

---

### Slide 03 · 主题聚焦：特征演化（Feature evolution）

![Slide 03：Outline——高亮“特征演化（Feature evolution）”](/assets/slides/lec08/slide-03.jpg)

大纲首先高亮第一部分：**特征演化（Feature evolution）**。本节先从上一讲权重初始化的遗留问题切入，探讨初始化与优化动态之间的关系——不良的初始化尺度究竟能否在优化过程中自行修复？其尺度效应又会在训练过程中持续多久？（注：第 16–20 页和第 23–29 页将在正则化语境下进一步展开神经网络内部的分布式特征演化图景。）

---

### Slide 04 · 主题聚焦：归一化（Normalization）

![Slide 04：Outline——高亮“归一化（Normalization）”](/assets/slides/lec08/slide-04.jpg)

大纲高亮第二部分：**归一化（Normalization）**。紧接初始化与优化的讨论，当权重初始化与训练动态导致层间激活尺度不再保持一致时，我们将顺理成章地引入显式归一化层来直接约束每一层的激活分布。

---

## 二、初始化与优化的博弈（Slides 5–6）

### Slide 05 · 不良初始化无法被普通 SGD 修复

![Slide 05：Initialization vs. optimization——50 层 ReLU 网络在不同初始化方差下的激活范数与梯度范数对比](/assets/slides/lec08/slide-05.jpg)

假设我们对深度 ReLU 网络的每一层权重采用高斯初始化：

$$
W_i \sim \mathcal{N}\!\left(0, \frac{c}{n}\right), \quad \text{其中（对于 ReLU 网络）}\; c \neq 2\dots
$$

**核心问题**：初始权重的尺度难道不会在几轮优化迭代之后就被“自动修复（fixed）”吗？

- **答案是否定的（No!）** 一个权重初始化选择不当的深度网络，**永远无法训练起来**（至少在使用标准 Vanilla SGD 时如此）。

下方两幅实证曲线图对比了 50 层全连接 ReLU 网络在三种初始化方差下的各层前向激活范数（左图，`Activation norm` vs. `Layer` $0\text{–}50$）与反向梯度范数（右图，`Gradient norm` vs. `Layer` $0\text{–}50$）：

- **$\sigma^2 = 3/n \implies \text{NaN}$（绿色曲线）**：随着网络深度从第 1 层增至第 50 层，前向激活范数呈指数级爆炸（突破 $10^3$），反向梯度范数维持在 $10^4$ 以上，训练立即数值溢出变为 `NaN`。
- **$\sigma^2 = 2/n \implies \text{Works}$（橙色曲线）**：Kaiming 初始化使各层激活范数稳定在 $10^1\text{–}10^2$ 之间，各层梯度范数平稳维持在 $10^0$ 附近，网络能够正常训练。
- **$\sigma^2 = 1/n \implies \text{No progress}$（蓝色曲线）**：激活范数随层数指数级衰减（在第 50 层跌至 $10^{-2}$ 以下），梯度范数整体塌缩至 $10^{-8}$ 量级，参数更新停滞不前（无任何训练进展）。

---

### Slide 06 · 初始化的尺度效应贯穿整个训练过程

![Slide 06：Initialization vs. optimization——训练至 MNIST 5% 误差前后的激活范数、梯度范数与权重方差对比](/assets/slides/lec08/slide-06.jpg)

然而，问题比“能否启动训练”更加根本：**即使网络最终成功完成训练，初始化时存在的效应与尺度差异仍会在整个训练过程中持续存在（persist throughout training）**。

在对比实验中，我们将三个较为接近的初始化方差 $\sigma^2 = 1.7/n$（蓝线）、$\sigma^2 = 2/n$（橙线）与 $\sigma^2 = 2.3/n$（绿线）分别在 MNIST 数据集上训练至 **5% 测试误差**（图中右侧红色弯箭头标注：`Train to 5% error on MNIST`），对比训练前（上排三图）与训练后（下排三图）50 层网络的三个统计量：

| 观察指标 | 训练前（上排：初始化时刻） | 训练后（下排：训练至 MNIST 5% 误差） |
| :--- | :--- | :--- |
| **激活范数（Activation norm）** | $2.3/n$ 随层数上升，$2/n$ 保持平稳，$1.7/n$ 随层数下降 | 三条曲线整体均向上倾斜，但 $2.3/n > 2/n > 1.7/n$ 的相对高低层级依然保持不变 |
| **梯度范数（Gradient norm）** | $2.3/n > 2/n > 1.7/n$，跨层呈近似水平分布 | 三条曲线在深层均有回落，但 $1.7/n$ 的梯度范数在中间层仍显著低于 $2.3/n$ |
| **权重方差（Weight variance，乘以 $n$）** | 严格位于 $2.3$、$2.0$、$1.7$ 三条水平线上 | **几乎原封不动地停留在 $2.3$、$2.0$、$1.7$ 三条水平线上！** |

这表明：标准的优化过程并不会抹平不同初始化留下的权重尺度烙印；权重初始化决定了网络在整个优化轨迹中所处的尺度流形。

---

## 三、归一化（Normalization，Slides 7–13）

### Slide 07 · 归一化动机：用计算层“固定”激活分布

![Slide 07：Normalization——引入显式归一化层固定激活统计量的动机](/assets/slides/lec08/slide-07.jpg)

- 初始化对训练至关重要，**并且**它在训练过程中还可能不断变化，从而不再在各层之间或不同网络之间保持“一致（consistent）”。
- 但请记住，深度网络中的一个“层（layer）”可以是**任意计算操作**……
- ……那我们干脆直接在网络中添加专门的计算层，将激活值的归一化统计量“固定（fix）”成我们想要的任何分布！

---

### Slide 08 · 批归一化与层归一化：矩阵视角下的归一化轴向

![Slide 08：Batch and layer normalization——矩阵按行（LayerNorm）与按列（BatchNorm）归一化示意图](/assets/slides/lec08/slide-08.jpg)

设第 $i+1$ 层的批处理激活矩阵为 $\hat{Z}_{(i+1)} \in \mathbb{R}^{m \times d}$，其中每一**行**对应一个训练样本（共 $m$ 个样本），每一**列**对应一个特征维度（共 $d$ 个特征）。从矩阵的两个正交维度来看，存在两种最直接的归一化轴向：

- **左图——Layer Normalization（层归一化）**：橙色高亮首行并沿横向箭头标注 `Normalize (layer norm)`，表示对矩阵的每一**行**（单个样本的所有特征）执行归一化。
- **右图——Batch Normalization（批归一化）**：橙色高亮最右列并沿纵向箭头标注 `Normalize (batch norm)`，表示对矩阵的每一**列**（同一特征通道在整个小批量所有样本上的激活）执行归一化。

---

### Slide 09 · 饱和非线性激活函数：Logistic Sigmoid 的梯度困境

![Slide 09：Saturating nonlinearity: the logistic sigmoid——Sigmoid 响应区与饱和区梯度分布](/assets/slides/lec08/slide-09.jpg)

**饱和非线性函数：Logistic Sigmoid（Saturating nonlinearity: the logistic sigmoid）**

较大的 $|x|$ 会将输出推向 $0$ 或 $1$ 的渐近边界，在这些区域曲线斜率消失，梯度停止反向流动：

$$
\sigma(x) = \frac{1}{1 + e^{-x}}, \qquad \sigma'(x) = \sigma(x)\bigl(1 - \sigma(x)\bigr)
$$

横轴为前激活值（`pre-activation x`，范围 $-10$ 至 $10$），图像明确划分出两个关键数值区间：

- **响应区（Responsive region，约 $x \in (-4, 4)$）**：蓝色实线 $\sigma(x)$ 平滑上升，橙色虚线导数 $\sigma'(x)$ 显著非零，并在 $x = 0$ 处取得最大梯度 `max gradient = 0.25`。
- **饱和区（Saturated，两侧浅红阴影区域 $|x| > 4$）**：输出趋于平坦（`output flat`），导数趋近于零（`gradient ≈ 0`），反向传播梯度停止流动（梯度消失）。

因此，通过归一化将每层进入非线性激活函数的激活值控制在零均值、单位方差的合理尺度内，对于防止神经元陷入饱和区至关重要。

---

### Slide 10 · 层归一化（Layer Normalization）数学定义

![Slide 10：Layer normalization——LayerNorm 数学公式与仿射参数说明](/assets/slides/lec08/slide-10.jpg)

**第一个思路**：在每一层对单个样本的激活值执行归一化，使其均值为 $0$、方差为 $1$，这被称为**层归一化（layer normalization）**：

$$
\hat{z}_{i+1} = \sigma_i\!\left(W_i^T z_i + b_i\right)
$$

$$
z_{i+1} = \frac{\hat{z}_{i+1} - \mathbf{E}[\hat{z}_{i+1}]}{\left(\mathbf{Var}[\hat{z}_{i+1}] + \epsilon\right)^{1/2}}
$$

其中 $\mathbf{E}[\hat{z}_{i+1}]$ 与 $\mathbf{Var}[\hat{z}_{i+1}]$ 均是对单个样本的激活向量 $\hat{z}_{i+1}$ 的全部特征分量求均值与方差，$\epsilon > 0$ 为数值稳定性常数。

- **附加可学习参数**：在工程实践中，通常还会为归一化后的每一项增加一个可学习的标量缩放权重（$\gamma$）与偏置（$\beta$）。需要注意的是，这种仿射变换只有在特定位置下才会真正改变层的表达能力（例如，当我们将归一化放在非线性激活函数**之前**而不是之后时）。

---

### Slide 11 · LayerNorm 实证效果与全连接网络中的局限性

![Slide 11：LayerNorm illustration——50 层网络加入 LayerNorm 后的激活范数与梯度范数曲线及局限性](/assets/slides/lec08/slide-11.jpg)

- 如曲线所示，LayerNorm“修复”了各层激活范数剧烈变化的问题（这显而易见）：
  - **左图（`Activation norm (before norm layer)` vs. `Layer`）**：在 $\sigma^2 \in \{1/n, 2/n, 3/n\}$ 三种初始化下，虽然在进入归一化层之前的激活范数仍呈现小幅锯齿波动，但所有层的范数都被牢牢限制在 $10^2$ 附近的窄带内，不再随深度指数爆炸或衰减。
  - **右图（`Gradient norm` vs. `Layer`）**：三种不同初始化对应的梯度范数曲线几乎完全重合，从浅层约 $10^1$ 平滑衰减至第 50 层约 $10^0$。
- **实践中的局限性**：尽管如此，在实践中对于标准的全连接网络（standard FCN），**加入 LayerNorm 后反而更难将网络训练到很低的损失**——原因在于**不同样本激活向量的相对范数本身就是一个很有用的判别特征（relative norms of examples are a useful discriminative feature）**，而逐样本归一化会直接消除样本间的绝对幅值差异。

---

### Slide 12 · 批归一化（Batch Normalization）矩阵推导

![Slide 12：Batch normalization——矩阵前向形式与按行/按列归一化对比](/assets/slides/lec08/slide-12.jpg)

**一个看似古怪的想法**：考虑全连接层在批处理模式下的矩阵前向更新形式：

$$
\hat{Z}_{i+1} = \sigma_i\!\left(Z_i W_i + b_i^T\right)
$$

其中 $Z_i \in \mathbb{R}^{m \times d_i}$ 堆叠了一个小批量中的 $m$ 个样本。如前所示，Layer Normalization 等价于对矩阵 $\hat{Z}_{i+1}$ 的**行（rows）**进行归一化。

**如果我们改为对它的列（columns）进行归一化呢？** 这被称为**批归一化（batch normalization）**，因为我们是在**整个小批量（over the minibatch）**维度上对每个特征通道的激活值进行归一化。

底部示意图再次直观对比了同一张激活矩阵上的两种归一化方向：左侧为按行归一化（LayerNorm），右侧为按列归一化（BatchNorm）。

---

### Slide 13 · 小批量依赖（Minibatch dependence）与推理期滑动平均

![Slide 13：Minibatch dependence——BatchNorm 的小批量依赖特性与测试阶段归一化公式](/assets/slides/lec08/slide-13.jpg)

- **小批量依赖**：BatchNorm 的一个古怪之处在于，它使得网络对**单个样本的预测结果依赖于它所在的整个批次（entire batch）**。这在模型部署推理时通常是不合理的（例如单样本在线推理时批次大小为 1，方差无法估计，且样本预测不应受同批其他输入影响）。
- **标准工程解法**：在训练过程中，为每一层的所有特征通道计算均值与方差的**滑动平均（running average）**，记作 $\hat{\mu}_{i+1}$ 与 $\hat{\sigma}_{i+1}^2$；在测试（推理）阶段，不再统计当前测试批次，而是直接使用这两项累计统计量对第 $j$ 维特征进行归一化：

$$
(z_{i+1})_j = \frac{(\hat{z}_{i+1})_j - (\hat{\mu}_{i+1})_j}{\left((\hat{\sigma}_{i+1}^2)_j + \epsilon\right)^{1/2}}
$$

---

## 四、正则化与特征演化（Slides 14–29）

### Slide 14 · 主题聚焦：正则化（Regularization）

![Slide 14：Outline——高亮“正则化（Regularization）”](/assets/slides/lec08/slide-14.jpg)

大纲高亮第三部分：**正则化（Regularization）**。接下来我们将从深度网络的过参数化悖论出发，借助分布式特征演化图景，深入剖析正则化的分类与经典方法。

---

### Slide 15 · 深度网络的正则化与过参数化谜题

![Slide 15：Regularization of deep networks——过参数化模型拟合能力与传统统计直觉的冲突](/assets/slides/lec08/slide-15.jpg)

- 通常情况下，深度神经网络（甚至包括你在作业中编写的简单两层网络）都是**过参数化模型（overparameterized models）**：它们包含的参数（权重）数量多于训练样本的数量。
  - 这在形式上（在满足少量假设的条件下）意味着它们有能力**精确拟合（fit exactly）**全部训练数据（使训练误差降为零）。
- 按照“传统”机器学习/统计学习理论的思维（附带若干重要的前提条件），这应当意味着模型会严重**过拟合（overfit）**训练集，而无法很好地泛化：
  - ……但现实中它们往往能在测试样本上**泛化得很好（generalize well）**；
  - ……但也**并非总是如此**（许多规模更大的模型通常仍然会过拟合）。

---

### Slide 16 · 什么是分布式特征表征？

![Slide 16：What are distributed feature representations?——Cat、Dog、Car 的多神经元组合编码示意图](/assets/slides/lec08/slide-16.jpg)

为了直观理解神经网络内部如何组织知识以及正则化如何起作用，本页展示了**分布式特征表征（Distributed feature representations）**的概念。图中用一列 4 个神经元节点来编码不同概念，涂色圆圈表示该神经元被激活：

- **“Cat”**：第 2、4 个神经元激活（蓝色），第 1、3 个保持未激活；
- **“Dog”**：第 1、2、4 个神经元激活（黄色），第 3 个保持未激活；
- **“Car”**：第 1、3 个神经元激活（洋红色），第 2、4 个保持未激活。

由此可见，神经元的表征不是“一个神经元对应一个独立类别”的局部编码，而是通过**共享与组合不同的子特征神经元**来表示不同类别（例如第 1 个神经元同时参与 Dog 与 Car，第 2、4 个神经元同时参与 Cat 与 Dog）。

---

### Slide 17 · 神经网络如何开始学习：输入分辨率与误差分辨率梯度

![Slide 17：How neural networks start to learn: Initial features——网络跨层的输入分辨率与误差分辨率示意图](/assets/slides/lec08/slide-17.jpg)

本图建立了一个 $4 \times 7$ 的多层神经元网格来刻画神经网络的学习起始动力学：最左侧为输入端（`Inputs`），最右侧为输出端（含目标类别 `Dog`）与误差/损失（`Error/Loss`）。网络中存在两个方向相反的分辨率梯度：

- **输入分辨率（`Input resolution`）**：顶部箭头从左向右由 **High（高）$\to$ Medium（中）$\to$ Low（低）** 递减，表明浅层保留丰富的原始输入细节，越向深层信息越抽象。
- **误差分辨率（`Error resolution`）**：底部箭头从右向左由 **High（高）$\to$ Medium（中）$\to$ Low（低）** 递减，表明靠近损失函数的深层能接收到清晰、针对特定类别的强误差信号，而浅层接收到的误差信号经过多层混合后变得模糊。
- **图例 `Error size`**：右上角用橙色代表 **High（高误差幅值）**，蓝色代表 **Low（低误差幅值）**。在初始时刻，连接通路尚未成形。

---

### Slide 18 · 神经网络如何开始学习：形成第一条初始特征通路

![Slide 18：How neural networks start to learn: Initial features——Dog 类别首条初始特征通路的形成](/assets/slides/lec08/slide-18.jpg)

训练启动后，以识别 **Dog** 类别为例，网络逐渐建立起第一条端到端的初始特征连接：

- **右侧深层段（橙色，High error size）**：靠近输出与误差端承受着高强度的梯度误差信号，率先驱动深层连接快速收敛，指向 “Dog” 输出节点；
- **左侧浅层段（蓝色，Low error size）**：靠近输入端虽然误差信号较小且分辨率较低，但仍在持续微调并与深层特征在中间层节点汇合对接，打通从 `Inputs` 到 `Dog` 的第一条初始特征通路。

---

### Slide 19 · 每个类别建立一条初始特征通路

![Slide 19：One initial feature for each class——Cat、Dog、Car、Rug 四类各自的初始特征通路](/assets/slides/lec08/slide-19.jpg)

随着训练继续，输出端的四个类别 **Cat**、**Dog**、**Car**、**Rug** 各自都在网络中建立了一条初始特征路径：

- **图例说明**：右上角紫红色代表 **New feature（新特征）**，蓝色代表 **Old feature（旧特征）**。
- **特征共享萌芽**：在已有的蓝色 **Dog** 旧特征路径基础上，**Cat**、**Car** 与 **Rug** 分别长出了各自的紫红色新特征路径，并且在中间隐藏层的神经元节点处自然出现了路径交汇与共享（例如第 2 列与第 4 列节点）。

---

### Slide 20 · 克服特征竞争（Overcoming feature competition）

![Slide 20：Overcoming feature competition——从旧特征路径分叉出新特征路径以缓解类别混淆](/assets/slides/lec08/slide-20.jpg)

当上述四条初始路径全部固化为**蓝色旧特征（Old feature）**后，由于不同类别在中间节点上共享路径（例如 Cat 与 Dog 在动物特征上高度重叠，Car 与 Rug 在部分中间特征上共用节点），模型容易出现**特征竞争（feature competition）**，导致易混类别之间难以精细区分。

为了克服特征竞争，网络会在既有蓝色旧特征路径的中间节点处**分叉生长出新的紫红色特征路径（New feature）**（图中可见多条紫红色分支从第 2、3、4 列的蓝色节点分叉引向 Cat、Dog 与 Rug），专职捕捉特定类别的补充判别线索，从而提升分类准确率。

---

### Slide 21 · 正则化分类：隐式正则化与显式正则化

![Slide 21：Regularization——隐式正则化与显式正则化的定义与对比](/assets/slides/lec08/slide-21.jpg)

**正则化（Regularization）**是为了确保神经网络能够更好地泛化到新数据而**“限制函数类复杂度（limiting the complexity of the function class）”**的过程；在深度学习中，它通常以两种形式发生：

1. **隐式正则化（Implicit regularization）**：指我们现有的优化算法（尤其是 SGD）或网络架构本身就已经在无形中限制了搜索所考虑的函数空间。
   - 例如：我们在训练时实际上并不是在“所有神经网络”构成的全空间上优化，而是在**给定权重初始化的条件下、能被 SGD 优化轨迹所考虑到的所有神经网络**上寻找解。
2. **显式正则化（Explicit regularization）**：指为了明确正则化网络而对网络架构和训练过程做出的主动修改。

---

### Slide 22 · $\ell_2$ 正则化，即权重衰减（Weight Decay）

![Slide 22：l2 Regularization a.k.a. weight decay——l2 正则化目标函数与权重衰减更新规则](/assets/slides/lec08/slide-22.jpg)

在经典机器学习中，模型参数的幅值大小通常是衡量模型复杂度的合理代理指标（proxy），因此我们可以在最小化经验损失的同时约束参数保持较小：

$$
\underset{W_{1:L}}{\operatorname{minimize}} \;\; \frac{1}{m}\sum_{i=1}^{m} \ell\!\left(h_{W_{1:L}}\!\left(x^{(i)}\right), y^{(i)}\right) + \frac{\lambda}{2}\sum_{i=1}^{L} \|W_i\|_2^2
$$

对其进行梯度下降，得到的参数更新公式为：

$$
W_i := W_i - \alpha \nabla_{W_i}\ell(h(X), y) - \alpha \lambda W_i = (1 - \alpha \lambda) W_i - \alpha \nabla_{W_i}\ell(h(X), y)
$$

也就是说，在每一次迭代执行梯度下降步长之前，我们都会先将权重按因子 $(1 - \alpha \lambda)$ 进行**收缩（shrink）**——这正是它被称为 **Weight Decay（权重衰减）** 的原因。

---

### Slide 23 · 克服特征饱和：饱和状态的基线网络

![Slide 23：Overcoming feature saturation——网络路径被蓝色旧特征占满陷入饱和状态](/assets/slides/lec08/slide-23.jpg)

从特征演化的角度来看，随着训练推进，网络中的所有通路都已被早期形成且固化的**蓝色旧特征（Old feature）**占据。图中可见各层神经元之间密布蓝色旧特征连线，网络进入**特征饱和（feature saturation）**状态——此时缺乏空闲容量或足够梯度来为尚未充分区分的类别分配新特征。

---

### Slide 24 · 权重衰减如何克服特征饱和

![Slide 24：Overcoming feature saturation——权重衰减使旧特征路径淡化退化并释放容量生长新特征](/assets/slides/lec08/slide-24.jpg)

引入权重衰减后，所有连接权重在每一步都承受向零收缩的拉力：

- **旧特征萎缩退化**：图中那条从输入第 3 行延伸至输出 `Car` 的低效旧特征路径（变为**淡蓝色**）因难以抵抗权重衰减而逐渐淡化、萎缩；
- **新特征得以生长**：原本被占用的中间层节点容量随之释放，网络从第 4 列节点生长出一条新的**紫红色特征路径（New feature）**通向 `Car` 输出端，从而打破特征饱和、改善模型泛化能力。

---

### Slide 25 · $\ell_2$ 正则化的重要警示（Caveats of $\ell_2$ regularization）

![Slide 25：Caveats of l2 regularization——不同初始化下训练至相同误差后权重方差仍各不相同的实验警示](/assets/slides/lec08/slide-25.jpg)

- $\ell_2$ 正则化在深度学习中极其普遍，通常会直接作为“weight decay（权重衰减）”项被揉进优化过程里。
- 然而，请回想此前我们用不同初始化方差训练并优化得到的网络（图中再次展示 Slide 6 训练至 MNIST 5% 误差后的激活范数、梯度范数与权重方差对比图）：
  - 三个网络达到了相同的泛化误差，但它们的**权重方差依然稳稳停留在 $1.7$、$2.0$、$2.3$** 三个截然不同的数值水平上。
- ……由此引出关键警示：**在深度神经网络中，参数幅值（parameter magnitude）可能并不是衡量模型复杂度的良好代理指标！**（对于 ReLU 等齐次激活函数，缩放相邻层权重 $c W_1$ 与 $\frac{1}{c} W_2$ 不改变网络表达的函数，却能任意改变权重的 $\ell_2$ 范数。）

---

### Slide 26 · Dropout 原理与 Inverted Dropout 公式

![Slide 26：Dropout——Inverted Dropout 数学公式与直观困惑](/assets/slides/lec08/slide-26.jpg)

**Dropout** 是另一种极为常用的显式正则化策略：在每一层中随机将一定比例的激活值置零。具体采用 **Inverted Dropout** 公式如下：

$$
\hat{z}_{i+1} = \sigma_i\!\left(W_i^T z_i + b_i\right)
$$

$$
(z_{i+1})_j = \begin{cases}
\dfrac{(\hat{z}_{i+1})_j}{1 - p}, & \text{以概率 } 1 - p \\[8pt]
0, & \text{以概率 } p
\end{cases}
$$

**直观困惑**：（与 BatchNorm 相似）这种方法乍看之下非常古怪——随机把一定比例的神经元置零并放大其余神经元，难道不会剧烈地改变网络正在逼近的函数吗？

---

### Slide 27 · Dropout 克服特征饱和（第一步：饱和基线状态）

![Slide 27：Overcoming feature saturation——Dropout 介入前被蓝色旧特征占据的网络](/assets/slides/lec08/slide-27.jpg)

再次回到**克服特征饱和（Overcoming feature saturation）**的特征网络视图。在 Dropout 发挥作用之前，网络中各层神经元同样被固化的**蓝色旧特征（Old feature）**占据，特征通道高度耦合且缺乏冗余容错能力。

---

### Slide 28 · Dropout 克服特征饱和（第二步：随机失活阻断旧特征）

![Slide 28：Overcoming feature saturation——Dropout 用红色叉号随机失活关键节点](/assets/slides/lec08/slide-28.jpg)

在某次训练前向传播中，Dropout 对第 4 列第 2 行的关键神经元执行随机丢弃（图中以**红色叉号 $\times$** 标出），将该节点的激活值强行置零。原本途经该节点并指向最上方输出类别的蓝色旧特征通路瞬间被切断，导致当前训练样本产生较大的预测误差。

---

### Slide 29 · Dropout 克服特征饱和（第三步：被迫生长冗余新特征路径）

![Slide 29：Overcoming feature saturation——围绕被丢弃节点生长出两条紫红色新特征路径](/assets/slides/lec08/slide-29.jpg)

为了在关键节点被红色 $\times$ 随机失活的情况下依然能够正确分类并压低损失，反向传播梯度迫使网络启用该列上方（第 1 行）和下方（第 3 行）原本未被充分利用的神经元，生长出**两条新的紫红色特征路径（New feature）**绕过被丢弃节点并汇向最上方输出端。通过反复随机失活，网络形成了去耦合、多路径冗余的分布式特征表征，从而有效克服特征饱和。

---

## 五、优化、初始化、归一化与正则化的相互作用（Slides 30–36）

### Slide 30 · 主题聚焦：四大机制的相互作用

![Slide 30：Outline——高亮“优化、初始化、归一化与正则化的相互作用”](/assets/slides/lec08/slide-30.jpg)

大纲高亮第四部分，也是本讲的收官主题：**优化、初始化、归一化与正则化的相互作用（Interaction of optimization, initialization, normalization, regularization）**。

---

### Slide 31 · 诸多手段，更多疑问（Many solutions ... many more questions）

![Slide 31：Many solutions ... many more questions——深度学习中相互耦合的设计选择](/assets/slides/lec08/slide-31.jpg)

为了提升深度神经网络的可优化性，我们已经见识了**许多（Many）**设计选择：

- 优化器学习率与动量的选择（Choice of optimizer learning rate / momentum）
- 权重初始化的选择（Choice of weight initialization）
- 归一化层（Normalization layer）
- 正则化方法（Regularization，幻灯片原图拼写为 `Reguarlization`）

幻灯片右侧用红色大括号将上述四项括起并特别指出：**这些因素（毫无疑问）全都会彼此相互作用（These factors all (of course) interact with each other）**。

而且，这些甚至还远未囊括我们在后续课程中将要讲到的许多其他“技巧”：例如**残差连接（residual connections）**、**学习率调度（learning rate schedules）**，以及许多其他可能一时想不起来的技巧。

……因此，如果觉得深度学习的工程实践看起来全都是在“拿着一大堆 GPU 到处乱撞（flailing around randomly with lots of GPUs）”，你是完全情有可原的。

---

### Slide 32 · BatchNorm 案例研究（一）：内部协变量偏移假说（2015）

![Slide 32：BatchNorm: An illustrative example——Ioffe & Szegedy (2015) Batch Normalization 论文摘要](/assets/slides/lec08/slide-32.jpg)

讲义以 **BatchNorm** 为解剖标本，展示了学术界对其“究竟为何有效”认识的数次演进。首先是 Sergey Ioffe 与 Christian Szegedy（Google Inc.）发表于 ICML 2015 的奠基性论文 *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift* 的摘要（左侧黄色高亮段落）：

> 深度神经网络的训练之所以复杂，是因为随着前面各层参数的变化，每一层输入的分布也会在训练过程中不断变化。这迫使训练必须使用更小的学习率和极其谨慎的参数初始化，并使得带有饱和非线性激活函数的模型臭名昭著地难以训练。我们将这一现象称为**内部协变量偏移（internal covariate shift）**，并通过对层输入进行归一化来解决这一问题。我们的方法通过将归一化作为模型架构的一部分，并对**每个训练小批量（each training mini-batch）**执行归一化来获得力量。Batch Normalization 允许我们使用高得多的学习率，并降低对初始化的苛刻依赖；同时它还起到了正则化器的作用，在某些情况下甚至可以省去 Dropout。

（论文摘要右侧两段同时指出：使用小批量样本不仅能以更高质量估计全集梯度、借由现代计算平台的并行性大幅提高计算效率；同时在深层网络中，前面所有层参数的微小变动都会逐层放大，使得超参数与学习率调优尤为敏感。）

---

### Slide 33 · BatchNorm 案例研究（二）：Ali Rahimi 的“炼金术”质疑（2017）

![Slide 33：BatchNorm: An illustrative example——Ali Rahimi NeurIPS 2017 Test of Time 演讲引言](/assets/slides/lec08/slide-33.jpg)

在 NeurIPS 2017 的时间检验奖（Test of Time Talk）著名演讲中，Ali Rahimi 对深度学习领域普遍缺乏严格理论与实证检验的现状提出了尖锐批评：

> “这就是我们整个领域对 BatchNorm 所了解的一切。它有效，是因为它减少了内部协变量偏移。难道你不想知道为什么减少内部协变量偏移就能加速梯度下降吗？难道你不想看到一个定理或一个实验吗？难道你不想知道、难道你不想看到 BatchNorm 确实减少了内部协变量偏移的证据吗？难道你不想知道内部协变量偏移究竟是什么吗？难道你不想看到它的一个定义吗？”
> —— Ali Rahimi（NeurIPS 2017 Test of Time Talk）

---

### Slide 34 · BatchNorm 案例研究（三）：损失地形平滑性假说（2018）

![Slide 34：BatchNorm: An illustrative example——Santurkar et al. (2018) 论文摘要](/assets/slides/lec08/slide-34.jpg)

随后，MIT 团队（Shibani Santurkar、Dimitris Tsipras、Andrew Ilyas、Aleksander Mądry）在 NeurIPS 2018 发表了知名论文 *How Does Batch Normalization Help Optimization?*，对“内部协变量偏移假说”展开了正面实证检验（黄色高亮部分）：

> 尽管 Batch Normalization（BatchNorm）是一项被广泛采用、能够实现更快且更稳定 DNN 训练的技术，但其有效性的确切原因仍鲜为人知。**普遍的观点认为，这种有效性源于在训练过程中控制层输入分布的变化，以减少所谓的“内部协变量偏移（internal covariate shift）”。在这项工作中，我们证明了层输入分布的这种稳定性与 BatchNorm 的成功几乎毫无关系。相反，我们揭示了 BatchNorm 对训练过程更为根本的影响：它使优化地形（optimization landscape）变得显著更加平滑（significantly smoother）。** 这种平滑性使梯度行为更具可预测性和稳定性，从而允许更快的训练。

---

### Slide 35 · BatchNorm 案例研究（四）：稳定性边缘的反驳（2021）

![Slide 35：BatchNorm: An illustrative example——Cohen et al. (ICLR 2021) 附录 K.1 对平滑性假说的反驳](/assets/slides/lec08/slide-35.jpg)

然而故事并未就此结束！在 ICLR 2021 论文 *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability*（作者：Jeremy Cohen、Simran Kaur、Yuanzhi Li、J. Zico Kolter 与 Ameet Talwalkar，CMU 等）的附录 K.1（`RELATION TO SANTURKAR ET AL. (2018)`）中，研究者在“稳定性边缘（Edge of Stability）”框架下进一步推翻了“平滑性假说”：

- **附录 K.1 首段**：我们已经证明，当使用合理步长 $\eta$ 通过梯度下降训练带 BN 与不带 BN 的网络时，两者的锐度（sharpness，即损失函数 Hessian 矩阵的最大特征值）都会刚好悬停在 $2/\eta$ 处（或略高于该值）。因此，至少在全批量梯度下降（full-batch gradient descent）的情形下，不能说 Batch Normalization 降低了优化轨迹上的锐度（即改善了局部 $L$-平滑性）。
- **附录 K.1 高亮结论**：因此，**我们得出结论：没有任何证据表明使用 Batch Normalization 改善了优化轨迹上的平滑性（smoothness）或有效平滑性（effective smoothness）**。（话虽如此，该实验或许解释了为什么经过批归一化的网络允许使用更大的步长 $\eta$ 进行训练。）

---

### Slide 36 · 终极启示（The ultimate takeaway message）

![Slide 36：The ultimate takeaway message——深度学习系统工程的三条核心总结](/assets/slides/lec08/slide-36.jpg)

本讲最后给出三条清醒而务实的终极启示：

1. **并非全是随机拼凑**：我并不想给人留下“深度学习全靠随机的技巧拼凑（random hacks）”的印象——围绕上述所有主题，学术界与工程界已经开展了大量非常出色的科学实验。
2. **尚无完备统一图景**：但确实，我们目前还没有一幅完整的理论图景，能够彻底解释人们日常使用的各种经验技巧究竟是如何运作并彼此相互作用的。
3. **工程上的“好”消息**：令人欣慰的“好”消息在于，在许多实际场景中，**即便采用截然不同的架构与方法论选择（wildly different architectural and methodological choices），似乎也完全有可能取得同样出色的结果**。

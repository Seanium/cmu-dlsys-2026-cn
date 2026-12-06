本讲为 CMU 10-414 / 10-714 *Deep Learning Systems: Algorithms and Implementation*（Fall 2026，9 月 17 日，主讲：Tim Dettmers；讲义作者：Tim Dettmers 与 Tianqi Chen）第 8 讲的完整中文讲义翻译。课程围绕深度学习系统中的核心稳定性与泛化机制展开，涵盖四大主题：**特征演化（Feature Evolution）**、**归一化（Normalization）**、**正则化（Regularization）**，以及**优化、初始化、归一化与正则化之间的相互作用（Interaction of Optimization, Initialization, Normalization, Regularization）**。

---

## 课程大纲（Slides 1–4）

本讲共 36 页幻灯片，按照以下逻辑主线层层推进：

1. **特征演化（Feature evolution）**：神经网络在训练初期如何建立分布式特征表征，以及特征竞争与饱和如何影响学习。
2. **归一化（Normalization）**：从权重初始化尺度的持久影响出发，引入 Layer Normalization 与 Batch Normalization，分析激活饱和与小批量依赖问题。
3. **正则化（Regularization）**：从过参数化模型的泛化谜题出发，区分隐式正则化与显式正则化，剖析 $\ell_2$ 正则化（Weight Decay）与 Dropout 的作用机理及其局限。
4. **优化、初始化、归一化与正则化的相互作用（Interaction）**：以 BatchNorm 为典型案例，回溯学术界对“它究竟为何有效”的三次认知更迭，给出深度学习系统工程的科学方法论总结。

---

## 一、初始化与优化的博弈（Slides 5–6）

在上一讲讨论权重初始化时，我们发现对于深度 ReLU 网络，选择方差 $\sigma^2 = \frac{2}{n}$（Kaiming 初始化）能够使前向激活范数与反向梯度范数在各层之间保持稳定。一个自然产生的问题是：**如果我们故意选择偏离最优尺度的初始化，优化器能否在几步迭代后自行把权重尺度“修正”回来？**

### 1.1 不良初始化无法被普通 SGD 修复（Slide 5）

假设对深度 ReLU 网络的每一层权重采用高斯初始化：

$$
W_i \sim \mathcal{N}\!\left(0, \frac{c}{n}\right), \quad \text{其中（对于 ReLU 网络）}\; c \neq 2
$$

**问题**：初始权重的尺度难道不会在几轮优化迭代后就被“自动修复”吗？

- **答案是否定的！** 一个权重初始化选择不当的深度网络，**永远无法训练起来**（至少在使用标准 Vanilla SGD 时如此）。

在 50 层深度全连接 ReLU 网络上的实证曲线清晰地展示了三种截然不同的命运：

- **$\sigma^2 = 3/n \implies \text{NaN}$**：随着网络深度从第 1 层增至第 50 层，前向激活范数（Activation norm）呈指数级爆炸（突破 $10^3$），反向梯度范数（Gradient norm）维持在 $10^4$ 以上，训练立即数值溢出变为 `NaN`。
- **$\sigma^2 = 2/n \implies \text{Works}$**：各层激活范数稳定在 $10^1\text{–}10^2$ 之间，各层梯度范数平稳维持在 $10^0$ 附近，网络能够正常训练。
- **$\sigma^2 = 1/n \implies \text{No progress}$**：激活范数随层数指数级衰减（在第 50 层跌至 $10^{-2}$ 以下），梯度范数整体塌缩至 $10^{-8}$ 量级，参数更新停滞不前。

![Lecture 8 Slide 5：在 50 层 ReLU 网络中，不同初始化方差（1/n、2/n、3/n）导致的各层激活范数与梯度范数对比](/assets/images/lec08_s05.png)

### 1.2 初始化的尺度效应贯穿整个训练过程（Slide 6）

然而，问题比“能否启动训练”更加根本：**即使网络最终成功收敛，初始化时引入的尺度差异仍然会在整个训练过程中持续存在（persist throughout training）**。

在 Slide 6 的对比实验中，我们将三个较为接近的初始化方差 $\sigma^2 \in \{1.7/n,\, 2/n,\, 2.3/n\}$ 分别在 MNIST 上训练至 **5% 测试误差**，并观察训练前后 50 层网络的三个统计量：

| 观察指标 | 训练前（初始化时刻） | 训练至 MNIST 5% 误差后 |
| :--- | :--- | :--- |
| **激活范数（Activation norm）** | $2.3/n$ 随层数上升，$2/n$ 平稳，$1.7/n$ 随层数下降 | 三条曲线整体上扬，但三者之间的相对高低层级依然保持原样 |
| **梯度范数（Gradient norm）** | $2.3/n > 2/n > 1.7/n$，跨层呈近似水平分布 | 三条曲线在深层下降，但 $1.7/n$ 的梯度范数仍显著低于 $2.3/n$ |
| **权重方差（Weight variance，乘以 $n$）** | 严格位于 $2.3$、$2.0$、$1.7$ 三条水平线上 | **几乎原封不动地停留在 $2.3$、$2.0$、$1.7$！** |

这说明：优化过程并不会抹平不同初始化留下的权重尺度烙印；权重初始化决定了网络在优化轨迹中所处的尺度流形。

---

## 二、归一化（Normalization，Slides 7–13）

### 2.1 核心动机：用显式计算层“锁定”激活分布（Slide 7）

既然初始化对训练至关重要，而且在漫长的训练过程中激活统计量还可能发生漂移，不再在不同层或不同网络之间保持“一致”，我们应当如何从系统架构上根治这一问题？

请记住深度学习框架的核心抽象原则：**深度网络中的一个“层（layer）”可以是任意可微计算**。既然如此，**我们干脆直接在网络中插入专门的计算层，强行将激活值的归一化统计量“固定（fix）”为我们想要的任何分布！**

### 2.2 矩阵视角下的两种归一化方向（Slide 8）

设第 $i+1$ 层的批处理激活矩阵为 $\hat{Z}_{(i+1)} \in \mathbb{R}^{m \times d}$，其中每一**行**对应一个样本（共 $m$ 个样本），每一**列**对应一个特征通道（共 $d$ 个特征）。从矩阵维度来看，存在两种最直接的归一化轴向：

- **Layer Normalization（层归一化）**：沿**行（row）**方向，对单个样本的所有特征维度做归一化。
- **Batch Normalization（批归一化）**：沿**列（column）**方向，对同一个特征维度在当前小批量（minibatch）的所有样本上做归一化。

![Lecture 8 Slide 8：批处理激活矩阵上的 Layer Normalization（按行归一化）与 Batch Normalization（按列归一化）方向示意图](/assets/images/lec08_s08.png)

### 2.3 饱和非线性激活函数的梯度困境（Slide 9）

为了进一步说明控制前激活值（pre-activation）尺度的必要性，Slide 9 展示了经典的**饱和非线性函数——Logistic Sigmoid**：

$$
\sigma(x) = \frac{1}{1 + e^{-x}}, \qquad \sigma'(x) = \sigma(x)\bigl(1 - \sigma(x)\bigr)
$$

该曲线呈现出两个关键的数值区域：

- **响应区（Responsive region，约 $x \in (-4, 4)$）**：函数输出平滑变化，梯度显著非零；在 $x = 0$ 处取得最大梯度 $\sigma'(0) = 0.25$。
- **饱和区（Saturated regions，$|x| > 4$）**：较大的 $|x|$ 会将输出推向 $0$ 或 $1$ 的平坦渐近线，此时曲线斜率趋近于零（$\sigma'(x) \approx 0$），反向传播梯度停止流动（梯度消失）。

因此，将每层进入非线性函数的激活尺度约束在零均值、单位方差附近，对于维持神经元处于高响应区域至关重要。

### 2.4 Layer Normalization 数学定义与实证表现（Slides 10–11）

**第一个思路**：在每一层对单个样本的所有激活值做归一化，使其均值为 $0$、方差为 $1$，这就是 **Layer Normalization（层归一化）**：

$$
\hat{z}_{i+1} = \sigma_i\!\left(W_i^T z_i + b_i\right)
$$

$$
z_{i+1} = \frac{\hat{z}_{i+1} - \mathbf{E}[\hat{z}_{i+1}]}{\left(\mathbf{Var}[\hat{z}_{i+1}] + \epsilon\right)^{1/2}}
$$

其中 $\mathbf{E}[\hat{z}_{i+1}]$ 与 $\mathbf{Var}[\hat{z}_{i+1}]$ 均是对单个样本的隐藏层向量 $\hat{z}_{i+1}$ 的各个元素求均值与方差，$\epsilon > 0$ 是防止除零的数值稳定常数。

- **可学习仿射参数**：在工程实践中，通常还会为每一维特征额外增加一个可学习的标量缩放权重（$\gamma$）与偏置（$\beta$）。需要注意的是，这只有在特定位置（例如将归一化放在非线性激活函数**之前**而非之后）时，才会真正改变层的表达能力。

**LayerNorm 的实证效果（Slide 11）**：
- 在同样采用 $\sigma^2 \in \{1/n,\, 2/n,\, 3/n\}$ 初始化的 50 层全连接网络（FCN）中，加入 LayerNorm 后：
  - **激活范数**（在归一化层之前观测）被牢牢锚定在 $10^2$ 左右的窄带内，不再随深度指数爆炸或衰减；
  - **梯度范数**在三种不同初始化下几乎完全重合（从浅层约 $10^1$ 平滑过渡至深层约 $10^0$）。
- **局限性**：尽管 LayerNorm 显而易见地“修复”了各层激活范数剧烈变化的问题，但在实践中，对于标准的全连接网络（standard FCN），**加入 LayerNorm 后反而更难将训练损失降到很低**——因为**不同样本激活向量的相对范数本身就是一个很有用的判别特征（discriminative feature）**，而逐样本归一化会直接抹除样本间的绝对幅值差异。

### 2.5 Batch Normalization 矩阵推导与小批量依赖（Slides 12–13）

**一个看似古怪却极其有效的想法（Slide 12）**：考虑小批量前向传播的矩阵形式：

$$
\hat{Z}_{i+1} = \sigma_i\!\left(Z_i W_i + b_i^T\right)
$$

其中 $Z_i \in \mathbb{R}^{m \times d_i}$ 堆叠了一个 minibatch 中的 $m$ 个样本。如前所述，Layer Normalization 等价于对矩阵 $\hat{Z}_{i+1}$ 的**行（rows）**做归一化。

**如果我们改为对它的列（columns）做归一化呢？** 这被称为 **Batch Normalization（批归一化）**，因为我们是在**整个小批量（over the minibatch）**维度上对每个特征通道的激活值进行标准化。

![Lecture 8 Slide 12：Batch Normalization 的矩阵前向形式与按行（LayerNorm）vs 按列（BatchNorm）归一化对比](/assets/images/lec08_s12.png)

**小批量依赖问题（Minibatch dependence，Slide 13）**：
- BatchNorm 引入了一个独特且反直觉的性质：**网络对单个样本的预测结果依赖于它所在的整个批次（batch）**。这在推理阶段是不可接受的（测试时可能每次仅输入 1 个样本，或者不能让一个样本的预测受同批其他样本污染）。
- **标准工程解法**：在训练过程中，为每一层的所有特征通道维护均值与方差的**滑动平均（running average）**，记作 $\hat{\mu}_{i+1}$ 与 $\hat{\sigma}_{i+1}^2$；在测试（推理）阶段，不再使用当前批次统计量，而是直接使用这两个累计统计量对第 $j$ 维特征进行归一化：

$$
(z_{i+1})_j = \frac{(\hat{z}_{i+1})_j - (\hat{\mu}_{i+1})_j}{\left((\hat{\sigma}_{i+1}^2)_j + \epsilon\right)^{1/2}}
$$

---

## 三、特征演化与正则化（Slides 14–29）

### 3.1 过参数化深度网络的泛化谜题（Slide 15）

现代深度神经网络（甚至包括同学们在作业中编写的简单两层神经网络）通常都是**过参数化模型（overparameterized models）**：它们包含的参数（权重）数量远远超过训练样本的数量。

- 从数学上讲（在少量温和假设下），这意味着网络有能力**精确拟合（fit exactly）**全部训练数据（训练误差归零）。
- 按照“传统”机器学习与统计学习理论的直觉（附带若干重要前提条件），过参数化应当意味着模型会严重**过拟合（overfit）**训练集，无法很好地泛化到未见样本。
- **现实却是**：
  - 深度神经网络往往能够在测试集上取得极佳的泛化表现；
  - **但并非总是如此**——许多规模更大的模型在缺乏适当约束时依然会出现显著过拟合。

### 3.2 分布式特征表征与特征演化动力学（Slides 16–20）

为了深入理解正则化（特别是 Weight Decay 与 Dropout）如何塑造网络内部结构，讲义引入了**分布式特征表征（Distributed feature representations）**与**特征演化**的直观框架。

#### 1. 什么是分布式特征表征？（Slide 16）

在神经网络的隐藏层中，概念并不是由“一个神经元对应一个类别”的局部编码表示的，而是通过**多个神经元的组合激活模式**共同编码：

- 设有 4 个隐藏神经元 $\{h_1, h_2, h_3, h_4\}$：
  - **“Cat”** 由 $\{h_2, h_4\}$ 激活（蓝色）共同表示；
  - **“Dog”** 由 $\{h_1, h_2, h_4\}$ 激活（黄色）共同表示；
  - **“Car”** 由 $\{h_1, h_3\}$ 激活（洋红色）共同表示。

同一神经元可以参与多个类别的表达（如 $h_1$ 同时参与 Dog 与 Car，$h_2, h_4$ 同时参与 Cat 与 Dog），不同概念共享底层子特征，从而指数级提升表征容量。

#### 2. 神经网络如何起步学习：初始特征（Slides 17–18）

考虑一个横跨多层的网络（左侧为输入 Inputs，右侧为输出类别与误差 Error/Loss），存在两条方向相反的“分辨率梯度”：

- **输入分辨率（Input resolution）**：从左向右（从输入层到深层）由 **高（High）$\to$ 中（Medium）$\to$ 低（Low）** 递减（深层逐渐丢失细粒度原始像素信息，抽象为语义）。
- **误差分辨率（Error resolution）**：从右向左（从损失函数反传到输入层）由 **高（High）$\to$ 中（Medium）$\to$ 低（Low）** 递减（靠近输出层的神经元能收到清晰、特定于类别的高误差信号，而浅层收到的误差信号经过多层混合后变模糊）。

在训练初期（以识别 “Dog” 为例）：
- 靠近输出层的路径承受**高误差（High error，橙色）**，驱动深层快速形成针对 Dog 类的强响应路径；
- 靠近输入层的路径误差较小（**Low error，蓝色**），沿着梯度逐步与深层特征对接，在网络中打通第一条从输入直达 “Dog” 输出的初始特征通路。

#### 3. 各类别建立初始特征与克服特征竞争（Slides 19–20）

- **每个类别形成一条初始特征通路（Slide 19）**：随着训练继续，Cat、Dog、Car、Rug 等每个类别各自在网络中形成一条贯穿输入到输出的初始特征路径（紫色新特征与蓝色旧特征），并在中间层自然地发生节点交汇与共享。
- **克服特征竞争（Overcoming feature competition，Slide 20）**：当多个类别在共享的旧特征路径（蓝色）上发生混淆或竞争时（例如 Cat 与 Dog 共享动物外观特征，Car 与 Rug 在某些局部纹理上共享节点），网络会从已有路径的中途分叉出**新的特征路径（紫色）**，专职区分易混淆的类别对，从而提升判别精度。

### 3.3 正则化的两类范式：隐式与显式（Slide 21）

**正则化（Regularization）** 的本质是**“限制函数类的复杂度（limiting the complexity of the function class）”**，以确保神经网络能够更好地泛化到新数据。在深度学习中，正则化主要通过两种方式发挥作用：

1. **隐式正则化（Implicit regularization）**：指现有的优化算法（尤其是 SGD）或网络架构本身就已经在无形中限制了搜索到的函数空间。
   - 例如：我们在训练时实际上并不是在“所有可能的神经网络函数”空间里做全局优化，而仅仅是在**由给定权重初始化出发、能被 SGD 轨迹访问到的那一小部分神经网络**中寻找解。
2. **显式正则化（Explicit regularization）**：指为了明确提升泛化能力而对网络结构或训练过程做出的主动修改（如权重衰减、Dropout 等）。

### 3.4 $\ell_2$ 正则化（权重衰减 / Weight Decay）及其局限（Slides 22–25）

#### 1. 数学形式与梯度更新（Slide 22）

按照经典统计学习的观点，模型参数的幅值大小通常是函数复杂度的合理代理指标（proxy），因此我们在最小化经验损失的同时，显式惩罚所有层权重的平方 $\ell_2$ 范数：

$$
\underset{W_{1:L}}{\operatorname{minimize}} \;\; \frac{1}{m}\sum_{i=1}^{m} \ell\!\left(h_{W_{1:L}}\!\left(x^{(i)}\right), y^{(i)}\right) + \frac{\lambda}{2}\sum_{i=1}^{L} \|W_i\|_2^2
$$

对其进行梯度下降，得到的参数更新规则为：

$$
W_i := W_i - \alpha \nabla_{W_i}\ell(h(X), y) - \alpha \lambda W_i = (1 - \alpha \lambda) W_i - \alpha \nabla_{W_i}\ell(h(X), y)
$$

也就是说，在每一次迭代执行梯度下降步长之前，我们都将当前权重按因子 $(1 - \alpha \lambda)$ 进行一次**收缩（shrink）**——这正是它被称为 **Weight Decay（权重衰减）** 的原因。

#### 2. 特征演化视角：权重衰减如何克服特征饱和（Slides 23–24）

从特征演化的视角来看（Slides 23–24），当网络中所有路径都已被早期学到的蓝色旧特征占满时，模型会陷入**特征饱和（feature saturation）**，难以为次优类别（如 Car / Rug）分配新的表征容量。

Weight Decay 持续对所有连接施加衰减力：
- 那些贡献较弱或冗余的旧特征路径（Slide 24 中变淡的浅蓝色路径）在权重衰减作用下逐渐萎缩退化；
- 被释放出的神经元与连接容量允许网络重新长出**新的、更具判别力的特征路径（紫色）**，从而打破特征饱和并改善泛化。

#### 3. $\ell_2$ 正则化的重要警示（Caveats of $\ell_2$ regularization，Slide 25）

尽管 $\ell_2$ 正则化在深度学习中极其普遍（通常直接作为“weight decay”项集成在优化器中），但请回想 Slide 6 中不同初始化方差（$\sigma^2 \in \{1.7/n,\, 2.0/n,\, 2.3/n\}$）训练至相同 5% 误差后的实验图：

- 三个模型达到了完全相同的泛化误差，但它们的**权重方差却始终保持在 $1.7$、$2.0$、$2.3$ 三个迥异的水平**。
- 由此得出深刻警示：**在深度神经网络中，参数幅值（parameter magnitude）可能并不是衡量模型复杂度的良好代理指标！**（对于齐次激活函数如 ReLU，相邻两层权重做 $c W_1$ 与 $\frac{1}{c} W_2$ 的缩放完全不改变网络表达的函数，却可以任意改变参数的 $\ell_2$ 范数之和。）

### 3.5 Dropout 及其打破特征饱和的机理（Slides 26–29）

#### 1. Inverted Dropout 的数学定义（Slide 26）

另一种极其常用的显式正则化策略是 **Dropout**：在训练时的每一层前向传播中，以概率 $p$ 随机将一部分神经元的激活值置零，同时将保留下来的激活值除以 $(1 - p)$ 进行反向缩放（Inverted Dropout）：

$$
\hat{z}_{i+1} = \sigma_i\!\left(W_i^T z_i + b_i\right)
$$

$$
(z_{i+1})_j = \begin{cases}
\dfrac{(\hat{z}_{i+1})_j}{1 - p}, & \text{以概率 } 1 - p \\[8pt]
0, & \text{以概率 } p
\end{cases}
$$

**直觉困惑**：与 BatchNorm 一样，Dropout 乍看之下非常古怪——随机把一半左右的神经元清零，难道不会剧烈地改变网络所逼近的函数吗？

#### 2. 特征演化视角：Dropout 如何克服特征饱和（Slides 27–29）

在 Slides 27–29 的特征网络示意图中，Dropout 的作用机理一目了然：

1. **饱和状态（Slide 27）**：网络中的神经元被固化的旧特征路径（蓝色）占据，神经元之间形成高度耦合的协同适应（co-adaptation）。
2. **随机失活（Slide 28）**：Dropout 随机“叉掉”（置零，红色 $\times$）中间层某个正在承载蓝色旧特征的关键神经元，瞬间切断了依赖该节点的原有特征通路，导致当前样本产生较大的分类误差。
3. **被迫开辟新路径（Slide 29）**：为了在关键节点缺失的情况下依然能够正确分类并降低误差，反向传播梯度迫使网络利用周围原本闲置或弱激活的神经元，生长出**多条冗余的紫色新特征路径**来绕过被丢弃的节点。

结果是：网络不再过度依赖少数单一特征通道，而是形成了高度分散、冗余且鲁棒的分布式表征，有效克服了特征饱和与过拟合。

---

## 四、优化、初始化、归一化与正则化的相互作用（Slides 30–36）

### 4.1 诸多手段，更多疑问（Slide 31）

为了提升深度神经网络的可优化性与泛化能力，我们已经见到了大量设计选择：

- 优化器的学习率（learning rate）与动量（momentum）选择；
- 权重初始化（weight initialization）策略；
- 归一化层（normalization layer）；
- 正则化方法（regularization）。

而且，这些还远未涵盖后续课程中将要学习的诸多“技巧”，例如**残差连接（residual connections）**、**学习率调度（learning rate schedules）** 等。更为复杂的是：**上述所有因素之间（毫无疑问地）都存在剧烈的相互作用（interact with each other）**。

面对如此盘根错节的设计空间，你完全有理由产生一种错觉：深度学习的工程实践似乎只是在“拿着一大堆 GPU 随机乱撞（flailing around randomly with lots of GPUs）”。

### 4.2 典型案例：BatchNorm 究竟为何有效？（Slides 32–35）

讲义以 **BatchNorm** 为解剖标本，精彩地回顾了深度学习领域在 2015–2021 年间对其底层机理认识的三次反转：

#### 第一幕：内部协变量偏移假说（Ioffe & Szegedy, 2015，Slide 32）

Sergey Ioffe 与 Christian Szegedy 在开创性论文 *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*（ICML 2015）的摘要中提出：

> 深度神经网络训练之所以困难，是因为随着前面层参数的变化，每一层输入的分布也在训练过程中不断变化。这迫使训练必须使用更小的学习率和极其谨慎的参数初始化，并使得带有饱和非线性激活函数的模型臭名昭著地难以训练。我们将这一现象称为**内部协变量偏移（internal covariate shift, ICS）**，并通过对层输入进行归一化来解决它。我们的方法将归一化作为模型架构的一部分，并对**每个训练小批量**执行归一化。BatchNorm 允许使用高得多的学习率、降低对初始化的敏感度，同时还充当了正则化器，在某些场景下甚至可以省去 Dropout。

#### 第二幕：“炼金术”质疑（Ali Rahimi, NeurIPS 2017，Slide 33）

在 NeurIPS 2017 的时间检验奖（Test of Time）演讲中，Ali Rahimi 对领域内缺乏严谨理论与实证检验的现状提出了尖锐批评：

> “这就是我们整个领域目前对 BatchNorm 的全部认知：它之所以有效，是因为它减少了内部协变量偏移。难道你不想知道为什么减少内部协变量偏移就能加速梯度下降吗？难道你不想看到一个定理或一个对照实验吗？难道你不想看到 BatchNorm 确实减少了内部协变量偏移的证据吗？难道你不想知道内部协变量偏移究竟是什么吗？难道你不想看到它的一个严格数学定义吗？”
> —— Ali Rahimi（NeurIPS 2017 Test of Time 演讲）

#### 第三幕：损失地形平滑性假说（Santurkar et al., NeurIPS 2018，Slide 34）

随后，MIT 团队（Shibani Santurkar、Dimitris Tsipras、Andrew Ilyas、Aleksander Mądry）发表了著名论文 *How Does Batch Normalization Help Optimization?*（NeurIPS 2018），对 ICS 假说展开了正面实证检验：

> 普遍观点认为，BatchNorm 的有效性源于控制训练过程中层输入分布的变化以减少所谓的“内部协变量偏移”。在这项工作中，我们证明**层输入分布的稳定性与 BatchNorm 的成功几乎毫无关系**。相反，我们揭示了 BatchNorm 对训练过程更为根本的影响：**它使优化地形（optimization landscape）变得显著更加平滑（significantly smoother）**。这种平滑性使得梯度行为更具可预测性和稳定性，从而实现了更快的训练。

#### 第四幕：稳定性边缘的反驳（Cohen et al., ICLR 2021，Slide 35）

然而，故事并未就此画上句号！仅仅三年后，CMU 团队（Jeremy Cohen、Simran Kaur、Yuanzhi Li、J. Zico Kolter、Ameet Talwalkar）在 *Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability*（ICLR 2021，附录 K.1）中进一步推翻了“平滑性假说”：

> 我们证明，当使用合理步长 $\eta$ 执行梯度下降时，**无论是否使用 BatchNorm**，网络的局部锐度（sharpness，即 Hessian 矩阵的最大特征值）都会悬停在 $2/\eta$ 处（或略高于该值）。因此，至少在全批量梯度下降的情形下，不能说 BatchNorm 降低了优化轨迹上的锐度（即改善了局部 $L$-平滑性）。……因此，**我们得出结论：没有任何证据表明使用 BatchNorm 改善了优化轨迹上的平滑性或有效平滑性**。（话虽如此，该实验或许解释了为什么带 BatchNorm 的网络允许使用更大的步长 $\eta$。）

![Lecture 8 Slide 35：Cohen et al. (ICLR 2021) 论文附录 K.1 节选——在 Edge of Stability 框架下对 BatchNorm 平滑性假说的重新检验](/assets/images/lec08_s35.png)

### 4.3 终极启示（The Ultimate Takeaway Message，Slide 36）

本讲最后给出三条清醒而务实的深度学习系统工程总结：

1. **并非盲目试错**：不要误以为深度学习全靠随机拼凑的“黑魔法（random hacks）”——事实上，围绕上述每一个机制，学术界与工业界都已经开展了大量极为出色的科学实验。
2. **尚无完备统一理论**：但我们必须坦诚，目前仍未建立起关于各种经验技巧究竟如何运作、又如何彼此交互的完整理论图景。
3. **工程上的“好消息”**：在绝大多数实际任务中，**完全可以通过截然不同的架构与方法论组合（wildly different architectural and methodological choices），同样达到极其优异的模型效果**。理解各组件的数值行为与系统权衡，比盲从单一教条更为重要。

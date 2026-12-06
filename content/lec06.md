本讲为 CMU 10-414 / 10-714《Deep Learning Systems: Algorithms and Implementation》（Fall 2026）第 6 讲完整中文翻译与精讲，由 Tim Dettmers 主讲（课程共同讲师 Tianqi Chen）。在完成前几讲自动微分（Automatic Differentiation）的原理与系统实现后，本讲回归标准深度神经网络的训练核心，系统梳理三个紧密耦合的主题：**全连接网络（Fully Connected Networks）**、**优化算法（Optimization）**与**权重初始化（Initialization）**。

---

## 课程导入与大纲（Slides 1–3）

### Slide 01 · 课程标题页

![Slide 01：Deep Learning Systems 第 6 讲封面——全连接网络、优化与初始化](/assets/slides/lec06/slide-01.jpg)

**课程信息**：
- **课程名称**：Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Fully connected networks, optimization, initialization（全连接网络、优化与初始化）
- **授课教师**：Tim Dettmers（本讲主讲）与 Tianqi Chen（陈天奇）
- **所属机构**：Carnegie Mellon University（卡内基梅隆大学）

---

### Slide 02 · 课程大纲（Outline）

![Slide 02：第 6 讲三大核心板块大纲](/assets/slides/lec06/slide-02.jpg)

本讲围绕以下三个紧密关联的核心部分展开：

1. **全连接网络（Fully connected networks）**：带显式偏置项的标准多层感知机（MLP）定义、矩阵批处理形式与广播（Broadcasting）机制的底层细节，以及训练深度网络必须回答的四大关键问题。
2. **优化（Optimization）**：从梯度下降（GD）与牛顿法（Newton's Method）出发，过渡到动量法（Momentum）、动量无偏修正（Unbiasing）、Nesterov 加速动量（Nesterov Momentum）、自适应梯度方法（Adam），以及实践中真正使用的随机小批量变体（SGD）。
3. **初始化（Initialization）**：全零初始化的退化陷阱、权重在训练中移动幅度的经验规律，以及初始化方差如何通过前向激活范数与反向梯度范数决定深层网络的可训练性（Kaiming 正态初始化）。

---

### Slide 03 · 课程大纲：进入第一部分（全连接网络）

![Slide 03：大纲高亮“全连接网络”部分](/assets/slides/lec06/slide-03.jpg)

幻灯片高亮第一板块 **Fully connected networks（全连接网络）**，首先建立多层感知机（MLP）的数学表达与批处理张量运算规范。

---

## 一、全连接网络（Slides 4–6）

### Slide 04 · 全连接网络的定义（Fully connected networks）

![Slide 04：带显式偏置项的 L 层全连接网络（MLP）迭代定义](/assets/slides/lec06/slide-04.jpg)

在掌握了自动微分（Automatic Differentiation）的基础机制后，我们可以回到深度神经网络的“标准”形式。

一个包含显式偏置项（Explicit Bias Term）的 $L$ 层**全连接网络（Fully Connected Network）**——亦称**多层感知机（Multi-Layer Perceptron, MLP）**——由如下迭代关系定义：

$$z_{i+1} = \sigma_i\left(W_i^T z_i + b_i\right), \quad i = 1, \dots, L$$

$$h_\theta(x) \equiv z_{L+1}$$

$$z_1 \equiv x$$

其中：
- 模型的可学习参数集合为 $\theta = \{W_{1:L}, b_{1:L}\}$；
- $\sigma_i(x)$ 为第 $i$ 层的非线性激活函数（Nonlinear Activation）；
- 通常在最后一层不施加非线性变换，即 $\sigma_L(x) = x$（直接输出原始 logits）。

---

### Slide 05 · 矩阵形式与广播机制的微妙之处（Matrix form and broadcasting subtleties）

![Slide 05：全连接网络的矩阵批处理形式与零拷贝广播机制](/assets/slides/lec06/slide-05.jpg)

在实际训练中，我们通常一次处理一个小批量样本矩阵 $Z_i \in \mathbb{R}^{m \times d_i}$（$m$ 为批大小）。考虑该迭代关系的矩阵形式：

$$Z_{i+1} = \sigma_i\left(Z_i W_i + \mathbf{1} b_i^T\right)$$

（注：幻灯片用红色高亮标出了 $\mathbf{1}b_i^T$ 项。）这里存在一个需要留意的细节：为了在数学上写出维度严格匹配的矩阵加法，计算 $Z_{i+1} \in \mathbb{R}^{m \times n}$ 时，在严格矩阵记法下必须先构造出全形状矩阵 $\mathbf{1} b_i^T \in \mathbb{R}^{m \times n}$（其中 $\mathbf{1} \in \mathbb{R}^m$ 为全 $1$ 列向量，使偏置行向量 $b_i^T \in \mathbb{R}^{1 \times n}$ 在样本维度上重复 $m$ 次）。

但在深度学习系统的工程实践中，我们**不会真的在内存中构造这些重复矩阵**，而是通过**广播（Broadcasting）**来完成该运算：

- **概念示例**：例如对于一个 $n \times 1$ 的向量（或更高阶张量），广播机制将其逻辑上视为一个 $n \times p$ 的矩阵，将同一列重复 $p$ 次（同理，$1 \times n$ 的行向量 $b_i^T$ 在批维度上逻辑重复 $m$ 次以匹配 $m \times n$ 矩阵）。
- **非正式简写**：在系统与算法文献中，我们通常将上述矩阵迭代（非正式地）简写为（幻灯片以红色标出 $b_i^T$）：

$$Z_{i+1} = \sigma_i\left(Z_i W_i + b_i^T\right)$$

- **关键系统特性**：广播操作**不会复制任何底层数据（does not copy any data）**，它仅通过调整张量的步长（Stride）元数据实现零拷贝视图访问（该底层实现机制将在后续的硬件加速与 `NDArray` 讲次中详细介绍）。

---

### Slide 06 · 全连接网络的核心问题（Key questions for fully connected networks）

![Slide 06：训练全连接与深度网络必须回答的四大相互关联问题](/assets/slides/lec06/slide-06.jpg)

为了真正把一个全连接网络（或任意深度网络）训练起来，我们需要解决一系列核心问题：

1. **网络规模选择**：如何选择网络的宽度（Width）与深度（Depth）？
2. **目标函数优化**：如何实际优化目标函数？（回答“SGD”很容易，但它并不是实践中最常用的优化算法。）
3. **权重初始化**：如何初始化网络的权重（Weights）？
4. **持续可训练性**：如何确保网络在多轮优化迭代过程中始终保持易于训练的状态？

幻灯片右侧红色花括号批注指出：**“All related questions that affect each other”（所有这些问题彼此关联、相互影响）**。

迄今为止，这些问题**依然没有确定无疑的唯一标准答案**；在深度学习中，它们最终往往是高度依赖具体任务（Problem-specific）的，但本讲及后续课程将梳理出一系列基本原理。

---

## 二、优化算法（Slides 7–20）

### Slide 07 · 课程大纲：进入第二部分（优化）

![Slide 07：大纲高亮“优化”部分](/assets/slides/lec06/slide-07.jpg)

幻灯片高亮第二板块 **Optimization（优化）**。接下来我们将从最基础的梯度下降出发，对比二阶牛顿法，再引出动量法、无偏修正、Nesterov 动量、Adam 以及深度学习真正依赖的小批量随机梯度下降。

---

### Slide 08 · 梯度下降（Gradient descent）

![Slide 08：一般目标函数的梯度下降更新公式与局部最速下降性质](/assets/slides/lec06/slide-08.jpg)

让我们重新审视此前介绍过的一般梯度下降更新公式，这次针对任意一般目标函数 $f$，并显式写出迭代步数下标 $t$：

$$\theta_{t+1} = \theta_t - \alpha \nabla_\theta f(\theta_t)$$

其中：
- $\alpha > 0$ 为步长（Step Size），在深度学习中称为学习率（Learning Rate）；
- $\nabla_\theta f(\theta_t)$ 为在当前参数 $\theta_t$ 处计算得到的梯度。

**几何性质与局限**：梯度下降在局部（Locally）沿“最速下降方向（Steepest Descent Direction）”前进（该最速性是在 $\ell_2$ 范数度量下定义的，这一点将在后续进一步讨论）；然而在更大的时间尺度上，它很容易在狭窄山谷地形中发生来回振荡。

---

### Slide 09 · 梯度下降图示（Illustration of gradient descent）

![Slide 09：二维正定二次函数上不同步长（α=0.35 与 α=0.1）的梯度下降轨迹与收敛对比](/assets/slides/lec06/slide-09.jpg)

对于二维参数 $\theta \in \mathbb{R}^2$，考虑如下二次函数（Quadratic Function）：

$$f(\theta) = \frac{1}{2}\theta^T P \theta + q^T \theta$$

其中 $P$ 为正定矩阵（Positive Definite，所有特征值均为正），其等高线呈一族倾斜的椭圆。

图中展示了从同一初始点 $(4, -4)$ 出发、采用不同步长 $\alpha$ 时梯度下降的运行轨迹（横轴为迭代次数 $\text{Iteration} \in [0, 30]$，纵轴为目标函数值 $f(\theta)$）：

| 步长设定 | $(\theta_1, \theta_2)$ 空间优化轨迹特征 | 目标函数 $f(\theta)$ 随迭代次数的收敛表现 |
| :--- | :--- | :--- |
| **左图（蓝色，较大步长 $\alpha = 0.35$）** | 在椭圆短轴（高曲率方向）两侧剧烈“之字形（Zig-Zag）”来回反弹振荡，但沿着长轴向原点推进速度较快 | 前 $10$ 步内目标值迅速下降至接近 $0$，随后在极小值附近快速收束 |
| **右图（橙色，较小步长 $\alpha = 0.1$）** | 轨迹平滑无明显振荡，迅速落入椭圆山谷谷底后，只能沿着长轴（低曲率方向）缓慢蠕动前进 | 目标值下降明显更慢，至第 $30$ 步时仍未完全收敛至零点 |

---

### Slide 10 · 牛顿法（Newton's Method）

![Slide 10：利用 Hessian 矩阵之逆进行梯度缩放的牛顿法公式与二阶泰勒近似解释](/assets/slides/lec06/slide-10.jpg)

在优化方法中融入更多“全局（Global）”曲率结构的一种经典方式是**牛顿法（Newton's Method）**，它根据 **Hessian 矩阵**（二阶导数矩阵）的逆对梯度进行缩放：

$$\theta_{t+1} = \theta_t - \alpha \left(\nabla_\theta^2 f(\theta_t)\right)^{-1} \nabla_\theta f(\theta_t)$$

其中 $\nabla_\theta^2 f(\theta_t)$ 是包含所有二阶偏导数的 $n \times n$ **Hessian 矩阵**。

- **等价解释**：牛顿法等价于在当前点处使用二阶泰勒展开（Second-order Taylor Expansion）将目标函数局部近似为一个二次函数，然后直接求解该二次近似模型的最优解。
- **步长约定**：取完整步长 $\alpha = 1$ 时称为标准牛顿法；取其它步长（通常 $0 < \alpha < 1$）时称为**阻尼牛顿法（Damped Newton Method）**。

---

### Slide 11 · 牛顿法图示与局限性（Illustration of Newton's method）

![Slide 11：阻尼牛顿法（α=0.5）的直线收敛轨迹及在深度学习中的两大局限](/assets/slides/lec06/slide-11.jpg)

在二次目标函数上，取 $\alpha = 1$ 的标准牛顿法**仅需一步**即可直接优化至最优解（注：原幻灯片文字写作 `will \alpha = 1`，即 `with \alpha = 1`）。右侧图示展示了阻尼牛顿法（$\alpha = 0.5$）在同一二维二次函数上的表现：参数点沿一条笔直路径直接指向椭圆中心 $(0, 0)$，没有任何锯齿振荡，目标函数 $f(\theta)$ 在约 $5$ 步内即平滑降至接近 $0$。

尽管在凸二次问题上近乎完美，牛顿法在深度学习中却**并没有太多实际相关性（not of that much practical relevance）**，原因有两点：

1. **无法高效求解牛顿步**：即便借助自动微分技术，我们也无法在高维神经网络上高效求解牛顿步（尽管存在一些用于近似求解的技巧，如共轭梯度、L-BFGS、K-FAC 等，开销依然巨大）。
2. **非凸优化下方向合理性不明**：对于非凸优化问题（Non-convex Optimization），我们甚至很难确定自己**是否真的想要**沿着牛顿方向更新（例如在鞍点附近 Hessian 矩阵不定，牛顿方向反而可能把参数推向鞍点而非极小值）。

---

### Slide 12 · 动量法（Momentum）

![Slide 12：结合多个历史梯度指数移动平均的动量更新公式](/assets/slides/lec06/slide-12.jpg)

我们自然会思考：能否找到一种“折中方案（Middle Grounds）”，它的计算开销像梯度下降一样低廉，同时又能像牛顿法那样兼顾更多“全局”几何结构？

一种常用策略是使用**动量更新（Momentum Update）**，它通过维护**多个历史梯度的移动平均（Moving Average）**来指导更新：

$$u_{t+1} = \beta u_t + (1 - \beta)\nabla_\theta f(\theta_t)$$

$$\theta_{t+1} = \theta_t - \alpha u_{t+1}$$

其中 $\alpha$ 与之前一样表示步长，$\beta$ 为动量平均系数（Momentum Averaging Parameter）。

- **记法对比注记**：动量更新在文献中常被写成其它等价形式，例如 $u_{t+1} = \beta u_t + \nabla_\theta f(\theta_t)$（或者 $u_{t+1} = \beta u_t + \alpha \nabla_\theta f(\theta_t)$）；但主讲人更偏好上方带 $(1 - \beta)$ 的形式，因为这样可以**使动量项 $u$ 与原始梯度保持相同的数值“尺度（Scale）”**。

---

### Slide 13 · 动量法图示（Illustration of momentum）

![Slide 13：无动量（β=0）与动量法（β=0.7）在二维二次型上的下降轨迹与非下降行为对比](/assets/slides/lec06/slide-13.jpg)

幻灯片对比了在相同步长 $\alpha = 0.35$ 下，无动量梯度下降（左图蓝色，$\beta = 0$）与动量法（右图橙色，$\beta = 0.7$）的表现：

- 动量法**“平滑（Smooths）”了每一步的下降轨迹**（右图曲线绕过高频锯齿直接顺着山谷弯向中心），但同时也可能引入**其他形式的振荡（例如在原点附近因惯性过冲产生螺旋回绕）以及局部的非下降行为（Non-descent Behavior）**——观察右图目标函数曲线可见，在第 $3\text{–}4$ 步与第 $10$ 步附近出现了短暂的平台或微幅回弹；
- 尽管如此，动量法在深度学习的实际训练中依然**非常有效且被广泛使用**。

---

### Slide 14 · 动量项的“无偏修正”（"Unbiasing" momentum terms）

![Slide 14：零初始化动量冷启动偏差及其 1/(1-β^{t+1}) 无偏修正对比实验](/assets/slides/lec06/slide-14.jpg)

由于动量项 $u_t$ 通常按惯例初始化为零（$u_0 = 0$），它在初始若干次迭代中的数值会系统性地小于后期迭代中的量级（例如首步 $u_1 = (1-\beta)\nabla_\theta f(\theta_0)$，幅度被压缩了 $1-\beta$ 倍）。

为了对更新量进行**“无偏化（Unbias）”处理**，使其在所有迭代步中具有相等的期望量级，我们可以采用如下修正更新公式：

$$\theta_{t+1} = \theta_t - \alpha u_{t+1} / \left(1 - \beta^{t+1}\right)$$

即：

$$\theta_{t+1} = \theta_t - \frac{\alpha u_{t+1}}{1 - \beta^{t+1}}$$

**实验图对比（均取 $\alpha = 0.35, \beta = 0.7$）**：
- **左图（橙色，未做无偏修正）**：前两步步幅受零初始化冷启动压制，轨迹起步短促，目标函数下降较缓。
- **右图（绿色，无偏修正 Unbiased）**：首步即恢复全尺度迈进，目标函数在前几步迅速跌至 $2$ 以下，随后在第 $4\text{–}5$ 步出现轻微惯性反弹后平稳收敛至极小值。

---

### Slide 15 · Nesterov 动量（Nesterov Momentum）

![Slide 15：标准动量与 Nesterov 动量公式变换及光滑单调收敛对比](/assets/slides/lec06/slide-15.jpg)

优化领域众多实用技巧中极具代表性的一个是 **Nesterov 动量（或称 Nesterov 加速法，Nesterov Acceleration）**，其核心是在预估的“下一个位置”处计算梯度以更新动量：

$$
\begin{aligned}
u_{t+1} &= \beta u_t + (1 - \beta)\nabla_\theta f(\theta_t) \\
\theta_{t+1} &= \theta_t - \alpha u_{t+1}
\end{aligned}
\quad \Longrightarrow \quad
\begin{aligned}
u_{t+1} &= \beta u_t + (1 - \beta)\nabla_\theta f(\theta_t - \alpha u_t) \\
\theta_{t+1} &= \theta_t - \alpha u_{t+1}
\end{aligned}
$$

（注：幻灯片用红色高亮标出了前瞻偏移项 $-\alpha u_t$。）

- 对于**凸优化（Convex Optimization）**问题，Nesterov 加速具有明确的理论收敛优势（是“好”的加速方法）；对于深度神经网络，它**有时也能起到帮助作用**。
- **实验图对比（均取 $\alpha = 0.35, \beta = 0.7$）**：左侧（橙色）标准动量在接近中心时会弯折过冲；右侧（绿色）Nesterov 动量因为提前在 $\theta_t - \alpha u_t$ 处感知曲率并及时“刹车”，参数轨迹平顺直指 $(0, 0)$，目标函数 $f(\theta)$ 呈单调光滑下降。

---

### Slide 16 · Adam 优化器（Adam）

![Slide 16：结合一阶动量与二阶自适应尺度估计的 Adam 算法公式](/assets/slides/lec06/slide-16.jpg)

在深度神经网络中，不同参数的**梯度尺度（Scale）**往往差异巨大——例如在不同深度的网络层之间、不同类型的层（如线性层、归一化层、嵌入层）之间，梯度量级可能相差数个数量级。

所谓**自适应梯度方法（Adaptive Gradient Methods）**，正是试图在迭代过程中动态估计每个参数维度上的梯度尺度，并据此对梯度更新量进行逐参数重标定（Re-scale）。

深度学习中最广泛使用的自适应梯度算法是 **Adam 算法**，它将**动量（一阶矩）**与**自适应尺度估计（二阶矩）**结合在一起：

$$u_{t+1} = \beta_1 u_t + (1 - \beta_1)\nabla_\theta f(\theta_t)$$

$$v_{t+1} = \beta_2 v_t + (1 - \beta_2)\left(\nabla_\theta f(\theta_t)\right)^2$$

$$\theta_{t+1} = \theta_t - \alpha u_{t+1} / \left(v_{t+1}^{1/2} + \epsilon\right)$$

（其中平方、开方与除法均为逐元素操作，等价于 $\theta_{t+1} = \theta_t - \frac{\alpha u_{t+1}}{v_{t+1}^{1/2} + \epsilon}$。）

幻灯片右侧红色批注特别指出：**“（Common to use unbiased momentum estimated for both terms）”（工程中通常同时对 $u_{t+1}$ 与 $v_{t+1}$ 两项使用无偏动量估计）**，即分别除以 $1 - \beta_1^{t+1}$ 与 $1 - \beta_2^{t+1}$ 后再执行参数更新。

---

### Slide 17 · 关于 Adam 的注记与图示（Notes on / illustration of Adam）

![Slide 17：关于 Adam 优化器的社区讨论与二维二次型收敛轨迹（α=0.6, β1=0.7, β2=0.8）](/assets/slides/lec06/slide-17.jpg)

关于 Adam 的实践评价与实验表现：

- **社区争论与实用性**：“Adam 究竟是不是一个‘好’优化器”在深度学习界引发了无休止的争论，但在实践中它往往开箱即用、表现相当不错（至少看起来如此？）。
- **“平行宇宙”中的其他变体**：完全可能存在某个“平行宇宙”，在那里无数其他变体成为了行业“标准”（例如不做无偏修正？用梯度绝对值的平均代替梯度平方的平均？加入类似 Nesterov 的加速机制？），但 Adam 已经过长期充分的超参数调优打磨，**很难被单一替代方案一致击败（hard to uniformly beat）**。
- **图示说明（$\alpha = 0.6, \beta_1 = 0.7, \beta_2 = 0.8$）**：在二维二次型上，由于 $v_{t+1}^{1/2}$ 自动平衡了 $\theta_1$ 与 $\theta_2$ 两个方向上的梯度尺度，绿色轨迹几乎沿着一条直线稳健切向原点 $(0, 0)$，目标函数 $f(\theta)$ 在约 $12$ 步内平滑收敛至零。

---

### Slide 18 · 随机变体（Stochastic variants）

![Slide 18：从全批量经验风险最小化到基于小批量的无偏随机梯度估计](/assets/slides/lec06/slide-18.jpg)

前面展示的所有优化示例都假设对参数执行**全批量（Batch）更新**；然而在深度学习实践中，**唯一最重要的优化决策是使用这些算法的随机变体（Stochastic Variants）**。

回顾我们的机器学习优化问题：

$$\underset{\theta}{\text{minimize}}\; \frac{1}{m}\sum_{i=1}^m \ell\left(h_\theta(x^{(i)}), y^{(i)}\right)$$

该目标函数本质上是在数据集各样本损失上的**经验期望（Empirical Expectation）**。

因此，我们只需在一小部分样本子集——称为**小批量（Minibatch）**——上计算损失的梯度，即可获得真实全梯度一个**带噪声（但无偏，Unbiased）的估计**。

---

### Slide 19 · 随机梯度下降（Stochastic Gradient Descent）

![Slide 19：小批量 SGD 公式及同等算力预算下全批量 GD 与 SGD 的收敛对比](/assets/slides/lec06/slide-19.jpg)

这就将我们带回到**随机梯度下降（SGD）**算法——在各个小批量 $B \subset \{1, \dots, m\}$ 上重复执行更新：

$$\theta_{t+1} = \theta_t - \frac{\alpha}{B}\sum_{i \in B} \nabla_\theta \ell\left(h(x^{(i)}), y^{(i)}\right)$$

（注：幻灯片原文将批量大小 $|B|$ 简记为分母 $B$，且将模型输出 $h_\theta(x^{(i)})$ 简写为 $h(x^{(i)})$。）

**核心算力权衡**：与其花费巨大计算代价走极少数几次昂贵且无噪声的全批量步，不如以相同成本走**大量（Many）**廉价、带噪声的小批量步——后者最终在**单位算力性能（Performance per Compute）**上远胜前者。

**实验对比图（红色圆圈标出了等价总计算量对应的位置）**：
- **左图（蓝色，全批量 GD，$\alpha = 0.35$）**：在同等总算力预算下仅完成了约 $2$ 步更新，轨迹刚刚跨出两步，目标函数值仍高悬在 $10$ 附近。
- **右图（橙色，小批量 SGD，$\alpha = 0.1$）**：在同等算力下已迭代完整整 $30$ 步；虽然轨迹在参数空间中有明显随机抖动、目标函数曲线也在局部存在震荡起伏，但已深入逼近原点 $(0, 0)$，目标函数降至接近 $0$。

---

### Slide 20 · 优化部分最重要的收获（The most important takeaways）

![Slide 20：关于深度网络优化的三条核心经验总结](/assets/slides/lec06/slide-20.jpg)

关于前面介绍的所有优化方法，请务必牢记以下三条最重要的结论：

1. **全员仅以随机形式使用**：截至目前你所看到的所有优化方法，在实践中**都只以它们的随机（Stochastic）形式使用**。
2. **简单凸问题直觉的局限性**：通过观察简单（凸、二次）优化问题所能获得的关于这些优化算法的有效直觉是**有限的**。
3. **持续实验以建立真知**：你必须**不断开展实验**，才能真正建立关于这些优化方法如何实际作用于不同类型深度网络的理解与直觉。

---

## 三、权重初始化（Slides 21–25）

### Slide 21 · 课程大纲：进入第三部分（初始化）

![Slide 21：大纲高亮“初始化”部分](/assets/slides/lec06/slide-21.jpg)

幻灯片高亮第三板块 **Initialization（初始化）**，探讨如何为深层神经网络设置合理的初始参数尺度，以确保前向信号与反向梯度在深层网络中都能稳定传播。

---

### Slide 22 · 权重初始化与全零初始化陷阱（Initialization of weights）

![Slide 22：全零初始化导致梯度恒零与陷入极差局部极值的推导](/assets/slides/lec06/slide-22.jpg)

回顾我们通过随机梯度下降迭代优化参数的过程，例如对权重矩阵 $W_i$ 执行：

$$W_i := W_i - \alpha \nabla_{W_i} \ell\left(h_\theta(X), y\right)$$

那么，我们该如何选择 $W_i$ 与 $b_i$ 的**初始值**呢？（也许全部初始化为零就行？）

回顾第 3 讲推导的手工反向传播前向与反向递推公式（暂略偏置项）：

$$Z_{i+1} = \sigma_i(Z_i W_i)$$

$$G_i = \left(G_{i+1} \circ \sigma_i'(Z_i W_i)\right) W_i^T$$

其中 $G_i = \nabla_{Z_i} \ell$，$\circ$ 表示逐元素乘积。由此可见：
- 若某层权重 $W_i = 0$，则反向传播到该层及所有更浅层的梯度伴随量全部归零：$G_j = 0$（对所有 $j \le i$），进而推出 $\nabla_{W_i} \ell(h_\theta(X), y) = 0$（具体而言，对于任意满足全零权重或 $W_i=0$ 且 $Z_i=0$ 情形，参数梯度恒为零）；
- 换言之，$W_i = 0$ 是目标函数的一个**（极其糟糕的）局部极值点 / 驻点（a very bad local optimum）**，基于梯度的优化器一旦从此处出发将完全无法学到任何特征。

---

### Slide 23 · 核心洞见 #1：权重并不会移动“那么远”（Key idea #1: Weights don't move "that much"）

![Slide 23：核心洞见 #1——神经网络权重往往停留在比人们想象更靠近初始点的地方](/assets/slides/lec06/slide-23.jpg)

人们脑海中或许会有这样一种直觉图景：无论从哪里初始化，神经网络的参数最终都会收敛到某个彼此相似的区域。

**但事实并非如此**：在训练完成后，权重往往**停留在距离自身初始点很近的位置**，远比距离从不同随机初始化出发优化得到的“最终点”要近得多。（注：原幻灯片第二句末尾在 `from different` 处截断，完整语义即 `from different initializations`。）

**最终结论**：**初始化至关重要**……我们将在下一讲进一步看到它在工程实践中的更多具体体现。

---

### Slide 24 · 核心洞见 #2：初始化方差的选择至关重要（Key idea #2: Choice of initialization matters）

![Slide 24：50 层 ReLU 网络在 MNIST 上不同高斯初始化方差的前向激活范数与反向梯度范数对比](/assets/slides/lec06/slide-24.jpg)

既然不能全零初始化，我们就尝试“随机”初始化权重，例如采样自零均值各向同性高斯分布：

$$W_i \sim \mathcal{N}(0, \sigma^2 I)$$

此时，方差超参数 $\sigma^2$ 的选择会直接影响两个（相互关联的）核心物理量：
1. **前向激活值的范数**：$\|Z_i\|$；
2. **反向梯度的范数**：$\|\nabla_{W_i} \ell(h_\theta(X), y)\|$。

幻灯片右侧红色批注给出了实验设定：**在 MNIST 数据集上，构建一个每层 $n = 100$ 个隐藏单元、深度为 $50$ 层、采用 ReLU 非线性激活函数的全连接网络**，分别对比三种方差设定（横轴为层数 $\text{Layer} \in [0, 50]$，纵轴均为对数坐标）：

- **$\sigma^2 = 1/n$（蓝色曲线）**：前向激活范数随网络深度呈指数级衰减（从约 $10^2$ 跌落至第 $50$ 层的不足 $10^{-2}$）；反向梯度范数更是在全部 $50$ 层间整体坍缩至 $\sim 10^{-8}$，导致梯度消失、难以更新。
- **$\sigma^2 = 2/n$（橙色曲线）**：前向激活范数跨越全部 $50$ 层始终稳定保持在数十（$\sim 30\text{–}40$）的恒定水平；各层梯度范数也平稳维持在 $\sim 10^0$ 的理想量级。
- **$\sigma^2 = 3/n$（绿色曲线）**：前向激活范数随层数呈指数级爆炸（飙升至超过 $10^3\text{–}10^4$）；各层梯度范数同步爆炸至 $\sim 10^4\text{–}10^5$，极易触发数值溢出与训练发散。

---

### Slide 25 · 这些现象的数学成因（What causes these effects?）

![Slide 25：独立高斯乘积和的方差传播推导与 Kaiming 正态初始化（2/n）的由来](/assets/slides/lec06/slide-25.jpg)

为什么恰好是 $\sigma^2 = 2/n$ 能让 $50$ 层 ReLU 网络保持方差守恒？我们可以通过基础概率论直观推导出背后的成因。

考虑相互独立的随机变量 $x_i \sim \mathcal{N}(0, 1)$ 与 $w_i \sim \mathcal{N}\left(0, \frac{1}{n}\right)$（$i = 1, \dots, n$），则每一对乘积的期望与方差分别为：

$$\mathbf{E}[x_i w_i] = \mathbf{E}[x_i]\mathbf{E}[w_i] = 0, \qquad \mathbf{Var}[x_i w_i] = \mathbf{Var}[x_i]\mathbf{Var}[w_i] = \frac{1}{n}$$

将这 $n$ 项独立同分布的乘积求和构成内积 $w^T x = \sum_{i=1}^n x_i w_i$，可得：

$$\mathbf{E}[w^T x] = 0, \qquad \mathbf{Var}[w^T x] = 1$$

（由中心极限定理 Central Limit Theorem 可知，当 $n$ 较大时，$w^T x \to \mathcal{N}(0, 1)$。）

因此，非正式地讲：
- **线性激活情形**：如果网络使用线性激活函数，且当前层激活满足 $z_i \sim \mathcal{N}(0, I)$、权重按 $W_i \sim \mathcal{N}\left(0, \frac{1}{n}I\right)$ 初始化，那么下一层输出 $z_{i+1} = W_i^T z_i$ 仍近似服从 $\mathcal{N}(0, I)$，信号方差在逐层传播中得以保持。
- **ReLU 非线性情形（Kaiming 正态初始化）**：如果网络使用 ReLU 非线性激活函数，对称分布的输入 $z_i$ 中大约会有“一半（half）”的分量被 ReLU 截断置零，使输出能量（二阶矩）减半。为了在经过 ReLU 后依然获得与输入相同的最终方差，我们需要将权重 $W_i$ 的方差扩大为线性情形的**两倍**，即：

$$W_i \sim \mathcal{N}\left(0, \frac{2}{n}I\right)$$

这正是深度学习中最经典的 **Kaiming 正态初始化（Kaiming Normal Initialization，亦称 He 初始化）**，也解释了 Slide 24 中唯有 $\sigma^2 = 2/n$ 能在 $50$ 层深度上使激活范数与梯度范数双双保持稳定的原因。

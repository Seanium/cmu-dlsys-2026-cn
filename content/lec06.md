CMU 10-414 / 10-714《Deep Learning Systems: Algorithms and Implementation》第 6 讲由 Tim Dettmers 主讲（与 Tianqi Chen 联合授课）。继自动微分的基础原理与实现之后，本讲回归标准深度神经网络的训练核心，依次覆盖**全连接网络**、**优化算法**与**权重初始化**三个相互耦合的主题。

---

## 课程导入与大纲（Slides 1–3）

### Slide 01 · 课程标题页

![Slide 01：Deep Learning Systems 第 6 讲封面——全连接网络、优化与初始化](/assets/slides/lec06/slide-01.jpg)

- **课程名称**：Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Fully connected networks, optimization, initialization（全连接网络、优化、初始化）
- **授课教师**：Tim Dettmers（本讲主讲）与 Tianqi Chen（陈天奇）
- **所属机构**：Carnegie Mellon University（卡内基梅隆大学）

---

### Slide 02 · 课程大纲（Outline）

![Slide 02：第 6 讲三大核心主题大纲](/assets/slides/lec06/slide-02.jpg)

本讲大纲包含三个依次递进的主题：

1. **全连接网络**（Fully connected networks）
2. **优化**（Optimization）
3. **初始化**（Initialization）

---

### Slide 03 · 课程大纲：全连接网络

![Slide 03：大纲高亮第一部分“全连接网络”](/assets/slides/lec06/slide-03.jpg)

大纲中 **Fully connected networks**（全连接网络）高亮显示，其余两项（Optimization、Initialization）置灰，标志本讲首先从标准全连接网络的形式化定义与张量批处理规则切入。

---

## 一、全连接网络（Slides 4–6）

### Slide 04 · 全连接网络（Fully connected networks）

![Slide 04：带显式偏置项的 L 层全连接网络（MLP）迭代定义](/assets/slides/lec06/slide-04.jpg)

在完成了自动微分（Automatic Differentiation）的基础内容后，现在可以回到深度神经网络的“标准”形式。

一个带有显式偏置项的 $L$ 层**全连接网络**（fully connected network），亦称**多层感知机**（multi-layer perceptron, MLP），由如下迭代关系定义：

$$z_{i+1} = \sigma_i\left(W_i^T z_i + b_i\right), \qquad i = 1, \dots, L$$

$$h_\theta(x) \equiv z_{L+1}$$

$$z_1 \equiv x$$

其中：

- 模型参数为 $\theta = \{W_{1:L}, b_{1:L}\}$；
- $\sigma_i(x)$ 是第 $i$ 层的非线性激活函数（nonlinear activation）；
- 通常在最后一层取恒等映射，即 $\sigma_L(x) = x$。

---

### Slide 05 · 矩阵形式与广播机制的微妙之处（Matrix form and broadcasting subtleties）

![Slide 05：全连接网络的批处理矩阵形式与零拷贝广播机制](/assets/slides/lec06/slide-05.jpg)

考虑上述迭代关系的矩阵形式（幻灯片以红色高亮标出 $\mathbf{1}b_i^T$）：

$$Z_{i+1} = \sigma_i\left(Z_i W_i + \mathbf{1} b_i^T\right)$$

这里需要注意一个微妙之处：为了在数学上把矩阵形式写严格，计算 $Z_{i+1} \in \mathbb{R}^{m \times n}$ 的更新时，必须显式构造出矩阵 $\mathbf{1} b_i^T \in \mathbb{R}^{m \times n}$（其中 $\mathbf{1} \in \mathbb{R}^m$ 为全 $1$ 列向量，用于将偏置行向量 $b_i^T$ 沿批样本维度复制 $m$ 行）。

但在实际系统中，我们**并不会真的构造这些矩阵**，而是通过**广播**（broadcasting）来执行该运算：

- **示例**：对于一个 $n \times 1$ 的向量（或更高阶张量），广播将其视作一个 $n \times p$ 的矩阵，把同一列重复 $p$ 次；
- **非正式简写**：在推导与表达中，我们可以（非正式地）将迭代直接简写为（幻灯片以红色高亮标出 $b_i^T$）：

$$Z_{i+1} = \sigma_i\left(Z_i W_i + b_i^T\right)$$

- **零拷贝特性**：广播**不会复制任何数据**（底层实现细节将在后续讲次中展开介绍）。

---

### Slide 06 · 全连接网络的关键问题（Key questions for fully connected networks）

![Slide 06：训练全连接及任意深度网络必须解决的四个相互关联问题](/assets/slides/lec06/slide-06.jpg)

为了真正把一个全连接网络（或任意深度网络）训练起来，我们需要回答一系列关键问题：

- 如何选择网络的宽度（width）与深度（depth）？
- 如何实际优化目标函数？（“SGD”是随口就能给出的答案，但并非实践中最常用的算法。）
- 如何初始化网络的权重（weights）？
- 如何确保网络在多轮优化迭代过程中能够持续、容易地训练？

幻灯片右侧红色花括号将上述四个问题括在一起并标注：**所有这些问题彼此关联、相互影响**（All related questions that affect each other）。

对于这些问题，学界与工程界（至今）依然没有确定无疑的标准答案；在深度学习中，它们最终往往取决于具体问题（problem-specific），但本讲及后续课程将系统梳理其中的核心基本原理。

---

## 二、优化算法（Slides 7–20）

### Slide 07 · 课程大纲：优化

![Slide 07：大纲高亮第二部分“优化”](/assets/slides/lec06/slide-07.jpg)

大纲中 **Optimization**（优化）高亮显示，其余两项（Fully connected networks、Initialization）置灰，进入本讲第二部分，系统梳理从经典梯度下降、牛顿法到动量法、Adam 及小批量随机优化算法。

---

### Slide 08 · 梯度下降（Gradient descent）

![Slide 08：一般目标函数的梯度下降迭代公式与局部最速下降特性](/assets/slides/lec06/slide-08.jpg)

重新审视此前介绍过的一般梯度下降更新公式——这次针对任意一般函数 $f$，并显式写出迭代步数下标 $t$：

$$\theta_{t+1} = \theta_t - \alpha \nabla_\theta f(\theta_t)$$

其中：

- $\alpha > 0$ 是步长（step size），即学习率（learning rate）；
- $\nabla_\theta f(\theta_t)$ 是在当前参数 $\theta_t$ 处求得的梯度。

梯度下降在局部（locally）沿着“最速下降方向”（steepest descent direction，按 $\ell_2$ 范数定义，稍后将展开讨论）前进，但在更大的时间尺度上可能会出现振荡。

---

### Slide 09 · 梯度下降图示（Illustration of gradient descent）

![Slide 09：二维正定二次函数上不同步长（α=0.35 与 α=0.1）的梯度下降轨迹与目标值收敛对比](/assets/slides/lec06/slide-09.jpg)

对于二维参数 $\theta \in \mathbb{R}^2$，考虑二次函数：

$$f(\theta) = \frac{1}{2}\theta^T P \theta + q^T \theta$$

其中 $P$ 为正定矩阵（positive definite，所有特征值均为正），因此等高线是一组倾斜的椭圆。

下方四张子图展示了从初始点 $(4, -4)$ 出发、采用不同步长 $\alpha$ 时梯度下降的表现（左、右两组各包含 $(\theta_1, \theta_2)$ 平面上的等高线优化轨迹图，以及横轴为迭代次数 $\text{Iteration} \in [0, 30]$、纵轴为目标值 $\text{Objective } f(\theta)$ 的收敛曲线）：

| 步长设定 | $(\theta_1, \theta_2)$ 参数空间轨迹 | 目标函数 $f(\theta)$ 收敛曲线 |
| :--- | :--- | :--- |
| **左图（蓝色，$\alpha = 0.35$）** | 步长较大，在窄山谷两侧（高曲率短轴方向）剧烈“之字形”来回振荡，但沿长轴向原点 $(0, 0)$ 推进迅速 | 前 $10$ 步内从约 $18$ 迅速降至接近 $0$，随后平稳收束 |
| **右图（橙色，$\alpha = 0.1$）** | 步长较小，轨迹平滑无振荡，迅速落入山谷底部后沿低曲率长轴缓慢蠕动 | 下降速度显著偏慢，至第 $30$ 步时仍未完全收敛至 $0$ |

---

### Slide 10 · 牛顿法（Newton's Method）

![Slide 10：使用 Hessian 矩阵逆缩放梯度的牛顿法公式与二阶泰勒近似解释](/assets/slides/lec06/slide-10.jpg)

将更多“全局”（global）结构引入优化方法的一种途径是**牛顿法**（Newton's method），它按 **Hessian 矩阵**（二阶导数矩阵）的逆来对梯度进行缩放：

$$\theta_{t+1} = \theta_t - \alpha \left(\nabla_\theta^2 f(\theta_t)\right)^{-1} \nabla_\theta f(\theta_t)$$

其中 $\nabla_\theta^2 f(\theta_t)$ 是 **Hessian 矩阵**，即包含所有二阶偏导数的 $n \times n$ 矩阵。

- **二次近似等价性**：牛顿法等价于在当前点处用二阶泰勒展开（second-order Taylor expansion）将目标函数近似为二次函数，再直接求解该二次近似模型的最优解。
- **完整步长与阻尼牛顿法**：当 $\alpha = 1$ 时称为完整牛顿步（full step）；取其它步长时则称为**阻尼牛顿法**（damped Newton method）。

---

### Slide 11 · 牛顿法图示（Illustration of Newton's method）

![Slide 11：阻尼牛顿法（α=0.5）的直线收敛轨迹及在深度学习中的两大局限](/assets/slides/lec06/slide-11.jpg)

当取 $\alpha = 1$ 时，牛顿法仅需**一步**即可将二次函数优化至最优解（注：原幻灯片写作 `will \alpha = 1`，系 `with \alpha = 1` 之笔误）。

右侧两张图展示了**阻尼牛顿法**（$\alpha = 0.5$，蓝色）在前述同一二维正定二次函数上的运行结果：参数轨迹从 $(4, -4)$ 出发，沿一条毫无振荡的直线直指椭圆中心 $(0, 0)$（每步将剩余距离折半），目标函数 $f(\theta)$ 在约 $5$ 步内即平滑降至接近 $0$。

尽管如此，牛顿法在深度学习中**并没有太多实际相关性**，原因有两点：

1. **无法高效求解牛顿步**：即便借助自动微分，我们也无法在神经网络上高效求解牛顿步（尽管存在一些用于近似求解牛顿步的技巧）。
2. **非凸问题下方向合理性存疑**：对于非凸优化问题（non-convex optimization），我们甚至非常不确定自己**是否真的想要**沿牛顿方向更新。

---

### Slide 12 · 动量法（Momentum）

![Slide 12：维护历史梯度指数移动平均的动量更新公式与尺度注记](/assets/slides/lec06/slide-12.jpg)

自然会产生一个问题：能否找到某种“折中方案”（middle grounds），计算代价像梯度下降一样简单，却又能像牛顿法那样纳入更多“全局”几何结构？

一种常用策略是使用**动量更新**（momentum update），它结合了**多个**历史梯度的移动平均（moving average）：

$$u_{t+1} = \beta u_t + (1 - \beta)\nabla_\theta f(\theta_t)$$

$$\theta_{t+1} = \theta_t - \alpha u_{t+1}$$

其中 $\alpha$ 同前为步长，$\beta$ 为动量平均参数（momentum averaging parameter）。

- **注记**：动量更新在文献中常写成其它等价形式，例如 $u_{t+1} = \beta u_t + \nabla_\theta f(\theta_t)$ 或 $u_{t+1} = \beta u_t + \alpha \nabla_\theta f(\theta_t)$，但主讲人更偏好上方带 $(1 - \beta)$ 系数的写法，以使动量项 $u$ 与梯度保持相同的数值“尺度”（scale）。

---

### Slide 13 · 动量法图示（Illustration of momentum）

![Slide 13：无动量（β=0）与动量法（β=0.7）的轨迹平滑效果与非下降行为对比](/assets/slides/lec06/slide-13.jpg)

动量法会“平滑”（smooths）各次下降步，但同时也会引入其他形式的振荡（oscillation）以及非下降行为（non-descent behavior）。不过，它在深度网络的实际训练中依然非常有用。

下方四张子图对比了相同步长 $\alpha = 0.35$ 下 $\beta = 0$ 与 $\beta = 0.7$ 的效果：

- **左组（蓝色，$\alpha = 0.35, \beta = 0$）**：退化为普通梯度下降，轨迹沿椭圆短轴剧烈锯齿振荡，但目标函数 $f(\theta)$ 单调快速下降，约在第 $10$ 步接近 $0$。
- **右组（橙色，$\alpha = 0.35, \beta = 0.7$）**：高频锯齿消失，轨迹先向下切入山谷再顺着谷底平稳左拐；但在接近原点 $(0, 0)$ 时因动量惯性略微过冲到左上象限并盘旋回折，对应目标函数曲线在第 $3\text{–}4$ 步出现明显折角平台，在第 $10\text{–}12$ 步附近更是出现小幅上升（非下降行为）后才最终收敛至 $0$。

---

### Slide 14 · 动量项的“无偏化”修正（"Unbiasing" momentum terms）

![Slide 14：零初始化动量项偏差及 1/(1-β^{t+1}) 无偏修正对比实验](/assets/slides/lec06/slide-14.jpg)

动量项 $u_t$ 通常按惯例初始化为零（$u_0 = 0$），因此它在初始若干次迭代中的幅值会小于后期迭代中的幅值。

为了对更新量进行“无偏化”（unbias）修正，使其在所有迭代步上具有相等的期望量级，可以使用如下更新公式：

$$\theta_{t+1} = \theta_t - \alpha u_{t+1} / \left(1 - \beta^{t+1}\right)$$

下方四张子图在 $\alpha = 0.35, \beta = 0.7$ 下对比了修正前后的表现：

- **左组（橙色，未修正）**：前两步因 $u_0 = 0$ 导致有效步幅偏小，轨迹从 $(4, -4)$ 起步短促，目标函数前几步下降相对缓和。
- **右组（绿色，unbiased 无偏修正）**：首步即恢复全尺度迈进，直接大幅跨向山谷；目标函数在前 $3\text{–}4$ 步迅速跌落至 $2$ 以下，随后在第 $4\text{–}6$ 步与第 $9$ 步附近出现轻微惯性回弹，最终紧凑收敛于原点 $(0, 0)$。

---

### Slide 15 · Nesterov 动量（Nesterov Momentum）

![Slide 15：标准动量到 Nesterov 动量的公式变换与收敛曲线对比](/assets/slides/lec06/slide-15.jpg)

在众多实用技巧中，一个颇具代表性的思路是 **Nesterov 动量**（亦称 **Nesterov 加速法**，Nesterov acceleration），它在预估的“下一个位置”处计算梯度来更新动量（幻灯片以红色高亮标出前瞻项 $-\alpha u_t$）：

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

对于凸优化（convex optimization）而言，这是一项有明确理论收益的“好”方法；对于深度网络，它（有时）也会带来帮助。

下方四张子图对比了 $\alpha = 0.35, \beta = 0.7$ 下的标准动量与 Nesterov 动量：

- **左组（橙色，标准动量）**：在谷底前行并在原点附近轻微过冲，目标函数曲线出现折角和局部微幅回弹。
- **右组（绿色，Nesterov）**：由于提前在 $\theta_t - \alpha u_t$ 处评估梯度，轨迹顺滑切入山谷并径直收束至 $(0, 0)$，几乎无过冲；目标函数 $f(\theta)$ 全程单调光滑下降，约在第 $10$ 步即降至 $0$。

---

### Slide 16 · Adam 优化器（Adam）

![Slide 16：结合一阶动量与自适应二阶尺度估计的 Adam 算法更新公式](/assets/slides/lec06/slide-16.jpg)

不同参数的梯度**尺度**（scale）可能相差极大——例如在深度网络的不同层之间、不同类型层之间尤为明显。

所谓**自适应梯度**（adaptive gradient）方法，试图在迭代过程中动态估计这一梯度尺度，并据此对梯度更新量进行重新缩放（re-scale）。

深度学习中最广泛使用的自适应梯度方法是 **Adam 算法**，它将动量与自适应尺度估计结合在一起：

$$u_{t+1} = \beta_1 u_t + (1 - \beta_1)\nabla_\theta f(\theta_t)$$

$$v_{t+1} = \beta_2 v_t + (1 - \beta_2)\left(\nabla_\theta f(\theta_t)\right)^2$$

$$\theta_{t+1} = \theta_t - \alpha u_{t+1} / \left(v_{t+1}^{1/2} + \epsilon\right)$$

（其中平方、开方与除法均按逐元素进行。）

幻灯片右侧红色批注指出：**实践中通常同时对两项使用无偏动量估计**（Common to use unbiased momentum estimated for both terms），即在更新参数前分别将 $u_{t+1}$ 除以 $1 - \beta_1^{t+1}$、将 $v_{t+1}$ 除以 $1 - \beta_2^{t+1}$。

---

### Slide 17 · 关于 Adam 的注记与图示（Notes on / illustration of Adam）

![Slide 17：关于 Adam 优化器的社区讨论与二维二次型轨迹图示（α=0.6, β1=0.7, β2=0.8）](/assets/slides/lec06/slide-17.jpg)

- **实践表现与社区争论**：Adam 究竟是不是一个“好”优化器，在深度学习领域引发了无休止的争论，但它在实践中往往表现得相当不错（或许吧？）。
- **其他可能成为“标准”的变体**：在无数个“平行宇宙”中，完全可能有其他各种变体成为行业“标准”（例如不做无偏修正？用梯度绝对值的平均代替平方平均？引入类似 Nesterov 的加速？），但 Adam 已经过长期充分调优，**很难被单一替代方案一致击败**（hard to uniformly beat）。

下方两张子图展示了 Adam（绿色，$\alpha = 0.6, \beta_1 = 0.7, \beta_2 = 0.8$）在二维二次函数上的表现：

- **左图（等高线轨迹）**：从 $(4, -4)$ 起步微调后，逐维自适应缩放使步长在两个坐标方向上趋于均衡，轨迹几乎沿一条笔直对角线步幅均匀地迈向原点 $(0, 0)$，几乎无过冲。
- **右图（目标函数曲线）**：$f(\theta)$ 光滑单调下降，在约第 $12\text{–}13$ 步平稳收敛至 $0$。

---

### Slide 18 · 随机变体（Stochastic variants）

![Slide 18：从全批量经验期望最小化到基于小批量的无偏随机梯度估计](/assets/slides/lec06/slide-18.jpg)

前面所有的示例都假设对参数执行**全批量**（batch）更新，但在优化决策中**唯一最重要的选择**是使用这些算法的**随机**（stochastic）变体。

回顾我们的机器学习优化问题：

$$\underset{\theta}{\text{minimize}}\; \frac{1}{m}\sum_{i=1}^m \ell\left(h_\theta(x^{(i)}), y^{(i)}\right)$$

该目标函数本质上是在所有样本损失上最小化一个经验**期望**（expectation）。

因此，我们只需在数据集的一个小子集——称为**小批量**（minibatch）——上计算损失的梯度，就能得到真实全梯度的一个带噪声（但**无偏**，unbiased）的估计。

---

### Slide 19 · 随机梯度下降（Stochastic Gradient Descent）

![Slide 19：小批量 SGD 公式及同等算力预算下全批量 GD 与 SGD 的收敛对比](/assets/slides/lec06/slide-19.jpg)

由此我们再次回到 **SGD 算法**——在各个小批量 $B \subset \{1, \dots, m\}$ 上重复执行如下更新：

$$\theta_{t+1} = \theta_t - \frac{\alpha}{B}\sum_{i \in B} \nabla_\theta \ell\left(h(x^{(i)}), y^{(i)}\right)$$

（注：原幻灯片在分母中以 $B$ 简记批大小 $|B|$，并将 $h_\theta(x^{(i)})$ 简写为 $h(x^{(i)})$。）

与其花费高昂代价走极少数几次昂贵且无噪声的全批量步，不如走**大量**（many）廉价且带噪声的小批量步，后者最终在**单位算力性能**（performance per compute）上要强得多（注：原幻灯片写作 `much strong`，实为 `much stronger`）。

下方四张子图用**红色圆圈**标出了相同总计算量预算下的进展位置：

- **左组（蓝色，全批量 GD，$\alpha = 0.35$）**：在同等总算力下仅完成约 $2$ 步更新（红圈位于第 $2$ 步附近），参数仍停留在 $(4, -0.5)$ 一带，目标函数 $f(\theta)$ 仍高达约 $10$。
- **右组（橙色，小批量 SGD，$\alpha = 0.1$）**：在同等算力下已迭代完所有 $30$ 步（红圈位于第 $30$ 步）；尽管 $(\theta_1, \theta_2)$ 轨迹随机抖动、$f(\theta)$ 曲线在第 $11\text{–}13$ 步附近还出现局部反弹，但参数已稳步抵达原点 $(0, 0)$ 附近，目标函数降至接近 $0$。

---

### Slide 20 · 最重要的核心结论（The most important takeaways）

![Slide 20：深度网络优化部分的三条核心结论](/assets/slides/lec06/slide-20.jpg)

关于优化算法，最核心的三条结论如下：

1. 到目前为止所展示的**所有**优化方法，在实践中**都仅**以它们的随机（stochastic）形式使用。
2. 通过观察简单（凸、二次）优化问题所能获得的关于这些优化方法的有效直觉是有限的。
3. 你必须持续不断地做实验，才能真正建立起关于这些方法如何实际作用于不同类型深度网络的理解与直觉。

---

## 三、权重初始化（Slides 21–25）

### Slide 21 · 课程大纲：初始化

![Slide 21：大纲高亮第三部分“初始化”](/assets/slides/lec06/slide-21.jpg)

大纲中 **Initialization**（初始化）高亮显示，其余两项（Fully connected networks、Optimization）置灰，进入本讲第三部分，分析权重初始值如何决定深层网络的前向激活尺度、反向梯度尺度与可训练性。

---

### Slide 22 · 权重初始化（Initialization of weights）

![Slide 22：全零初始化导致梯度恒零与陷入极差局部极值的反向传播推导](/assets/slides/lec06/slide-22.jpg)

回顾我们通过随机梯度下降迭代优化参数的过程，例如对权重 $W_i$ 执行：

$$W_i := W_i - \alpha \nabla_{W_i} \ell\left(h_\theta(X), y\right)$$

那么，我们该如何选择 $W_i$ 与 $b_i$ 的**初始**（initial）值呢？（也许直接全部初始化为零？）

回顾此前推导的手工反向传播前向与反向递推公式（暂不含偏置项）：

$$Z_{i+1} = \sigma_i(Z_i W_i)$$

$$G_i = \left(G_{i+1} \circ \sigma_i'(Z_i W_i)\right) W_i^T$$

由此可以得到两条直接推论：

- 若 $W_i = 0$，则对所有 $j \le i$ 均有 $G_j = 0$，进而推出 $\nabla_{W_i} \ell(h_\theta(X), y) = 0$（具体而言，反向伴随量 $G_j$ 对所有 $j \le i$ 归零，且全零初始化下各隐层输入与权重梯度均坍缩为零）；
- 也就是说，$W_i = 0$ 是目标函数的一个（极其糟糕的）**局部最优解**（local optimum）。

---

### Slide 23 · 核心洞见 #1：权重并不会移动“那么远”（Key idea #1: Weights don't move "that much"）

![Slide 23：核心洞见 #1——神经网络权重往往比想象中更接近其初始值](/assets/slides/lec06/slide-23.jpg)

很多人脑海中可能会有这样一幅图景：无论从哪里初始化，神经网络的参数最终都会收敛到某个彼此相近的参数区域。

**事实并非如此**……训练后的权重往往停留在距离自身初始值近得多的位置，远比距离从不同初始值出发优化得到的“最终”点要近得多。（注：原幻灯片第二句末尾截断于 `from different`，完整语义即 `from different initializations`。）

**最终结果**：初始化至关重要……我们将在下一讲中看到其中一些具体的实践方面。

---

### Slide 24 · 核心洞见 #2：初始化的选择至关重要（Key idea #2: Choice of initialization matters）

![Slide 24：50 层 ReLU 网络在 MNIST 上三种高斯初始化方差的前向激活范数与反向梯度范数对比](/assets/slides/lec06/slide-24.jpg)

既然不能全零初始化，那不妨“随机”初始化权重，例如采样自高斯分布：

$$W_i \sim \mathcal{N}(0, \sigma^2 I)$$

方差 $\sigma^2$ 的选择会影响两个（相互关联的）核心量：

1. 前向激活 $Z_i$ 的范数；
2. 梯度 $\nabla_{W_i} \ell(h_\theta(X), y)$ 的范数。

幻灯片右侧红色标注给出了下方实验的配置：**在 MNIST 数据集上，构建每层 $n = 100$ 个隐藏单元、深度为 $50$、使用 ReLU 非线性激活的网络**（Illustration on MNIST with $n = 100$ hidden units, depth $50$, ReLU nonlinearities）。

下方两张对数纵坐标图（横轴均为层数 $\text{Layer} \in [0, 50]$）分别对比了三种方差设定下的前向激活范数（左图 `Activation norm`）与反向梯度范数（右图 `Gradient norm`）：

| 初始化方差 | 左图：前向激活范数 $\lVert Z_i \rVert$ | 右图：反向梯度范数 $\lVert \nabla_{W_i} \ell \rVert$ |
| :--- | :--- | :--- |
| **蓝色（$\sigma^2 = 1/n$）** | 随层数呈指数级衰减，从首层约 $10^2$ 跌至第 $50$ 层的不足 $10^{-2}$ | 跨越全部 $50$ 层整体坍缩至约 $10^{-8}$（梯度消失） |
| **橙色（$\sigma^2 = 2/n$）** | 跨越全部 $50$ 层始终稳定保持在 $10^1\text{–}10^2$ 之间的恒定水平（约 $30\text{–}50$） | 在全部 $50$ 层间平稳维持在约 $10^0$ 的理想量级 |
| **绿色（$\sigma^2 = 3/n$）** | 随层数呈指数级增长，从首层约 $10^2$ 飙升至第 $50$ 层远超 $10^3$（逼近 $10^4$） | 跨越全部 $50$ 层整体爆炸至约 $10^4\text{–}10^5$（梯度爆炸） |

---

### Slide 25 · 这些现象是由什么引起的？（What causes these effects?）

![Slide 25：独立随机变量乘积和的方差传播推导与 Kaiming 正态初始化的成因](/assets/slides/lec06/slide-25.jpg)

考虑相互独立的随机变量 $x \sim \mathcal{N}(0, 1)$ 与 $w \sim \mathcal{N}\left(0, \frac{1}{n}\right)$（各分量 $x_i, w_i$ 独立同分布），则逐分量乘积的期望与方差分别为：

$$\mathbf{E}[x_i w_i] = \mathbf{E}[x_i]\mathbf{E}[w_i] = 0, \qquad \mathbf{Var}[x_i w_i] = \mathbf{Var}[x_i]\mathbf{Var}[w_i] = 1/n$$

因此，对于 $n$ 维内积 $w^T x = \sum_{i=1}^n x_i w_i$，有：

$$\mathbf{E}[w^T x] = 0, \qquad \mathbf{Var}[w^T x] = 1$$

（由中心极限定理 central limit theorem 可知，$w^T x \to \mathcal{N}(0, 1)$。）

由此非正式地讲：

- **线性激活情形**：如果网络使用线性激活函数，且满足 $z_i \sim \mathcal{N}(0, I)$、$W_i \sim \mathcal{N}\left(0, \frac{1}{n}I\right)$，则下一层激活 $z_{i+1} = W_i^T z_i \sim \mathcal{N}(0, I)$，方差在逐层前向传播中保持不变。
- **ReLU 非线性情形**：如果使用 ReLU 非线性激活函数，则 $z_i$ 中大约“一半”（half）的分量会被置为零；为了在经过 ReLU 后依然获得相同的最终方差，我们需要将 $W_i$ 的方差扩大为原来的两倍，即：

$$W_i \sim \mathcal{N}\left(0, \frac{2}{n}I\right)$$

这正是深度学习中标准的 **Kaiming 正态初始化**（Kaiming normal initialization）。

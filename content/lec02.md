本讲为 CMU 10-414 / 10-714 *Deep Learning Systems: Algorithms and Implementation*（Fall 2026，8 月 27 日，授课教师 Tim Dettmers 与 Tianqi Chen）第 2 讲完整讲义译注。本讲涵盖三个核心主题：**mugrade 自动评测系统的使用流程**、**机器学习作为数据驱动编程的基本框架与三大要素**，以及以 **Softmax 回归（Softmax Regression）** 为完整实例的建模、交叉熵损失、梯度下降、小批量随机梯度下降（SGD）与矩阵化梯度推导。

---

## 课程大纲（Slides 1–2）

本讲包含以下三个部分：

1. **如何使用 mugrade（How to use mugrade）**：课程作业在线注册、API Key 获取、Colab 提交与源码归档流程。
2. **机器学习基础（Basics of machine learning）**：数据驱动编程范式与机器学习算法的三大基本要素。
3. **实例剖析：Softmax 回归（Example: softmax regression）**：多分类问题形式化、线性假设函数与矩阵批量表示、分类误差与交叉熵损失、梯度下降与随机梯度下降，以及 Softmax 目标函数的矩阵梯度推导与端到端训练算法。

---

## 一、mugrade 自动评测系统使用指南（Slides 3–8）

课程编程作业（HW0–HW4）通过 **mugrade** 平台进行在线自动评分与代码提交，具体操作流程如下：

1. **课程注册与登录（Slide 4）**：
   - 访问课程注册链接：`https://mugrade.org/courses/1?enroll=664EqzbhsV5p99rbBYf0`。
   - 使用个人的 Andrew Google 账号（`@andrew.cmu.edu`）登录系统。
2. **进入课程页面（Slide 5）**：
   - 登录成功后，在课程列表中应可以看到 **Deep Learning Systems**（如 `10-714`）。点击课程卡片进入作业管理界面。
3. **获取 API Key（Slide 6）**：
   - 点击页面右上角的 **“Show API Key”** 按钮以查看个人 API Key。
   - 该 API Key 将用于作业的 Google Colab Notebook 中，以便通过命令行/脚本向 mugrade 服务器提交各题目的运行结果与评分请求。
4. **查看作业详情与各题得分（Slide 7–8）**：
   - 在 Assignments 列表中点击具体作业（例如 `hw0`），即可查看截止时间、提交记录、总分以及各子题目的独立得分。
   - 以 `hw0` 为例，包含的评测题目依次为：`add`（10 分）、`parse_mnist`（10 分）、`softmax_loss`（10 分）、`softmax_regression_epoch`（20 分）、`nn_epoch`（25 分）以及 `softmax_regression_epoch_cpp`（25 分），满分共 100 分。
5. **上传代码压缩包（Slide 8）**：
   - 在完成所有题目的在线评测提交后，需将本地或 Colab 中的全部代码文件打包为 `.zip` 压缩包，并点击作业页面底部的 **“Upload Code Archive”** 按钮上传至 mugrade。
   - 该源码压缩包不用于自动打分，而是供课程教师与助教进行代码核查与参考。

---

## 二、机器学习基础（Slides 9–12）

### 2.1 机器学习作为数据驱动编程（Slides 10–11）

假设你需要编写一个程序，将手写数字图像自动分类到对应的类别 $0, 1, \dots, 9$（即经典的 **MNIST 数据集** 任务）。

传统编程思路是：深入思考每个数字的几何与笔画特征，试图总结出“什么样的局部模式决定它是某个数字”的显式规则，并用代码将这些逻辑硬编码下来。然而，即使对于经验丰富的程序员，通过手工编写规则准确识别形态各异的手写数字也几乎是不可能完成的任务。

相比之下，**（监督）机器学习方法（Supervised ML Approach）** 将其转化为**数据驱动编程（Data-driven Programming）**：收集一组带有已知真实标签（ground-truth labels）的图像构成**训练集（training set）**，将其输入到一个**机器学习算法（machine learning algorithm）**中；只要设计得当，算法便会自动产出一个能够解决该任务的“程序”（即模型 $h$）。

![Slide 11：监督学习作为数据驱动编程的流程示意图——将带标签的手写数字训练样本输入机器学习算法，自动产出一个能将输入图像映射到对应数字标签的模型 h](/assets/images/lec02_s11.png)

如图所示，输入训练样本对 $(x^{(1)}, 4)$、$(x^{(2)}, 5)$、$(x^{(3)}, 8)$ 等经过机器学习算法训练后，得到模型 $h$，使其满足对输入手写图像 $4, 5, 8$ 分别输出近似于 $4, 5, 8$ 的预测结果。

### 2.2 机器学习算法的三大要素（Slide 12）

每一个机器学习算法都由以下三个不同的核心要素构成：

1. **假设类（The hypothesis class）**：即“程序结构”，通过一组**参数（parameters）**进行参数化，用来描述如何将输入（例如数字图像）映射到输出（例如类别标签，或各个类别标签的概率分布）。
2. **损失函数（The loss function）**：一个用于量化给定假设（即某一组具体参数选择）在目标任务上表现有多“好”（或误差有多大）的函数。
3. **优化方法（An optimization method）**：一套用于寻找一组参数的计算过程，使该组参数在训练集上的总损失（或平均损失）达到（近似）最小化。

---

## 三、实例剖析：Softmax 回归（Slides 13–26）

下面以 **Softmax 回归** 为例，逐一落实上述机器学习三大要素，并完整推导其优化与梯度计算公式。

### 3.1 多分类问题设定（Slide 14）

考虑一个 $k$ 分类问题（$k$-class classification setting），其基本符号定义如下：

- **训练数据**：$\left(x^{(i)}, y^{(i)}\right)$，其中 $x^{(i)} \in \mathbb{R}^n$，$y^{(i)} \in \{1, \dots, k\}$，样本索引 $i = 1, \dots, m$。
- $n$：输入数据的特征维度（dimensionality of the input data）。
- $k$：不同类别 / 标签的总数（number of different classes / labels）。
- $m$：训练集中的样本点数（number of points in the training set）。

**示例：$28 \times 28$ MNIST 手写数字分类任务**

| 符号 | 含义 | MNIST 取值 |
| :--- | :--- | :--- |
| $n$ | 单张图像展平后的像素维度 | $n = 28 \cdot 28 = 784$ |
| $k$ | 数字类别数（$0 \sim 9$） | $k = 10$ |
| $m$ | 训练集图像总数 | $m = 60{,}000$ |

### 3.2 线性假设函数与矩阵批量表示（Slides 15–16）

#### 线性假设函数（Slide 15）

假设函数 $h$ 将输入向量 $x \in \mathbb{R}^n$ 映射为一个 $k$ 维实值向量：

$$h : \mathbb{R}^n \to \mathbb{R}^k$$

其中第 $i$ 个分量 $h_i(x)$ 表示模型对“该样本标签属于类别 $i$”的某种“置信度 / 信念（belief）”度量——因此，“最可能”的预测类别就是令 $h_i(x)$ 取得最大值的坐标 $i$（即 $\arg\max_i h_i(x)$）。

**线性假设函数（Linear hypothesis function）** 使用线性算子（即矩阵乘法）来实现这一变换：

$$h_\theta(x) = \theta^T x$$

其中模型**参数（parameters）**为矩阵 $\theta \in \mathbb{R}^{n \times k}$。

#### 矩阵批量表示（Slide 16）

在理论表述中更简洁、同时也是实际编程中为了**计算效率**所必须采用的方式，是将数据与运算写成**矩阵批量（matrix batch）**形式。将 $m$ 个样本按行堆叠为输入矩阵 $X$，标签堆叠为向量 $y$：

$$X \in \mathbb{R}^{m \times n} = \begin{bmatrix} - \; {x^{(1)}}^T \; - \\ \vdots \\ - \; {x^{(m)}}^T \; - \end{bmatrix}, \qquad y \in \{1, \dots, k\}^m = \begin{bmatrix} y^{(1)} \\ \vdots \\ y^{(m)} \end{bmatrix}$$

此时，将线性假设函数批量应用于整个矩阵 $X$ 可紧凑地写为单次矩阵乘法：

$$h_\theta(X) = \begin{bmatrix} - \; h_\theta(x^{(1)})^T \; - \\ \vdots \\ - \; h_\theta(x^{(m)})^T \; - \end{bmatrix} = \begin{bmatrix} - \; {x^{(1)}}^T \theta \; - \\ \vdots \\ - \; {x^{(m)}}^T \theta \; - \end{bmatrix} = X\theta \in \mathbb{R}^{m \times k}$$

### 3.3 损失函数设计（Slides 17–18）

#### 损失函数 #1：分类误差（Classification Error，Slide 17）

分类任务中最直观、最简单的损失函数是**分类误差（0-1 损失）**，即直接判断分类器是否预测出错：

$$\ell_{\mathrm{err}}(h(x), y) = \begin{cases} 0 & \text{if } \arg\max_i h_i(x) = y \\ 1 & \text{otherwise} \end{cases}$$

我们通常使用分类误差来**评估（assess）**分类器的最终质量（例如测试集错误率）。然而，分类误差作为**优化（optimization）**（即选择最优参数）的目标函数非常糟糕，因为它是**不可微的（not differentiable）**——它在绝大多数位置导数为零，而在决策边界处发生阶跃跳变，无法为基于梯度的优化算法提供有效更新方向。

#### 损失函数 #2：Softmax / 交叉熵损失（Softmax / Cross-Entropy Loss，Slide 18）

为了构造光滑可微的替代损失函数，我们首先对假设函数的输出（logits）取指数并做归一化，使其所有分量严格为正且总和为 $1$，从而将其转化为“概率分布”：

$$z_i = p(\text{label} = i) = \frac{\exp(h_i(x))}{\sum_{j=1}^k \exp(h_j(x))} \iff z \equiv \mathrm{softmax}(h(x))$$

随后，将损失函数定义为真实类别 $y$ 所对应预测概率的**负对数（negative log probability）**，这就是 **Softmax 损失** 或 **交叉熵损失（cross-entropy loss）**：

$$\ell_{\mathrm{ce}}(h(x), y) = -\log p(\text{label} = y) = -h_y(x) + \log \sum_{j=1}^k \exp\big(h_j(x)\big)$$

### 3.4 Softmax 回归优化问题与梯度下降（Slides 19–21）

#### 优化问题形式化（Slide 19）

机器学习算法的第三个要素是求解对应优化问题的方法，即最小化训练集上的平均损失：

$$\operatorname*{minimize}_{\theta} \; \frac{1}{m} \sum_{i=1}^m \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)$$

对于 **Softmax 回归**（即选用线性假设类 $h_\theta(x) = \theta^T x$ 与 Softmax 交叉熵损失 $\ell_{\mathrm{ce}}$），其优化目标具体写为：

$$\operatorname*{minimize}_{\theta} \; \frac{1}{m} \sum_{i=1}^m \ell_{\mathrm{ce}}\big(\theta^T x^{(i)}, y^{(i)}\big)$$

那么，如何求得解决该优化问题的参数 $\theta$？

#### 梯度定义与局部最速上升方向（Slide 20）

对于一个以矩阵为输入、标量为输出的函数 $f : \mathbb{R}^{n \times k} \to \mathbb{R}$，其**梯度（gradient）**定义为与输入矩阵同形状的偏导数矩阵：

$$\nabla_\theta f(\theta) \in \mathbb{R}^{n \times k} = \begin{bmatrix} \dfrac{\partial f(\theta)}{\partial \theta_{11}} & \cdots & \dfrac{\partial f(\theta)}{\partial \theta_{1k}} \\ \vdots & \ddots & \vdots \\ \dfrac{\partial f(\theta)}{\partial \theta_{n1}} & \cdots & \dfrac{\partial f(\theta)}{\partial \theta_{nk}} \end{bmatrix}$$

梯度 $\nabla_\theta f(\theta)$ 指向函数 $f$ 在当前点局部**增长最快**的方向（几何上垂直于当前点所在的等高线切线，指向函数值增大的一侧）。

![Slide 20：矩阵输入标量输出函数的梯度定义与二维参数空间等高线上的梯度方向示意图](/assets/images/lec02_s20.png)

#### 梯度下降迭代更新与学习率影响（Slide 21）

为了**最小化**目标函数 $f(\theta)$，**梯度下降（Gradient Descent）**算法沿着负梯度方向反复执行迭代更新：

$$\theta := \theta - \alpha \nabla_\theta f(\theta)$$

其中 $\alpha > 0$ 称为**步长（step size）**或**学习率（learning rate）**。学习率的选取直接决定收敛行为：

- **$\alpha = 0.05$（偏小）**：每步移动幅度较小，沿着最速下降轨迹平滑、单调地逼近极小值点，但所需迭代步数较多。
- **$\alpha = 0.2$（适中）**：能够在较少步数内快速且稳定地收敛至极小值点。
- **$\alpha = 0.42$（偏大）**：步长过大导致每次更新跨过峡谷底部，在等高线两侧剧烈震荡（zig-zag），收敛显著变慢（若进一步增大则会发散）。

![Slide 21：梯度下降更新规则及三种不同学习率（α = 0.05、0.2、0.42）在二维等高线上的优化轨迹对比](/assets/images/lec02_s21.png)

### 3.5 随机梯度下降（Stochastic Gradient Descent, SGD，Slide 22）

在机器学习中，目标函数通常是海量单个样本损失之和（或平均）。如果每做**一次**参数更新都必须遍历全部 $m$ 个训练样本以计算精确梯度，计算代价过于高昂。

取而代之的是 **随机梯度下降（SGD）**：将数据集划分为若干**小批量（minibatch）**，每次仅基于一个小批量估计梯度并执行一次参数更新，从而在单次数据遍历（epoch）内完成多次高效的参数更新。

算法流程如下：

- **重复（Repeat）**：
  1. 采样一个小批量数据：$X \in \mathbb{R}^{B \times n},\; y \in \{1, \dots, k\}^B$（批量大小为 $B$）。
  2. 更新参数：

$$\theta := \theta - \frac{\alpha}{B} \sum_{i=1}^B \nabla_\theta \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)$$

### 3.6 Softmax 目标函数的梯度推导（Slides 23–25）

现在的核心问题是：如何计算单样本及批量形式下 Softmax 交叉熵损失对参数矩阵 $\theta$ 的梯度 $\nabla_\theta \ell_{\mathrm{ce}}(\theta^T x, y)$？

#### 第一步：对 Logit 向量 $h$ 求梯度（Slide 23）

先求 Softmax 损失函数本身对输入向量 $h \in \mathbb{R}^k$ 的偏导数：

$$\begin{aligned}
\frac{\partial \ell_{\mathrm{ce}}(h, y)}{\partial h_i}
&= \frac{\partial}{\partial h_i}\left(-h_y + \log \sum_{j=1}^k \exp h_j\right) \\
&= -\mathbf{1}\{i = y\} + \frac{\exp h_i}{\sum_{j=1}^k \exp h_j}
\end{aligned}$$

其中 $\mathbf{1}\{i = y\}$ 为指示函数（当 $i = y$ 时取 $1$，否则取 $0$）。将其写为向量形式：

$$\nabla_h \ell_{\mathrm{ce}}(h, y) = z - e_y, \qquad \text{where } z = \mathrm{softmax}(h)$$

此处 $e_y \in \mathbb{R}^k$ 为第 $y$ 个分量等于 $1$、其余分量均为 $0$ 的标准基向量（one-hot 向量）。

#### 第二步：计算 $\nabla_\theta \ell_{\mathrm{ce}}(\theta^T x, y)$ 的两种路径（Slide 24）

要进一步求出对参数矩阵 $\theta$ 的梯度，本质上需要应用多元微积分的**链式法则（chain rule）**，但涉及矩阵与向量的高阶张量维度会显得颇为繁琐。实践中存在两种主流思路：

- **方法 #1（即“正规 / 严格路线”，the right way）**：使用严格的矩阵微分学（matrix differential calculus）、雅可比矩阵（Jacobians）、克罗内克积（Kronecker products）以及矩阵向量化（vectorization）进行严谨推导。
- **方法 #2（即“所有人实际都在用的速算技巧”，the hacky quick way that everyone actually does）**：先将所有矩阵和向量“假装成标量”，按一元微积分的链式法则写出导数因子，再根据目标梯度的形状重新排列与转置各矩阵/向量以使维度严格匹配——**并且务必通过数值梯度检验（numerical gradient check）来验证结果的正确性！**

#### 维度匹配速算与批量矩阵梯度形式（Slide 25）

在标题为 *“The slide I'm embarrassed to include…”（让我不好意思放进 PPT 的一页……）* 的 Slide 25 中，讲义直观展示了方法 #2 的操作过程：

1. **按标量链式法则形式化展开**：

$$\frac{\partial}{\partial \theta} \ell_{\mathrm{ce}}(\theta^T x, y) = \frac{\partial \ell_{\mathrm{ce}}(\theta^T x, y)}{\partial \theta^T x} \frac{\partial \theta^T x}{\partial \theta} = \underbrace{(z - e_y)}_{k\text{-dimensional}} \underbrace{(x)}_{n\text{-dimensional}}, \qquad \text{where } z = \mathrm{softmax}(\theta^T x)$$

2. **按目标形状 $\mathbb{R}^{n \times k}$ 对齐维度**：由于 $\theta \in \mathbb{R}^{n \times k}$，其梯度也必须位于 $\mathbb{R}^{n \times k}$ 空间中，因此将 $n$ 维列向量 $x$ 与 $k$ 维行向量 $(z - e_y)^T$ 相乘（外积），即得单样本梯度：

$$\nabla_\theta \ell_{\mathrm{ce}}(\theta^T x, y) \in \mathbb{R}^{n \times k} = x (z - e_y)^T$$

3. **推广至矩阵批量（matrix batch）形式**：对于批量输入 $X \in \mathbb{R}^{B \times n}$，定义行级 Softmax 输出矩阵 $Z = \mathrm{softmax}(X\theta) \in \mathbb{R}^{B \times k}$ 以及对应的 one-hot 标签矩阵 $I_y \in \{0, 1\}^{B \times k}$（第 $i$ 行仅在真实类别列 $y^{(i)}$ 处为 $1$），按同样维度匹配原则（$X^T \in \mathbb{R}^{n \times B}$ 乘以 $(Z - I_y) \in \mathbb{R}^{B \times k}$）得到批量总损失的梯度：

$$\nabla_\theta \ell_{\mathrm{ce}}(X\theta, y) \in \mathbb{R}^{n \times k} = X^T (Z - I_y), \qquad Z = \mathrm{softmax}(X\theta)$$

![Slide 25：基于链式法则与维度匹配的 Softmax 回归梯度推导——单样本外积形式与矩阵批量乘法形式](/assets/images/lec02_s25.png)

### 3.7 汇总：完整的 Softmax 回归算法（Slide 26）

尽管背后的微积分推导过程颇具技巧，但最终落地的算法却极其简洁。只需循环执行以下步骤，直至参数或损失收敛：

1. 遍历训练集中的各个小批量（minibatches）：$X \in \mathbb{R}^{B \times n},\; y \in \{1, \dots, k\}^B$。
2. 计算行级归一化概率矩阵 $Z = \mathrm{softmax}(X\theta)$ 并更新参数：

$$\theta := \theta - \frac{\alpha}{B} X^T (Z - I_y)$$

这就是 Softmax 回归算法的全部内容。正如你在作业（HW0）中将会亲手验证的那样，这个极其简洁的线性算法在 MNIST 手写数字分类任务上即可取得 **低于 8% 的分类错误率**，且完整训练仅需 **几秒钟**。

**下讲预告**：神经网络（Neural Networks，即更具表达能力的“花哨假设类” / fancier hypothesis classes）。

本讲为 CMU 10-414 / 10-714 *Deep Learning Systems: Algorithms and Implementation*（Fall 2026，8 月 27 日，授课教师 Tim Dettmers 与 Tianqi Chen）第 2 讲完整讲义逐页译注。本讲涵盖三个核心主题：**mugrade 自动评测系统的使用流程**、**机器学习作为数据驱动编程的基本框架与三大要素**，以及以 **Softmax 回归（Softmax Regression）** 为完整实例的多分类建模、交叉熵损失、梯度下降、小批量随机梯度下降（SGD）与矩阵化梯度推导。

---

## 课程导引与大纲（Slides 1–2）

### Slide 01 · 课程封面：机器学习基础复习与 Softmax 回归

![Slide 01：Deep Learning Systems 课程第 2 讲封面——ML Refresher / Softmax Regression](/assets/slides/lec02/slide-01.jpg)

- **课程名称**：*Deep Learning Systems: Algorithms and Implementation*（深度学习系统：算法与实现）
- **本讲主题**：*ML Refresher / Softmax Regression*（机器学习基础复习 / Softmax 回归）
- **授课教师**：Tim Dettmers（本讲主讲）与 Tianqi Chen（陈天奇）
- **开课院校**：Carnegie Mellon University（卡内基梅隆大学）

### Slide 02 · 本讲大纲（Outline）

![Slide 02：本讲内容大纲——mugrade 使用指南、机器学习基础与 Softmax 回归实例](/assets/slides/lec02/slide-02.jpg)

本讲内容分为以下三个部分：

1. **如何使用 mugrade（How to use mugrade）**：课程作业在线注册、API Key 获取、Colab 提交与源码归档流程。
2. **机器学习基础（Basics of machine learning）**：数据驱动编程范式与机器学习算法的三大基本要素。
3. **实例剖析：Softmax 回归（Example: softmax regression）**：多分类问题形式化、线性假设函数与矩阵批量表示、分类误差与交叉熵损失、梯度下降与随机梯度下降，以及 Softmax 目标函数的矩阵梯度推导与端到端训练算法。

---

## 一、mugrade 自动评测系统使用指南（Slides 3–8）

### Slide 03 · 章节导引：如何使用 mugrade

![Slide 03：大纲高亮第一部分——如何使用 mugrade](/assets/slides/lec02/slide-03.jpg)

进入第一部分：**如何使用 mugrade（How to use mugrade）**。本学期编程作业（HW0–HW4）通过 **mugrade** 平台进行在线自动评测与提交。

### Slide 04 · 课程注册与 Andrew 账号登录

![Slide 04：mugrade 课程注册页面与 Andrew Google 账号登录指引](/assets/slides/lec02/slide-04.jpg)

- **注册入口**：通过课程专属链接 `https://mugrade.org/courses/1?enroll=664EqzbhsV5p99rbBYf0` 完成选课注册。
- **登录方式**：在欢迎页点击 Google 登录按钮，使用你的 **Andrew Google 账号**（`@andrew.cmu.edu`，如图中红色箭头所示的登录选项）登录系统，即可查看已加入的课程。

### Slide 05 · 在课程列表中确认 Deep Learning Systems

![Slide 05：mugrade 课程列表页面——确认出现 Deep Learning Systems 课程卡片](/assets/slides/lec02/slide-05.jpg)

- 登录成功后，你应当能在个人课程列表中看到 **Deep Learning Systems**（例如图中课程卡片显示的 `10-714`；演示沿用了往期学期页面截图）。
- 点击该课程卡片，即可进入课程作业管理与提交界面。

### Slide 06 · 获取个人 API Key

![Slide 06：课程作业列表页面右上角“Show API Key”按钮位置指引](/assets/slides/lec02/slide-06.jpg)

- 点击页面右上角的 **“Show API Key”** 按钮（红色箭头所指处）以获取你的个人 API Key。
- 该 API Key 将用于各次作业的 **Google Colab Notebook** 中，供评测客户端向 mugrade 服务器提交你的代码输出与答案。

### Slide 07 · 查看具体作业详情

![Slide 07：在 Assignments 列表中点击具体作业（如 hw0）进入题目明细页](/assets/slides/lec02/slide-07.jpg)

- 在 **Assignments** 列表中，可以看到作业名称（如 `hw0`）、截止时间（Due Date）、最近一次提交时间（Last Submission）、迟交天数（Late Days）与当前总分（Score）。
- 点击具体的作业名称（如红色箭头所指的 `hw0`），即可展开查看该作业下每道子题的详细提交与评分状态。

### Slide 08 · 作业子题得分明细与上传代码归档

![Slide 08：hw0 题目列表、各子题得分及“Upload Code Archive”按钮界面](/assets/slides/lec02/slide-08.jpg)

进入具体作业页面（以 `hw0` 为例）后，界面顶部展示发布时间（Release）、截止时间（Due）以及当前总分（例如 `100 / 100`），下方 **Problems** 表格列出每道子题的提交时间与独立得分：

| 题目名称（Problem Name） | 满分分值 | 说明 |
| :--- | :--- | :--- |
| `add` | 10 / 10 | 环境与 mugrade 提交流程热身题 |
| `parse_mnist` | 10 / 10 | MNIST 二进制数据集解析 |
| `softmax_loss` | 10 / 10 | Softmax 交叉熵损失实现 |
| `softmax_regression_epoch` | 20 / 20 | NumPy 版 Softmax 回归单轮训练 |
| `nn_epoch` | 25 / 25 | 两层神经网络单轮训练 |
| `softmax_regression_epoch_cpp` | 25 / 25 | C++ 扩展加速的 Softmax 回归实现 |

页面底部提示：**“After you have submitted all the problems, upload an archive with your code here. This is not used for autograding, but just as a reference for the instructors to check.”**
- 在完成所有题目的在线自动评测提交后，需将完整代码打包为压缩包并点击蓝色按钮 **“Upload Code Archive”** 上传。
- 该代码归档不参与自动打分，仅作为课程教师与助教核查代码的参考依据。

---

## 二、机器学习基础（Slides 9–12）

### Slide 09 · 章节导引：机器学习基础

![Slide 09：大纲高亮第二部分——机器学习基础](/assets/slides/lec02/slide-09.jpg)

进入第二部分：**机器学习基础（Basics of machine learning）**。

### Slide 10 · 机器学习即数据驱动编程：手写数字分类动机与 MNIST

![Slide 10：手写数字分类问题与 MNIST 数据集样例网格](/assets/slides/lec02/slide-10.jpg)

- 假设你想编写一个程序，将手写数字图像自动分类到对应的类别 $0, 1, \dots, 9$（右侧展示的即为经典的 **MNIST 数据集** 样本网格）。
- **传统手工编程的困境**：你**固然可以**深入研究数字的笔画与几何特征，尝试归纳“什么样的图形规则决定了它属于哪个数字”，再用代码把这些判断逻辑一条条写死。
- 然而正如图中所言：*“尽管我自认还算是个不错的程序员，但我并不觉得自己能把这件事手工写得很好。”*（*Despite being a reasonable coder, I don’t think I could do this very well*）——面对形态千差万别的手写体，手工规则既脆弱又难以泛化。

### Slide 11 · 监督学习范式：从训练数据自动学习模型

![Slide 11：监督学习作为数据驱动编程的流程示意图——训练数据输入机器学习算法产出模型 h](/assets/slides/lec02/slide-11.jpg)

- **（监督）机器学习方法（The supervised ML approach）**：收集一组带有已知真实标签（known labels）的图像作为**训练集（training set）**，并将这些样本送入**机器学习算法（machine learning algorithm）**；只要设计得当，算法就会**自动产出一个能够解决该任务的“程序”**（即模型 $h$）。
- 如图中流程所示：
  - **训练数据（Training data）**：成对的输入图像与标签 $(x^{(1)}, 4)$、$(x^{(2)}, 5)$、$(x^{(3)}, 8)$ 等；
  - 经过**机器学习算法（Machine learning algorithm）**训练后；
  - 输出**模型 $h$（Model $h$）**，使其满足对未见或训练手写数字图像分别输出近似于对应数字的预测：$h(\text{图像 } 4) \approx 4$、$h(\text{图像 } 5) \approx 5$、$h(\text{图像 } 8) \approx 8$。

### Slide 12 · 机器学习算法的三大要素

![Slide 12：机器学习算法的三大核心要素——假设类、损失函数与优化方法](/assets/slides/lec02/slide-12.jpg)

每一个机器学习算法都由以下三个不同的核心要素构成：

1. **假设类（The hypothesis class）**：即“程序结构（program structure）”，通过一组**参数（parameters）**进行参数化，用来描述如何将输入（例如手写数字图像）映射到输出（例如类别标签，或各个类别标签的概率分布）。
2. **损失函数（The loss function）**：一个用于衡量给定假设（即某一组具体的参数选择）在目标任务上表现有多“好”（或预测误差有多大）的函数。
3. **优化方法（An optimization method）**：一套用于确定一组参数的计算过程，使这组参数在训练集上的总损失（或平均损失）达到（近似）最小化。

---

## 三、实例剖析：Softmax 回归（Slides 13–26）

### Slide 13 · 章节导引：Softmax 回归实例

![Slide 13：大纲高亮第三部分——实例：Softmax 回归](/assets/slides/lec02/slide-13.jpg)

进入第三部分：**实例剖析：Softmax 回归（Example: softmax regression）**。下面我们将以 Softmax 回归为具体载体，逐一落实上述机器学习三大要素，并完成梯度推导与算法汇总。

### Slide 14 · 多分类问题设定与符号定义

![Slide 14：k 分类问题设定与 MNIST 数据集维度示例](/assets/slides/lec02/slide-14.jpg)

考虑一个 **$k$ 分类问题（$k$-class classification setting）**，其基本符号定义如下：

- **训练数据（Training data）**：$x^{(i)} \in \mathbb{R}^n,\; y^{(i)} \in \{1, \dots, k\}$，样本索引 $i = 1, \dots, m$。
- $n =$ 输入数据的特征维度（dimensionality of the input data）。
- $k =$ 不同类别 / 标签的总数（number of different classes / labels）。
- $m =$ 训练集中的样本点数（number of points in the training set）。

**示例：$28 \times 28$ MNIST 手写数字分类任务**

| 符号 | 含义 | MNIST 取值 |
| :--- | :--- | :--- |
| $n$ | 单张图像展平后的像素维度 | $n = 28 \cdot 28 = 784$ |
| $k$ | 数字类别数（$0 \sim 9$） | $k = 10$ |
| $m$ | 训练集图像总数 | $m = 60{,}000$ |

### Slide 15 · 线性假设函数

![Slide 15：线性假设函数的定义与参数矩阵维度](/assets/slides/lec02/slide-15.jpg)

我们的假设函数 $h$ 将输入向量 $x \in \mathbb{R}^n$ 映射为一个 $k$ 维实值向量：

$$h : \mathbb{R}^n \to \mathbb{R}^k$$

其中第 $i$ 个分量 $h_i(x)$ 表示模型对“该样本标签属于类别 $i$”的某种“置信度 / 信念（belief）”度量——换言之，“最可能”的预测类别就是令 $h_i(x)$ 取得最大值的坐标 $i$（即 $\arg\max_i h_i(x)$）。

**线性假设函数（Linear hypothesis function）**使用一个**线性**算子（即矩阵乘法）来实现这一变换：

$$h_\theta(x) = \theta^T x$$

其中模型**参数（parameters）**为矩阵 $\theta \in \mathbb{R}^{n \times k}$。

### Slide 16 · 矩阵批量表示（Matrix Batch Notation）

![Slide 16：矩阵批量表示形式与批量前向计算 Xθ](/assets/slides/lec02/slide-16.jpg)

在数学推导中更加简洁、同时也是实际编程中为了**计算效率**所必须采用的做法，是将数据与运算写成**矩阵批量（matrix batch）**形式。将 $m$ 个样本向量按行堆叠为输入矩阵 $X$，对应标签堆叠为向量 $y$：

$$X \in \mathbb{R}^{m \times n} = \begin{bmatrix} - \; {x^{(1)}}^T \; - \\ \vdots \\ - \; {x^{(m)}}^T \; - \end{bmatrix}, \qquad y \in \{1, \dots, k\}^m = \begin{bmatrix} y^{(1)} \\ \vdots \\ y^{(m)} \end{bmatrix}$$

此时，将线性假设函数批量应用于整个数据矩阵 $X$ 可以紧凑地写为单次矩阵乘法：

$$h_\theta(X) = \begin{bmatrix} - \; h_\theta(x^{(1)})^T \; - \\ \vdots \\ - \; h_\theta(x^{(m)})^T \; - \end{bmatrix} = \begin{bmatrix} - \; {x^{(1)}}^T \theta \; - \\ \vdots \\ - \; {x^{(m)}}^T \theta \; - \end{bmatrix} = X\theta \in \mathbb{R}^{m \times k}$$

### Slide 17 · 损失函数 #1：分类误差（Classification Error）

![Slide 17：损失函数 #1——分类误差（0-1 损失）及其不可微缺陷](/assets/slides/lec02/slide-17.jpg)

分类任务中最简单的损失函数就是**分类误差（classification error，即 0-1 损失）**，用于直接衡量分类器是否预测出错：

$$\ell_{\mathrm{err}}(h(x), y) = \begin{cases} 0 & \text{if } \arg\max_i h_i(x) = y \\ 1 & \text{otherwise} \end{cases}$$

- 我们通常使用这个损失函数来**评估（assess）**分类器的最终**质量（quality）**（例如测试集错误率）。
- 然而，分类误差作为**优化（optimization）**（即寻找最优参数）的目标函数非常糟糕，因为它是**不可微的（not differentiable）**——它在绝大多数区域导数为零，而在决策边界处发生阶跃跳变，无法通过梯度指导参数更新。

### Slide 18 · 损失函数 #2：Softmax / 交叉熵损失

![Slide 18：损失函数 #2——Softmax 概率归一化与交叉熵损失公式](/assets/slides/lec02/slide-18.jpg)

为了构造光滑可微的替代损失函数，我们首先通过对假设函数的输出取指数并做归一化，使其所有分量均为正且总和为 $1$，从而将实值输出转化为“概率分布”：

$$z_i = p(\text{label} = i) = \frac{\exp(h_i(x))}{\sum_{j=1}^k \exp(h_j(x))} \iff z \equiv \mathrm{softmax}(h(x))$$

随后，将损失定义为真实类别 $y$ 所对应预测概率的**负对数（negative log probability）**——这就是 **Softmax 损失** 或 **交叉熵损失（cross-entropy loss）**：

$$\ell_{\mathrm{ce}}(h(x), y) = -\log p(\text{label} = y) = -h_y(x) + \log \sum_{j=1}^k \exp\big(h_j(x)\big)$$

### Slide 19 · Softmax 回归的优化问题形式化

![Slide 19：机器学习平均损失最小化形式与 Softmax 回归优化目标](/assets/slides/lec02/slide-19.jpg)

机器学习算法的第三个要素是求解对应优化问题的方法，即最小化训练集上的平均损失：

$$\operatorname*{minimize}_{\theta} \; \frac{1}{m} \sum_{i=1}^m \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)$$

对于 **Softmax 回归**（即选用线性假设类 $h_\theta(x) = \theta^T x$ 与 Softmax 交叉熵损失 $\ell_{\mathrm{ce}}$），优化问题具体写为：

$$\operatorname*{minimize}_{\theta} \; \frac{1}{m} \sum_{i=1}^m \ell_{\mathrm{ce}}\big(\theta^T x^{(i)}, y^{(i)}\big)$$

那么，我们如何找到求解该优化问题的参数 $\theta$ 呢？

### Slide 20 · 优化方法：梯度定义与几何直觉

![Slide 20：矩阵输入标量输出函数的梯度定义与二维参数空间等高线上的局部最速上升方向](/assets/slides/lec02/slide-20.jpg)

对于一个以矩阵为输入、标量为输出的函数 $f : \mathbb{R}^{n \times k} \to \mathbb{R}$，其**梯度（gradient）**定义为由各分量偏导数构成的同维矩阵：

$$\nabla_\theta f(\theta) \in \mathbb{R}^{n \times k} = \begin{bmatrix} \dfrac{\partial f(\theta)}{\partial \theta_{11}} & \cdots & \dfrac{\partial f(\theta)}{\partial \theta_{1k}} \\ \vdots & \ddots & \vdots \\ \dfrac{\partial f(\theta)}{\partial \theta_{n1}} & \cdots & \dfrac{\partial f(\theta)}{\partial \theta_{nk}} \end{bmatrix}$$

如图所示的二维参数空间等高线中，梯度 $\nabla_\theta f(\theta)$ 垂直于当前点处的等高线切线（虚线），指向函数 $f$ 局部**增长最快（most increases $f$ locally）**的方向。

### Slide 21 · 梯度下降迭代更新与学习率对比

![Slide 21：梯度下降更新规则及三种学习率 α = 0.05、0.2、0.42 在等高线上的优化轨迹对比](/assets/slides/lec02/slide-21.jpg)

为了**最小化（minimize）**目标函数 $f(\theta)$，**梯度下降（Gradient Descent）**算法沿着负梯度方向反复执行步进更新：

$$\theta := \theta - \alpha \nabla_\theta f(\theta)$$

其中 $\alpha > 0$ 称为**步长（step size）**或**学习率（learning rate）**。幻灯片下方的三幅等高线轨迹图展示了不同学习率对从 $(0, 0)$ 出发逼近极小值点 $(1, 2)$ 的影响：

- **$\alpha = 0.05$（偏小）**：单步跨度较小，沿着平滑的下降曲线稳定逼近极小值，但需要较多的迭代步数。
- **$\alpha = 0.2$（适中）**：步长恰当，仅用较少步数即快速、平稳地收敛到极小值点。
- **$\alpha = 0.42$（偏大）**：步长过大导致每次更新跨过峡谷谷底，在狭长等高线两侧剧烈来回震荡（zig-zag），收敛速度明显变慢（若继续增大则会发散）。

### Slide 22 · 随机梯度下降（Stochastic Gradient Descent, SGD）

![Slide 22：随机梯度下降（SGD）的动机与小批量更新伪代码](/assets/slides/lec02/slide-22.jpg)

如果我们的目标函数（正如机器学习中常见的情形）是海量单个样本损失的**总和（sum）**或平均，我们并不希望每次仅更新**一步**参数都要遍历全部样本去计算精确梯度。

取而代之的是，我们基于**小批量（minibatch）**（数据集的一个小划分）执行多步梯度更新，从而在单次遍历数据集（a single “pass” over data）的过程中完成大量参数更新。算法流程如下：

- **重复（Repeat）**：
  1. 采样一个小批量数据（Sample a minibatch of data）：$X \in \mathbb{R}^{B \times n},\; y \in \{1, \dots, k\}^B$
  2. 更新参数（Update parameters）：

$$\theta := \theta - \frac{\alpha}{B} \sum_{i=1}^B \nabla_\theta \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)$$

### Slide 23 · Softmax 目标函数梯度推导（一）：对 Logits 求导

![Slide 23：Softmax 交叉熵损失对输入向量 h 的偏导与向量化梯度 z - e_y](/assets/slides/lec02/slide-23.jpg)

那么，如何计算 Softmax 目标函数的梯度 $\nabla_\theta \ell_{\mathrm{ce}}(\theta^T x, y) = \; ?$

我们首先从推导 Softmax 损失函数本身对其输入向量 $h \in \mathbb{R}^k$ 的梯度开始：

$$
\begin{aligned}
\frac{\partial \ell_{\mathrm{ce}}(h, y)}{\partial h_i}
&= \frac{\partial}{\partial h_i}\left(-h_y + \log \sum_{j=1}^k \exp h_j\right) \\
&= -\mathbf{1}\{i = y\} + \frac{\exp h_i}{\sum_{j=1}^k \exp h_j}
\end{aligned}
$$

其中 $\mathbf{1}\{i = y\}$ 为指示函数（当 $i = y$ 时取 $1$，否则取 $0$）。因此，写为向量形式即得：

$$\nabla_h \ell_{\mathrm{ce}}(h, y) = z - e_y, \qquad \text{where } z = \mathrm{softmax}(h)$$

此处 $e_y \in \mathbb{R}^k$ 表示仅在第 $y$ 个坐标为 $1$、其余位置全为 $0$ 的标准基向量（one-hot 向量）。

### Slide 24 · Softmax 目标函数梯度推导（二）：两种链式法则路径

![Slide 24：求解参数梯度时的两种路径——正规矩阵微分学 vs 维度匹配速算技巧](/assets/slides/lec02/slide-24.jpg)

进一步地，如何求取对参数矩阵 $\theta$ 的梯度 $\nabla_\theta \ell_{\mathrm{ce}}(\theta^T x, y)$？

- 本质上需要应用多元微积分的**链式法则（chain rule of multivariate calculus）**……但所有矩阵和向量的维度组合会变得相当繁琐（cumbersome）。

实践中通常有两种做法：

- **方法 #1（即“正规 / 严格路线”，a.k.a. the right way）**：使用严格的矩阵微分学（matrix differential calculus）、雅可比矩阵（Jacobians）、克罗内克积（Kronecker products）以及矩阵向量化（vectorization）来推导。
- **方法 #2（即“所有人实际都在用的速算技巧”，a.k.a. the hacky quick way that everyone actually does）**：先假装所有量都是标量，按常规标量链式法则写出导数因子，再通过重新排列或转置矩阵/向量使维度严格匹配（**并且务必通过数值梯度检验来验证答案的正确性**）。

### Slide 25 · 维度匹配速算与矩阵批量梯度形式

![Slide 25：基于标量链式法则与维度匹配推导单样本外积梯度与矩阵批量梯度](/assets/slides/lec02/slide-25.jpg)

在标题为 *“The slide I’m embarrassed to include…”（让我不好意思放进 PPT 的一页……）* 的这页幻灯片中，直观展示了上述方法 #2 的具体步骤。我们来计算损失的“导数”：

1. **按标量链式法则形式化展开**：

$$
\begin{aligned}
\frac{\partial}{\partial \theta} \ell_{\mathrm{ce}}(\theta^T x, y)
&= \frac{\partial \ell_{\mathrm{ce}}(\theta^T x, y)}{\partial \theta^T x} \frac{\partial \theta^T x}{\partial \theta} \\
&= \underbrace{(z - e_y)}_{k\text{-dimensional}} \underbrace{(x)}_{n\text{-dimensional}}, \qquad \text{where } z = \mathrm{softmax}(\theta^T x)
\end{aligned}
$$

2. **按目标梯度形状对齐维度**：因为参数矩阵 $\theta \in \mathbb{R}^{n \times k}$，其梯度也必须属于 $\mathbb{R}^{n \times k}$，所以将 $n$ 维列向量 $x$ 与 $k$ 维行向量 $(z - e_y)^T$ 相乘（外积）使维度对齐：

$$\nabla_\theta \ell_{\mathrm{ce}}(\theta^T x, y) \in \mathbb{R}^{n \times k} = x (z - e_y)^T$$

3. **推广至“矩阵批量（matrix batch）”形式的损失**：同样的过程直接适用于批量输入 $X \in \mathbb{R}^{B \times n}$。令 $Z = \mathrm{softmax}(X\theta) \in \mathbb{R}^{B \times k}$ 为按行归一化的概率矩阵，$I_y \in \{0, 1\}^{B \times k}$ 为对应的 one-hot 标签矩阵（第 $i$ 行仅在第 $y^{(i)}$ 列为 $1$），由 $X^T \in \mathbb{R}^{n \times B}$ 与 $(Z - I_y) \in \mathbb{R}^{B \times k}$ 相乘即得 $\mathbb{R}^{n \times k}$ 维度的批量梯度：

$$\nabla_\theta \ell_{\mathrm{ce}}(X\theta, y) \in \mathbb{R}^{n \times k} = X^T (Z - I_y), \qquad Z = \mathrm{softmax}(X\theta)$$

### Slide 26 · 汇总：完整的 Softmax 回归算法与下讲预告

![Slide 26：汇总完整的 Softmax 回归小批量训练算法、MNIST 效果与下讲预告](/assets/slides/lec02/slide-26.jpg)

尽管背后的推导过程颇为曲折，但我们应当强调（注：幻灯片原文中 *highly* 为 *highlight* 之笔误）最终得到的算法是多么**简洁（simple）**：

- **持续迭代直至参数或损失收敛（Repeat until parameters / loss converges）**：
  1. 遍历训练集中的各个小批量（minibatches）：$X \in \mathbb{R}^{B \times n},\; y \in \{1, \dots, k\}^B$
  2. 计算 $Z = \mathrm{softmax}(X\theta)$ 并更新参数：

$$\theta := \theta - \frac{\alpha}{B} X^T (Z - I_y)$$

这就是 Softmax 回归算法的全部内容。正如你在作业（HW0）中将会亲手验证的那样，这一极简算法在 MNIST 手写数字分类任务上即可取得 **低于 8% 的错误率**，且完整运行仅需 **几秒钟**。

**下讲预告（Up next time）**：神经网络（Neural networks，即“更花哨的假设类” / *fancier hypothesis classes*）。

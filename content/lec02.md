本讲对应 CMU 10-414 / 10-714 *Deep Learning Systems: Algorithms and Implementation*（深度学习系统：算法与实现）第 2 讲，由 Tim Dettmers 与 Tianqi Chen 联合开设（本讲由 Tim Dettmers 主讲）。内容涵盖三部分：mugrade 自动评测系统使用流程、机器学习作为数据驱动编程的三大要素，以及以 Softmax 回归为例的多分类建模、交叉熵损失、梯度下降、小批量随机梯度下降与矩阵化梯度推导。

---

## 课程导引与大纲（Slides 1–2）

### Slide 01 · 课程封面：机器学习基础复习与 Softmax 回归

![Slide 01：Deep Learning Systems 第 2 讲封面——ML Refresher / Softmax Regression](/assets/slides/lec02/slide-01.jpg)

- **课程名称**：*Deep Learning Systems: Algorithms and Implementation*（深度学习系统：算法与实现）
- **本讲主题**：*ML Refresher / Softmax Regression*（机器学习基础复习 / Softmax 回归）
- **授课教师**：Tim Dettmers（本讲主讲）与 Tianqi Chen（陈天奇）
- **开课院校**：Carnegie Mellon University（卡内基梅隆大学）

### Slide 02 · 本讲大纲（Outline）

![Slide 02：本讲内容大纲——mugrade 使用指南、机器学习基础与 Softmax 回归实例](/assets/slides/lec02/slide-02.jpg)

本讲分为以下三个部分：

1. **如何使用 mugrade**（How to use mugrade）
2. **机器学习基础**（Basics of machine learning）
3. **实例：Softmax 回归**（Example: softmax regression）

---

## 一、mugrade 自动评测系统使用指南（Slides 3–8）

### Slide 03 · 章节导引：如何使用 mugrade

![Slide 03：大纲高亮第一部分——如何使用 mugrade](/assets/slides/lec02/slide-03.jpg)

大纲高亮第一项，进入第一部分：**如何使用 mugrade**（How to use mugrade）。后续两项（机器学习基础、Softmax 回归实例）以灰显列出。

### Slide 04 · 课程注册与 Andrew 账号登录

![Slide 04：mugrade 课程注册链接与 Andrew Google 账号登录页面截图](/assets/slides/lec02/slide-04.jpg)

- **课程注册链接**：通过 `https://mugrade.org/courses/1?enroll=664EqzbhsV5p99rbBYf0` 注册加入课程。
- **账号登录**：使用你的 **Andrew Google 账号**登录（Sign in with your andrew Google account）。
- **界面截图说明**：页面顶部为 `mugrade` 导航栏，中央卡片显示欢迎提示 *“Welcome — Sign in with Google to view your courses.”*（欢迎——请使用 Google 登录以查看你的课程）。红色箭头指向下方的 Google 登录按钮（示例中显示为 `Sign in as James`、`gyeongwk@andrew.cmu.edu`），表明必须选用 `@andrew.cmu.edu` 域名下的校园账号完成认证。

### Slide 05 · 在课程列表中查看 Deep Learning Systems

![Slide 05：mugrade 个人课程列表——显示 Deep Learning Systems 课程卡片](/assets/slides/lec02/slide-05.jpg)

- **正文提示**：你应当能在个人课程列表中看到 **Deep Learning Systems**（You should see Deep Learning Systems in your courses!）。
- **界面截图说明**：登录后右上角显示当前用户名称与退出按钮（`Sign out`），主区域列出已注册课程卡片。红色箭头指向 `Deep Learning Systems`（图中演示截图显示编号与学期为 `10-714 · Fall 2025`），点击该卡片即可进入课程作业页面。

### Slide 06 · 获取个人 API Key

![Slide 06：课程作业列表页右上角 Show API Key 按钮位置指引](/assets/slides/lec02/slide-06.jpg)

- **获取方式**：点击页面右上角的“**Show API Key**”按钮以获取你的 API Key（Click “Show API Key” to retrieve your API key.）。
- **用途说明**：该 API Key 将用于各次作业的 **HW Colab Notebooks** 中，以向评测平台提交你的答案（This API key is used in HW Colab notebooks to submit your answers）。
- **界面截图说明**：左上角提供返回按钮 `Back to Courses`，下方标题为 `Deep Learning Systems`（`10-714 · Fall 2025`），右侧红色箭头明确指向 `Show API Key` 按钮。下方 `Assignments` 表格汇总各次作业状态，包含五列：`ASSIGNMENT NAME`（作业名称）、`DUE DATE`（截止日期）、`LAST SUBMISSION`（最近提交时间）、`LATE DAYS`（迟交天数）与 `SCORE`（得分；图中 `hw0` 显示 `75 / 100` 及黄色感叹号警示图标）。

### Slide 07 · 进入具体作业查看详情

![Slide 07：点击 Assignments 列表中的具体作业名称 hw0 查看详情](/assets/slides/lec02/slide-07.jpg)

- **正文提示**：点击具体的某次作业以查看详细信息（Click on a specific assignment to see details）。
- **界面截图说明**：界面与上一页相同，红色箭头由右上角移至 `Assignments` 列表中的作业名称 `hw0`（表格行显示截止日期 `9/11/2025, 11:59:00 PM`、最近提交 `8/24/2025, 11:22:24 AM`、迟交天数 `0`、得分 `75 / 100`）。点击 `hw0` 即可展开该作业下的全部子题评测记录。

### Slide 08 · 作业子题得分明细与代码归档上传

![Slide 08：hw0 作业详情页——各子题提交记录、得分与 Upload Code Archive 上传入口](/assets/slides/lec02/slide-08.jpg)

本页整屏展示 `hw0` 作业详情页界面（无页下补充文字）：

- **顶部状态栏**：左上角为 `Back to Course` 返回按钮，标题为 `hw0`，下方列出发布时间（`Release: 8/24/2025, 11:59:00 PM`）、截止时间（`Due: 9/11/2025, 11:59:00 PM`）以及总分徽章（`Your Score: 100 / 100`）。
- **子题评分表**（Problems）：列出每道题目的名称（`PROBLEM NAME`）、提交时间（`SUBMISSION DATE`）与得分（`SCORE`）：

| 题目名称（PROBLEM NAME） | 提交时间（SUBMISSION DATE） | 得分（SCORE） |
| :--- | :--- | :--- |
| `add` | `8/24/2025, 11:22:24 AM` | `10 / 10` |
| `parse_mnist` | `8/24/2025, 1:24:17 AM` | `10 / 10` |
| `softmax_loss` | `8/24/2025, 1:29:52 AM` | `10 / 10` |
| `softmax_regression_epoch` | `8/24/2025, 1:30:12 AM` | `20 / 20` |
| `nn_epoch` | `8/24/2025, 1:31:01 AM` | `25 / 25` |
| `softmax_regression_epoch_cpp` | `8/26/2025, 12:21:15 PM` | `25 / 25` |

- **底部代码归档说明**：原文提示为 *“After you have submitted all the problems, upload an archive with your code here. This is not used for autograding, but just as a reference for the instructors to check.”*（在提交完所有题目后，请在此上传包含你代码的压缩归档。该归档不用于自动评分，仅作为授课团队核查代码的参考）。
- **上传操作**：红色箭头指向左下角的紫色按钮 **Upload Code Archive**；按钮右侧的红色状态标签 `Code Not Uploaded` 提示当前尚未上传源码压缩包。

---

## 二、机器学习基础（Slides 9–12）

### Slide 09 · 章节导引：机器学习基础

![Slide 09：大纲高亮第二部分——机器学习基础](/assets/slides/lec02/slide-09.jpg)

大纲高亮第二项，进入第二部分：**机器学习基础**（Basics of machine learning）。

### Slide 10 · 机器学习即数据驱动编程：手写数字分类问题

![Slide 10：手写数字分类问题动机与 MNIST 数据集样本网格](/assets/slides/lec02/slide-10.jpg)

- 假设你想编写一个程序，将手写数字图像分类到对应的正确类别：$0, 1, \dots, 9$。
- 你**固然可以**（*could*）深入思考数字的本质特征，设法归纳出决定“哪种笔画形态对应哪个数字”的判断逻辑，再编写代码将这些规则显式实现出来。
- （尽管我自认还算是一名不错的程序员，但我并不觉得自己能把这件事手工写得很好。）
- **右侧图示说明**：展示 **MNIST 数据集**（MNIST Dataset）的 10 行 × 16 列手写数字灰度样本网格，直观呈现同一数字在不同书写者笔下的倾斜度、粗细、连笔和字形差异，说明手工规则难以覆盖此类多样性。

### Slide 11 · 机器学习即数据驱动编程：监督学习范式

![Slide 11：监督学习数据驱动编程流程图——训练数据输入机器学习算法产出预测模型 h](/assets/slides/lec02/slide-11.jpg)

- （监督）**机器学习方法**：收集一个带有已知标签的图像**训练集**（*training set*），并将其输入到一个**机器学习算法**（*machine learning algorithm*）中；如果设计得当，该算法会自动生成一个能够解决该任务的“程序”。
- **流程图详解**（自左向右以两个蓝色粗箭头串联三个方框）：
  1. **左侧方框——训练数据**（Training data）：由“手写数字图像与对应真实标签”组成的样本对序列，图中示例为 $(\text{手写图像 } 4,\; 4)$、$(\text{手写图像 } 5,\; 5)$、$(\text{手写图像 } 8,\; 8)$ 等，下方以省略号表示更多样本。
  2. **中间方框——机器学习算法**（Machine learning algorithm）：接收训练数据并自动学习映射关系。
  3. **右侧方框——模型 $h$**（Model $h$ such that）：算法输出的预测程序 $h$，满足：
     - $h(\text{手写图像 } 4) \approx 4$
     - $h(\text{手写图像 } 5) \approx 5$
     - $h(\text{手写图像 } 8) \approx 8$
     - $\vdots$

### Slide 12 · 机器学习算法的三大要素

![Slide 12：机器学习算法的三大构成要素——假设类、损失函数与优化方法](/assets/slides/lec02/slide-12.jpg)

每一个机器学习算法都由以下三个不同的要素组成：

1. **假设类**（The hypothesis class）：即“程序结构”，通过一组**参数**（*parameters*）进行参数化，用于描述如何将输入（例如数字图像）映射到输出（例如类别标签，或各个类别标签的概率分布）。
2. **损失函数**（The loss function）：用于刻画给定假设（即一组特定参数取值）在目标任务上表现得有多“好”的函数。
3. **优化方法**（An optimization method）：用于寻找一组参数的计算过程，使该组参数在训练集上的损失总和达到（近似）最小。

---

## 三、实例剖析：Softmax 回归（Slides 13–26）

### Slide 13 · 章节导引：Softmax 回归实例

![Slide 13：大纲高亮第三部分——实例：Softmax 回归](/assets/slides/lec02/slide-13.jpg)

大纲高亮第三项，进入第三部分：**实例：Softmax 回归**（Example: softmax regression）。以下将严格按照 Slide 12 的三大要素框架，逐一形式化并推导完整的 Softmax 回归算法。

### Slide 14 · 多分类问题设定

![Slide 14：k 类多分类问题的符号定义与 MNIST 维度示例](/assets/slides/lec02/slide-14.jpg)

考虑一个 **$k$ 类分类设定**（*k-class classification setting*），其中包含：

- **训练数据**：$x^{(i)} \in \mathbb{R}^n$，$y^{(i)} \in \{1, \dots, k\}$，其中 $i = 1, \dots, m$
- $n =$ 输入数据的维度（dimensionality of the input data）
- $k =$ 不同类别 / 标签的数量（number of different classes / labels）
- $m =$ 训练集中的数据点数量（number of points in the training set）

**示例**：$28 \times 28$ 分辨率的 MNIST 手写数字分类任务

- $n = 28 \cdot 28 = 784$
- $k = 10$
- $m = 60,000$

### Slide 15 · 线性假设函数

![Slide 15：线性假设函数的定义与参数矩阵维度](/assets/slides/lec02/slide-15.jpg)

我们的假设函数将输入 $x \in \mathbb{R}^n$ 映射为一个 $k$ 维向量：

$$h : \mathbb{R}^n \to \mathbb{R}^k$$

其中第 $i$ 个分量 $h_i(x)$ 表示样本标签属于第 $i$ 类的某种“置信度”度量（即“最可能”的预测结果是使 $h_i(x)$ 取最大值的坐标索引 $i$）。

**线性假设函数**（linear hypothesis function）使用一个**线性**算子（即矩阵乘法）来完成这一变换：

$$h_\theta(x) = \theta^T x$$

其中**参数**（*parameters*）为矩阵 $\theta \in \mathbb{R}^{n \times k}$。

### Slide 16 · 矩阵批量表示法

![Slide 16：矩阵批量形式的数据堆叠与线性假设前向计算 Xθ](/assets/slides/lec02/slide-16.jpg)

将数据与运算写成**矩阵批量**（*matrix batch*）形式往往更为便捷（而且出于计算效率考虑，这也是编写代码时应当采用的形式）：

$$X \in \mathbb{R}^{m \times n} = \begin{bmatrix} - & {x^{(1)}}^T & - \\ & \vdots & \\ - & {x^{(m)}}^T & - \end{bmatrix}, \qquad y \in \{1, \dots, k\}^m = \begin{bmatrix} y^{(1)} \\ \vdots \\ y^{(m)} \end{bmatrix}$$

此时，将线性假设函数作用于整批数据 $X$ 上，可以紧凑地写为单次矩阵乘法（注：原幻灯片左下角行写作 $h_\theta(x^m)^T$，即 $h_\theta(x^{(m)})^T$ 的简写）：

$$h_\theta(X) = \begin{bmatrix} - & h_\theta(x^{(1)})^T & - \\ & \vdots & \\ - & h_\theta(x^{(m)})^T & - \end{bmatrix} = \begin{bmatrix} - & {x^{(1)}}^T \theta & - \\ & \vdots & \\ - & {x^{(m)}}^T \theta & - \end{bmatrix} = X\theta$$

输出矩阵 $h_\theta(X) = X\theta \in \mathbb{R}^{m \times k}$ 的第 $i$ 行即为第 $i$ 个样本在 $k$ 个类别上的预测得分向量。

### Slide 17 · 损失函数 #1：分类误差

![Slide 17：分类误差（0-1 损失）的定义及其不可微缺陷](/assets/slides/lec02/slide-17.jpg)

分类任务中最简单的损失函数就是**分类误差**（classification error），即仅判断分类器是否预测出错：

$$\ell_{\text{err}}\big(h(x), y\big) = \begin{cases} 0 & \text{if } \arg\max_i h_i(x) = y \\ 1 & \text{otherwise} \end{cases}$$

- 我们通常使用该损失函数来评估分类器的**质量**（*quality*）。
- 但遗憾的是，分类误差并不适合用于**优化**（*optimization*，即寻找最优参数），因为它是**不可微的**（not differentiable）。

### Slide 18 · 损失函数 #2：Softmax / 交叉熵损失

![Slide 18：Softmax 概率归一化变换与交叉熵损失函数推导](/assets/slides/lec02/slide-18.jpg)

通过对假设函数输出的各个分量取指数并归一化（使其全部为正且总和为 $1$），将假设函数转化为一个“概率”分布：

$$z_i = p(\text{label} = i) = \frac{\exp\big(h_i(x)\big)}{\sum_{j=1}^k \exp\big(h_j(x)\big)} \iff z \equiv \operatorname{softmax}\big(h(x)\big)$$

随后，将损失定义为真实类别对应概率的（负）对数，这称为 **Softmax 损失**（*softmax loss*）或**交叉熵损失**（*cross-entropy loss*）：

$$\ell_{ce}\big(h(x), y\big) = -\log p(\text{label} = y) = -h_y(x) + \log \sum_{j=1}^k \exp\big(h_j(x)\big)$$

该损失函数关于 $h(x)$ 处处光滑可微，能够直接用于基于梯度的参数优化。

### Slide 19 · Softmax 回归优化问题

![Slide 19：一般经验风险最小化与 Softmax 回归优化问题形式化](/assets/slides/lec02/slide-19.jpg)

机器学习算法的第三个要素是求解对应优化问题的方法，即最小化训练集上的平均损失：

$$\operatorname*{minimize}_{\theta} \; \frac{1}{m} \sum_{i=1}^m \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)$$

具体到 **Softmax 回归**（即线性假设类搭配 Softmax 损失），优化问题写为：

$$\operatorname*{minimize}_{\theta} \; \frac{1}{m} \sum_{i=1}^m \ell_{ce}\big(\theta^T x^{(i)}, y^{(i)}\big)$$

那么，我们该如何求出求解这一优化问题的参数 $\theta$ 呢？

### Slide 20 · 优化方法：梯度下降（梯度定义与几何意义）

![Slide 20：矩阵输入标量输出函数的梯度矩阵定义与等高线法向几何图示](/assets/slides/lec02/slide-20.jpg)

对于一个矩阵输入、标量输出的函数 $f : \mathbb{R}^{n \times k} \to \mathbb{R}$，其**梯度**（*gradient*）定义为由全部偏导数组成的同形状矩阵：

$$\nabla_\theta f(\theta) \in \mathbb{R}^{n \times k} = \begin{bmatrix} \dfrac{\partial f(\theta)}{\partial \theta_{11}} & \cdots & \dfrac{\partial f(\theta)}{\partial \theta_{1k}} \\ \vdots & \ddots & \vdots \\ \dfrac{\partial f(\theta)}{\partial \theta_{n1}} & \cdots & \dfrac{\partial f(\theta)}{\partial \theta_{nk}} \end{bmatrix}$$

- **核心性质**：梯度指向函数 $f$ 在局部**增长最快**（*increases*）的方向。
- **右侧等高线图示说明**：横轴为 $\theta_2$、纵轴为 $\theta_1$，嵌套的灰色闭合曲线表示 $f(\theta)$ 的等高线（由内向外函数值递增）。在某条等高线上的黑点处，虚线为该点处的等高线切线，黑色实心箭头标为 $\nabla_\theta f(\theta)$，垂直于切线指向等高线外侧（函数值上升最陡的方向）。

### Slide 21 · 优化方法：梯度下降（迭代更新与学习率影响）

![Slide 21：梯度下降迭代公式及三种学习率 α=0.05、0.2、0.42 下的等高线优化轨迹对比](/assets/slides/lec02/slide-21.jpg)

为了**最小化**（*minimize*）一个函数，梯度下降算法通过沿**负梯度**方向反复迭代更新参数来推进：

$$\theta := \theta - \alpha \nabla_\theta f(\theta)$$

其中 $\alpha > 0$ 称为**步长**（*step size*）或**学习率**（*learning rate*）。

**下方三幅等高线轨迹图对比**（横轴为 $\theta_1 \in [0.0, 3.0]$，纵轴为 $\theta_2 \in [0.0, 3.0]$，蓝色同心椭圆为二次目标函数的等高线，极小值位于 $(1.0, 2.0)$ 附近，所有轨迹均从左下角 $(0.0, 0.0)$ 出发）：

| 学习率取值 | 优化轨迹视觉特征与行为分析 |
| :--- | :--- |
| **$\alpha = 0.05$**（左图） | 步长偏小：迭代点密集排列，沿平滑弯曲路径稳步向谷底中心收敛，过程稳定但所需步数较多。 |
| **$\alpha = 0.2$**（中图） | 步长适中：第一步跨越幅度较大，随后迅速沿山谷方向直达极小值附近，在较少迭代步内高效收敛。 |
| **$\alpha = 0.42$**（右图） | 步长过大：第一步直接越过中心谷底跳至右侧 $(2.5, 2.1)$ 附近，随后在狭窄等高线山谷两侧剧烈往复折返（锯齿形震荡），收敛效率显著下降。 |

### Slide 22 · 随机梯度下降（SGD）

![Slide 22：小批量随机梯度下降动机与标准迭代算法](/assets/slides/lec02/slide-22.jpg)

- 如果我们的目标函数（正如机器学习中的常见情形）是各个样本损失的**总和**（*sum*），我们并不希望每更新一次参数都要用全部样本来计算梯度。
- 相反，我们每次仅基于一个**小批量**（*minibatch*，即数据集的一个小子集划分）执行梯度更新，从而仅在数据上遍历一“趟”（single “pass”）就能完成大量参数更新：

**算法流程**：

- **重复执行**（Repeat）：
  1. 采样一个小批量数据 $X \in \mathbb{R}^{B \times n},\; y \in \{1, \dots, k\}^B$
  2. 更新参数：
     $$\theta := \theta - \frac{\alpha}{B} \sum_{i=1}^B \nabla_\theta \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)$$

### Slide 23 · Softmax 目标函数的梯度（第一步：对 logits 求导）

![Slide 23：交叉熵损失关于预测得分向量 h 的偏导数与向量形式梯度 z - e_y](/assets/slides/lec02/slide-23.jpg)

那么，如何计算 Softmax 目标函数的梯度？

$$\nabla_\theta \ell_{ce}(\theta^T x, y) = \; ?$$

我们先从推导 Softmax 损失本身对其输入向量 $h \in \mathbb{R}^k$ 的梯度开始：

$$\begin{aligned}
\frac{\partial \ell_{ce}(h, y)}{\partial h_i} &= \frac{\partial}{\partial h_i} \left( -h_y + \log \sum_{j=1}^k \exp h_j \right) \\
&= -1\{i = y\} + \frac{\exp h_i}{\sum_{j=1}^k \exp h_j}
\end{aligned}$$

其中指示函数 $1\{i = y\}$ 在 $i = y$ 时取 $1$，否则取 $0$。

因此，写成向量形式即为：

$$\nabla_h \ell_{ce}(h, y) = z - e_y, \qquad \text{其中 } z = \operatorname{softmax}(h)$$

（$e_y \in \mathbb{R}^k$ 为第 $y$ 个分量为 $1$、其余分量为 $0$ 的标准基向量 / one-hot 向量。）

### Slide 24 · Softmax 目标函数的梯度（两种求导思路）

![Slide 24：求解矩阵参数梯度 ∇_θ ℓ_ce(θ^T x, y) 的严谨方法与工程捷径对比](/assets/slides/lec02/slide-24.jpg)

那么，接下来如何计算关于参数矩阵的梯度 $\nabla_\theta \ell_{ce}(\theta^T x, y)$？

- 依据多元微积分的链式法则……但所有矩阵与向量的维度处理起来相当繁琐。
- **方法 #1**（又称“正统方法”，Approach #1, a.k.a. the right way）：严格使用矩阵微分学、雅可比矩阵（Jacobians）、克罗内克积（Kronecker products）以及向量化（vectorization）进行推导。
- **方法 #2**（又称“所有人实际都在用的速算野路子”，Approach #2, a.k.a. the hacky quick way that everyone actually does）：假装所有量都是标量，套用常规标量链式法则，然后通过重排和转置矩阵/向量使维度对齐 😱（**并且一定要用数值梯度检验你的答案**）。

### Slide 25 · “让我不好意思放进来的这一页……”：维度配平推导与批量梯度

![Slide 25：基于维度匹配的链式法则推导单样本梯度与矩阵批量梯度 X^T (Z - I_y)](/assets/slides/lec02/slide-25.jpg)

我们来计算损失函数的“导数”：

$$\begin{aligned}
\frac{\partial}{\partial \theta} \ell_{ce}(\theta^T x, y) &= \frac{\partial \ell_{ce}(\theta^T x, y)}{\partial \theta^T x} \frac{\partial \theta^T x}{\partial \theta} \\
&= (z - e_y)(x), \qquad \text{其中 } z = \operatorname{softmax}(\theta^T x)
\end{aligned}$$

- **原图彩色维度标注**：$(z - e_y)$ 以红色标出，下方注明为 **$k$ 维**（*k-dimensional*）；$(x)$ 以绿色标出，下方注明为 **$n$ 维**（*n-dimensional*）。
- **为了使最终梯度维度与 $\theta \in \mathbb{R}^{n \times k}$ 匹配**，将两个向量排布为外积形式：

$$\nabla_\theta \ell_{ce}(\theta^T x, y) \in \mathbb{R}^{n \times k} = x(z - e_y)^T$$

- **同样的过程也适用于“矩阵批量”形式的损失**（对批次内所有样本的损失求和）：

$$\nabla_\theta \ell_{ce}(X\theta, y) \in \mathbb{R}^{n \times k} = X^T (Z - I_y), \qquad Z = \operatorname{softmax}(X\theta)$$

其中 $X \in \mathbb{R}^{B \times n}$，$Z = \operatorname{softmax}(X\theta) \in \mathbb{R}^{B \times k}$ 表示按行施加 Softmax 后的预测概率矩阵，$I_y \in \{0, 1\}^{B \times k}$ 表示按行堆叠的真实标签 one-hot 矩阵（第 $i$ 行为 $e_{y^{(i)}}^T$）。矩阵乘法 $X^T(Z - I_y)$ 的形状恰好为 $(n \times B) \times (B \times k) = n \times k$，与参数矩阵 $\theta$ 完全一致。

### Slide 26 · 融会贯通：完整的 Softmax 回归算法

![Slide 26：完整的批量随机梯度下降 Softmax 回归算法总结与下讲预告](/assets/slides/lec02/slide-26.jpg)

尽管前面的推导过程看起来颇为复杂，但我们应当强调（注：原幻灯片存在轻微拼写笔误 `highly`，原意为 `highlight`）最终得到的算法实际上多么**简洁**（*simple*）：

- **重复执行，直至参数 / 损失收敛**（Repeat until parameters / loss converges）：
  1. 遍历训练集中的各个小批量 $X \in \mathbb{R}^{B \times n},\; y \in \{1, \dots, k\}^B$
  2. 更新参数：
     $$\theta := \theta - \frac{\alpha}{B} X^T (Z - I_y)$$
     （其中 $Z = \operatorname{softmax}(X\theta)$。）

- 这就是 **Softmax 回归算法的全部内容**。
- 正如你将在作业中看到的，这个极其简洁的线性算法在 MNIST 手写数字分类任务上就能取得**低于 8% 的错误率**，且仅需**几秒钟**即可运行完成。
- **下讲预告**：神经网络（Neural networks，又称“更花哨的假设类” / a.k.a. fancier hypothesis classes）。

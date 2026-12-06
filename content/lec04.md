本讲为 CMU 10-414/714《Deep Learning Systems: Algorithms and Implementation》（2026 年秋季学期，9 月 3 日，主讲人：陈天奇 Tianqi Chen）第 4 讲讲义完整中文翻译。本讲系统梳理了数值微分、符号微分、前向模式自动微分（Forward Mode AD）与反向模式自动微分（Reverse Mode AD）的原理与复杂度差异，重点推导了多分支计算图上的伴随量（Adjoint）累加规则、通用反向模式 AD 算法、基于扩展计算图（Extended Computational Graph）的现代实现范式，以及该算法向张量、高阶导数与复合数据结构的自然推广。

---

## 课程标题与讲义大纲（Slides 01–03）

### Slide 01 · 课程标题：自动微分（Automatic Differentiation）

![Slide 01：10-414/714 Deep Learning Systems——Automatic Differentiation 课程标题页](/assets/slides/lec04/slide-01.jpg)

- **课程编号与名称**：10-414/714 – Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Automatic Differentiation（自动微分）
- **学期**：Fall 2026（2026 年秋季学期）
- **授课教师**：Tianqi Chen（陈天奇，本讲主讲）与 Tim Dettmers
- **开课机构**：Carnegie Mellon University（卡内基梅隆大学）

### Slide 02 · 课程大纲（总览）

![Slide 02：本讲课程大纲总览——各类微分方法概述与反向模式自动微分](/assets/slides/lec04/slide-02.jpg)

本讲内容分为两大核心部分：

1. **各类微分方法概述**（General introduction to different differentiation methods）
2. **反向模式自动微分**（Reverse mode automatic differentiation）

### Slide 03 · 课程大纲（第一部分：各类微分方法概述）

![Slide 03：课程大纲——进入第一部分“各类微分方法概述”](/assets/slides/lec04/slide-03.jpg)

本讲第一部分首先聚焦于**各类微分方法概述**（General introduction to different differentiation methods），依次对比数值微分、符号微分、计算图表示以及前向模式自动微分。

---

## 各类微分方法概述（Slides 04–10）

### Slide 04 · 微分如何融入机器学习

![Slide 04：微分如何融入机器学习——假设类、Softmax 交叉熵损失与小批量 SGD 优化](/assets/slides/lec04/slide-04.jpg)

回顾前序课程：每一个机器学习算法都由以下三个核心要素构成：

1. **假设类（The hypothesis class）**：将输入 $x$ 通过带参数 $\theta$ 的模型（例如图中的卷积神经网络）映射为预测输出 $h_\theta(x)$。
2. **损失函数（The loss function）**：例如多分类 Softmax 交叉熵损失：

$$\ell(h_\theta(x), y) = -h_y(x) + \log \sum_{j=1}^k \exp\big(h_j(x)\big)$$

3. **优化方法（An optimization method）**：例如小批量随机梯度下降（Mini-batch SGD）：

$$\theta := \theta - \frac{\alpha}{B} \sum_{i=1}^B \nabla_\theta \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)$$

讲义中用红圈特别标出了梯度项 $\nabla_\theta \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)$，并总结道：**计算损失函数关于假设类参数的梯度，是机器学习中最普遍、最核心的计算操作。**

### Slide 05 · 数值微分（Numerical Differentiation）

![Slide 05：数值微分——前向有限差分与中心差分公式](/assets/slides/lec04/slide-05.jpg)

最直观的求导方式是直接根据偏导数的极限定义来计算局部梯度（前向有限差分）：

$$\frac{\partial f(\theta)}{\partial \theta_i} = \lim_{\epsilon \to 0} \frac{f(\theta + \epsilon e_i) - f(\theta)}{\epsilon}$$

其中 $e_i$ 为第 $i$ 个分量为 $1$、其余分量为 $0$ 的标准单位基向量。一种数值精度更高的梯度近似方式是使用**中心差分（Central Difference）**公式：

$$\frac{\partial f(\theta)}{\partial \theta_i} = \frac{f(\theta + \epsilon e_i) - f(\theta - \epsilon e_i)}{2\epsilon} + o(\epsilon^2)$$

然而，数值微分存在两大致命缺陷：
- **存在数值误差（Suffer from numerical error）**：既受步长 $\epsilon$ 带来的截断误差影响，又受浮点数相减导致的舍入误差（有效数字抵消）影响。
- **计算效率低下（Less efficient to compute）**：对于包含 $n$ 个参数的函数 $f(\theta)$，仅计算一次完整梯度就需要至少 $O(n)$ 次独立的前向求值。

### Slide 06 · 数值梯度检验（Numerical Gradient Checking）

![Slide 06：数值梯度检验——在单位球采样随机方向向量验证自动微分实现](/assets/slides/lec04/slide-06.jpg)

尽管数值微分不适合直接用于大规模模型训练，但它是**在单元测试用例（Unit Test Cases）中检验自动微分算法实现是否正确**的强有力工具。

为了避免对全部 $n$ 个坐标轴逐一做中心差分，可以从单位球（Unit Ball）中随机挑选一个方向向量 $\delta$，检验如下方向导数恒等式是否成立：

$$\delta^T \nabla_\theta f(\theta) = \frac{f(\theta + \epsilon \delta) - f(\theta - \epsilon \delta)}{2\epsilon} + o(\epsilon^2)$$

通过将自动微分算出的梯度 $\nabla_\theta f(\theta)$ 与随机方向 $\delta$ 做内积，并与右侧仅需两次前向求值的中心差分结果进行比对，即可高效、可靠地捕获自动微分实现中的错误。

### Slide 07 · 符号微分（Symbolic Differentiation）

![Slide 07：符号微分——加法、乘法、链式求导法则与连乘示例的冗余计算](/assets/slides/lec04/slide-07.jpg)

符号微分直接写出目标函数的解析表达式，并利用**加法法则、乘法法则与链式法则**推导梯度表达式：

- **加法法则（Sum Rule）**：

$$\frac{\partial \big(f(\theta) + g(\theta)\big)}{\partial \theta} = \frac{\partial f(\theta)}{\partial \theta} + \frac{\partial g(\theta)}{\partial \theta}$$

- **乘法法则（Product Rule）**：

$$\frac{\partial \big(f(\theta) g(\theta)\big)}{\partial \theta} = g(\theta)\frac{\partial f(\theta)}{\partial \theta} + f(\theta)\frac{\partial g(\theta)}{\partial \theta}$$

- **链式法则（Chain Rule）**：

$$\frac{\partial f(g(\theta))}{\partial \theta} = \frac{\partial f(g(\theta))}{\partial g(\theta)} \frac{\partial g(\theta)}{\partial \theta}$$

然而，**朴素地应用符号微分会导致严重的计算浪费（Wasted Computations）**与表达式膨胀。考虑如下连乘函数示例：

$$f(\theta) = \prod_{i=1}^n \theta_i, \qquad \frac{\partial f(\theta)}{\partial \theta_k} = \prod_{j \neq k}^{n} \theta_j$$

如果对每个 $k \in \{1, \dots, n\}$ 独立计算上述符号偏导表达式，每个偏导包含 $n-1$ 个因子的乘积（需要 $n-2$ 次乘法），因此计算全部 $n$ 个偏导数总共需要耗费 **$n(n-2)$ 次乘法**——而这些表达式之间实际上共享大量可复用的公共子乘积。

### Slide 08 · 计算图（Computational Graph）

![Slide 08：计算图表示与前向求值轨迹示例](/assets/slides/lec04/slide-08.jpg)

为了在微分过程中系统性地复用中间计算结果，我们将数学计算表示为**计算图（Computational Graph）**：
- **节点（Nodes）**：每个节点表示计算过程中的一个输入值或中间值（Intermediate Value）。
- **有向边（Edges）**：每条边表示算子之间的输入-输出依赖关系。

讲义引用 Baydin、Pearlmutter、Radul 与 Siskind 在 JMLR 综述论文《*Automatic differentiation in machine learning: a survey*》中的经典示例函数：

$$y = f(x_1, x_2) = \ln(x_1) + x_1 x_2 - \sin(x_2)$$

该计算图的拓扑结构如下（其中输入 $x_1, x_2$ 分别对应节点 $v_1, v_2$）：

```text
  x1 ──► (v1) ──(ln)──► (v3) ──(+)──► (v6) ──(-)──► (v7) ──► y
           │                           ▲              ▲
           └───(×)───► (v4) ───────────┘              │
           ▲                                          │
  x2 ──► (v2) ─────────────────(sin)───► (v5) ────────┘
```

在输入 $(x_1, x_2) = (2, 5)$ 处的**前向求值轨迹（Forward Evaluation Trace）**如下：

| 节点 | 算子表达式 | 在 $(x_1, x_2) = (2, 5)$ 处的前向求值结果 |
| :--- | :--- | :--- |
| $v_1$ | $x_1$ | $2$ |
| $v_2$ | $x_2$ | $5$ |
| $v_3$ | $\ln(v_1)$ | $\ln 2 \approx 0.693$ |
| $v_4$ | $v_1 \times v_2$ | $10$ |
| $v_5$ | $\sin(v_2)$ | $\sin 5 \approx -0.959$ |
| $v_6$ | $v_3 + v_4$ | $10.693$ |
| $v_7$ | $v_6 - v_5$ | $10.693 + 0.959 = 11.652$ |
| $y$ | $v_7$ | $11.652$ |

### Slide 09 · 前向模式自动微分（Forward Mode AD）

![Slide 09：前向模式自动微分（Forward Mode AD）的切向量定义与前向 AD 轨迹](/assets/slides/lec04/slide-09.jpg)

在**前向模式自动微分（Forward Mode AD）**中，选定某一个输入变量（此处为 $x_1$），为计算图中的每个节点 $v_i$ 定义其关于该输入的导数（切向量 / Tangent）：

$$\dot{v}_i = \frac{\partial v_i}{\partial x_1}$$

随后，我们可以沿着计算图的**前向拓扑序（Forward Topological Order）**，在执行前向求值的同时迭代计算出所有节点的 $\dot{v}_i$。对于示例函数 $y = f(x_1, x_2) = \ln(x_1) + x_1 x_2 - \sin(x_2)$ 在 $(x_1, x_2) = (2, 5)$ 处的前向求值轨迹（Forward evaluation trace）与前向 AD 轨迹（Forward AD trace）对比如下：

| 节点 | 前向求值 $v_i$ | 前向 AD 导数表达式 $\dot{v}_i = \frac{\partial v_i}{\partial x_1}$ | 数值结果 |
| :--- | :--- | :--- | :--- |
| $v_1$ | $x_1 = 2$ | $\dot{v}_1 = 1$ | $1$ |
| $v_2$ | $x_2 = 5$ | $\dot{v}_2 = 0$ | $0$ |
| $v_3$ | $\ln v_1 = 0.693$ | $\dot{v}_3 = \dot{v}_1 / v_1$ | $1 / 2 = 0.5$ |
| $v_4$ | $v_1 \times v_2 = 10$ | $\dot{v}_4 = \dot{v}_1 v_2 + \dot{v}_2 v_1$ | $1 \times 5 + 0 \times 2 = 5$ |
| $v_5$ | $\sin v_2 = -0.959$ | $\dot{v}_5 = \dot{v}_2 \cos(v_2)$ | $0 \times \cos 5 = 0$ |
| $v_6$ | $v_3 + v_4 = 10.693$ | $\dot{v}_6 = \dot{v}_3 + \dot{v}_4$ | $0.5 + 5 = 5.5$ |
| $v_7$ | $v_6 - v_5 = 11.652$ | $\dot{v}_7 = \dot{v}_6 - \dot{v}_5$ | $5.5 - 0 = 5.5$ |

最终在输出节点直接得到目标偏导数：

$$\frac{\partial y}{\partial x_1} = \dot{v}_7 = 5.5$$

### Slide 10 · 前向模式 AD 的局限性

![Slide 10：前向模式自动微分的局限性——多输入单输出场景需要 n 次前向遍历](/assets/slides/lec04/slide-10.jpg)

对于一般的多输入多输出函数 $f: \mathbb{R}^n \to \mathbb{R}^k$：
- 我们需要执行 **$n$ 次前向 AD 遍历（$n$ forward AD passes）**，才能分别求得函数关于每一个输入分量的梯度。
- 而在机器学习与深度学习中，我们最关心的情况往往是 **$k = 1$（标量损失函数）且 $n$ 非常大（海量模型参数）**。
- 为了高效解决这一问题，我们需要采用另一种自动微分方法——**反向模式自动微分（Reverse Mode AD）**。

---

## 反向模式自动微分（Slides 11–14）

### Slide 11 · 课程大纲（第二部分：反向模式自动微分）

![Slide 11：课程大纲——进入第二部分“反向模式自动微分”](/assets/slides/lec04/slide-11.jpg)

进入本讲第二部分：**反向模式自动微分（Reverse mode automatic differentiation）**。

### Slide 12 · 反向模式自动微分（Reverse Mode AD）与伴随量追踪

![Slide 12：反向模式自动微分（Reverse Mode AD）的伴随量定义与反向 AD 求值轨迹](/assets/slides/lec04/slide-12.jpg)

在**反向模式自动微分（Reverse Mode AD）**中，固定标量输出 $y$，为计算图中的每一个节点 $v_i$ 定义其**伴随量（Adjoint）**：

$$\bar{v}_i = \frac{\partial y}{\partial v_i}$$

与前向模式相反，在完成一次前向求值之后，我们可以沿着计算图的**反向拓扑序（Reverse Topological Order）**迭代计算出全部节点的伴随量 $\bar{v}_i$。

仍以 $y = f(x_1, x_2) = \ln(x_1) + x_1 x_2 - \sin(x_2)$ 在 $(x_1, x_2) = (2, 5)$ 处为例（前向求值轨迹为 $v_1=2, v_2=5, v_3=0.693, v_4=10, v_5=-0.959, v_6=10.693, v_7=11.652, y=v_7=11.652$），**反向 AD 求值轨迹（Reverse AD evaluation trace）**如下所示：

| 反向步骤 | 节点伴随量 $\bar{v}_i$ | 链式法则展开 | 数值计算结果 |
| :--- | :--- | :--- | :--- |
| 1 | $\bar{v}_7$ | $\dfrac{\partial y}{\partial v_7}$ | $1$ |
| 2 | $\bar{v}_6$ | $\bar{v}_7 \dfrac{\partial v_7}{\partial v_6} = \bar{v}_7 \times 1$ | $1$ |
| 3 | $\bar{v}_5$ | $\bar{v}_7 \dfrac{\partial v_7}{\partial v_5} = \bar{v}_7 \times (-1)$ | $-1$ |
| 4 | $\bar{v}_4$ | $\bar{v}_6 \dfrac{\partial v_6}{\partial v_4} = \bar{v}_6 \times 1$ | $1$ |
| 5 | $\bar{v}_3$ | $\bar{v}_6 \dfrac{\partial v_6}{\partial v_3} = \bar{v}_6 \times 1$ | $1$ |
| 6 | $\bar{v}_2$ | $\bar{v}_5 \dfrac{\partial v_5}{\partial v_2} + \bar{v}_4 \dfrac{\partial v_4}{\partial v_2} = \bar{v}_5 \times \cos v_2 + \bar{v}_4 \times v_1$ | $-0.284 + 2 = 1.716$ |
| 7 | $\bar{v}_1$ | $\bar{v}_4 \dfrac{\partial v_4}{\partial v_1} + \bar{v}_3 \dfrac{\partial v_3}{\partial v_1} = \bar{v}_4 \times v_2 + \bar{v}_3 \dfrac{1}{v_1}$ | $5 + \dfrac{1}{2} = 5.5$ |

仅通过**一次反向遍历**，我们就同时得到了输出 $y$ 关于所有输入变量 $x_1$ 和 $x_2$ 的偏导数（$\frac{\partial y}{\partial x_1} = \bar{v}_1 = 5.5$，$\frac{\partial y}{\partial x_2} = \bar{v}_2 = 1.716$）。

### Slide 13 · 多分支路径的伴随量推导

![Slide 13：多分支路径下的伴随量推导与局部伴随量（Partial Adjoint）定义](/assets/slides/lec04/slide-13.jpg)

在计算图中，单个节点常常会流向多个下游算子。如 Slide 13 中的示例图所示，节点 $v_1$ 同时被两条路径使用（分别流向 $v_2$ 和 $v_3$，最终汇合至 $v_4$ 并输出 $y$）：

```text
          ┌──► v2 ──┐
  v1 ─────┤         ├──► v4 ──► y
          └──► v3 ──┘
```

此时，输出 $y$ 可以写成关于 $v_2$ 和 $v_3$ 的函数 $y = f(v_2, v_3)$。应用多元链式法则，节点 $v_1$ 的伴随量为：

$$\bar{v}_1 = \frac{\partial y}{\partial v_1} = \frac{\partial f(v_2, v_3)}{\partial v_2} \frac{\partial v_2}{\partial v_1} + \frac{\partial f(v_2, v_3)}{\partial v_3} \frac{\partial v_3}{\partial v_1} = \bar{v}_2 \frac{\partial v_2}{\partial v_1} + \bar{v}_3 \frac{\partial v_3}{\partial v_1}$$

为了将多路径梯度的计算拆解开来，对每一对直接相连的输入-输出节点 $(i, j)$（即 $i$ 是 $j$ 的输入），定义**局部伴随量（Partial Adjoint）**：

$$\overline{v_{i \to j}} = \bar{v}_j \frac{\partial v_j}{\partial v_i}$$

于是，任意节点 $i$ 的总伴随量等于其所有后继节点 $j \in \text{next}(i)$ 传来的局部伴随量之和：

$$\bar{v}_i = \sum_{j \in \text{next}(i)} \overline{v_{i \to j}}$$

这一分解意味着：**我们可以先分别独立计算出各个局部伴随量，最后再将它们累加在一起。**

### Slide 14 · 通用反向模式 AD 算法

![Slide 14：通用反向模式 AD 算法伪代码及三处关键标注](/assets/slides/lec04/slide-14.jpg)

基于“局部伴随量分解 + 反向拓扑序遍历”，Slide 14 给出了完整的反向模式 AD 算法伪代码（并用红字标出了三处核心步骤）：

```python
def gradient(out):
    # 字典：记录每个节点收集到的局部伴随量列表
    # (Dictionary that records a list of partial adjoints of each node)
    node_to_grad = {out: [1]}

    for i in reverse_topo_order(out):
        # 将所有局部伴随量求和 (Sum up partial adjoints)
        v_bar_i = sum(node_to_grad[i])  # \bar{v}_i = \sum_j \overline{v_{i -> j}}

        for k in inputs(i):
            # 计算局部伴随量 \overline{v_{k -> i}} = \bar{v}_i * (\partial v_i / \partial v_k)
            v_bar_k_to_i = v_bar_i * partial_derivative(v_i, v_k)
            # 将局部伴随量“传播”给输入节点 (“Propagates” partial adjoint to its input)
            node_to_grad[k].append(v_bar_k_to_i)

    # 返回目标输入节点的伴随量 \overline{v_{input}}
    return adjoint of input v_input
```

该算法的核心逻辑由三部分组成：
1. **维护 `node_to_grad` 字典**：为每个节点保存一个列表，记录从各个消费者传来的局部伴随量（初始化时输出节点 `out` 的梯度列表为 `[1]`）。
2. **汇总求和（Sum up partial adjoints）**：在反向拓扑序访问节点 $i$ 时，将其列表中已收集到的所有局部伴随量相加，得到总伴随量 $\bar{v}_i = \sum_j \overline{v_{i \to j}}$。
3. **反向传播（Propagates partial adjoint to its input）**：遍历节点 $i$ 的每一个输入 $k \in \text{inputs}(i)$，计算局部伴随量 $\overline{v_{k \to i}} = \bar{v}_i \frac{\partial v_i}{\partial v_k}$，并追加到 `node_to_grad[k]` 中。

---

## 通过扩展计算图实现反向模式 AD（Slides 15–21）

### Slide 15 · 通过扩展计算图实现反向模式 AD：问题提出与前向图

![Slide 15：如何构造用于计算伴随量值的计算图——问题提出与示例前向计算图](/assets/slides/lec04/slide-15.jpg)

在前面的手算示例中，我们直接算出了伴随量的数值。然而在深度学习框架中，一个更关键的问题是：
> **如何构建一个计算图（Computational Graph），由这个图本身来计算伴随量的值？**

答案是：依然运行同一套 `gradient(out)` 算法，但算法中的每一步运算（初始化常量、求和、乘法、恒等映射等）不再直接返回裸浮点数值，而是**在原计算图的基础上创建新的计算节点与有向边**。

Slide 15 给出了接下来逐步追踪（Slides 15–20）所使用的前向计算图示例：
- $v_1$：输入节点；
- $v_2 = \exp(v_1)$；
- 常量节点 $1$；
- $v_3 = v_2 + 1$（由 $v_2$ 与常量 $1$ 相加）；
- $v_4 = v_2 \times v_3$（由 $v_2$ 与 $v_3$ 相乘并输出）。

注意节点 $v_2$ 同时被 $v_3$ 和 $v_4$ 两条路径使用。

### Slide 16 · 扩展计算图构造（第 1 步：i = 4 汇总输出伴随量）

![Slide 16：扩展计算图构造第 1 步——在 i = 4 处通过 id 算子生成输出伴随节点 \bar{v}_4](/assets/slides/lec04/slide-16.jpg)

开始沿反向拓扑序执行 `gradient(out)`，当前红色箭头指向伪代码中的汇总行 $\bar{v}_i = \sum_j \overline{v_{i \to j}} = \text{sum}(\text{node\_to\_grad}[i])$，当前访问节点 $i = 4$：

- 初始化 `node_to_grad = {4: [1]}`，并在扩展图右侧创建一个红色常量节点 `1`。
- 访问 $i = 4$ 时，对列表 `[1]` 求和：由于只有一个元素，通过恒等函数 $\mathrm{id}$（`NOTE: id is identity function`）构造出红色伴随节点 $\bar{v}_4$。
- 此时字典状态框中的内容为：

```text
i = 4
node_to_grad: {
  4: [\bar{v}_4]
}
```

### Slide 17 · 扩展计算图构造（第 2 步：i = 4 向输入 v2, v3 传播）

![Slide 17：扩展计算图构造第 2 步——i = 4 向输入 v_2 和 v_3 传播局部伴随量，复用前向节点 v_3 和 v_2](/assets/slides/lec04/slide-17.jpg)

红色箭头移至伪代码中的 `append \overline{v_{k->i}} to node_to_grad[k]`，仍处于 $i = 4$ 阶段，向其两个输入节点 $v_2$ 与 $v_3$ 反向传播局部伴随量：

- 由于前向运算为 $v_4 = v_2 \times v_3$，其对两个输入的局部偏导分别为 $\frac{\partial v_4}{\partial v_2} = v_3$ 和 $\frac{\partial v_4}{\partial v_3} = v_2$。
- 在右侧扩展图中新增两个红色乘法算子节点（`×`）：
  - 节点 $\overline{v_{2 \to 4}} = \bar{v}_4 \times v_3$（直接连边复用前向节点 $v_3$）；
  - 节点 $\bar{v}_3 = \bar{v}_4 \times v_2$（直接连边复用前向节点 $v_2$；因 $v_3$ 仅有 $v_4$ 一个后继，图中直接记为 $\bar{v}_3$）。
- 此时字典状态框更新为：

```text
i = 4
node_to_grad: {
  2: [\overline{v_{2->4}}]
  3: [\bar{v}_3]
  4: [\bar{v}_4]
}
```

### Slide 18 · 扩展计算图构造（第 3 步：i = 3 汇总并向 v2 传播）

![Slide 18：扩展计算图构造第 3 步——i = 3 通过 id 算子将梯度传播至 v_2，生成节点 \overline{v_{2->3}}](/assets/slides/lec04/slide-18.jpg)

红色箭头仍停留在 `append` 行，当前反向拓扑序进入节点 $i = 3$：

- 节点 $3$ 的列表中只有一项 $\bar{v}_3$，汇总后即得 $\bar{v}_3$。
- 前向运算为 $v_3 = v_2 + 1$，因此关于输入 $v_2$ 的局部偏导为 $\frac{\partial v_3}{\partial v_2} = 1$（常量节点 $1$ 无需计算梯度）。
- 在扩展图中通过恒等函数 $\mathrm{id}$ 从 $\bar{v}_3$ 连出红色节点 $\overline{v_{2 \to 3}} = \mathrm{id}(\bar{v}_3)$，并将其追加到节点 $2$ 的列表中。
- 此时字典状态框更新为：

```text
i = 3
node_to_grad: {
  2: [\overline{v_{2->4}}, \overline{v_{2->3}}]
  3: [\bar{v}_3]
  4: [\bar{v}_4]
}
```

### Slide 19 · 扩展计算图构造（第 4 步：i = 2 汇总多分支局部伴随量）

![Slide 19：扩展计算图构造第 4 步——i = 2 处新增加法节点将 \overline{v_{2->4}} 与 \overline{v_{2->3}} 求和为 \bar{v}_2](/assets/slides/lec04/slide-19.jpg)

红色箭头回到汇总行 `sum(node_to_grad[i])`，当前反向拓扑序进入节点 $i = 2$：

- 节点 $2$ 在字典中的列表此时包含来自 $v_4$ 与 $v_3$ 两条路径的局部伴随量 `[\overline{v_{2->4}}, \overline{v_{2->3}}]`。
- 因此，在扩展计算图中新增一个红色加法算子节点（`+`），将 $\overline{v_{2 \to 4}}$ 与 $\overline{v_{2 \to 3}}$ 相加，生成总伴随量节点 $\bar{v}_2$。
- 此时字典状态框为：

```text
i = 2
node_to_grad: {
  2: [\overline{v_{2->4}}, \overline{v_{2->3}}]
  3: [\bar{v}_3]
  4: [\bar{v}_4]
}
```

### Slide 20 · 扩展计算图构造（第 5 步：i = 2 向输入 v1 传播）

![Slide 20：扩展计算图构造第 5 步——复用前向节点 v_2 构建乘法节点 \bar{v}_1 = \bar{v}_2 \times v_2，完成扩展计算图](/assets/slides/lec04/slide-20.jpg)

红色箭头再次移至 `append` 行，完成 $i = 2$ 向其唯一输入 $v_1$ 的反向传播：

- 前向运算为 $v_2 = \exp(v_1)$，其导数具有非常优美的自指性质：

$$\frac{\partial v_2}{\partial v_1} = \exp(v_1) = v_2$$

- 在扩展图中新增一个红色乘法算子节点（`×`），将 $\bar{v}_2$ 与前向计算图中的节点 $v_2$ 相乘，直接构造出节点 $\bar{v}_1 = \bar{v}_2 \times v_2$——**巧妙复用已经算出的前向节点 $v_2$，无需再次计算 $\exp(v_1)$**。
- 此时字典状态框更新为：

```text
i = 2
node_to_grad: {
  1: [\bar{v}_1]
  2: [\overline{v_{2->4}}, \overline{v_{2->3}}]
  3: [\bar{v}_3]
  4: [\bar{v}_4]
}
```

最后再处理 $i = 1$（输入节点无前驱输入），算法返回输入伴随节点 $\bar{v}_1$。至此，整张**扩展计算图（Extended Computational Graph）**构造完毕！

### Slide 21 · 反向模式 AD vs 传统反向传播（Backprop）

![Slide 21：传统反向传播（左，沿原前向图反向执行）与扩展计算图反向模式 AD（右，构建独立伴随节点）对比](/assets/slides/lec04/slide-21.jpg)

Slide 21 将上述两种实现范式进行了直观对比：

- **左侧：传统反向传播（Backprop）**
  - 直接在**同一张前向计算图**上沿边反向运行求导操作（图中红色箭头直接附着在原黑色图边上反向传播）。
  - 被第一代深度学习框架广泛采用（如 `caffe`、`cuda-convnet`）。
- **右侧：通过扩展计算图实现反向模式 AD（Reverse mode AD by extending computational graph）**
  - 为伴随量计算构建**独立的图节点（Separate graph nodes for adjoints）**，并与原前向图连接成一张更大的统一计算图。
  - 被现代深度学习框架广泛采用（如 PyTorch、TensorFlow、JAX 以及本课程实现的 Needle）。

---

## 反向模式 AD 的推广与讨论（Slides 22–25）

### Slide 22 · 张量上的反向模式 AD（Reverse Mode AD on Tensors）

![Slide 22：张量（矩阵）上的反向模式 AD——从标量元素推导至紧凑矩阵形式 \bar{X} = \bar{Z} W^T](/assets/slides/lec04/slide-22.jpg)

在深度学习系统中，计算图中的节点通常是矩阵或高维张量。以矩阵乘法（`matmul`）节点为例：输入矩阵 $X, W$ 经过 `matmul` 得到矩阵 $Z$，再经过 $f$ 得到 $v$ 并最终输出标量 $y$。

首先，为张量（矩阵）节点 $Z \in \mathbb{R}^{m \times n}$ 定义与其**形状完全相同**的伴随矩阵 $\bar{Z} \in \mathbb{R}^{m \times n}$：

$$\bar{Z} = \begin{bmatrix} \dfrac{\partial y}{\partial Z_{1,1}} & \cdots & \dfrac{\partial y}{\partial Z_{1,n}} \\[8pt] \cdots & \cdots & \cdots \\[6pt] \dfrac{\partial y}{\partial Z_{m,1}} & \cdots & \dfrac{\partial y}{\partial Z_{m,n}} \end{bmatrix}$$

下面对比前向计算与反向求值的**标量展开形式**与**矩阵形式**：

- **前向求值轨迹（Forward evaluation trace）**：
  - 标量形式：

$$Z_{ij} = \sum_k X_{ik} W_{kj}, \qquad v = f(Z)$$

  - 前向矩阵形式（Forward matrix form）：

$$Z = XW, \qquad v = f(Z)$$

- **反向求值（Reverse evaluation）**：
  - 标量形式（Reverse evaluation in scalar form）：固定元素 $X_{i,k}$，它参与了 $Z$ 第 $i$ 行所有元素 $Z_{i,j}$ 的计算，应用多路径伴随累加规则：

$$\overline{X_{i,k}} = \sum_j \frac{\partial Z_{i,j}}{\partial X_{i,k}} \bar{Z}_{i,j} = \sum_j W_{k,j} \bar{Z}_{i,j}$$

  - 反向矩阵形式（Reverse matrix form）：将上述求和还原为紧凑的矩阵乘法：

$$\bar{X} = \bar{Z} W^T$$

  - （同理可得权重矩阵的伴随量为 $\bar{W} = X^T \bar{Z}$。）

由此可见，张量级计算图完全沿用同一套反向模式 AD 算法，只需为每个张量算子定义对应的张量级伴随传播规则即可。

### Slide 23 · 课堂讨论：Backprop 与扩展计算图 AD 的优缺点

![Slide 23：课堂讨论——Backprop 与基于扩展计算图的反向模式 AD 各自有哪些优缺点](/assets/slides/lec04/slide-23.jpg)

**课堂讨论问题（Discussions）**：传统反向传播（Backprop）与基于扩展计算图的反向模式 AD 各自有哪些优缺点（What are the pros/cons of backprop and reverse mode AD）？

- **扩展计算图 AD 的优势**：
  - 反向求导结果本身仍然是一张标准的计算图，因此可以无缝支持**高阶导数（梯度的梯度）**。
  - 前向与反向计算共享同一套算子原语与图表示，现代深度学习编译器可以在整张扩展图上统一执行**算子融合、公共子表达式消除（CSE）与死代码消除（DCE）**等全局图优化，且天然适应动态计算图与复杂共享分支拓扑。
- **传统 Backprop 的特点**：
  - 结构紧凑，无需在运行时动态分配额外的反向图节点对象，在固定拓扑网络中更容易做静态原地显存规划与内存复用。
  - 局限在于难以自然支持动态控制流，也无法直接对“反向传播过程本身”再次自动求导以获得高阶导数。

### Slide 24 · 高阶导数：处理梯度的梯度

![Slide 24：处理梯度的梯度——反向模式 AD 的结果仍是计算图，可再次对其运行反向模式 AD](/assets/slides/lec04/slide-24.jpg)

采用扩展计算图范式带来了一个非常优雅的性质，能够直接**处理梯度的梯度（Handling gradient of gradient）**：

1. **反向模式 AD 的输出仍然是一张计算图**（The result of reverse mode AD is still a computational graph）。
2. 我们可以将梯度节点进一步与其他算子组合（例如构造包含梯度范数的正则项或高阶目标），从而进一步扩展这张图，然后**在这张扩展图上再次运行反向模式 AD**，即可自动求出高阶梯度。
3. 这一功能将在**作业 1（Part of homework 1）**中亲自实现与验证。

### Slide 25 · 复合数据结构上的反向模式 AD

![Slide 25：复合数据结构上的反向模式 AD——以字典 lookup("cat") 为例](/assets/slides/lec04/slide-25.jpg)

反向模式 AD 甚至可以进一步推广到**通用数据结构（Data Structures）**上。Slide 25 以一个包含字典查找 `lookup("cat")` 的计算图为例：

- **前向计算图与前向求值轨迹（Forward evaluation trace）**：
  - 构造字典：$d = \{\text{"cat"}: a_0,\; \text{"dog"}: a_1\}$
  - 键值查找：$b = d[\text{"cat"}]$
  - 后续计算：$v = f(b)$，最终输出标量 $y$。
- **定义伴随数据结构（Define adjoint data structure）**：
  - 为字典 $d$ 定义同构的伴随字典（注：原幻灯片右上方将 $a_1$ 误印为 $1$，此处按前向定义 $a_1$ 给出）：

$$\bar{d} = \left\{\text{"cat"}: \frac{\partial y}{\partial a_0},\; \text{"dog"}: \frac{\partial y}{\partial a_1}\right\}$$

- **反向求值（Reverse evaluation）**：
  - 先计算节点 $b$ 的伴随量：

$$\bar{b} = \frac{\partial v}{\partial b} \bar{v}$$

  - 经过 `lookup("cat")` 的反向传播规则，构造稀疏伴随字典：

$$\bar{d} = \{\text{"cat"}: \bar{b}\}$$

  - 未被查询的键 `"dog"` 对应的偏导数隐式为 $0$，无需显式存储。

**核心工程启示（Key take away）**：只要为某种数据结构定义好“伴随值（Adjoint value）”——通常采用与前向值相同的数据类型（Same data type as the forward value）——并定义好对应的伴随传播规则（Adjoint propagation rule），**同一套反向模式 AD 算法就可以原封不动地工作**（注：幻灯片中 `sample algorithm` 为 `same algorithm` 之笔误）。

在我们的教学框架（Needle）中，不需要支持任意通用字典形式的自动微分，但可能会支持**元组值（Tuple values）**（例如支持返回多个张量的算子）。

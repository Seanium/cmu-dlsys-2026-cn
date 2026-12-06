本讲对应 CMU 10-414/714 *Deep Learning Systems: Algorithms and Implementation*（Fall 2026）第 4 讲 **Automatic Differentiation**（自动微分），由陈天奇（Tianqi Chen）主讲。承接上一讲（[Lecture 03](../lec03/)）的手动反向传播，本讲依次梳理数值微分、符号微分、计算图与前向模式自动微分，重点推导多分支计算图上的反向模式自动微分（Reverse Mode AD）算法与基于扩展计算图的现代框架实现范式，并将其推广至张量、高阶导数与复合数据结构。

---

## 课程标题与讲义大纲（Slides 01–03）

### Slide 01 · 课程标题：自动微分

![Slide 01：10-414/714 自动微分课程标题页](/assets/slides/lec04/slide-01.jpg)

- **课程编号与名称**：10-414/714 – Deep Learning Systems: Algorithms and Implementation（深度学习系统：算法与实现）
- **本讲主题**：Automatic Differentiation（自动微分）
- **学期**：Fall 2026（2026 年秋季学期）
- **授课教师**：Tianqi Chen（陈天奇，本讲主讲）与 Tim Dettmers
- **所属院校**：Carnegie Mellon University（卡内基梅隆大学）

### Slide 02 · 课程大纲（总览）

![Slide 02：本讲课程大纲总览](/assets/slides/lec04/slide-02.jpg)

本讲内容分为两个部分：

1. **不同微分方法的总体介绍**（General introduction to different differentiation methods）
2. **反向模式自动微分**（Reverse mode automatic differentiation）

### Slide 03 · 大纲导航：第一部分

![Slide 03：大纲导航——进入第一部分不同微分方法总体介绍](/assets/slides/lec04/slide-03.jpg)

大纲导航页高亮第一部分 **不同微分方法的总体介绍**（General introduction to different differentiation methods），将第二部分 **反向模式自动微分**（Reverse mode automatic differentiation）置灰待讲。

---

## 一、不同微分方法的总体介绍（Slides 04–10）

### Slide 04 · 微分如何融入机器学习

![Slide 04：微分如何融入机器学习三要素](/assets/slides/lec04/slide-04.jpg)

回顾前序内容：每个机器学习算法都由三个核心要素构成：

1. **假设类**（The hypothesis class）：图示输入图像 $x$（小狗照片）经多层神经网络（卷积特征提取结构）映射为预测输出 $h_\theta(x)$。
2. **损失函数**（The loss function）：以多分类 Softmax 交叉熵损失为例：

$$
l(h_\theta(x), y) = -h_y(x) + \log \sum_{j=1}^k \exp\big(h_j(x)\big)
$$

3. **优化方法**（An optimization method）：以小批量随机梯度下降（Mini-batch SGD）为例：

$$
\theta := \theta - \frac{\alpha}{B} \sum_{i=1}^B \nabla_\theta \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)
$$

幻灯片用红色椭圆圈出了梯度项 $\nabla_\theta \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)$，并总结：**计算损失函数关于假设类参数的梯度，是机器学习中最常见的核心操作。**

### Slide 05 · 数值微分

![Slide 05：数值微分——前向有限差分与中心差分公式](/assets/slides/lec04/slide-05.jpg)

**数值微分**（Numerical differentiation）最直接的做法是按偏导数的极限定义计算偏梯度（前向有限差分）：

$$
\frac{\partial f(\theta)}{\partial \theta_i} = \lim_{\epsilon \to 0} \frac{f(\theta + \epsilon e_i) - f(\theta)}{\epsilon}
$$

其中 $e_i$ 是第 $i$ 个分量为 $1$、其余分量为 $0$ 的标准单位基向量。一种数值精度更高的梯度近似方法是**中心差分**（Central difference）：

$$
\frac{\partial f(\theta)}{\partial \theta_i} = \frac{f(\theta + \epsilon e_i) - f(\theta - \epsilon e_i)}{2\epsilon} + o(\epsilon^2)
$$

核心缺点：

- **存在数值误差**（Suffer from numerical error）：步长 $\epsilon$ 偏大会引入截断误差，偏小则受浮点数相减导致的舍入误差（有效数字抵消）影响。
- **计算效率低下**（Less efficient to compute）：对 $n$ 维参数 $\theta$ 逐分量求偏导至少需要 $O(n)$ 次独立的前向函数求值。

### Slide 06 · 数值梯度检验

![Slide 06：数值梯度检验——随机方向中心差分恒等式](/assets/slides/lec04/slide-06.jpg)

尽管数值微分不适合直接用于大规模模型训练，它却是在**单元测试用例**（unit test cases）中校验自动微分算法实现的强有力工具（原文 `implement` 为 `implementation` 的简写）。

从单位球（unit ball）中随机选取方向向量 $\delta$，检验如下方向导数恒等式：

$$
\delta^T \nabla_\theta f(\theta) = \frac{f(\theta + \epsilon \delta) - f(\theta - \epsilon \delta)}{2\epsilon} + o(\epsilon^2)
$$

该检验将自动微分算出的完整梯度 $\nabla_\theta f(\theta)$ 与随机方向 $\delta$ 做内积，仅需右侧两次前向求值即可比对结果，避免对全部 $n$ 个参数坐标逐一执行有限差分。

### Slide 07 · 符号微分

![Slide 07：符号微分法则与连乘示例的冗余计算](/assets/slides/lec04/slide-07.jpg)

**符号微分**（Symbolic differentiation）直接写出函数的解析公式，并运用加法法则、乘法法则与链式法则推导梯度表达式：

- **加法法则**（Sum rule）：

$$
\frac{\partial \big(f(\theta) + g(\theta)\big)}{\partial \theta} = \frac{\partial f(\theta)}{\partial \theta} + \frac{\partial g(\theta)}{\partial \theta}
$$

- **乘法法则**（Product rule）：

$$
\frac{\partial \big(f(\theta) g(\theta)\big)}{\partial \theta} = g(\theta)\frac{\partial f(\theta)}{\partial \theta} + f(\theta)\frac{\partial g(\theta)}{\partial \theta}
$$

- **链式法则**（Chain rule）：

$$
\frac{\partial f(g(\theta))}{\partial \theta} = \frac{\partial f(g(\theta))}{\partial g(\theta)} \frac{\partial g(\theta)}{\partial \theta}
$$

朴素地展开符号求导会导致严重的**冗余计算**（wasted computations）。以连乘函数为例：

$$
f(\theta) = \prod_{i=1}^n \theta_i, \qquad \frac{\partial f(\theta)}{\partial \theta_k} = \prod_{j \neq k}^{n} \theta_j
$$

（注：原幻灯片在偏导数分子处漏印偏导符号 $\partial$，写作 $\frac{f(\theta)}{\partial \theta_k}$，其数学含义为 $\frac{\partial f(\theta)}{\partial \theta_k}$。）

若对每个 $k \in \{1, \dots, n\}$ 独立求值上述符号表达式，每个偏导需要 $n - 2$ 次乘法，计算全部 $n$ 个偏梯度共耗费 $n(n - 2)$ 次乘法——大量公共子乘积被重复计算而未复用。

### Slide 08 · 计算图

![Slide 08：计算图结构与前向求值轨迹](/assets/slides/lec04/slide-08.jpg)

为复用中间结果，将计算过程表示为有向无环的**计算图**（Computational graph）：每个节点代表计算中的一个（中间）值，每条有向边表示输入与输出之间的依赖关系。

以二元标量函数为例：

$$
y = f(x_1, x_2) = \ln(x_1) + x_1 x_2 - \sin x_2
$$

左侧计算图中的节点与算子连接关系如下：

```text
  x1 ──► (v1) ──(ln)──► (v3) ──(+)──► (v6) ──(-)──► (v7) ──► y
           │                           ▲              ▲
           └───(×)───► (v4) ───────────┘              │
           ▲                                          │
  x2 ──► (v2) ─────────────────(sin)───► (v5) ────────┘
```

右侧给出在 $(x_1, x_2) = (2, 5)$ 处的**前向求值轨迹**（Forward evaluation trace）：

| 节点 | 表达式 | 数值结果 |
| :--- | :--- | :--- |
| $v_1$ | $x_1$ | $2$ |
| $v_2$ | $x_2$ | $5$ |
| $v_3$ | $\ln v_1 = \ln 2$ | $0.693$ |
| $v_4$ | $v_1 \times v_2$ | $10$ |
| $v_5$ | $\sin v_2 = \sin 5$ | $-0.959$ |
| $v_6$ | $v_3 + v_4$ | $10.693$ |
| $v_7$ | $v_6 - v_5 = 10.693 + 0.959$ | $11.652$ |
| $y$ | $v_7$ | $11.652$ |

- **脚注出处**：本例改编自 A. G. Baydin, B. A. Pearlmutter, A. A. Radul, and J. M. Siskind, *Automatic differentiation in machine learning: a survey*, JMLR。

### Slide 09 · 前向模式自动微分

![Slide 09：前向模式自动微分定义与前向 AD 轨迹](/assets/slides/lec04/slide-09.jpg)

在**前向模式自动微分**（Forward mode AD）中，固定一个输入变量（此处为 $x_1$），为计算图中的每个节点 $v_i$ 定义其关于该输入的导数：

$$
\dot{v}_i = \frac{\partial v_i}{\partial x_1}
$$

随后沿着计算图的**前向拓扑序**（forward topological order）迭代计算每个节点的 $\dot{v}_i$。对于 $y = f(x_1, x_2) = \ln(x_1) + x_1 x_2 - \sin x_2$ 在 $(x_1, x_2) = (2, 5)$ 处，左侧**前向求值轨迹**（Forward evaluation trace）与右侧**前向 AD 轨迹**（Forward AD trace）逐行对应如下：

| 节点 | 前向求值轨迹 $v_i$ | 前向 AD 轨迹 $\dot{v}_i = \partial v_i / \partial x_1$ | 数值结果 |
| :--- | :--- | :--- | :--- |
| $v_1$ | $x_1 = 2$ | $\dot{v}_1 = 1$ | $1$ |
| $v_2$ | $x_2 = 5$ | $\dot{v}_2 = 0$ | $0$ |
| $v_3$ | $\ln v_1 = \ln 2 = 0.693$ | $\dot{v}_3 = \dot{v}_1 / v_1$ | $0.5$ |
| $v_4$ | $v_1 \times v_2 = 10$ | $\dot{v}_4 = \dot{v}_1 v_2 + \dot{v}_2 v_1 = 1 \times 5 + 0 \times 2$ | $5$ |
| $v_5$ | $\sin v_2 = \sin 5 = -0.959$ | $\dot{v}_5 = \dot{v}_2 \cos v_2 = 0 \times \cos 5$ | $0$ |
| $v_6$ | $v_3 + v_4 = 10.693$ | $\dot{v}_6 = \dot{v}_3 + \dot{v}_4 = 0.5 + 5$ | $5.5$ |
| $v_7$ | $v_6 - v_5 = 10.693 + 0.959 = 11.652$ | $\dot{v}_7 = \dot{v}_6 - \dot{v}_5 = 5.5 - 0$ | $5.5$ |
| $y$ | $v_7 = 11.652$ | — | — |

由此直接得到输出关于 $x_1$ 的偏导数：

$$
\frac{\partial y}{\partial x_1} = \dot{v}_7 = 5.5
$$

### Slide 10 · 前向模式 AD 的局限性

![Slide 10：前向模式 AD 的局限性](/assets/slides/lec04/slide-10.jpg)

- 对于函数 $f: \mathbb{R}^n \to \mathbb{R}^k$，前向模式 AD 需要执行 $n$ 次前向遍历（forward AD passes），才能求得输出关于每一个输入分量的梯度。
- 机器学习中最常面对的是 $k = 1$（标量损失）且 $n$ 极大（海量模型参数）的情形。
- 为了高效解决这一问题，需要引入另一种自动微分模式。

---

## 二、反向模式自动微分（Slides 11–14）

### Slide 11 · 大纲导航：第二部分

![Slide 11：大纲导航——进入第二部分反向模式自动微分](/assets/slides/lec04/slide-11.jpg)

大纲导航页将第一部分 **不同微分方法的总体介绍**（General introduction to different differentiation methods）置灰，高亮第二部分 **反向模式自动微分**（Reverse mode automatic differentiation）。

### Slide 12 · 反向模式自动微分与伴随量轨迹

![Slide 12：反向模式自动微分——伴随量定义与反向 AD 求值轨迹](/assets/slides/lec04/slide-12.jpg)

在**反向模式自动微分**（Reverse mode AD）中，固定标量输出 $y$，为计算图中的每个节点 $v_i$ 定义**伴随量**（adjoint）：

$$
\bar{v}_i = \frac{\partial y}{\partial v_i}
$$

在完成一次前向求值后，沿着计算图的**反向拓扑序**（reverse topological order）迭代计算所有节点的 $\bar{v}_i$。

仍以 $y = f(x_1, x_2) = \ln(x_1) + x_1 x_2 - \sin x_2$ 在 $(x_1, x_2) = (2, 5)$ 处为例，左侧为相同的计算图与前向求值轨迹（$v_1 = 2$，$v_2 = 5$，$v_3 = \ln 2 = 0.693$，$v_4 = 10$，$v_5 = \sin 5 = -0.959$，$v_6 = 10.693$，$v_7 = 11.652$，$y = v_7 = 11.652$），右侧给出**反向 AD 求值轨迹**（Reverse AD evaluation trace）：

| 反向步骤 | 伴随量 | 链式法则展开 | 数值结果 |
| :--- | :--- | :--- | :--- |
| 1 | $\bar{v}_7$ | $\dfrac{\partial y}{\partial v_7}$ | $1$ |
| 2 | $\bar{v}_6$ | $\bar{v}_7 \dfrac{\partial v_7}{\partial v_6} = \bar{v}_7 \times 1$ | $1$ |
| 3 | $\bar{v}_5$ | $\bar{v}_7 \dfrac{\partial v_7}{\partial v_5} = \bar{v}_7 \times (-1)$ | $-1$ |
| 4 | $\bar{v}_4$ | $\bar{v}_6 \dfrac{\partial v_6}{\partial v_4} = \bar{v}_6 \times 1$ | $1$ |
| 5 | $\bar{v}_3$ | $\bar{v}_6 \dfrac{\partial v_6}{\partial v_3} = \bar{v}_6 \times 1$ | $1$ |
| 6 | $\bar{v}_2$ | $\bar{v}_5 \dfrac{\partial v_5}{\partial v_2} + \bar{v}_4 \dfrac{\partial v_4}{\partial v_2} = \bar{v}_5 \times \cos v_2 + \bar{v}_4 \times v_1$ | $-0.284 + 2 = 1.716$ |
| 7 | $\bar{v}_1$ | $\bar{v}_4 \dfrac{\partial v_4}{\partial v_1} + \bar{v}_3 \dfrac{\partial v_3}{\partial v_1} = \bar{v}_4 \times v_2 + \bar{v}_3 \dfrac{1}{v_1}$ | $5 + \dfrac{1}{2} = 5.5$ |

仅需一次反向遍历，即同时得到标量输出 $y$ 关于所有输入 $x_1, x_2$ 的偏导数：$\frac{\partial y}{\partial x_1} = \bar{v}_1 = 5.5$，$\frac{\partial y}{\partial x_2} = \bar{v}_2 = 1.716$。

### Slide 13 · 多分支路径的伴随量推导

![Slide 13：多分支路径下的伴随量推导与局部伴随量定义](/assets/slides/lec04/slide-13.jpg)

当单个节点流向多条下游路径时（如图中 $v_1$ 同时被 $v_2$ 和 $v_3$ 使用，随后汇入 $v_4$ 并输出 $y$）：

```text
          ┌──► (v2) ──┐
  (v1) ───┤           ├──► (v4) ──► y
          └──► (v3) ──┘
```

此时 $y$ 可以写成 $y = f(v_2, v_3)$ 的形式。由多元链式法则可得：

$$
\bar{v}_1 = \frac{\partial y}{\partial v_1} = \frac{\partial f(v_2, v_3)}{\partial v_2}\frac{\partial v_2}{\partial v_1} + \frac{\partial f(v_2, v_3)}{\partial v_3}\frac{\partial v_3}{\partial v_1} = \bar{v}_2 \frac{\partial v_2}{\partial v_1} + \bar{v}_3 \frac{\partial v_3}{\partial v_1}
$$

对每一对直接相连的输入-输出节点 $i$ 和 $j$，定义**局部伴随量**（partial adjoint）：

$$
\overline{v_{i \to j}} = \bar{v}_j \frac{\partial v_j}{\partial v_i}
$$

则任意节点 $i$ 的总伴随量等于其所有直接后继节点 $j \in \text{next}(i)$ 贡献的局部伴随量之和：

$$
\bar{v}_i = \sum_{j \in \text{next}(i)} \overline{v_{i \to j}}
$$

这一形式允许先独立计算每条边上的局部伴随量，最后再汇总求和。

### Slide 14 · 反向模式 AD 通用算法

![Slide 14：反向模式 AD 算法伪代码与三处核心标注](/assets/slides/lec04/slide-14.jpg)

结合反向拓扑序遍历与局部伴随量分解，幻灯片给出完整的反向模式 AD 算法伪代码：

```python
def gradient(out):
    node_to_grad = {out: [1]}                 # 记录每个节点局部伴随量列表的字典

    for i in reverse_topo_order(out):
        # 汇总局部伴随量: \bar{v}_i = \sum_j \overline{v_{i -> j}}
        v_bar_i = sum(node_to_grad[i])

        for k in inputs(i):
            # 计算局部伴随量: \overline{v_{k -> i}} = \bar{v}_i * (\partial v_i / \partial v_k)
            v_bar_k_to_i = v_bar_i * d(v_i) / d(v_k)
            # 将局部伴随量“传播”给输入节点 k
            append v_bar_k_to_i to node_to_grad[k]

    return adjoint of input v_input           # 返回目标输入节点的伴随量 \overline{v_input}
```

图中右侧的三处红色箭头标注精确对应算法的三项核心操作：

1. **指向 `node_to_grad = {out: [1]}`**：字典 `node_to_grad` 记录每个节点收到的局部伴随量列表（Dictionary that records a list of partial adjoints of each node）。
2. **指向 `sum(node_to_grad[i])`**：将节点 $i$ 收集到的所有局部伴随量求和（Sum up partial adjoints），得到总伴随量 $\bar{v}_i$。
3. **指向 `append ... to node_to_grad[k]`**：将计算出的局部伴随量“传播”给其输入节点 $k$（“Propagates” partial adjoint to its input）。

---

## 三、通过扩展计算图实现反向模式 AD（Slides 15–21）

### Slide 15 · 扩展计算图实现反向模式 AD：问题与前向图

![Slide 15：扩展计算图实现反向模式 AD——问题提出与前向图示例](/assets/slides/lec04/slide-15.jpg)

左侧保留 Slide 14 的 `gradient(out)` 伪代码，底部提出本节的核心系统问题：

- 前面的例子都是手工直接算出伴随量的数值（Our previous examples compute adjoint values directly by hand.）。
- **如何构造一个计算图，由该计算图来计算伴随量的值？**（How can we construct a computational graph that calculates the adjoint values?）

右侧给出了 Slides 15–20 用于逐步演示的前向计算图（黑色节点与箭头）：

- 输入节点 $v_1$ 经 $\exp$ 算子得到 $v_2 = \exp(v_1)$；
- 节点 $v_2$ 与常量节点 $1$ 经加法（`+`）得到 $v_3 = v_2 + 1$；
- 节点 $v_2$ 与 $v_3$ 经乘法（`×`）得到 $v_4 = v_2 \times v_3$，底部箭头引出最终输出。

其中节点 $v_2$ 同时服务于 $v_3$ 与 $v_4$ 两条下游分支。核心思路是运行同一套 `gradient(out)` 算法，但把其中的每一步运算替换成**向计算图中追加新的算子节点与依赖边**。

### Slide 16 · 扩展计算图分步构造：第 1 步（i = 4 汇总）

![Slide 16：扩展计算图构造第 1 步——节点 4 汇总并生成输出伴随节点](/assets/slides/lec04/slide-16.jpg)

开始执行 `gradient(out)`，当前处于第 1 步（$i = 4$）：

- **执行位置**：左侧红色粗箭头指向伪代码的汇总行 $\bar{v}_i = \sum_j \overline{v_{i \to j}} = \text{sum}(\text{node\_to\_grad}[i])$。
- **扩展图变化**：在右侧以红色绘制伴随子图的起点——创建常量节点 `1`，经恒等算子 `id` 指向输出伴随节点 $\bar{v}_4$。
- **右下角注释**：`NOTE: id is identity function`（注：`id` 为恒等函数）。
- **状态框内容**：

```text
i = 4
node_to_grad: {
  4: [\bar{v}_4]
}
```

### Slide 17 · 扩展计算图分步构造：第 2 步（i = 4 反向传播）

![Slide 17：扩展计算图构造第 2 步——节点 4 向 v2 与 v3 传播局部伴随量](/assets/slides/lec04/slide-17.jpg)

继续处理 $i = 4$，向其输入节点 $v_2$ 与 $v_3$ 反向传播局部伴随量：

- **执行位置**：左侧红色粗箭头下移至 `compute` 与 `append` 语句处。
- **扩展图变化**：前向算子为 $v_4 = v_2 \times v_3$，局部偏导分别为 $\frac{\partial v_4}{\partial v_2} = v_3$ 与 $\frac{\partial v_4}{\partial v_3} = v_2$。在右侧新增两个红色乘法（`×`）节点并直接复用前向节点：
  - 节点 $\overline{v_{2 \to 4}}$：由前向节点 $v_3$ 与伴随节点 $\bar{v}_4$ 相乘得到（$\overline{v_{2 \to 4}} = \bar{v}_4 \times v_3$）。
  - 节点 $\bar{v}_3$：由前向节点 $v_2$（上方长红色弧线）与伴随节点 $\bar{v}_4$ 相乘得到（$\bar{v}_3 = \bar{v}_4 \times v_2$；因 $v_3$ 仅有单一后继 $v_4$，图中直接记作 $\bar{v}_3$）。
- **右下角注释**：`NOTE: id is identity function`。
- **状态框内容**：

```text
i = 4
node_to_grad: {
  2: [\overline{v_{2->4}}]
  3: [\bar{v}_3]
  4: [\bar{v}_4]
}
```

### Slide 18 · 扩展计算图分步构造：第 3 步（i = 3 反向传播）

![Slide 18：扩展计算图构造第 3 步——节点 3 通过恒等算子向 v2 传播梯度](/assets/slides/lec04/slide-18.jpg)

反向拓扑序推进至 $i = 3$：

- **执行位置**：左侧红色粗箭头仍位于 `compute` 与 `append` 处（$v_3$ 的列表中仅有一项 $\bar{v}_3$，汇总结果即其本身）。
- **扩展图变化**：前向算子为 $v_3 = v_2 + 1$，关于输入 $v_2$ 的局部偏导为 $\frac{\partial v_3}{\partial v_2} = 1$（常量节点 $1$ 无需梯度）。在右侧从 $\bar{v}_3$ 经恒等算子 `id` 连出红色节点 $\overline{v_{2 \to 3}}$，并追加到节点 $2$ 的伴随列表中。
- **右下角注释**：`NOTE: id is identity function`。
- **状态框内容**：

```text
i = 3
node_to_grad: {
  2: [\overline{v_{2->4}}, \overline{v_{2->3}}]
  3: [\bar{v}_3]
  4: [\bar{v}_4]
}
```

### Slide 19 · 扩展计算图分步构造：第 4 步（i = 2 汇总多分支梯度）

![Slide 19：扩展计算图构造第 4 步——节点 2 处新增求和节点汇总两条分支的局部伴随量](/assets/slides/lec04/slide-19.jpg)

反向拓扑序推进至 $i = 2$：

- **执行位置**：左侧红色粗箭头回到汇总行 $\bar{v}_i = \sum_j \overline{v_{i \to j}} = \text{sum}(\text{node\_to\_grad}[i])$。
- **扩展图变化**：节点 $2$ 的列表中包含两条路径传来的局部伴随量 $\overline{v_{2 \to 4}}$ 与 $\overline{v_{2 \to 3}}$。在右侧新增一个红色加法（`+`）节点 $\bar{v}_2$，由 $\overline{v_{2 \to 4}}$ 与 $\overline{v_{2 \to 3}}$ 共同连入：$\bar{v}_2 = \overline{v_{2 \to 4}} + \overline{v_{2 \to 3}}$。
- **右下角注释**：`NOTE: id is identity function`。
- **状态框内容**：

```text
i = 2
node_to_grad: {
  2: [\overline{v_{2->4}}, \overline{v_{2->3}}]
  3: [\bar{v}_3]
  4: [\bar{v}_4]
}
```

### Slide 20 · 扩展计算图分步构造：第 5 步（i = 2 向 v1 传播）

![Slide 20：扩展计算图构造第 5 步——复用前向节点 v2 构造输入伴随节点 v1](/assets/slides/lec04/slide-20.jpg)

继续处理 $i = 2$，向输入节点 $v_1$ 反向传播：

- **执行位置**：左侧红色粗箭头移至 `compute` 与 `append` 处。
- **扩展图变化**：前向算子为 $v_2 = \exp(v_1)$，其局部偏导为：

$$
\frac{\partial v_2}{\partial v_1} = \exp(v_1) = v_2
$$

  因此在右侧新增红色乘法（`×`）节点 $\bar{v}_1$，由前向节点 $v_2$（顶部弯曲红色弧线，直接复用前向结果而不重复计算 $\exp$）与伴随节点 $\bar{v}_2$ 相乘得到：$\bar{v}_1 = \bar{v}_2 \times v_2$。
- **右下角注释**：`NOTE: id is identity function`。
- **状态框内容**：

```text
i = 2
node_to_grad: {
  1: [\bar{v}_1]
  2: [\overline{v_{2->4}}, \overline{v_{2->3}}]
  3: [\bar{v}_3]
  4: [\bar{v}_4]
}
```

随后遍历到输入节点 $i = 1$（无前驱输入），算法返回节点 $\bar{v}_1$，完整的扩展计算图构造完毕。

### Slide 21 · 反向模式 AD 与传统反向传播的对比

![Slide 21：传统反向传播（左）与扩展计算图反向模式 AD（右）架构对比](/assets/slides/lec04/slide-21.jpg)

本页将两种反向求导的实现方式左右并列对比：

- **左侧：传统反向传播**（Backprop）
  - **图示**：在原黑色前向图（$v_1, v_2, 1, v_3, v_4$）的边旁紧贴绘制反向红色箭头，直接沿原图倒序执行反向算子。
  - 在同一张前向计算图上运行反向操作（Run backward operations [on] the same forward graph）。
  - 用于第一代深度学习框架，如 `caffe`、`cuda-convnet`（Used in first generation deep learning frameworks (caffe, cuda-convnet)）。
- **右侧：通过扩展计算图实现反向模式 AD**（Reverse mode AD by extending computational graph）
  - **图示**：左侧为黑色前向计算图，右侧为独立构造的红色伴随子图，二者通过引用边复用前向中间节点（如 $v_2, v_3$）。
  - 为伴随量构造独立的计算图节点（Construct separate graph nodes for adjoints）。
  - 被现代深度学习框架广泛采用（Used by modern deep learning frameworks）。

---

## 四、反向模式 AD 的推广与讨论（Slides 22–25）

### Slide 22 · 张量上的反向模式 AD

![Slide 22：张量与矩阵乘法上的反向模式 AD 推导](/assets/slides/lec04/slide-22.jpg)

将反向模式 AD 从标量推广到矩阵与张量。左上角计算图展示了两个矩阵输入 $X$（红字标注 `matrix`）与 $W$ 经矩阵乘法 `matmul` 得到矩阵 $Z$，再经函数 $f$ 得到节点 $v$ 并输出标量 $y$（红字标注 `Scalar output`）。

右上角为张量节点 $Z \in \mathbb{R}^{m \times n}$ 定义形状相同的**张量伴随量**（adjoint for tensor values）：

$$
\bar{Z} = \begin{bmatrix}
\dfrac{\partial y}{\partial Z_{1,1}} & \cdots & \dfrac{\partial y}{\partial Z_{1,n}} \\[6pt]
\cdots & \cdots & \cdots \\[4pt]
\dfrac{\partial y}{\partial Z_{m,1}} & \cdots & \dfrac{\partial y}{\partial Z_{m,n}}
\end{bmatrix}
$$

将前向与反向求值分别写成标量展开形式与紧凑矩阵形式：

- **前向求值轨迹**（Forward evaluation trace，标量形式）：

$$
Z_{ij} = \sum_k X_{ik} W_{kj}, \qquad v = f(Z)
$$

- **前向矩阵形式**（Forward matrix form）：

$$
Z = XW, \qquad v = f(Z)
$$

- **标量形式的反向求值**（Reverse evaluation in scalar form）：元素 $X_{i,k}$ 参与了 $Z$ 第 $i$ 行所有元素 $Z_{i,j}$ 的计算，按多分支伴随累加规则展开：

$$
\overline{X_{i,k}} = \sum_j \frac{\partial Z_{i,j}}{\partial X_{i,k}} \bar{Z}_{i,j} = \sum_j W_{k,j} \bar{Z}_{i,j}
$$

- **反向矩阵形式**（Reverse matrix form）：将上述求和直接写作矩阵乘法：

$$
\bar{X} = \bar{Z} W^T
$$

（同理可得权重矩阵的伴随量为 $\bar{W} = X^T \bar{Z}$。）因此，张量级计算图只需为每个张量算子定义对应的伴随矩阵传播规则，即可直接套用同一套反向模式 AD 算法。

### Slide 23 · 课堂讨论：Backprop 与反向模式 AD 的优缺点

![Slide 23：课堂讨论——Backprop 与反向模式 AD 的优缺点](/assets/slides/lec04/slide-23.jpg)

幻灯片提出课堂讨论问题（Discussions）：

> **传统反向传播（Backprop）与基于扩展计算图的反向模式 AD 各自有哪些优缺点？**（What are the pros/cons of backprop and reverse mode AD）

工程权衡要点：

| 对比维度 | 传统反向传播（Backprop） | 扩展计算图反向模式 AD |
| :--- | :--- | :--- |
| **高阶导数** | 反向操作不生成可微图节点，难以直接求二阶及以上梯度 | 伴随子图本身仍是标准计算图，可递归运行反向模式 AD 求高阶梯度 |
| **图优化与编译** | 前向与反向逻辑分离，难以跨阶段统一优化 | 前向与反向共享统一 IR 与算子原语，可直接应用算子融合、CSE 与 DCE |
| **动态图与拓扑灵活性** | 适合固定层堆叠结构，处理动态控制流与复杂分支共享较繁琐 | 天然支持任意 DAG、共享节点与动态构图 |
| **实现复杂度与内存开销** | 不创建额外反向节点对象，静态网络中原地显存复用与规划直观 | 需额外图节点与生命周期管理，依赖执行引擎或编译器做内存规划与回收 |

### Slide 24 · 处理梯度的梯度

![Slide 24：处理梯度的梯度——对反向模式 AD 生成的计算图再次求导](/assets/slides/lec04/slide-24.jpg)

基于扩展计算图的反向模式 AD 天然支持高阶导数，即**处理梯度的梯度**（Handling gradient of gradient）：

- **反向模式 AD 的结果本身仍然是一张计算图**（The result of reverse mode AD is still a computational graph）。
- 我们可以在所得梯度节点之上继续组合更多算子以扩展该图，并**对梯度再次运行反向模式 AD**（We can extend that graph further by composing more operations and run reverse mode AD again on the gradient）。
- 该特性将作为 **Homework 1** 的一部分在实验中实现（Part of homework 1）。

### Slide 25 · 数据结构上的反向模式 AD

![Slide 25：复合数据结构上的反向模式 AD——字典查找示例](/assets/slides/lec04/slide-25.jpg)

反向模式 AD 可进一步推广至一般的**复合数据结构**（data structures）。左上角计算图演示了字典查询流程：字典节点 $d$ 经 `lookup("cat")` 算子取出值节点 $b$，再经算子 $f$ 得到节点 $v$ 并输出标量 $y$。

- **前向求值轨迹**（Forward evaluation trace）：

$$
d = \{\text{"cat"}: a_0,\; \text{"dog"}: a_1\}, \qquad b = d[\text{"cat"}], \qquad v = f(b)
$$

- **定义伴随数据结构**（Define adjoint data structure）：与前向字典同构，每个键对应其前向值的伴随偏导：

$$
\bar{d} = \left\{\text{"cat"}: \frac{\partial y}{\partial a_0},\; \text{"dog"}: \frac{\partial y}{\partial a_1}\right\}
$$

  （注：原幻灯片右上方将分母 $\partial a_1$ 误印为 $\partial 1$，结合前向定义 $d = \{\text{"cat"}: a_0, \text{"dog"}: a_1\}$，正确形式应为 $\partial a_1$。）

- **反向求值**（Reverse evaluation）：

$$
\bar{b} = \frac{\partial v}{\partial b} \bar{v}, \qquad \bar{d} = \{\text{"cat"}: \bar{b}\}
$$

  未被访问的键 `"dog"` 对应的梯度为 $0$，在稀疏伴随字典中隐式省略。

- **核心要点**（Key take away）：只要定义好“伴随值”（通常与前向值采用相同的数据类型）以及对应的伴随传播规则，**同一套算法即可直接适用**（注：原幻灯片中 `sample algorithm` 为 `same algorithm` 的笔误）。
- **框架实现说明**：本课程实现的框架无需支持上述最一般化的字典自动微分，但可能会支持**元组值**（tuple values，例如支持多输出算子）。

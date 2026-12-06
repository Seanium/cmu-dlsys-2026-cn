本讲为 CMU 10-414/714《Deep Learning Systems: Algorithms and Implementation》（2026 年秋季学期，9 月 3 日，主讲人：陈天奇 Tianqi Chen）第 4 讲讲义完整中文翻译。本讲系统梳理了数值微分、符号微分、前向模式自动微分（Forward Mode AD）与反向模式自动微分（Reverse Mode AD）的原理与复杂度差异，重点推导了多分支计算图上的伴随量（Adjoint）累加规则、通用反向模式 AD 算法、基于扩展计算图（Extended Computational Graph）的现代实现范式，以及该算法向张量、高阶导数与复合数据结构的自然推广。

## 课程大纲与微分在机器学习中的核心地位

本讲主要包含以下两个核心部分（对应 Slides 1–3）：

1. **各类微分方法概述**（General introduction to different differentiation methods）：对比数值微分、符号微分与前向模式自动微分。
2. **反向模式自动微分**（Reverse mode automatic differentiation）：伴随量定义、多分支路径推导、反向拓扑遍历算法、扩展计算图构建，以及向张量、高阶导数与通用数据结构的推广。

### 微分如何融入机器学习（Slide 4）

回顾前序课程：每一个机器学习算法都由以下三个核心要素构成：

1. **假设类（The hypothesis class）**：将输入 $x$ 通过带参数 $\theta$ 的模型（例如深度神经网络）映射为预测输出 $h_\theta(x)$。
2. **损失函数（The loss function）**：例如多分类 Softmax 交叉熵损失
   $$\ell(h_\theta(x), y) = -h_y(x) + \log \sum_{j=1}^k \exp(h_j(x))$$
3. **优化方法（An optimization method）**：例如小批量随机梯度下降（Mini-batch SGD）
   $$\theta := \theta - \frac{\alpha}{B} \sum_{i=1}^B \nabla_\theta \ell\big(h_\theta(x^{(i)}), y^{(i)}\big)$$

计算损失函数关于假设类参数的梯度 $\nabla_\theta \ell(h_\theta(x^{(i)}), y^{(i)})$，是机器学习系统中最普遍、最核心的基础计算操作。

![Lecture 4 Slide 4：机器学习三要素（假设类、Softmax 交叉熵损失与小批量 SGD 优化）及梯度计算的核心位置](/assets/images/lec04_s04.png)

---

## 各类微分方法概述

### 数值微分（Numerical Differentiation，Slide 5）

最直观的求导方式是直接根据偏导数的极限定义进行近似计算（前向有限差分）：

$$\frac{\partial f(\theta)}{\partial \theta_i} = \lim_{\epsilon \to 0} \frac{f(\theta + \epsilon e_i) - f(\theta)}{\epsilon}$$

其中 $e_i$ 为第 $i$ 个分量为 $1$、其余分量为 $0$ 的标准单位基向量。为了获得更高的数值精度，通常采用**中心差分（Central Difference）**公式来近似偏导数：

$$\frac{\partial f(\theta)}{\partial \theta_i} = \frac{f(\theta + \epsilon e_i) - f(\theta - \epsilon e_i)}{2\epsilon} + o(\epsilon^2)$$

然而，数值微分在实际训练中存在两大致命缺陷：
- **存在数值误差**：既受步长 $\epsilon$ 带来的截断误差影响，又受浮点数相减导致的舍入误差（有效数字抵消）影响。
- **计算效率低下**：对于包含 $n$ 个参数的函数 $f(\theta)$，仅计算一次完整梯度就需要至少 $O(n)$ 次独立的前向求值。

### 数值梯度检验（Numerical Gradient Checking，Slide 6）

尽管数值微分不适合直接用于大规模模型训练，但它是在**单元测试（Unit Test Cases）**中验证自动微分算法实现是否正确的强有力工具。

为了避免对全部 $n$ 个坐标轴逐一做中心差分，可以从单位球（Unit Ball）中随机采样一个方向向量 $\delta$，检验如下方向导数恒等式是否成立：

$$\delta^T \nabla_\theta f(\theta) = \frac{f(\theta + \epsilon \delta) - f(\theta - \epsilon \delta)}{2\epsilon} + o(\epsilon^2)$$

通过将自动微分算出的梯度 $\nabla_\theta f(\theta)$ 与随机方向 $\delta$ 做内积，并与右侧仅需两次前向求值的中心差分结果进行比对，即可高效、可靠地捕获反向传播实现中的错误。

### 符号微分（Symbolic Differentiation，Slide 7）

符号微分直接写出目标函数的解析表达式，并机械地套用微积分中的求导法则来推导梯度公式：

- **加法法则（Sum Rule）**：
  $$\frac{\partial \big(f(\theta) + g(\theta)\big)}{\partial \theta} = \frac{\partial f(\theta)}{\partial \theta} + \frac{\partial g(\theta)}{\partial \theta}$$
- **乘法法则（Product Rule）**：
  $$\frac{\partial \big(f(\theta) g(\theta)\big)}{\partial \theta} = g(\theta)\frac{\partial f(\theta)}{\partial \theta} + f(\theta)\frac{\partial g(\theta)}{\partial \theta}$$
- **链式法则（Chain Rule）**：
  $$\frac{\partial f(g(\theta))}{\partial \theta} = \frac{\partial f(g(\theta))}{\partial g(\theta)} \frac{\partial g(\theta)}{\partial \theta}$$

然而，朴素地应用符号微分会导致严重的**计算冗余（Wasted Computations）**与表达式膨胀。考虑如下连乘函数示例：

$$f(\theta) = \prod_{i=1}^n \theta_i, \qquad \frac{\partial f(\theta)}{\partial \theta_k} = \prod_{j \neq k}^{n} \theta_j$$

如果对每个 $k \in \{1, \dots, n\}$ 独立求值上述符号偏导表达式，每个偏导包含 $n-1$ 个因子的乘积（需要 $n-2$ 次乘法），因此计算全部 $n$ 个偏导数总共需要耗费 $n(n-2)$ 次乘法——而这些表达式之间实际上共享大量公共子乘积。

### 计算图（Computational Graph，Slide 8）

为了在微分过程中系统性地复用中间计算结果，我们将数学计算表示为**计算图（Computational Graph）**：
- **节点（Nodes）**：每个节点表示计算过程中的一个输入值或中间值（Intermediate Value）。
- **有向边（Edges）**：每条边表示算子之间的输入-输出依赖关系。

下面以 Baydin、Pearlmutter、Radul 与 Siskind 在 JMLR 综述论文《*Automatic differentiation in machine learning: a survey*》中的经典函数为例：

$$y = f(x_1, x_2) = \ln(x_1) + x_1 x_2 - \sin(x_2)$$

该计算图的结构与在输入 $(x_1, x_2) = (2, 5)$ 处的前向求值轨迹（Forward Evaluation Trace）如下所示：

```text
  x1 (v1) ──────┬──► [ ln  ] ──► v3 ──┐
                │                      ├──► [ + ] ──► v6 ──┐
                └──► [  ×  ] ──► v4 ──┘                    ├──► [ - ] ──► v7 (y)
                ┌──►                                       │
  x2 (v2) ──────┴──► [ sin ] ──► v5 ───────────────────────┘
```

| 节点 | 算子表达式 | 在 $(x_1, x_2) = (2, 5)$ 处的前向求值结果 |
| :--- | :--- | :--- |
| $v_1$ | $x_1$ | $2$ |
| $v_2$ | $x_2$ | $5$ |
| $v_3$ | $\ln(v_1)$ | $\ln 2 \approx 0.693$ |
| $v_4$ | $v_1 \times v_2$ | $10$ |
| $v_5$ | $\sin(v_2)$ | $\sin 5 \approx -0.959$ |
| $v_6$ | $v_3 + v_4$ | $10.693$ |
| $v_7$ | $v_6 - v_5$ | $10.693 - (-0.959) = 11.652$ |
| $y$ | $v_7$ | $11.652$ |

### 前向模式自动微分（Forward Mode AD，Slide 9）

在前向模式自动微分中，固定某一个目标输入变量（例如 $x_1$），为计算图中的每个节点 $v_i$ 定义其关于该输入的导数（切向量 / Tangent）：

$$\dot{v}_i = \frac{\partial v_i}{\partial x_1}$$

我们可以沿着计算图的**前向拓扑序（Forward Topological Order）**，在执行前向求值的同时迭代计算每个节点的 $\dot{v}_i$。对于示例函数 $y = \ln(x_1) + x_1 x_2 - \sin(x_2)$ 在 $(x_1, x_2) = (2, 5)$ 处的前向模式 AD 轨迹如下：

| 节点 | 前向值 $v_i$ | 前向 AD 导数公式 $\dot{v}_i = \frac{\partial v_i}{\partial x_1}$ | 数值结果 |
| :--- | :--- | :--- | :--- |
| $v_1$ | $2$ | $\dot{v}_1 = 1$ | $1$ |
| $v_2$ | $5$ | $\dot{v}_2 = 0$ | $0$ |
| $v_3$ | $0.693$ | $\dot{v}_3 = \dot{v}_1 / v_1$ | $1 / 2 = 0.5$ |
| $v_4$ | $10$ | $\dot{v}_4 = \dot{v}_1 v_2 + \dot{v}_2 v_1$ | $1 \times 5 + 0 \times 2 = 5$ |
| $v_5$ | $-0.959$ | $\dot{v}_5 = \dot{v}_2 \cos(v_2)$ | $0 \times \cos 5 = 0$ |
| $v_6$ | $10.693$ | $\dot{v}_6 = \dot{v}_3 + \dot{v}_4$ | $0.5 + 5 = 5.5$ |
| $v_7$ | $11.652$ | $\dot{v}_7 = \dot{v}_6 - \dot{v}_5$ | $5.5 - 0 = 5.5$ |

最终在输出节点直接得到：

$$\frac{\partial y}{\partial x_1} = \dot{v}_7 = 5.5$$

### 前向模式 AD 的局限性（Slide 10）

对于一般的多输入多输出函数 $f: \mathbb{R}^n \to \mathbb{R}^k$：
- 每执行一次前向模式 AD 遍历，只能同时得到所有 $k$ 个输出关于**单个**输入分量的偏导数。
- 因此，要计算函数关于全部 $n$ 个输入分量的完整梯度，需要执行 **$n$ 次前向模式 AD 遍历**。

然而，在深度学习与机器学习中，我们最关心的绝大多数场景都是 **标量损失函数（$k = 1$）与超高维参数空间（$n$ 极大，可达数百万至数千亿）**。在这种 $n \gg k$ 的情况下，前向模式 AD 的效率远远无法接受。为了高效解决这一问题，我们需要引入另一种自动微分范式——**反向模式自动微分**。

---

## 反向模式自动微分（Reverse Mode AD）

### 伴随量定义与反向求值追踪（Slides 11–12）

在反向模式自动微分中，固定标量输出 $y$，为计算图中的每一个节点 $v_i$ 定义其**伴随量（Adjoint）**：

$$\bar{v}_i = \frac{\partial y}{\partial v_i}$$

与前向模式相反，我们在完成一次前向求值后，沿着计算图的**反向拓扑序（Reverse Topological Order）**自输出向输入迭代计算所有节点的伴随量 $\bar{v}_i$。

仍以 $y = \ln(x_1) + x_1 x_2 - \sin(x_2)$ 在 $(x_1, x_2) = (2, 5)$ 处为例（前向求值轨迹同上：$v_1=2, v_2=5, v_3=0.693, v_4=10, v_5=-0.959, v_6=10.693, v_7=11.652$），反向模式 AD 的完整追踪过程如下：

| 反向步骤 | 节点伴随量 $\bar{v}_i$ | 链式法则展开 | 数值计算结果 |
| :--- | :--- | :--- | :--- |
| 1 | $\bar{v}_7$ | $\dfrac{\partial y}{\partial v_7}$ | $1$ |
| 2 | $\bar{v}_6$ | $\bar{v}_7 \dfrac{\partial v_7}{\partial v_6} = \bar{v}_7 \times 1$ | $1$ |
| 3 | $\bar{v}_5$ | $\bar{v}_7 \dfrac{\partial v_7}{\partial v_5} = \bar{v}_7 \times (-1)$ | $-1$ |
| 4 | $\bar{v}_4$ | $\bar{v}_6 \dfrac{\partial v_6}{\partial v_4} = \bar{v}_6 \times 1$ | $1$ |
| 5 | $\bar{v}_3$ | $\bar{v}_6 \dfrac{\partial v_6}{\partial v_3} = \bar{v}_6 \times 1$ | $1$ |
| 6 | $\bar{v}_2$ | $\bar{v}_5 \dfrac{\partial v_5}{\partial v_2} + \bar{v}_4 \dfrac{\partial v_4}{\partial v_2} = \bar{v}_5 \cos(v_2) + \bar{v}_4 v_1$ | $(-1)\cos(5) + 1 \times 2 \approx -0.284 + 2 = 1.716$ |
| 7 | $\bar{v}_1$ | $\bar{v}_4 \dfrac{\partial v_4}{\partial v_1} + \bar{v}_3 \dfrac{\partial v_3}{\partial v_1} = \bar{v}_4 v_2 + \bar{v}_3 \dfrac{1}{v_1}$ | $1 \times 5 + 1 \times \dfrac{1}{2} = 5.5$ |

仅通过**一次反向遍历**，我们就同时得到了输出 $y$ 关于所有输入变量 $x_1$ 和 $x_2$ 的偏导数（$\frac{\partial y}{\partial x_1} = \bar{v}_1 = 5.5$，$\frac{\partial y}{\partial x_2} = \bar{v}_2 = 1.716$）。

### 多分支路径的伴随量推导（Slide 13）

在上述例子中，输入节点 $v_1$ 与 $v_2$ 都被多个后继算子使用（即计算图存在扇出 / 多条路径）。考虑一般性的多分支情形：节点 $v_1$ 同时流向中间节点 $v_2$ 和 $v_3$，二者最终汇合计算 $v_4 = y$：

```text
          ┌──► v2 ──┐
  v1 ─────┤         ├──► v4 = y
          └──► v3 ──┘
```

此时，最终输出 $y$ 可以写成 $v_2$ 与 $v_3$ 的函数 $y = f(v_2, v_3)$。根据多元微积分的链式法则：

$$\bar{v}_1 = \frac{\partial y}{\partial v_1} = \frac{\partial f(v_2, v_3)}{\partial v_2} \frac{\partial v_2}{\partial v_1} + \frac{\partial f(v_2, v_3)}{\partial v_3} \frac{\partial v_3}{\partial v_1} = \bar{v}_2 \frac{\partial v_2}{\partial v_1} + \bar{v}_3 \frac{\partial v_3}{\partial v_1}$$

为了将这一多路径求和过程模块化，对计算图中任意一对存在直接输入-输出关系的节点 $(i, j)$（即 $i$ 是 $j$ 的输入），定义**局部伴随量（Partial Adjoint）**：

$$\bar{v}_{i \to j} = \bar{v}_j \frac{\partial v_j}{\partial v_i}$$

于是，任意节点 $i$ 的总伴随量等于它向所有后继节点 $j \in \text{next}(i)$ 贡献的局部伴随量之和：

$$\bar{v}_i = \sum_{j \in \text{next}(i)} \bar{v}_{i \to j}$$

这一分解意味着：我们可以在反向遍历访问到每个后继节点 $j$ 时，分别独立地计算它向各个输入节点 $i$ 传递的局部伴随量 $\bar{v}_{i \to j}$，待所有后继节点处理完毕后再统一求和。

### 通用反向模式 AD 算法（Slide 14）

基于“局部伴随量分解 + 反向拓扑序遍历”的思想，可以得到简洁且通用的反向模式自动微分算法：

```python
def gradient(out):
    # 字典：记录每个节点收集到的所有局部伴随量列表
    node_to_grad = {out: [1]}

    # 沿计算图的反向拓扑序遍历所有节点
    for i in reverse_topo_order(out):
        # 将指向节点 i 的所有局部伴随量求和，得到总伴随量 \bar{v}_i = \sum_j \bar{v}_{i -> j}
        v_bar_i = sum(node_to_grad[i])

        # 将局部伴随量“反向传播”给节点 i 的每一个输入节点 k
        for k in inputs(i):
            # 计算局部伴随量 \bar{v}_{k -> i} = \bar{v}_i * (\partial v_i / \partial v_k)
            v_bar_k_to_i = v_bar_i * partial_derivative(v_i, v_k)
            # 追加到节点 k 的局部伴随量列表中
            node_to_grad[k].append(v_bar_k_to_i)

    # 返回目标输入节点的伴随量 \bar{v}_{input}
    return adjoint of input v_input
```

该算法的核心结构由三步构成：
1. **维护映射字典 `node_to_grad`**：为每个节点保存来自其全部消费者的局部伴随量列表。
2. **汇总求和**：在反向拓扑序访问节点 $i$ 时，其所有后继节点均已处理完毕，直接对 `node_to_grad[i]` 求和即得完整伴随量 $\bar{v}_i$。
3. **反向传播局部伴随量**：遍历节点 $i$ 的每个输入 $k \in \text{inputs}(i)$，计算 $\bar{v}_{k \to i}$ 并追加至 `node_to_grad[k]`。

---

## 通过扩展计算图实现反向模式 AD

### 逐步构建扩展计算图（Slides 15–20）

在前面的手算示例中，我们直接算出了伴随量的数值。然而在深度学习框架中，一个更关键的问题是：**如何构建一个计算图（Computational Graph），由这个图本身来计算伴随量的值？**

答案是：直接运行同一套 `gradient(out)` 算法，但算法中的每一步运算（求和、乘法、恒等映射等）不再返回裸浮点数值，而是**在原计算图的基础上追加新的图节点（符号算子节点）**，从而形成**扩展计算图（Extended Computational Graph）**。

以如下前向计算图为例：
- $v_1$ 为输入；
- $v_2 = \exp(v_1)$；
- $v_3 = v_2 + 1$（由 $v_2$ 与常量节点 $1$ 相加得到）；
- $v_4 = v_2 \times v_3$（输出节点）。

注意节点 $v_2$ 同时作为 $v_3$（加法）和 $v_4$（乘法）的输入，存在两条输出路径。下面逐步追踪扩展计算图的构造过程（注：图中 $\mathrm{id}$ 表示恒等函数 Identity Function）：

1. **初始化与 $i = 4$ 的汇总（Slide 15–16）**：
   - 初始化 `node_to_grad = {4: [1]}`（创建一个常量节点 $1$）。
   - 反向拓扑序首先访问输出节点 $i = 4$，对其列表求和（单元素列表经恒等算子 $\mathrm{id}$）生成伴随节点 $\bar{v}_4 = \mathrm{id}(1)$。
   - 此时字典状态：`node_to_grad = {4: [v_bar_4]}`。

2. **$i = 4$ 向输入节点 $2, 3$ 传播（Slide 17）**：
   - 由于 $v_4 = v_2 \times v_3$，其对两个输入的局部偏导分别为 $\frac{\partial v_4}{\partial v_2} = v_3$ 与 $\frac{\partial v_4}{\partial v_3} = v_2$。
   - 在图中新增两个乘法算子节点：
     - $\bar{v}_{2 \to 4} = \bar{v}_4 \times v_3$（复用前向节点 $v_3$）；
     - $\bar{v}_3 = \bar{v}_{3 \to 4} = \bar{v}_4 \times v_2$（复用前向节点 $v_2$）。
   - 此时字典状态：`node_to_grad = {2: [v_bar_{2->4}], 3: [v_bar_3], 4: [v_bar_4]}`。

3. **$i = 3$ 的汇总与传播（Slide 18）**：
   - 访问节点 $i = 3$，其列表中仅有一项 $\bar{v}_3$。
   - 由于 $v_3 = v_2 + 1$，有 $\frac{\partial v_3}{\partial v_2} = 1$，因此通过恒等算子构造节点 $\bar{v}_{2 \to 3} = \mathrm{id}(\bar{v}_3)$，并追加至节点 $2$ 的列表中（常量节点 $1$ 无需梯度）。
   - 此时字典状态：`node_to_grad = {2: [v_bar_{2->4}, v_bar_{2->3}], 3: [v_bar_3], 4: [v_bar_4]}`。

4. **$i = 2$ 的局部伴随量汇总（Slide 19）**：
   - 访问节点 $i = 2$，其列表中包含两个分支的局部伴随节点 `[\bar{v}_{2->4}, \bar{v}_{2->3}]`。
   - 新增一个加法算子节点 $\bar{v}_2 = \bar{v}_{2 \to 4} + \bar{v}_{2 \to 3}$ 将两条路径的梯度汇聚。

![Lecture 4 Slide 19：扩展计算图在 i = 2 处对多分支局部伴随量求和生成节点 \bar{v}_2 的状态](/assets/images/lec04_s19.png)

5. **$i = 2$ 向输入节点 $1$ 传播（Slide 20）**：
   - 由于 $v_2 = \exp(v_1)$，其导数满足 $\frac{\partial v_2}{\partial v_1} = \exp(v_1) = v_2$。
   - 新增乘法算子节点 $\bar{v}_1 = \bar{v}_2 \times v_2$（直接连边复用已经计算出的前向节点 $v_2$，避免重复计算 $\exp(v_1)$）。
   - 此时字典状态：`node_to_grad = {1: [v_bar_1], 2: [v_bar_{2->4}, v_bar_{2->3}], 3: [v_bar_3], 4: [v_bar_4]}`，最终返回伴随节点 $\bar{v}_1$。

![Lecture 4 Slide 20：扩展计算图完成最后一步传播，复用前向节点 v_2 构建乘法节点 \bar{v}_1 = \bar{v}_2 \times v_2](/assets/images/lec04_s20.png)

### 扩展计算图 AD vs 传统反向传播（Slides 21 & 23）

课堂将上述基于扩展计算图的反向模式 AD 与传统神经网络中的“反向传播（Backprop）”进行了直接对比：

- **传统反向传播（Backprop）**：
  - 直接在**同一张前向计算图**上沿边反向执行求导操作，在原节点上就地存放梯度。
  - 被第一代深度学习框架广泛采用（如 `Caffe`、`cuda-convnet`）。
- **基于扩展计算图的反向模式 AD（Reverse Mode AD by Extending Computational Graph）**：
  - 为伴随量计算构建**独立的图节点**，并与原前向图组合成一张统一的更大计算图。
  - 被所有现代深度学习框架（如 PyTorch、TensorFlow、JAX 以及本课程的 Needle）采用。

![Lecture 4 Slide 21：第一代框架的传统反向传播（左）与现代框架的扩展计算图反向模式 AD（右）对比](/assets/images/lec04_s21.png)

**课堂讨论（Slide 23）**：传统反向传播（Backprop）与基于扩展计算图的反向模式 AD 各有哪些优缺点？
- **扩展计算图 AD 的优势**：反向求导结果本身仍是标准计算图，因此可以无缝支持**高阶导数（梯度的梯度）**；同时前向与反向图共享同一套算子原语与图表示，便于现代编译器在全图范围内执行算子融合、公共子表达式消除（CSE）与死代码消除（DCE）等全局图优化。
- **传统 Backprop 的特点**：实现结构紧凑、无需在运行时动态分配额外的反向图节点元数据结构，易于对固定网络拓扑进行静态显存复用；但难以自然地表达任意动态控制流、共享权重复杂拓扑以及二阶及更高阶微分的自动求导。

---

## 反向模式 AD 的推广：张量、高阶导数与复合数据结构

### 张量上的反向模式 AD（Slide 22）

上述推导均以标量节点为例，但在深度学习系统中，计算图的节点通常是多维张量（矩阵或高阶数组）。要将反向模式 AD 推广至张量，只需保持输出 $y$ 为标量，并为任意矩阵（张量）节点 $Z \in \mathbb{R}^{m \times n}$ 定义与其**形状完全相同**的伴随矩阵 $\bar{Z} \in \mathbb{R}^{m \times n}$：

$$\bar{Z} = \begin{bmatrix} \dfrac{\partial y}{\partial Z_{1,1}} & \cdots & \dfrac{\partial y}{\partial Z_{1,n}} \\[8pt] \vdots & \ddots & \vdots \\[6pt] \dfrac{\partial y}{\partial Z_{m,1}} & \cdots & \dfrac{\partial y}{\partial Z_{m,n}} \end{bmatrix}$$

以矩阵乘法节点 $Z = XW$（后接标量输出路径 $v = f(Z) \to y$）为例：

- **前向计算**：
  - 标量展开形式：$Z_{ij} = \sum_k X_{ik} W_{kj}$，随后 $v = f(Z)$。
  - 矩阵形式：$Z = XW$，$v = f(Z)$。
- **反向求值**：
  - 在标量形式下，固定元素 $X_{i,k}$，它参与了 $Z$ 的第 $i$ 行所有元素 $Z_{i,j}$ 的计算，因此应用多路径伴随累加规则：
    $$\bar{X}_{i,k} = \sum_j \frac{\partial Z_{i,j}}{\partial X_{i,k}} \bar{Z}_{i,j} = \sum_j W_{k,j} \bar{Z}_{i,j} = \sum_j \bar{Z}_{i,j} (W^T)_{j,k}$$
  - 还原为紧凑的**反向矩阵形式**：
    $$\bar{X} = \bar{Z} W^T$$
  - （同理可得关于权重矩阵 $W$ 的反向矩阵形式 $\bar{W} = X^T \bar{Z}$。）

由此可见，张量级计算图完全沿用同一套反向拓扑遍历算法，只需为每个张量算子定义好对应的张量级伴随传播规则（如 `matmul` 对应转置矩阵乘），即可高效调用底层并行线性代数算子库执行反向计算。

### 高阶导数：处理梯度的梯度（Slide 24）

采用“扩展计算图”范式带来了一个极具威力的直接推论：

1. 反向模式 AD 构造出的结果（包含伴随节点 $\bar{v}_1$ 等）**仍然是一张标准的计算图**。
2. 我们可以将梯度节点进一步与其他算子组合（例如构造梯度惩罚项 $\lambda \|\nabla_x f(x)\|_2^2$ 或二阶导数目标），然后**在这张扩展计算图上再次运行反向模式 AD**，自动求得“梯度的梯度”（即二阶及任意高阶导数）。
3. 这一高阶微分机制将在**作业 1（Homework 1）**的 Needle 自动微分引擎测试中直接实践与验证。

### 复合数据结构上的反向模式 AD（Slide 25）

反向模式 AD 甚至不局限于标量和张量，它可以无缝推广到任意数据结构（例如字典、元组等）。

以字典查询操作 `lookup("cat")` 为例：
- **前向求值轨迹**：
  - 构造字典：$d = \{\text{"cat"}: a_0,\; \text{"dog"}: a_1\}$
  - 键值查找：$b = d[\text{"cat"}]$
  - 后续计算：$v = f(b)$，最终输出标量 $y$。
- **定义伴随数据结构**：
  $$\bar{d} = \left\{\text{"cat"}: \frac{\partial y}{\partial a_0},\; \text{"dog"}: \frac{\partial y}{\partial a_1}\right\}$$
- **反向求值**：
  - 从 $\bar{v}$ 计算 $\bar{b} = \frac{\partial v}{\partial b} \bar{v}$；
  - 经 `lookup("cat")` 的反向传播规则，构造稀疏伴随字典 $\bar{d} = \{\text{"cat"}: \bar{b}\}$（未被引用的键 `"dog"` 对应梯度隐式为 $0$）。

**核心工程启示（Key Takeaway）**：只要为某种数据结构定义好“伴随值（Adjoint Value）”——通常采用与前向值相同的数据类型——并给出该数据结构上各操作的伴随传播规则，**同一套反向模式 AD 算法就可以原封不动地工作**。

在我们的教学框架（Needle）中，不需要支持任意通用字典形式的自动微分，但可能会支持**元组值（Tuple Values）**（例如支持返回多个张量的算子）。

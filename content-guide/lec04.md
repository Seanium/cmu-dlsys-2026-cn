在 Lecture 03 中，我们已经体会到哪怕只是一个两层 ReLU MLP，手推矩阵梯度公式、手工核对维度转置并维护中间激活缓存也极易出错；一旦模型演进为带残差跳连、多头注意力或动态控制流的现代神经网络，人工推导梯度将彻底不可维护。本讲是从“手写反向传播”迈向“现代深度学习框架自动微分引擎（Needle / PyTorch / JAX）”的关键分水岭：我们将从线性代数本质（JVP vs VJP）、图论拓扑约束、扩展计算图变换以及张量内存生命周期四个维度，彻底吃透自动微分（Automatic Differentiation, AD）的数学原理与系统工程实现。

## 系统全局定位：自动微分在深度学习栈中的角色

在机器学习“假设类 $h_\theta(x)$ + 损失函数 $\ell$ + 优化器（SGD/Adam）”的三要素闭环中，自动微分引擎承担着**将任意可微前向程序自动编译为等价梯度计算图**的职责：

```text
  高层模型定义 (Module / Transformer / ResNet)
        │  声明前向组合：y = Loss(Model(x; θ))
        ▼
  ┌──────────────────────────────────────────────────────────┐
  │  自动微分引擎 (Autograd / Lecture 04–05 & HW1)           │
  │  • 记录前向 DAG 计算图 (Value / Op / inputs)             │
  │  • 反向拓扑排序 (DFS Post-Order Reversal)                │
  │  • 扩展计算图构造 VJP 伴随节点 (支持高阶导与全图编译优化) │
  └──────────────────────────────────────────────────────────┘
        │  下发基础张量算子 (MatMul, Broadcast, Sum, Exp...)
        ▼
  底层张量与硬件加速后端 (NDArray / C++ SIMD / CUDA, Lec 10–14)
```

![Lecture 4 Slide 4：机器学习三要素中的梯度计算核心位置——AD 引擎负责自动化红圈中的 \nabla_\theta \ell 计算](/assets/images/lec04_s04.png)

---

## 四大微分范式全景对比与数学本质推导

工程实践中存在四种截然不同的求导技术，理解它们在**精确性、计算复杂度、内存占用与适用场景**上的根本差异，是设计 AD 引擎的第一步。

| 微分范式 | 数学原理 | 数值精度 | $f: \mathbb{R}^n \to \mathbb{R}^k$ 的时间复杂度 | 中间激活显存需求 | 在 DL 系统中的工程定位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **数值微分**（Numerical） | 有限差分近似 | 截断误差 + 浮点舍入误差 | $O(n) \cdot \text{Cost}(f)$（逐维扰动） | $O(1)$（仅前向峰值） | **仅用于单元测试梯度检验**（Gradient Checking） |
| **符号微分**（Symbolic） | 代数表达式重写 | 精确（解析式） | 存在**表达式膨胀**（可达 $\Theta(n^2)$ 甚至指数级） | 无统一中间值复用 | 计算机代数系统（SymPy/Mathematica），不直接用于大网络 |
| **前向模式 AD**（Forward AD） | 沿前向拓扑序传播切向量 $\dot{v}_i$（JVP） | 机器精度精确 | $O(n) \cdot \text{Cost}(f)$ | $O(1)$（可边算边释放） | 适用于 **$n \ll k$** 场景（如 JVP、部分二阶导 $Hv$ 计算） |
| **反向模式 AD**（Reverse AD） | 沿反向拓扑序传播伴随量 $\bar{v}_i$（VJP） | 机器精度精确 | **$O(k) \cdot \text{Cost}(f)$**（$k=1$ 时与 $n$ 无关！） | **$O(\text{图节点数})$**（需保存前向中间值） | **深度学习训练基石**（$n \gg k=1$，如十亿参数标量 Loss） |

### 深度推导 1：为什么中心差分是 $o(\epsilon^2)$，以及浮点误差的最优步长

将光滑函数 $f(\theta)$ 在点 $\theta$ 沿单位方向 $e_i$ 做三阶泰勒展开：

$$f(\theta + \epsilon e_i) = f(\theta) + \epsilon \frac{\partial f}{\partial \theta_i} + \frac{\epsilon^2}{2}\frac{\partial^2 f}{\partial \theta_i^2} + \frac{\epsilon^3}{6}\frac{\partial^3 f}{\partial \theta_i^3} + O(\epsilon^4)$$

$$f(\theta - \epsilon e_i) = f(\theta) - \epsilon \frac{\partial f}{\partial \theta_i} + \frac{\epsilon^2}{2}\frac{\partial^2 f}{\partial \theta_i^2} - \frac{\epsilon^3}{6}\frac{\partial^3 f}{\partial \theta_i^3} + O(\epsilon^4)$$

1. **前向差分**：仅用第一式，移项除以 $\epsilon$ 得
   $$\frac{f(\theta + \epsilon e_i) - f(\theta)}{\epsilon} = \frac{\partial f}{\partial \theta_i} + \underbrace{\frac{\epsilon}{2}\frac{\partial^2 f}{\partial \theta_i^2}}_{O(\epsilon)\text{ 截断误差}} + O(\epsilon^2)$$
2. **中心差分**：两式相减，**二阶导数项 $\frac{\epsilon^2}{2} f''$ 精确抵消**，除以 $2\epsilon$ 得
   $$\frac{f(\theta + \epsilon e_i) - f(\theta - \epsilon e_i)}{2\epsilon} = \frac{\partial f}{\partial \theta_i} + \underbrace{\frac{\epsilon^2}{6}\frac{\partial^3 f}{\partial \theta_i^3}}_{O(\epsilon^2)\text{ 截断误差}} + O(\epsilon^4)$$

**硬件浮点舍入与截断误差的博弈**：在 IEEE-754 浮点数中，函数求值存在相对机器精度 $\varepsilon_{\text{mach}}$（FP64 约为 $2.2 \times 10^{-16}$，FP32 约为 $1.2 \times 10^{-7}$）。当 $\epsilon$ 过小时，分子 $f(\theta + \epsilon e_i) - f(\theta - \epsilon e_i)$ 会遭遇**灾难性抵消（Catastrophic Cancellation）**，引入约 $O(\varepsilon_{\text{mach}} / \epsilon)$ 的舍入误差。令总误差 $E(\epsilon) \approx c_1 \epsilon^2 + c_2 \frac{\varepsilon_{\text{mach}}}{\epsilon}$ 对 $\epsilon$ 求导置零，得中心差分的最优步长：

$$\epsilon_{\text{central}}^* \sim \varepsilon_{\text{mach}}^{1/3} \approx \begin{cases} 6 \times 10^{-6}, & \text{FP64} \\ 5 \times 10^{-3}, & \text{FP32} \end{cases}$$

这也解释了为什么在 HW1 的梯度数值检验（`gradient_check`）中，通常使用 **FP64 + $\epsilon \approx 10^{-4}\text{–}10^{-6}$**，而不宜直接用 FP32 搭配极小步长 $10^{-8}$。

**随机方向梯度检验的 $O(1)$ 威力**：对于高维参数 $\theta \in \mathbb{R}^n$，若验证每个分量需 $2n$ 次前向计算。取单位球内随机向量 $\delta \in \mathbb{R}^n$，定义标量函数 $g(t) = f(\theta + t\delta)$，由方向导数定义 $g'(0) = \delta^T \nabla_\theta f(\theta)$，对 $g(t)$ 应用中心差分即得：

$$\delta^T \nabla_\theta f(\theta) \approx \frac{f(\theta + \epsilon \delta) - f(\theta - \epsilon \delta)}{2\epsilon}$$

仅需 **2 次前向求值**（与参数维度 $n$ 无关！），即可同时对 $\nabla_\theta f(\theta)$ 的全部 $n$ 个分量进行随机线性投影校验；若任意一个分量的 AD 实现有错，除非误差向量恰好与 $\delta$ 正交（连续空间下概率为 $0$），检验都会立即报错。

### 深度推导 2：为什么符号微分会膨胀，而计算图 AD 不会

以讲义 Slide 7 的连乘函数 $f(\theta) = \prod_{i=1}^n \theta_i$ 为例：
- **朴素符号微分**：将每个偏导写成独立解析式 $\frac{\partial f}{\partial \theta_k} = \prod_{j \neq k} \theta_j$。求一个偏导需 $n-2$ 次乘法，求全部 $n$ 个偏导总计 $n(n-2) = \Theta(n^2)$ 次乘法。
- **反向模式 AD（共享前缀/后缀 DAG）**：前向按链式顺序计算前缀积 $p_1 = \theta_1,\; p_k = p_{k-1} \cdot \theta_k$（共 $n-1$ 次乘法）；反向维护后缀伴随量 $s_n = 1,\; s_{k-1} = s_k \cdot \theta_k$，并立即输出 $\bar{\theta}_k = s_k \cdot p_{k-1}$（共 $2(n-1)$ 次乘法）。总乘法数仅为 $3(n-1) = \Theta(n)$！

核心本质：**自动微分并不是“对公式求导”，而是“对计算过程（DAG）求导”**。通过将公共中间变量绑定到图节点并复用其数值或节点引用，从根本上消除了符号微分中的公共子表达式重复展开。

---

## 前向模式 vs 反向模式 AD：雅可比矩阵与复杂度定理

设可微映射 $f: \mathbb{R}^n \to \mathbb{R}^k$，其在输入点 $x$ 处的完整雅可比矩阵（Jacobian Matrix）定义为：

$$J_f(x) = \begin{bmatrix} \frac{\partial f_1}{\partial x_1} & \cdots & \frac{\partial f_1}{\partial x_n} \\ \vdots & \ddots & \vdots \\ \frac{\partial f_k}{\partial x_1} & \cdots & \frac{\partial f_k}{\partial x_n} \end{bmatrix} \in \mathbb{R}^{k \times n}$$

假设 $f$ 由 $L$ 个基础算子复合而成：$f = f_L \circ f_{L-1} \circ \cdots \circ f_1$。由链式法则，整体雅可比等于各层局部雅可比矩阵的连乘：

$$J_f = J_L \cdot J_{L-1} \cdots J_2 \cdot J_1$$

矩阵乘法满足结合律，但**不同的加括号顺序（计算结合顺序）决定了两种截然不同的自动微分模式**：

1. **前向模式 AD = 雅可比-向量积（JVP, Jacobian-Vector Product）**
   - 给定输入切向量（种子向量）$\dot{x} \in \mathbb{R}^n$，**从右向左**依次乘以局部雅可比：
     $$\dot{y} = J_f \dot{x} = J_L \Big( J_{L-1} \big( \cdots (J_2 (J_1 \dot{x})) \big) \Big) \in \mathbb{R}^k$$
   - 令 $\dot{x} = e_i$（第 $i$ 个标准基向量），一次前向 AD 遍历精准提取出 $J_f$ 的**第 $i$ 列**。因此计算完整雅可比矩阵需要 **$n$ 次遍历**。
   - **代数视角（对偶数 Dual Numbers）**：在每个节点同时携带二元组 $(v_i, \dot{v}_i)$，即 $v_i + \dot{v}_i \varepsilon$（其中 $\varepsilon^2 = 0$）。每走过一个算子即可覆盖前驱节点的数值，**无需保存任何历史中间激活**，额外显存为 $O(1)$。

2. **反向模式 AD = 向量-雅可比积（VJP, Vector-Jacobian Product）**
   - 给定输出余切向量（伴随种子）$\bar{y}^T \in \mathbb{R}^{1 \times k}$，**从左向右**依次右乘局部雅可比：
     $$\bar{x}^T = \bar{y}^T J_f = \Big( \big( (\bar{y}^T J_L) J_{L-1} \big) \cdots J_2 \Big) J_1 \in \mathbb{R}^{1 \times n}$$
   - 令 $\bar{y} = e_j$，一次反向 AD 遍历精准提取出 $J_f$ 的**第 $j$ 行**。因此计算完整雅可比矩阵需要 **$k$ 次遍历**。
   - 当输出为标量损失（$k = 1$）时，设置 $\bar{y} = 1$，**仅需 1 次反向遍历**即可同时获得全部 $n$ 个参数的梯度 $\nabla_x f(x) = J_f^T \cdot 1$！

<div class="callout" markdown="1">
<strong>Baur–Strassen 定理（廉价梯度原理，Cheap Gradient Principle）</strong><br>
对于任意标量函数 $f: \mathbb{R}^n \to \mathbb{R}$，反向模式 AD 计算出全部 $n$ 个偏导数所需的算术运算量，严格满足上界：
$$\text{Cost}(\text{Forward} + \text{Reverse AD}) \le c \cdot \text{Cost}(f), \qquad c \le 5\text{（实际深度学习中 } c \approx 2.5 \sim 3.0\text{）}$$
这个常数因子 $c$ **完全独立于参数量 $n$**！但天下没有免费的午餐：反向模式付出的核心系统代价是**显存占用**——因为节点 $v_i$ 的局部偏导 $\frac{\partial v_i}{\partial v_k}$ 通常依赖前向激活值（例如 $v_4 = v_1 v_2$ 求导需要 $v_1, v_2$，$v_3 = \ln v_1$ 求导需要 $v_1$），所有前向中间激活必须驻留显存直到反向遍历消费完毕。这正是 Lecture 19 中 **Activation Checkpointing（重计算换显存）** 优化的根本动因。
</div>

### 示例对比：数据流与伴随流的双视角追踪

回顾讲义 Slide 8–12 的函数 $y = \ln(x_1) + x_1 x_2 - \sin(x_2)$ 在 $(x_1, x_2) = (2, 5)$ 处的数据流与梯度流：

```text
 前向数据流 (Forward Pass: 左 ──► 右，计算并缓存 v1..v7)
 ═══════════════════════════════════════════════════════════════════════►
   x1(v1=2) ──┬──► [ln]  ──► v3=0.693 ──┐
              │                         ├──► [+] ──► v6=10.693 ──┐
              └──► [×]   ──► v4=10.0  ──┘                        ├──► [-] ──► v7=11.652 (y)
              ┌──►                                               │
   x2(v2=5) ──┴──► [sin] ──► v5=-0.959 ──────────────────────────┘
 ◄═══════════════════════════════════════════════════════════════════════
 反向伴随流 (Reverse Pass: 右 ──► 左，沿反边传播 \bar{v} 并在扇出点累加)
   \bar{v1} = \bar{v3}*(1/v1) + \bar{v4}*v2 = 0.5 + 5.0 = 5.5
   \bar{v2} = \bar{v4}*v1 + \bar{v5}*cos(v2) = 2.0 + (-0.284) = 1.716
```

对比前向模式与反向模式在该图上的工作量：
- **前向模式**：若要同时拿到 $\frac{\partial y}{\partial x_1}$ 和 $\frac{\partial y}{\partial x_2}$，必须跑 **2 遍**（第一遍设 $(\dot{v}_1, \dot{v}_2) = (1, 0)$ 得 $5.5$，第二遍设 $(0, 1)$ 得 $1.716$）。
- **反向模式**：从 $\bar{v}_7 = 1$ 出发仅跑 **1 遍**，就在叶节点同时产出 $\bar{v}_1 = 5.5$ 与 $\bar{v}_2 = 1.716$。

---

## 多分支 DAG 的伴随累加、反向拓扑序与交互实验

在真实计算图中，几乎所有中间张量都存在**扇出（Fan-out）**——例如残差连接中的特征图 $x$ 同时流入主干层和恒等支路、RNN/Transformer 中同一权重矩阵 $W$ 被多个时间步共享。

### 局部伴随量（Partial Adjoint）分解

对于存在多条出边的节点 $v_i$，将其对最终输出 $y$ 的总敏感度分解为沿每条出边 $(i \to j)$ 传递的**局部伴随量**：

$$\bar{v}_{i \to j} = \bar{v}_j \frac{\partial v_j}{\partial v_i}, \qquad \bar{v}_i = \sum_{j \in \text{next}(i)} \bar{v}_{i \to j}$$

下面通过交互实验室直观体验多分支计算图的伴随量分解与汇聚过程：拖动输入滑块 $x_1, x_2$，观察节点 $v_1$ 如何分别接收来自乘法分支 $v_3 = v_1 v_2$ 的局部伴随贡献 $\bar{v}_{1 \to 3} = x_2$ 与对数分支 $v_4 = \ln(v_1 + 4)$ 的局部伴随贡献 $\bar{v}_{1 \to 4} = \frac{1}{x_1 + 4}$，并求和汇总为总梯度 $\frac{\partial y}{\partial x_1}$。

<div data-widget="dlsys-autograd-sim"></div>

### 严格证明：为什么必须按“反向拓扑序”遍历？

在 `gradient(out)` 算法中，当我们处理节点 $i$ 时，必须先执行：
$$\bar{v}_i = \sum_{j \in \text{next}(i)} \bar{v}_{i \to j} = \text{sum}(\text{node\_to\_grad}[i])$$
然后立刻用 $\bar{v}_i$ 计算传给前驱节点 $k \in \text{inputs}(i)$ 的梯度 $\bar{v}_{k \to i} = \bar{v}_i \frac{\partial v_i}{\partial v_k}$。

**正确性不变式（Invariant）**：节点 $i$ 在被弹出处理的那一刻，**所有依赖 $i$ 的后继节点 $j \in \text{next}(i)$ 必须已经全部处理完毕**，从而保证 `node_to_grad[i]` 中已经收齐了全部局部伴随量！

如果错误地使用**广度优先搜索（BFS）**从输出节点反向遍历，在菱形/跳连 DAG（如 Slide 15 的 $v_2 \to v_3 \to v_4$ 与 $v_2 \to v_4$）上会发生灾难性错误：

```text
  反向遍历起点：v4
    BFS 第 1 层邻居：v2, v3   ◄── 致命 Bug！v2 在 v3 之前被访问！
    此时处理 v2 时，node_to_grad[v2] 中只有 \bar{v}_{2->4}，
    来自 v3 的 \bar{v}_{2->3} 尚未计算，导致传给 v1 的梯度永久漏掉一条路径！
```

**工程标准解法：DFS 后序遍历反转（Reverse Post-Order DFS）**。
在 HW1 实现 `find_topo_sort` 时，从目标输出节点出发沿着 `node.inputs` 反向做深度优先搜索（DFS）：
1. 递归访问当前节点 `node` 的所有尚未访问的输入前驱 `inp in node.inputs`；
2. 直到所有输入前驱全部回溯完成后，才将 `node` 追加到 `topo_order` 列表末尾（后序位置）；
3. 此时 `topo_order` 满足**合法的前向拓扑序**（任何输入都在其消费者之前）；
4. 执行 `reversed(topo_order)`，即严格保证**任何消费者都在其输入之前被访问**！

```python
def find_topo_sort(node_list):
    visited = set()
    topo_order = []
    for node in node_list:
        topo_sort_dfs(node, visited, topo_order)
    return topo_order  # 前向拓扑序；调用方执行 reversed(topo_order) 即得反向拓扑序

def topo_sort_dfs(node, visited, topo_order):
    if node in visited:
        return
    visited.add(node)
    for inp in node.inputs:
        topo_sort_dfs(inp, visited, topo_order)
    topo_order.append(node)
```

---

## 扩展计算图（Extended Computational Graph）与高阶导数

第一代框架（如 Caffe）采用**就地反向传播（In-place Backprop）**：每个 `Layer` 类手动硬编码 `forward()` 和 `backward()` 两个方法，反向传播时直接沿前向图倒着写回数值缓冲区。而现代框架（PyTorch、TensorFlow、JAX、Needle）全部采用**基于扩展计算图的反向模式 AD**。

### 扩展计算图构造的精确代数验证（Slides 15–20）

考察讲义中的前向计算图：$v_1 \xrightarrow{\exp} v_2$，$v_3 = v_2 + 1$，$v_4 = v_2 \times v_3$，即函数：

$$y = v_4 = e^{v_1}(e^{v_1} + 1) = e^{2v_1} + e^{v_1}$$

按照 `gradient(v4)` 构造扩展计算图，其反向拓扑序为 `[v4, v3, v2, v1]`：

```text
  [前向图节点 (黑色)]                   [扩展出的伴随图节点 (红色)]
        v1                                      \bar{v1} ◄──(×)── v2 (复用前向节点!)
        │ (exp)                                    ▲
        ▼                                          │
        v2 ───────┬──────────────────────────►  \bar{v2} ◄──(+)── \bar{v2->3}
        │         │ (直接复用前向节点 v2!)         ▲                 ▲ (id)
        │ (+)     │                                │                 │
   1 ──►v3 ───────┼───────────────────► \bar{v2->4}│              \bar{v3}
        │         │                        ▲ (×)   │                 ▲ (×)
        │ (×)     └────────────────────────┼───────┼─────────────────┘
        ▼                                  │       │
        v4                                 └── \bar{v4} ◄──(id)── 1
```

![Lecture 4 Slide 19：扩展计算图在 i = 2 处新增加法节点 \bar{v}_2 = \bar{v}_{2\to 4} + \bar{v}_{2\to 3}](/assets/images/lec04_s19.png)

![Lecture 4 Slide 20：扩展计算图完成最后一步，直接连边复用前向节点 v_2 构造 \bar{v}_1 = \bar{v}_2 \times v_2](/assets/images/lec04_s20.png)

验证扩展计算图输出的符号表达式是否精确等于解析导数：
$$\bar{v}_4 = 1, \quad \bar{v}_{2 \to 4} = 1 \cdot v_3 = e^{v_1} + 1, \quad \bar{v}_3 = 1 \cdot v_2 = e^{v_1}, \quad \bar{v}_{2 \to 3} = \bar{v}_3 = e^{v_1}$$
$$\bar{v}_2 = \bar{v}_{2 \to 4} + \bar{v}_{2 \to 3} = (e^{v_1} + 1) + e^{v_1} = 2e^{v_1} + 1$$
$$\bar{v}_1 = \bar{v}_2 \cdot v_2 = (2e^{v_1} + 1) e^{v_1} = 2e^{2v_1} + e^{v_1} = \frac{d}{dv_1}\big(e^{2v_1} + e^{v_1}\big)$$

注意 Slide 20 中一个非常精妙的工程细节：构造 $\bar{v}_1$ 时**没有重新插入 $\exp(v_1)$ 节点**，而是直接拉一条跨图边复用已经存在的前向节点 $v_2$！这在数值求值时直接省去了一次昂贵的超越函数计算。

### 传统 Backprop vs 扩展计算图 AD：深度工程权衡（Slides 21 & 23）

![Lecture 4 Slide 21：传统就地反向传播（左）与扩展计算图反向模式 AD（右）的架构对比](/assets/images/lec04_s21.png)

| 对比维度 | 传统反向传播（Caffe / cuda-convnet） | 扩展计算图反向模式 AD（PyTorch / JAX / Needle） |
| :--- | :--- | :--- |
| **高阶导数（二阶/三阶导）** | **极难支持**：反向执行不产生图节点，必须手工推导并硬编码二阶反向算子 | **原生零成本支持**：$\bar{v}_1$ 本身就是普通计算图节点，可直接再调一次 `gradient()` |
| **全图编译与算子融合** | 割裂的前向/反向调用，编译器难以跨边界融合与公共子表达式消除 | 前向与反向同属一张统一 IR 图，TVM / XLA / Inductor 可执行全局融合、死代码消除（DCE）与重计算调度 |
| **任意 DAG 与控制流** | 受限于固定层堆叠结构，复杂权重共享与多分支汇聚需手工管理缓冲 | 任何合法 DAG 甚至动态分支均可自动正确累加局部伴随量 |
| **显存与图开销管理** | 静态预分配内存，开销固定且极低 | 若不加控制会持续扩展图导致显存泄漏——因此现代框架必须提供 **`detach()` / `no_grad()`** 在参数更新步主动截断计算图 |

### 高阶导数（梯度的梯度）机制剖析（Slide 24）

在 WGAN-GP（梯度惩罚 $\mathbb{E}[\|\nabla_x D(x)\|_2 - 1]^2$）、MAML 元学习（对内循环更新后的参数求外循环梯度）以及物理信息神经网络（PINNs，求解含 $\frac{\partial^2 u}{\partial x^2}$ 的偏微分方程）中，都必须计算**梯度的梯度**。

使用扩展计算图后，计算 $\frac{d^2 y}{dv_1^2}$ 只需对上面构造出的节点 $\bar{v}_1$ **再次调用完全相同的 `gradient(v_bar_1)`**：
- 此时整张扩展图 $\mathcal{G}_{\text{ext}}$（既包含原来的黑色前向节点 $v_1, v_2, v_3$，也包含第一次反向生成的红色节点 $\bar{v}_4, \bar{v}_3, \bar{v}_{2\to 4}, \bar{v}_{2\to 3}, \bar{v}_2, \bar{v}_1$）都被视为新的“前向图”。
- 第二次反向遍历会同时沿红色边和跨图连接向黑色前向节点 $v_2, v_3$ 回传二阶伴随量，并在 $v_1$ 处自动汇总所有路径贡献！
- 这也解释了为什么在 **HW1 的 Needle 框架**中，每个算子的 `gradient(out_grad, node)` 方法必须使用 **Needle Tensor 算子**（而不是底层 NumPy 数值）来构造返回值——只有这样返回的 `out_grad` 才依然挂在计算图上，从而支持高阶求导！

---

## 张量级 VJP 推导与数据结构推广（HW1 实战衔接）

### 矩阵乘法 $Z = XW$ 的完整下标推导与维度校验（Slide 22）

设 $X \in \mathbb{R}^{m \times p}$，$W \in \mathbb{R}^{p \times n}$，前向计算矩阵乘 $Z = XW \in \mathbb{R}^{m \times n}$，后续经任意复合运算输出标量 $y$。已知上游传入与 $Z$ 同形的伴随矩阵 $\bar{Z} \in \mathbb{R}^{m \times n}$，其中 $\bar{Z}_{i,j} = \frac{\partial y}{\partial Z_{i,j}}$。

**1. 推导 $\bar{X} \in \mathbb{R}^{m \times p}$**：
由 $Z_{i,j} = \sum_{r=1}^p X_{i,r} W_{r,j}$ 可知，元素 $X_{i,k}$ 仅影响矩阵 $Z$ 的第 $i$ 行全部元素 $\{Z_{i,1}, \dots, Z_{i,n}\}$（即 $X_{i,k}$ 有 $n$ 条扇出边），且 $\frac{\partial Z_{i,j}}{\partial X_{i,k}} = W_{k,j}$。应用多路径伴随累加公式：

$$\bar{X}_{i,k} = \frac{\partial y}{\partial X_{i,k}} = \sum_{j=1}^n \frac{\partial y}{\partial Z_{i,j}} \frac{\partial Z_{i,j}}{\partial X_{i,k}} = \sum_{j=1}^n \bar{Z}_{i,j} W_{k,j} = \sum_{j=1}^n \bar{Z}_{i,j} (W^T)_{j,k} = (\bar{Z} W^T)_{i,k}$$

**2. 推导 $\bar{W} \in \mathbb{R}^{p \times n}$**：
元素 $W_{k,j}$ 仅影响矩阵 $Z$ 的第 $j$ 列全部元素 $\{Z_{1,j}, \dots, Z_{m,j}\}$（$m$ 条扇出边），且 $\frac{\partial Z_{i,j}}{\partial W_{k,j}} = X_{i,k}$。同理：

$$\bar{W}_{k,j} = \frac{\partial y}{\partial W_{k,j}} = \sum_{i=1}^m \frac{\partial y}{\partial Z_{i,j}} \frac{\partial Z_{i,j}}{\partial W_{k,j}} = \sum_{i=1}^m X_{i,k} \bar{Z}_{i,j} = \sum_{i=1}^m (X^T)_{k,i} \bar{Z}_{i,j} = (X^T \bar{Z})_{k,j}$$

**维度一致性快速校验法（Shape Sanity Check）**：
- $\bar{Z}$ 形状 $(m, n)$，$W^T$ 形状 $(n, p)$ $\implies$ $\bar{X} = \bar{Z}W^T$ 形状 $(m, p) = \text{shape}(X)$ ✓
- $X^T$ 形状 $(p, m)$，$\bar{Z}$ 形状 $(m, n)$ $\implies$ $\bar{W} = X^T\bar{Z}$ 形状 $(p, n) = \text{shape}(W)$ ✓

<div class="callout" markdown="1">
<strong>HW1 避坑预警：张量形状不变式与 Broadcast / Summation 对偶性</strong><br>
在编写张量 AD 引擎时，有一条铁律：<strong>任何张量节点的伴随量 $\bar{X}$ 必须与前向节点 $X$ 具有严格相同的形状</strong>。这条铁律直接揭示了两个最高频算子的反向对偶关系：
<ul>
  <li><strong>广播（<code>broadcast_to</code>）的反向是求和（<code>summation</code>）</strong>：前向将一个标量或小维度张量复制到 $M$ 个位置（1 对 $M$ 扇出），反向时这 $M$ 个位置的梯度必须沿广播轴<strong>求和归约</strong>回原形状（多分支伴随累加）。</li>
  <li><strong>求和（<code>summation</code>）的反向是广播（<code>broadcast_to</code>）</strong>：前向将 $M$ 个元素相加（$s = \sum_{i=1}^M x_i$），每个元素局部偏导均为 $1$，因此反向时上游伴随量 $\bar{s}$ 需经 <code>reshape</code> 后<strong>广播</strong>回原张量形状。</li>
  <li><strong>批量矩阵乘（Batched MatMul）</strong>：若 $X$ 形状为 $(B, m, p)$ 而 $W$ 形状为 $(p, n)$（存在隐式 batch 广播），算出的 $X^T \bar{Z}$ 形状为 $(B, p, n)$，必须额外沿 batch 维求和归约才能匹配 $W$ 的形状 $(p, n)$！</li>
</ul>
</div>

### 通用数据结构上的 AD 与余切空间抽象（Slide 25）

从数学上看，只要某个数据类型 $\mathcal{X}$ 具有**可加性（存在零元素 $0$ 与加法 $+$，即构成向量空间 / 模）**，就可以为其定义与前向类型同构的伴随类型（余切空间 $T_x^* \mathcal{X}$）。
- 对于字典 $d = \{\text{"cat"}: a_0, \text{"dog"}: a_1\}$，`lookup("cat")` 本质上是一个**稀疏投影算子**（仅提取 `"cat"` 分量），其转置/伴随算子就是**稀疏注入（Scatter）**：将标量/张量梯度 $\bar{b}$ 填回键 `"cat"`，其余键默认记为 $0$（在稀疏字典表示中可省略为 `{"cat": \bar{b}}`）。
- 这一抽象在现代函数式框架 **JAX** 中被称为 **PyTree（任意嵌套的 list / tuple / dict / dataclass）**——JAX 的 `jax.grad` 可以直接对嵌套字典形式的参数树求导并返回同结构的梯度树。在 Needle 中，支持 **Tuple 值** 即可优雅地覆盖诸如 `split`、自定义多输出算子等场景。

---

## 深度推导与自测思考题

{% details 思考题 1：为什么在菱形跳连计算图中 BFS 会算出错误梯度？请构造最小反例并追踪 %}
**题目**：考察前向图 $v_1 \to v_2$（$v_2 = 2 v_1$），$v_2 \to v_3$（$v_3 = v_2 + 1$），$v_4 = v_2 \cdot v_3$（输出节点）。设 $v_1 = 3$。
1. 请分别按**反向 BFS 顺序**和**正确反向拓扑序**执行 `gradient(v4)`，比较两种顺序算出的 $\bar{v}_1$。
2. 说明为何在实际框架中如果不使用 `visited` 集合做 DFS 后序排序，还会出现指数级重复遍历的性能灾难。

**解答**：
1. **前向值**：$v_1 = 3,\; v_2 = 6,\; v_3 = 7,\; v_4 = 42$。
   解析真实导数：$v_4 = 2v_1(2v_1 + 1) = 4v_1^2 + 2v_1 \implies \frac{dv_4}{dv_1} = 8v_1 + 2 = 26$。
   - **错误反向 BFS 顺序 `[v4, v2, v3, v1]`**：
     - 处理 `v4`：$\bar{v}_4 = 1$；推送 $\bar{v}_{2\to 4} = 1 \cdot v_3 = 7$ 到 `v2`，推送 $\bar{v}_{3\to 4} = 1 \cdot v_2 = 6$ 到 `v3`。
     - 错误地先处理 `v2`：此时 `node_to_grad[v2]` 仅含 `[7]`！算得错误的 $\bar{v}_2^{\text{wrong}} = 7$，并立刻推送 $\bar{v}_{1\to 2} = 7 \times 2 = 14$ 给 `v1`！
     - 再处理 `v3`：$\bar{v}_3 = 6$，推送 $\bar{v}_{2\to 3} = 6$ 到 `v2`——但 **`v2` 已经处理过了**，这笔梯度永远不会传给 `v1`！
     - 处理 `v1`：输出错误结果 $\bar{v}_1^{\text{wrong}} = 14 \neq 26$。
   - **正确反向拓扑序 `[v4, v3, v2, v1]`**：
     - 处理 `v4` 后，`node_to_grad` 为 `{v2: [7], v3: [6]}`。
     - 先处理 `v3`：$\bar{v}_3 = 6$，推送 $\bar{v}_{2\to 3} = 6$ 给 `v2`，此时 `node_to_grad[v2] = [7, 6]`。
     - 再处理 `v2`：汇总 $\bar{v}_2 = 7 + 6 = 13$，推送 $\bar{v}_{1\to 2} = 13 \times 2 = 26$ 给 `v1`。
     - 处理 `v1`：输出精确结果 $\bar{v}_1 = 26$ ✓。

2. **性能灾难原因**：在一个由 $L$ 层 ResNet 残差块串联而成的网络中，每层节点都有两条路径连向下一层。如果 DFS 不维护 `visited` 集合，对同一节点反复展开递归，遍历路径数将达到 $2^L$（$L=50$ 时为 $10^{15}$ 次调用，直接死循环）；加上 `visited` 后，每个节点和每条边恰好访问一次，严格保证 $O(|V| + |E|)$ 线性时间复杂度。
{% enddetails %}

{% details 思考题 2：在扩展计算图上手动追踪二阶导数（Double Backprop） %}
**题目**：沿用 Slides 15–20 的扩展计算图（前向：$v_2 = \exp(v_1),\; v_3 = v_2 + 1,\; v_4 = v_2 v_3$；一阶伴随节点：$\bar{v}_4 = 1,\; \bar{v}_{2\to 4} = \bar{v}_4 v_3,\; \bar{v}_3 = \bar{v}_4 v_2,\; \bar{v}_{2\to 3} = \bar{v}_3,\; \bar{v}_2 = \bar{v}_{2\to 4} + \bar{v}_{2\to 3},\; \bar{v}_1 = \bar{v}_2 v_2$）。
现以 $\bar{v}_1$ 为新输出节点，对整张扩展计算图再次运行 `gradient(\bar{v}_1)`，逐步写出每个关键节点的二阶伴随量 $\widetilde{u} = \frac{\partial \bar{v}_1}{\partial u}$，并验证最终得到的 $\widetilde{v}_1$ 等于 $\frac{d^2 y}{dv_1^2}$。

**解答**：
从输出节点 $\bar{v}_1$ 出发，其可达子图的合法反向拓扑序为：$[\bar{v}_1,\; \bar{v}_2,\; \bar{v}_{2\to 4},\; \bar{v}_{2\to 3},\; \bar{v}_3,\; \bar{v}_4,\; v_3,\; v_2,\; v_1]$。注意：**前向节点 $v_3, v_2$ 因为同时被多个红色乘法节点引用，成为高阶微分中的多分支汇聚点！**

逐步反向传播二阶伴随量 $\widetilde{u} = \frac{\partial \bar{v}_1}{\partial u}$：
1. **$\bar{v}_1 = \bar{v}_2 \cdot v_2$**：
   - $\widetilde{\bar{v}_1} = 1$
   - 推给 $\bar{v}_2$：$\widetilde{\bar{v}_2} = 1 \cdot v_2 = v_2$
   - 推给前向节点 $v_2$（第 1 条路径）：$\widetilde{v_2}_{\leftarrow \bar{v}_1} = 1 \cdot \bar{v}_2 = \bar{v}_2$
2. **$\bar{v}_2 = \bar{v}_{2\to 4} + \bar{v}_{2\to 3}$**：
   - 推给 $\bar{v}_{2\to 4}$：$\widetilde{\bar{v}_{2\to 4}} = \widetilde{\bar{v}_2} = v_2$
   - 推给 $\bar{v}_{2\to 3}$：$\widetilde{\bar{v}_{2\to 3}} = \widetilde{\bar{v}_2} = v_2$
3. **$\bar{v}_{2\to 4} = \bar{v}_4 \cdot v_3$**：
   - 推给前向节点 $v_3$：$\widetilde{v_3} = \widetilde{\bar{v}_{2\to 4}} \cdot \bar{v}_4 = v_2 \cdot 1 = v_2$
   - （推给常量源 $\bar{v}_4$ 终止）
4. **$\bar{v}_{2\to 3} = \mathrm{id}(\bar{v}_3)$ 且 $\bar{v}_3 = \bar{v}_4 \cdot v_2$**：
   - $\widetilde{\bar{v}_3} = \widetilde{\bar{v}_{2\to 3}} = v_2$
   - 推给前向节点 $v_2$（第 2 条路径）：$\widetilde{v_2}_{\leftarrow \bar{v}_3} = \widetilde{\bar{v}_3} \cdot \bar{v}_4 = v_2 \cdot 1 = v_2$
5. **前向节点 $v_3 = v_2 + 1$**：
   - 推给前向节点 $v_2$（第 3 条路径）：$\widetilde{v_2}_{\leftarrow v_3} = \widetilde{v_3} \cdot 1 = v_2$
6. **前向节点 $v_2 = \exp(v_1)$ 汇总全部 3 条路径**：
   $$\widetilde{v_2} = \widetilde{v_2}_{\leftarrow \bar{v}_1} + \widetilde{v_2}_{\leftarrow \bar{v}_3} + \widetilde{v_2}_{\leftarrow v_3} = \bar{v}_2 + v_2 + v_2 = (2v_2 + 1) + 2v_2 = 4v_2 + 1$$
7. **传播至 $v_1$**：
   $$\widetilde{v_1} = \widetilde{v_2} \cdot \frac{\partial v_2}{\partial v_1} = (4v_2 + 1) \cdot v_2 = (4e^{v_1} + 1)e^{v_1} = 4e^{2v_1} + e^{v_1}$$

核对解析二阶导数：$\frac{d^2}{dv_1^2}(e^{2v_1} + e^{v_1}) = \frac{d}{dv_1}(2e^{2v_1} + e^{v_1}) = 4e^{2v_1} + e^{v_1}$，**完全精确一致！** 这生动展示了扩展计算图如何自动打通前向节点与一阶伴随节点之间的全部二阶依赖路径。
{% enddetails %}

{% details 思考题 3：如何不显式构造 $n \times n$ Hessian 矩阵而计算 Hessian-向量积 $Hv$（Pearlmutter 技巧）？ %}
**题目**：在二阶优化器（如 Newton-CG、K-FAC）或曲率分析中，设损失函数 $f: \mathbb{R}^n \to \mathbb{R}$（$n = 10^8$），直接存储 Hessian 矩阵 $H = \nabla^2 f(\theta) \in \mathbb{R}^{n \times n}$ 需要 $10^{16}$ 个浮点数（数万 TB，完全不可行）。请说明如何利用扩展计算图（Reverse-over-Reverse AD）或 Forward-over-Reverse AD，仅以 $O(\text{Cost}(f))$ 的代价精确计算任意给定向量 $v \in \mathbb{R}^n$ 与 Hessian 的乘积 $Hv$。

**解答**：
核心恒等式基于标量内积的梯度性质（$v$ 视为与 $\theta$ 无关的常量向量）：

$$H v = \nabla_\theta \Big( \underbrace{v^T \nabla_\theta f(\theta)}_{\text{标量函数 } g(\theta)} \Big)$$

证明：按分量展开 $[g(\theta)] = \sum_{j=1}^n v_j \frac{\partial f}{\partial \theta_j}$，对 $\theta_i$ 求偏导得 $\frac{\partial g}{\partial \theta_i} = \sum_{j=1}^n \frac{\partial^2 f}{\partial \theta_i \partial \theta_j} v_j = (Hv)_i$。

**两种 $O(\text{Cost}(f))$ 实现方式**：
1. **Reverse-over-Reverse（直接复用扩展计算图）**：
   - 第 1 步（Reverse AD）：从标量 $f(\theta)$ 构建扩展计算图得到梯度节点 $G = \nabla_\theta f(\theta)$；
   - 第 2 步（标量收缩）：在扩展图上追加内积节点 $g = \text{sum}(G \odot v)$（输出退化回标量！）；
   - 第 3 步（第二次 Reverse AD）：对标量 $g$ 再运行一次 `gradient(g)`，以 $O(1)$ 次反向遍历直接产出向量 $Hv \in \mathbb{R}^n$！全程显存仅为 $O(\text{前向激活})$，彻底绕过 $O(n^2)$ 的 Hessian 矩阵构造。
2. **Forward-over-Reverse（速度更快的工业标准）**：
   - 第 1 步同上，用 Reverse AD 构建函数 $G(\theta) = \nabla_\theta f(\theta): \mathbb{R}^n \to \mathbb{R}^n$；
   - 第 2 步对 $G(\theta)$ 在切向量 $\dot{\theta} = v$ 处执行**一次前向模式 AD（JVP）**，直接算出 $J_G(\theta) v = H v$。相比 Reverse-over-Reverse，Forward-over-Reverse 在第二阶段无需再保存第一阶段反向图的中间激活，显存开销更小、常数因子更优（PyTorch `torch.func.jvp` + `grad` 及 JAX `jax.jvp` + `jax.grad` 即采用此组合）。
{% enddetails %}

在 HW0 中，我们为两层 ReLU 神经网络手工推导了矩阵链式法则；一旦网络结构扩展为残差连接、多头注意力或循环单元，手工维护梯度方程在工程上便完全不可持续。**HW1 的核心使命，是从零构建 Needle 框架的通用反向模式自动微分（Reverse-Mode AD）引擎**：通过 `Value`/`Tensor` 计算图抽象、13 个基础张量算子的向量-雅可比积（VJP）规则、后序 DFS 拓扑排序与扩展计算图伴随量传播，使任意由基础算子组合而成的网络（乃至高阶导数）都能一键调用 `.backward()` 自动求导。

## 一、系统定位与 Needle 自动微分架构全景

在整个 CMU 10-414 / 10-714 的五次作业演进链条中，HW1 是承上启下的**计算图与微分内核层**：

```text
  HW0: 手写 Softmax / 两层 MLP 矩阵梯度（无计算图，扩展性 = 0）
   │
   ▼
  [HW1: Needle Autograd 自动微分引擎]  ◀── 当前核心层
   │   ├── autograd.py        : Value / Tensor / Op / 后序DFS拓扑排序 / 反向伴随量传播
   │   ├── ops_mathematic.py  : 13 个基础算子前向 compute() 与反向 gradient() (VJP)
   │   └── simple_ml.py       : 用 Autograd 重写 Softmax 损失与两层 ReLU 网络 SGD
   ▼
  HW2: nn.Module / Parameter / Optim / LayerNorm / BatchNorm / DataLoader
   ▼
  HW3: 自研 C++ & CUDA NDArray 后端（替换 array_api = numpy）
   ▼
  HW4: Conv / ResNet9 / RNN / LSTM / Transformer 语言模型端到端训练
```

### 1.1 四大核心类的职责分层与数据流

Needle 将**符号计算图构建（Graph Tracing）**与**底层数值执行（Array Execution）**彻底解耦，这是现代深度学习框架（PyTorch、JAX、TVM）的共同设计原则：

```text
                   用户代码 / Tensor 运算符重载 (a @ b + c)
                                    │
                                    ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  TensorOp.__call__(*inputs: Tensor)                                 │
  │    └─► Tensor.make_from_op(op, inputs)                              │
  │          ├── 创建新 Tensor 节点，记录 node.op = op, node.inputs     │
  │          ├── requires_grad = any(x.requires_grad for x in inputs)   │
  │          ├── [Eager 模式 LAZY_MODE=False]:                          │
  │          │     ├─ 若 requires_grad=False ──► 立即 return detach()   │
  │          │     └─ 若 requires_grad=True  ──► 调用 realize_cached_data│
  │          └── [Lazy  模式 LAZY_MODE=True ]:                          │
  │                └─ 暂不执行 compute()，待访问 .numpy()/.shape 时求值  │
  └─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │  Value.realize_cached_data()                                        │
  │    └─► op.compute(*[x.realize_cached_data() for x in self.inputs])  │
  │          └── 调用底层 array_api (HW1=numpy, HW3=自研 NDArray C++/GPU)│
  └─────────────────────────────────────────────────────────────────────┘
```

### 1.2 前向 `compute()` 与反向 `gradient()` 的本质契约差异

理解以下对照表是写对全部 13 个算子且支持高阶求导的关键：

| 维度 | `Op.compute(self, *args)`（前向） | `Op.gradient(self, out_grad, node)`（反向 VJP） |
|---|---|---|
| **输入参数类型** | 底层 `NDArray`（HW1 中为 `np.ndarray`） | 计算图节点 `Tensor`（`out_grad` 为上游伴随量，`node` 为前向输出节点） |
| **允许调用的运算** | 仅允许调用 `array_api.*`（`numpy` 数值函数） | **必须仅使用 Needle `TensorOp`**（如 `a / b`, `transpose`, `summation`），严禁解包做 NumPy 运算（`ReLU` 除外） |
| **返回对象类型** | 原始 `NDArray` | 单个 `Tensor` 或 `Tuple[Tensor, ...]`（由 `gradient_as_tuple` 统一标准化为元组） |
| **形状约束** | 按算子语义生成输出形状 | 返回的第 $i$ 个梯度形状**必须与 `node.inputs[i].shape` 严格一致** |
| **对计算图的影响** | 纯数值计算，不创建新图节点 | **向前向计算图追加新节点（扩展计算图）**，从而原生支持二阶及高阶求导 |

<div class="callout" markdown="1">
**工程核心洞察：为什么反向传播本身必须用 `TensorOp` 构造？**
若在 `gradient()` 中取出 `.numpy()` 手算梯度再包回 `Tensor(...)`，新生成的梯度节点 `op=None`（成为断链的叶子节点），计算图到此截断，无法对梯度再求导。反之，若 `gradient()` 完全由 `TensorOp` 复合而成，则一阶伴随量 $\bar{x}_i = \frac{\partial \ell}{\partial x_i}$ 本身就是原计算图的延伸子图节点；对其再次调用 `.backward()`，引擎会沿着扩展后的 DAG 自动算出海森-向量积（HVP）与二阶偏导 $\frac{\partial^2 \ell}{\partial x_i \partial x_j}$！
</div>

## 二、13 个核心算子前向与反向全推导

本节覆盖 HW1 要求实现的全部 13 个算子（Q1/Q2 的 12 个算子 + Q6 的 `ReLU`）。为了避免死记硬背，我们按数学结构将其分为四大类，逐一推导向量-雅可比积（Vector-Jacobian Product, VJP）规则并剖析官方测试集（`test_autograd_hw.py`）中的全部边界陷阱。

### 2.1 全部 13 个算子速查总表

记前向计算为 $y = f(x_1, \dots, x_k)$，下游标量损失 $\ell$ 对输出 $y$ 的伴随量（`out_grad`）为 $\bar{y} = \frac{\partial \ell}{\partial y}$。

| 分组 | 算子类 | 前向公式 $y = \text{compute}(\cdot)$ | 反向 VJP 公式 $\bar{x}_i = \text{gradient}(\bar{y}, \text{node})$ | 核心边界与易错点 |
|---|---|---|---|---|
| **A. 逐元素代数与幂指对** | `EWisePow` | $a^b$ | $\bar{a} = \bar{y} \circ b \circ a^{b-1}$，$\bar{b} = \bar{y} \circ a^b \circ \ln a$ | 底数须为正时对数有效；`b - 1` 走 `AddScalar(-1)` |
| | `PowerScalar(c)` | $a^c$ | $\bar{a} = \bar{y} \circ c \circ a^{c-1}$（$c=0$ 时为 $0$） | 官方测试 `np.random.randint(1)` **必出 `c=0`**！须防 `0 * a^{-1}` 触发 `nan`/整型负幂报错 |
| | `EWiseDiv` | $a / b$ | $\bar{a} = \bar{y} / b$，$\bar{b} = -\bar{y} \circ a / b^2$ | 避免写成 `-1 * out_grad` 以外的非 Needle 操作 |
| | `DivScalar(c)` | $a / c$ | $\bar{a} = \bar{y} / c$ | 官方测试 `c = np.random.randn(1)` 为 shape `(1,)` 数组 |
| | `Negate` | $-a$ | $\bar{a} = -\bar{y}$ | 需返回 `Tensor`，不可直接返回 `-out_grad.numpy()` |
| | `Log` | $\ln(a)$ | $\bar{a} = \bar{y} / a$ | 复用于 `EWisePow` 反向与 `softmax_loss` |
| | `Exp` | $e^a$ | $\bar{a} = \bar{y} \circ e^a = \bar{y} \circ \text{node}$ | 用 `out_grad * node` 可复用前向指数结果且保持高阶可微 |
| **B. 形状与对偶算子** | `Transpose(axes)` | 仅交换两轴 $(i, j)$，默认 $(-1, -2)$ | $\bar{a} = \text{transpose}(\bar{y}, \text{axes})$ | **严禁使用 `np.transpose(a)`**（它会反转全部轴）；必须用 `swapaxes` |
| | `Reshape(shape)` | 按行主序重塑为 `shape` | $\bar{a} = \text{reshape}(\bar{y}, a.\text{shape})$ | 仅改变视图布局，双射索引映射的伴随即逆重塑 |
| | `BroadcastTo(shape)` | 将 $a$ 广播到目标 `shape` | 对所有前导新增轴 + 原长度为 1 且被扩张的轴求和，再 `reshape` 回 `a.shape` | 必须同时处理 **0D 标量 `()`**、**(1,)→(3,3,3)** 与 **(5,4,1)→(5,4,3)** |
| | `Summation(axes)` | 沿 `axes` 规约求和（`None` 表示全轴） | 先将 $\bar{y}$ `reshape` 为在被求和轴补 `1` 的形状，再 `broadcast_to(a.shape)` | `axes` 可能是 `None`、单个 `int`、元组或含负索引轴 |
| **C. 批量矩阵乘** | `MatMul` | $A @ B$（支持 $N$ 维批量广播） | $\bar{A} = \text{reduce}(\bar{Y} @ B^T)$，$\bar{B} = \text{reduce}(A^T @ \bar{Y})$ | `transpose()` 交换最后两维；必须归约被广播的批维度（如 `(3,2,1)@(3,3,1,2)`） |
| **D. 分段非线性** | `ReLU` | $\max(a, 0)$ | $\bar{a} = \bar{y} \circ \mathbb{I}(y > 0)$ | 唯一允许读取 `node.realize_cached_data()`；构造掩码需保持 `dtype`/`device` 一致 |

---

### 2.2 第 A 组推导：逐元素代数与幂指对算子

对于逐元素（Element-wise）算子 $y_i = \phi(a_i, b_i)$，雅可比矩阵 $\frac{\partial y}{\partial a}$ 和 $\frac{\partial y}{\partial b}$ 均为对角阵，因此向量-雅可比积退化为逐元素哈达玛积（Hadamard Product）：

1. **`EWisePow`**：$y = a^b = \exp(b \ln a)$。分别对底数 $a$ 与指数 $b$ 求偏导：
   $$
   \frac{\partial y}{\partial a} = b \cdot a^{b-1}, \qquad \frac{\partial y}{\partial b} = a^b \ln a
   $$
   因此：
   $$
   \bar{a} = \bar{y} \circ b \circ a^{b-1}, \qquad \bar{b} = \bar{y} \circ a^b \circ \ln a
   $$
2. **`PowerScalar(c)`**：$y = a^c$（$c$ 为常数标量）。当 $c \neq 0$ 时 $\bar{a} = \bar{y} \circ c \circ a^{c-1}$；**特别注意 $c = 0$ 的奇点陷阱**：
   - 在官方测试 `test_power_scalar_backward()` 中，测试代码写的是 `scalar=np.random.randint(1)`——在 NumPy 中 `randint(1)` 的半开区间为 $[0, 1)$，**必然返回 `0`**！
   - 若直接计算 `out_grad * 0 * power_scalar(a, -1)`，当 `a` 含 `0.0` 时会产生 $0 \times \infty = \text{NaN}$，当 `a` 为整型数组时 `np.power(int_arr, -1)` 会直接抛出 `ValueError`；
   - 正确做法：当 `self.scalar == 0` 时直接返回 `out_grad * 0`（走 `MulScalar(0)`，既保留计算图连通性又彻底规避除零奇点）。
3. **`EWiseDiv` 与 `DivScalar(c)`**：对于 $y = a / b = a \cdot b^{-1}$：
   $$
   \frac{\partial y}{\partial a} = \frac{1}{b}, \qquad \frac{\partial y}{\partial b} = -\frac{a}{b^2} \implies \bar{a} = \frac{\bar{y}}{b}, \quad \bar{b} = -\frac{\bar{y} \circ a}{b^2}
   $$
   标量版本 $y = a / c$ 只需返回 $\bar{a} = \bar{y} / c$（注意在 `Tensor.__truediv__` 中，即使 `c` 是 `np.random.randn(1)` 这样的 1 元数组，因为 `isinstance(c, Tensor)` 为 `False`，仍会分派到 `DivScalar(c)` 并完成广播）。
4. **`Negate`、`Log`、`Exp`**：
   - $y = -a \implies \bar{a} = -\bar{y}$；
   - $y = \ln a \implies \bar{a} = \bar{y} / a$；
   - $y = e^a \implies \bar{a} = \bar{y} \circ e^a = \bar{y} \circ \text{node}$（直接复用前向节点 `node` 可省去一次指数运算，且由于 `node` 位于计算图内，对 $\bar{a}$ 求二阶导依然完全精确）。

{% details 展开查看：第 A 组 7 个算子经验证参考实现（`ops_mathematic.py`） %}
```python
class EWisePow(TensorOp):
    """Op to element-wise raise a tensor to a power."""

    def compute(self, a: NDArray, b: NDArray) -> NDArray:
        return array_api.power(a, b)

    def gradient(self, out_grad: Tensor, node: Tensor):
        a, b = node.inputs
        grad_a = out_grad * b * power(a, b - 1)
        grad_b = out_grad * power(a, b) * log(a)
        return grad_a, grad_b


class PowerScalar(TensorOp):
    """Op raise a tensor to an (integer) power."""

    def __init__(self, scalar: int):
        self.scalar = scalar

    def compute(self, a: NDArray) -> NDArray:
        return array_api.power(a, self.scalar)

    def gradient(self, out_grad: Tensor, node: Tensor):
        if self.scalar == 0:
            return out_grad * 0
        a = node.inputs[0]
        return out_grad * self.scalar * power_scalar(a, self.scalar - 1)


class EWiseDiv(TensorOp):
    """Op to element-wise divide two nodes."""

    def compute(self, a: NDArray, b: NDArray):
        return a / b

    def gradient(self, out_grad: Tensor, node: Tensor):
        a, b = node.inputs
        return out_grad / b, -out_grad * a / (b ** 2)


class DivScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a / self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad / self.scalar


class Negate(TensorOp):
    def compute(self, a: NDArray):
        return -a

    def gradient(self, out_grad: Tensor, node: Tensor):
        return -out_grad


class Log(TensorOp):
    def compute(self, a: NDArray):
        return array_api.log(a)

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad / node.inputs[0]


class Exp(TensorOp):
    def compute(self, a: NDArray):
        return array_api.exp(a)

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad * node
```
{% enddetails %}

---

### 2.3 第 B 组推导：形状变换与线性对偶算子（`Transpose` / `Reshape` / `BroadcastTo` / `Summation`）

本组 4 个算子全都是**线性算子** $y = \mathcal{L}(x)$。对于任意线性算子，其反向传播的伴随量（VJP）由内积恒等式唯一确定：

$$
\langle \mathcal{L}(x),\; \bar{y} \rangle = \langle x,\; \mathcal{L}^*(\bar{y}) \rangle \implies \bar{x} = \mathcal{L}^*(\bar{y})
$$

#### 1. `Transpose` 与 `Reshape`：正交/置换线性映射

- **`Transpose(axes)`**：Needle 规定 `Transpose` **仅交换两个轴** `(axis1, axis2)`，当 `axes=None` 时默认交换最后两个轴 `(-1, -2)`（对应 NumPy 的 `array_api.swapaxes`，而**绝不是**会逆转所有维度顺序的 `np.transpose(a)`！例如对 4D 张量 `(3, 2, 2, 2)` 调用 `ndl.transpose(x)` 应仅交换第 2、3 轴）。因为两轴对换矩阵满足 $P^T = P^{-1} = P$（对合变换），其反向传播只需以相同的 `self.axes` 再做一次 `transpose(out_grad, self.axes)`。
- **`Reshape(shape)`**：重塑不改变元素在逻辑线性展开序列中的顺序，仅重解释多维索引，其伴随映射即直接将 `out_grad` 重塑回原始输入形状 `node.inputs[0].shape`。

#### 2. `BroadcastTo` 与 `Summation`：精确互为伴随对偶

将广播与求和放入内积公式中，立即可见二者互为“逆向对偶”：

- **`BroadcastTo` 的伴随 = 沿被广播轴 `Summation` + `Reshape`**：
  设 $x \in \mathbb{R}^{d_1 \times \dots \times d_r}$ 被右对齐广播至目标形状 $Y \in \mathbb{R}^{s_1 \times \dots \times s_m}$（$m \ge r$）。广播发生于两类维度：
  1. **前导新增维度（Leading Broadcast Axes）**：轴 $0, 1, \dots, m - r - 1$（共 $\Delta = m - r$ 个轴）；
  2. **原长度为 1 的扩张维度（Size-1 Expanded Axes）**：所有满足 $d_i = 1$ 且 $s_{i+\Delta} > 1$ 的轴 $i + \Delta$。

  每个输入元素 $x_{j_1,\dots,j_r}$ 被复制到了输出中沿上述所有广播轴的所有位置，因此由多路径链式法则，上游梯度 $\bar{y}$ 沿这些轴**求和累加**，再 `reshape` 恢复被消除的长度为 1 的维度，即得 $\bar{x}$：

  ```text
  示例 1: input_shape = (1,)       ──BroadcastTo──► target_shape = (3, 3, 3)
          右对齐对比:
            target:  axis 0 (3)   axis 1 (3)   axis 2 (3)
            input :  [缺失 -> 0]  [缺失 -> 1]  dim=1 != 3 -> 2
          规约轴 axes = (0, 1, 2) ──► sum(out_grad, (0,1,2)) 形状 () ──► reshape((1,))

  示例 2: input_shape = ()  (0D)   ──BroadcastTo──► target_shape = (3, 3, 3)
          ndim_diff = 3 - 0 = 3 ──► axes = (0, 1, 2) ──► sum 形状 () ──► reshape(())

  示例 3: input_shape = (5, 4, 1)  ──BroadcastTo──► target_shape = (5, 4, 3)
          ndim_diff = 0，仅 axis 2 满足 dim==1 且 target!=1
          规约轴 axes = (2,) ──► sum(out_grad, (2,)) 形状 (5, 4) ──► reshape((5, 4, 1))
  ```

- **`Summation` 的伴随 = 补 1 `Reshape` + `BroadcastTo`**：
  设 $y = \sum_{\text{axes}} x$。因为求和是线性加法，$\frac{\partial y}{\partial x_j} = 1$ 对被求和轴上的每个分量都成立，所以上游梯度 $\bar{y}$ 需要**原样复制广播**到输入张量的完整形状 `input_shape`。
  **关键工程步骤**：由于 `np.sum(a, axis=axes)` 默认 `keepdims=False`（被求和的轴直接从输出形状中消失），若直接调用 `broadcast_to(out_grad, input_shape)`，右对齐广播会导致轴错位！例如 `input_shape=(5, 4)`、`axes=(1,)` 时，`out_grad` 形状为 `(5,)`，直接广播到 `(5, 4)` 会报错（`5 != 4`）！
  因此**必须先将 `out_grad` `reshape` 为在所有被求和轴上填 `1` 的中间形状 `new_shape`**（上例中 `(5,) -> (5, 1)`），再执行 `broadcast_to(..., (5, 4))`。同时需兼容 `self.axes` 为 `None`、单个 `int`、元组及负轴索引。

{% details 展开查看：第 B 组 4 个算子经验证参考实现（`ops_mathematic.py`） %}
```python
class Transpose(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a: NDArray):
        if self.axes is not None:
            return array_api.swapaxes(a, *self.axes)
        return array_api.swapaxes(a, -1, -2)

    def gradient(self, out_grad: Tensor, node: Tensor):
        return transpose(out_grad, self.axes)


class Reshape(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a: NDArray):
        return array_api.reshape(a, self.shape)

    def gradient(self, out_grad: Tensor, node: Tensor):
        return reshape(out_grad, node.inputs[0].shape)


class BroadcastTo(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a: NDArray):
        return array_api.broadcast_to(a, self.shape)

    def gradient(self, out_grad: Tensor, node: Tensor):
        input_shape = node.inputs[0].shape
        ndim_diff = len(self.shape) - len(input_shape)
        # 1. 前导新增维度均参与了广播
        axes = list(range(ndim_diff))
        # 2. 原输入中长度为 1 且在输出中被扩张的维度
        for i, dim in enumerate(input_shape):
            if dim == 1 and self.shape[i + ndim_diff] != 1:
                axes.append(i + ndim_diff)
        grad = summation(out_grad, tuple(axes)) if axes else out_grad
        return reshape(grad, input_shape)


class Summation(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a: NDArray):
        return array_api.sum(a, axis=self.axes)

    def gradient(self, out_grad: Tensor, node: Tensor):
        input_shape = node.inputs[0].shape
        new_shape = list(input_shape)
        if self.axes is None:
            axes = range(len(input_shape))
        elif isinstance(self.axes, int):
            axes = (self.axes,)
        else:
            axes = self.axes
        for axis in axes:
            new_shape[axis] = 1
        return broadcast_to(reshape(out_grad, tuple(new_shape)), input_shape)
```
{% enddetails %}

---

### 2.4 第 C 组推导：高维批量广播矩阵乘法（`MatMul`）

#### 1. 二维矩阵乘法的核心 VJP

设 $A \in \mathbb{R}^{m \times k}$，$B \in \mathbb{R}^{k \times n}$，$C = A B \in \mathbb{R}^{m \times n}$，其分量形式为 $C_{ij} = \sum_{p=1}^k A_{ip} B_{pj}$。对标量损失 $\ell(C)$ 求偏导：

$$
\bar{A}_{ip} = \frac{\partial \ell}{\partial A_{ip}} = \sum_{j=1}^n \frac{\partial \ell}{\partial C_{ij}} \frac{\partial C_{ij}}{\partial A_{ip}} = \sum_{j=1}^n \bar{C}_{ij} B_{pj} = \big(\bar{C} B^T\big)_{ip}
$$

$$
\bar{B}_{pj} = \frac{\partial \ell}{\partial B_{pj}} = \sum_{i=1}^m \frac{\partial \ell}{\partial C_{ij}} \frac{\partial C_{ij}}{\partial B_{pj}} = \sum_{i=1}^m A_{ip} \bar{C}_{ij} = \big(A^T \bar{C}\big)_{pj}
$$

于是二维矩阵乘法的伴随量简洁优美：

$$
\bar{A} = \bar{C} B^T, \qquad \bar{B} = A^T \bar{C}
$$

#### 2. 推广到 $N$ 维批量与批维度广播（Batched & Broadcasted MatMul）

在官方测试 `test_matmul_batched_backward` 和 `submit_backward` 中，存在以下典型高维广播场景：
- `(6, 6, 5, 4) @ (4, 3)` $\to$ 输出 `(6, 6, 5, 3)`（右操作数缺前导批维度 `(6, 6)`）；
- `(3, 2, 1) @ (3, 3, 1, 2)` $\to$ 输出 `(3, 3, 2, 2)`（左操作数缺 1 个前导批维度）；
- 更一般的批广播，如 `(6, 1, 5, 4) @ (1, 6, 4, 3)` $\to$ 输出 `(6, 6, 5, 3)`（左右各有一个长度为 1 的批维度被广播）。

求解法则分两步：
1. **最后两维批量矩阵乘**：利用默认交换最后两轴的 `transpose()` 计算未归约梯度：
   $$
   \tilde{G}_A = \bar{Y} @ B^{T_{(-1,-2)}}, \qquad \tilde{G}_B = A^{T_{(-1,-2)}} @ \bar{Y}
   $$
   此时 $\tilde{G}_A$ 的最后两维已精确对齐 `lhs.shape[-2:]`，$\tilde{G}_B$ 的最后两维已精确对齐 `rhs.shape[-2:]`，而二者前面的批维度均等于广播后的输出批维度 `out_grad.shape[:-2]`。
2. **批维度广播归约**：与 `BroadcastTo.gradient` 完全同构——若 `lgrad.shape != lhs.shape`，找出前导多余批维度 `0 .. ndim_diff - 1` 以及 `lhs.shape[:-2]` 中原长为 1 且被扩张的批维度，对这些轴执行 `summation` 并 `reshape` 回 `lhs.shape`（对 `rgrad` 与 `rhs` 做完全对称的操作）。

{% details 展开查看：第 C 组 `MatMul` 经验证参考实现（`ops_mathematic.py`） %}
```python
class MatMul(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return array_api.matmul(a, b)

    def gradient(self, out_grad: Tensor, node: Tensor):
        lhs, rhs = node.inputs
        lgrad = matmul(out_grad, transpose(rhs))
        rgrad = matmul(transpose(lhs), out_grad)

        if lgrad.shape != lhs.shape:
            ndim_diff = len(lgrad.shape) - len(lhs.shape)
            axes = list(range(ndim_diff))
            for i, dim in enumerate(lhs.shape[:-2]):
                if dim == 1 and lgrad.shape[i + ndim_diff] != 1:
                    axes.append(i + ndim_diff)
            if axes:
                lgrad = summation(lgrad, tuple(axes))
            lgrad = reshape(lgrad, lhs.shape)

        if rgrad.shape != rhs.shape:
            ndim_diff = len(rgrad.shape) - len(rhs.shape)
            axes = list(range(ndim_diff))
            for i, dim in enumerate(rhs.shape[:-2]):
                if dim == 1 and rgrad.shape[i + ndim_diff] != 1:
                    axes.append(i + ndim_diff)
            if axes:
                rgrad = summation(rgrad, tuple(axes))
            rgrad = reshape(rgrad, rhs.shape)

        return lgrad, rgrad
```
{% enddetails %}

---

### 2.5 第 D 组推导：分段非线性激活算子（`ReLU`）

前向定义 $y = \mathrm{ReLU}(a) = \max(a, 0)$。在 $a \neq 0$ 处其导数为阶跃指示函数，在 $a = 0$ 处工程上取次梯度 $0$：

$$
\frac{\partial \mathrm{ReLU}(a)}{\partial a} = \mathbb{I}(a > 0) = \mathbb{I}(y > 0) \implies \bar{a} = \bar{y} \circ \mathbb{I}(y > 0)
$$

注意两项关键工程细节：
1. 由于 $\mathbb{I}(y > 0)$ 几乎处处导数为 0（在 $0$ 点不可微），HW1 明确允许在 `ReLU.gradient` 中直接读取 `out = node.realize_cached_data()` 来构造布尔掩码 `out > 0`；
2. 构造掩码 `Tensor` 时应显式传入 `device=out_grad.device, dtype=out_grad.dtype, requires_grad=False`，避免在后续 HW3 切换到自研 GPU 后端或半精度/单精度训练时触发跨设备错误或隐式类型提升。

{% details 展开查看：第 D 组 `ReLU` 经验证参考实现（`ops_mathematic.py`） %}
```python
class ReLU(TensorOp):
    def compute(self, a: NDArray):
        return array_api.maximum(a, 0)

    def gradient(self, out_grad: Tensor, node: Tensor):
        out = node.realize_cached_data()
        mask = Tensor(
            out > 0,
            device=out_grad.device,
            dtype=out_grad.dtype,
            requires_grad=False,
        )
        return out_grad * mask
```
{% enddetails %}

## 三、交互实验室与反向模式 AD 核心引擎

在动手实现拓扑排序与 `compute_gradient_of_variables` 之前，先使用下方交互实验室拖动输入 $x_1, x_2$，实时观察钻石型计算图中**多条路径的偏伴随量如何在节点 $v_1$ 处汇聚累加**。

<div data-widget="dlsys-autograd-sim"></div>

### 3.1 后序 DFS 拓扑排序：为什么必须是 Post-Order？

在计算图中，有向边从输入指向输出（前向数据依赖），而每个 `Value` 对象存储的是指向前驱节点的反向引用列表 `node.inputs`。

如果我们从最终输出节点出发，沿 `node.inputs` 递归向下遍历，并在**所有输入前驱都访问并加入列表之后**才把当前 `node` 追加到 `topo_order`（即后序深度优先搜索，Post-Order DFS），那么对于图中的任意一条依赖边 $u \to v$（$u \in v.\text{inputs}$），必然有：
- $u$ 在 `topo_order` 中的下标**严格小于** $v$ 的下标；
- 将 `topo_order` 反转（`reversed(...)`）后，任意消费者 $v$ 必然排在其全部输入 $u$ **之前**！
- 这保证了当反向遍历到达 $u$ 时，所有以 $u$ 为输入的下游节点 $v$ 都已经完成了梯度计算并将各自的偏伴随量 $\bar{u}_{v \to u}$ 推送到了 `node_to_output_grads_list[u]` 中——**不会出现漏加或提前消耗梯度的问题**！

#### 结合官方 `test_topo_sort` 用例 1 逐节点手推验证

考察 `tests/hw1/test_autograd_hw.py` 第 1 个测试用例：

```python
c1 = 3 * a1 * a1 + 4 * b1 * a1 - a1
```

其 Python 运算符重载展开后的计算图与 `inputs` 顺序如下（注意 `x - y` 被实现为 `EWiseAdd(x, Negate(y))`）：

```text
           a1 (0.8828)                b1 (0.9017)
          /   │   │   \                   │
         ▼    │   │    ▼                  ▼
      n1=3*a1 │   │  n7=-a1           n4=4*b1
        │     │   │     │                 │
        └──┬──┘   │     │                 ├───┐ (引用 a1)
           ▼      │     │                 ▼   │
      n2=n1*a1    └─────┼───────────► n5=n4*a1│
           │            │                 │
           └──────┬─────┼─────────────────┘
                  ▼     │
             n6=n2+n5   │
                  │     │
                  └──┬──┘
                     ▼
                c1=n6+n7
```

从 `c1` 启动 `topo_sort_dfs`，按 `node.inputs` 从左到右递归、回溯时 `append`：

| 入队序号 | 节点表达式 | 数值 | 触发入队时机 |
|---|---|---|---|
| 1 | `a1` | `0.88282157` | 沿左支下探至叶子 `a1`，无输入直接入队 |
| 2 | `3 * a1` | `2.64846471` | 唯一输入 `a1` 已完成，回溯入队 |
| 3 | `(3 * a1) * a1` | `2.33812177` | 左输入 `3*a1` 完成，右输入 `a1` 已在 `visited` 中直接跳过，回溯入队 |
| 4 | `b1` | `0.90170084` | 转向右支 `4*b1*a1`，下探至叶子 `b1` 入队 |
| 5 | `4 * b1` | `3.60680336` | 输入 `b1` 已完成，回溯入队 |
| 6 | `(4 * b1) * a1` | `3.18416380` | 左输入 `4*b1` 完成，右输入 `a1` 已访问，回溯入队 |
| 7 | `n2 + n5` | `5.52228558` | 左右输入 `n2` 与 `n5` 均已完成，回溯入队 |
| 8 | `-a1` | `-0.88282157` | 转向 `c1` 右输入 `Negate(a1)`，`a1` 已访问，直接入队 |
| 9 | `c1` | `4.63946401` | 所有前驱完成，根节点最后入队 |

上述 9 个节点的顺序与 `test_topo_sort` 中的标准答案 `soln` 逐位完全吻合！同时注意：`visited = set()` 之所以能够直接存放 `Tensor` 对象，是因为 `Value` 继承了 Python `object` 的默认身份哈希（基于对象内存地址 `id()`），**即使两个不同的计算图节点恰好存有完全相同的浮点数，它们在 `visited` 集合与 `node_to_output_grads_list` 字典中依然互不冲突**。

### 3.2 `compute_gradient_of_variables` 与高阶求导图扩展

沿着 `reverse_topo_order` 逆序遍历时，对每个节点 `node` 执行四步：
1. 若 `node` 在 `node_to_output_grads_list` 中无记录则跳过（防御性检查）；
2. 调用 `sum_node_list(node_to_output_grads_list[node])` 将来自所有下游分支的偏伴随量相加，得到总伴随量 `adjoint` 并存入 `node.grad = adjoint`；
3. 若 `node.is_leaf()`（即 `node.op is None`），说明已到达叶子输入或常量节点，无需继续向前驱传播；
4. 否则调用 `input_grads = node.op.gradient_as_tuple(adjoint, node)`，并将每一项 `input_grad` 追加到对应 `input_node` 的贡献列表 `node_to_output_grads_list[input_node]` 中。

<div class="callout" markdown="1">
**为什么必须用 `sum_node_list`（`functools.reduce(operator.add, node_list)`）而非 Python 内置 `sum()`？**
Python 内置的 `sum(node_list)` 默认初始值为整数 `0`，执行 `0 + grad_0 + grad_1` 时：
1. 当列表仅有 1 个梯度元素时，会凭空多创建一个毫无意义的 `AddScalar(0)` 节点（拖慢计算并污染二阶导数计算图）；
2. `0 + Tensor` 依赖 `__radd__`，且可能干扰标量类型与 `TensorTuple` 的加法。
使用 `reduce(operator.add, node_list)` 时，单元素列表直接零开销返回 `node_list[0]`，多元素列表仅生成 $k - 1$ 个纯 `EWiseAdd` 节点。
</div>

#### 追踪高阶导数测试（`grad_x2.backward()`）的扩展计算图

在 `test_compute_gradient` 的最后一部分，测试对 $y = x_2^2 + x_2 x_3$（$x_2 = 6, x_3 = 0$）连续两次调用 `.backward()`：

```text
  [一阶前向图]                        [第一次 y.backward() 扩展出的伴随量图]
   x2 ──┬──► m1 = x2 * x2 ──┐          out_grad (=1)
        │                   ├──► y      ├──► g1 = out_grad * x2  (来自 m1 左输入)
        ├──► m2 = x2 * x3 ──┘           ├──► g2 = out_grad * x2  (来自 m1 右输入)
   x3 ──┘                               └──► g3 = out_grad * x3  (来自 m2 左输入)
                                                │
                                                ▼
                                     grad_x2 = (g1 + g2) + g3   （仍是计算图中的 Tensor！）

  [第二次 grad_x2.backward()]
   从 grad_x2 出发再次执行 find_topo_sort([grad_x2])：
     • 逆拓扑序遍历 (g1 + g2) + g3 → g1, g2, g3 → x2, x3, out_grad
     • 对 x2 累加来自 g1、g2 的两个 out_grad (=1)，得 x2.grad = 1 + 1 = 2
     • 对 x3 收集来自 g3 的 out_grad (=1)，得 x3.grad = 1
```

整个过程无需任何专门的二阶求导代码——只要一阶反向图由 `TensorOp` 构成，二阶乃至 $n$ 阶求导自动成立。

{% details 展开查看：`topo_sort_dfs`、`find_topo_sort` 与 `compute_gradient_of_variables` 经验证参考实现（`autograd.py`） %}
```python
def compute_gradient_of_variables(output_tensor, out_grad):
    """Take gradient of output node with respect to each node in node_list.

    Store the computed result in the grad field of each Variable.
    """
    # a map from node to a list of gradient contributions from each output node
    node_to_output_grads_list: Dict[Tensor, List[Tensor]] = {}
    node_to_output_grads_list[output_tensor] = [out_grad]

    # Traverse graph in reverse topological order given the output_node that we are taking gradient wrt.
    reverse_topo_order = list(reversed(find_topo_sort([output_tensor])))

    for node in reverse_topo_order:
        if node not in node_to_output_grads_list:
            continue
        adjoint = sum_node_list(node_to_output_grads_list[node])
        node.grad = adjoint
        if node.is_leaf():
            continue
        input_grads = node.op.gradient_as_tuple(adjoint, node)
        for input_node, input_grad in zip(node.inputs, input_grads):
            if input_node not in node_to_output_grads_list:
                node_to_output_grads_list[input_node] = []
            node_to_output_grads_list[input_node].append(input_grad)


def find_topo_sort(node_list: List[Value]) -> List[Value]:
    """Given a list of nodes, return a topological sort list of nodes ending in them."""
    visited = set()
    topo_order = []
    for node in node_list:
        topo_sort_dfs(node, visited, topo_order)
    return topo_order


def topo_sort_dfs(node, visited, topo_order):
    """Post-order DFS"""
    if node in visited:
        return
    visited.add(node)
    for input_node in node.inputs:
        topo_sort_dfs(input_node, visited, topo_order)
    topo_order.append(node)
```
{% enddetails %}

## 四、端到端实战：基于 Needle Autograd 重写 Softmax 与两层 MLP（`simple_ml.py`）

### 4.1 `softmax_loss` 的计算图流转与自动梯度等价性验证

对于形状为 $(m, k)$ 的 logits 张量 $Z$ 与 one-hot 标签张量 $Y$，批量平均 Softmax 损失为：

$$
\ell(Z, Y) = \frac{1}{m} \sum_{i=1}^m \left( \log \sum_{j=1}^k \exp(Z_{ij}) - \sum_{j=1}^k Z_{ij} Y_{ij} \right)
$$

其 Needle 算子组合与张量形状演化如下：

```text
  Z (m, k) ──► exp(Z) (m, k) ──► summation(axes=(1,)) (m,) ──► log (m,) ──┐
     │                                                                    ├──► sub (m,) ──► summation() () ──► / m ()
     └──► Z * y_one_hot (m, k) ──► summation(axes=(1,)) (m,) ─────────────┘
```

我们可以手工校验我们的 13 个算子反向规则在组合后是否自动还原了 HW0 手推的解析梯度：
- 从标量输出反传经过 `/ m`、`summation()` 后，差值项 `(m,)` 获得伴随量 $\frac{1}{m} \mathbf{1}_m$；
- 经左支 `log` → `summation(axes=(1,))` → `exp(Z)`：
  $$\bar{Z}_{\text{left}, ij} = \frac{1}{m} \cdot \frac{1}{\sum_{r=1}^k e^{Z_{ir}}} \cdot e^{Z_{ij}} = \frac{1}{m} \mathrm{softmax}(Z)_{ij}$$
- 经右支 `Negate` → `summation(axes=(1,))` → `EWiseMul(Z, Y)`：
  $$\bar{Z}_{\text{right}, ij} = -\frac{1}{m} Y_{ij}$$
- 两路在 `Z` 处由 `compute_gradient_of_variables` 自动相加：
  $$\frac{\partial \ell}{\partial Z} = \frac{1}{m}\big(\mathrm{softmax}(Z) - Y\big)$$
与 HW0 手工推导的矩阵公式分毫不差！

### 4.2 `nn_epoch` 中的三大高频工程陷阱

在编写基于 Needle 的两层网络 SGD 训练循环时，初学者最容易踩进以下三个隐蔽陷阱：

| 陷阱类型 | 错误写法示例 | 底层后果与根因 | 正确写法 |
|---|---|---|---|
| **1. 跨 Batch 计算图泄漏** | `W1 = W1 - lr * W1.grad` | 未截断计算图，第 $t$ 步的 `W1` 仍引用第 $t-1$ 步的整个前向+反向图，600 个 batch 串联成 $O(T^2)$ 巨图导致显存/内存爆炸与梯度错乱 | `W1 = ndl.Tensor(W1.numpy() - lr * W1.grad.numpy())` |
| **2. `detach()` 关闭梯度追踪** | `W1 = (W1 - lr * W1.grad).detach()` | 查看 `autograd.py` 可知 `detach()` 调用 `Tensor.make_const(...)`，**默认 `requires_grad=False`**！第二轮迭代将直接跳过梯度计算或报错 | 构造新叶子 `Tensor(...)`（默认 `requires_grad=True`），或在 HW2 中使用 `W1.data = W1.data - lr * W1.grad.data` 原地替换底层缓存 |
| **3. `float32` 隐式升为 `float64`** | `y_one_hot = np.zeros((b, k))` | NumPy 默认 `dtype=float64`，导致 `logits * y_one_hot` 升精度为 `float64`，更新后的 `W1`/`W2` 全部变成 `float64` | 显式指定 `dtype=np.float32`（与 `X`, `W1`, `W2` 保持一致） |

{% details 展开查看：`parse_mnist`、`softmax_loss` 与 `nn_epoch` 经验证参考实现（`apps/simple_ml.py`） %}
```python
def parse_mnist(image_filename, label_filename):
    with gzip.open(image_filename, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        X = np.frombuffer(f.read(), dtype=np.uint8).reshape(num_images, rows * cols)
        X = X.astype(np.float32) / 255.0
    with gzip.open(label_filename, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        y = np.frombuffer(f.read(), dtype=np.uint8)
    return X, y


def softmax_loss(Z, y_one_hot):
    m = Z.shape[0]
    lse = ndl.log(ndl.summation(ndl.exp(Z), axes=(1,)))
    z_y = ndl.summation(Z * y_one_hot, axes=(1,))
    return ndl.summation(lse - z_y) / m


def nn_epoch(X, y, W1, W2, lr=0.1, batch=100):
    num_examples = X.shape[0]
    num_classes = W2.shape[1]
    for i in range(0, num_examples, batch):
        X_batch = ndl.Tensor(X[i : i + batch])
        y_batch = y[i : i + batch]
        y_one_hot = np.zeros((y_batch.shape[0], num_classes), dtype=np.float32)
        y_one_hot[np.arange(y_batch.shape[0]), y_batch] = 1.0
        y_one_hot = ndl.Tensor(y_one_hot)

        logits = ndl.relu(X_batch @ W1) @ W2
        loss = softmax_loss(logits, y_one_hot)
        loss.backward()

        W1 = ndl.Tensor(W1.numpy() - lr * W1.grad.numpy())
        W2 = ndl.Tensor(W2.numpy() - lr * W2.grad.numpy())
    return W1, W2
```
{% enddetails %}

## 五、数值梯度检验原理与深度自测思考题

### 5.1 为什么中心差分是 $O(\epsilon^2)$ 精度？

对光滑标量函数 $f(\theta)$ 在 $\theta$ 处沿方向 $\delta$ 做三阶泰勒展开：

$$
f(\theta + \epsilon \delta) = f(\theta) + \epsilon \delta^T \nabla f(\theta) + \frac{\epsilon^2}{2} \delta^T H \delta + \frac{\epsilon^3}{6} D^3 f(\theta)[\delta, \delta, \delta] + O(\epsilon^4)
$$

$$
f(\theta - \epsilon \delta) = f(\theta) - \epsilon \delta^T \nabla f(\theta) + \frac{\epsilon^2}{2} \delta^T H \delta - \frac{\epsilon^3}{6} D^3 f(\theta)[\delta, \delta, \delta] + O(\epsilon^4)
$$

两式相减后，二阶海森误差项 $\frac{\epsilon^2}{2}\delta^T H \delta$ **精确抵消**，除以 $2\epsilon$ 得：

$$
\frac{f(\theta + \epsilon \delta) - f(\theta - \epsilon \delta)}{2\epsilon} = \delta^T \nabla f(\theta) + O(\epsilon^2)
$$

因此在 `test_autograd_hw.py` 的 `gradient_check` 中，取 $\epsilon = 10^{-4}$ 时，截断误差仅为 $O(10^{-8})$，远小于容忍阈值 `tol = 1e-6`（而在 `float32` 下的 Softmax 测试中，由于单精度机器精度 $\varepsilon_{\text{mach}} \approx 1.19 \times 10^{-7}$，$\frac{f_1 - f_2}{2\epsilon}$ 的舍入误差被放大到 $\sim 10^{-3}$，因此 `test_softmax_loss_ndl` 将容差放宽至 `tol = 0.01`）。

### 5.2 深度自测思考题

{% details 自测题 1：若用前序 DFS 或错误顺序遍历钻石 DAG，梯度会如何出错？ %}
**题目**：考察计算图 $v_1 = x$，$v_2 = 2 v_1$，$v_3 = v_1 + v_2$，$y = v_3^2$（$x = 3$）。
1. 正确的后序 DFS 前向拓扑序及逆拓扑序是什么？
2. 假设错误地在 `v_2` 尚未反传之前就先处理了 `v_1`（破坏逆拓扑序），`v_1.grad` 会算出什么错误数值？

**解析**：
1. 正确前向拓扑序为 `[v_1, v_2, v_3, y]`，逆拓扑序为 `[y, v_3, v_2, v_1]`。
   - 正常反传：$\bar{y} = 1 \to \bar{v}_3 = 2 v_3 = 2(9) = 18$；
   - `v_3` 向 `v_1` 推送 $18$，向 `v_2` 推送 $18$；
   - `v_2` 收到 $18$，向 `v_1` 推送 $2 \times 18 = 36$；
   - 最后处理 `v_1`，累加 `[18, 36]` 得 $\bar{v}_1 = 54$（验证：$y = (3x)^2 = 9x^2 \implies \frac{dy}{dx} = 18x = 54$）。
2. 若在 `v_2` 之前错误地先处理了 `v_1`，此时 `node_to_output_grads_list[v_1]` 仅包含来自 `v_3` 的 `[18]`，`v_1.grad` 被过早定格为 `18`；随后 `v_2` 虽向 `node_to_output_grads_list[v_1]` 追加了 `36`，但 `v_1` 已经遍历完毕，导致最终 `v_1.grad` 丢失整条 `v_2` 分支的贡献（少算了 $36$，相对误差高达 $66.7\%$）。
{% enddetails %}

{% details 自测题 2：手推复杂高维广播矩阵乘 `(4, 1, 5, 3) @ (1, 7, 3, 2)` 的梯度归约过程 %}
**题目**：给定 `lhs.shape = (4, 1, 5, 3)`，`rhs.shape = (1, 7, 3, 2)`，求 `out = matmul(lhs, rhs)` 的输出形状，以及 `MatMul.gradient` 中 `lgrad` 和 `rgrad` 在归约前后的形状与求和 `axes`。

**解析**：
1. **前向输出形状**：批维度 `(4, 1)` 与 `(1, 7)` 广播得 `(4, 7)`，矩阵维度 `(5, 3) @ (3, 2)` 得 `(5, 2)`，因此 `out.shape = out_grad.shape = (4, 7, 5, 2)`。
2. **左操作数梯度 `lgrad`**：
   - 原始矩阵乘：`out_grad @ transpose(rhs)` 形状为 `(4, 7, 5, 2) @ (1, 7, 2, 3) = (4, 7, 5, 3)`；
   - 与 `lhs.shape = (4, 1, 5, 3)` 对比：`ndim_diff = 0`，在批维度 `lhs.shape[:-2] = (4, 1)` 中，轴 `1` 满足 `dim == 1` 且 `lgrad.shape[1] == 7 != 1`；
   - 执行 `summation(lgrad, (1,))` $\to$ `(4, 5, 3)`，再 `reshape(..., (4, 1, 5, 3))` 精确匹配 `lhs.shape`。
3. **右操作数梯度 `rgrad`**：
   - 原始矩阵乘：`transpose(lhs) @ out_grad` 形状为 `(4, 1, 3, 5) @ (4, 7, 5, 2) = (4, 7, 3, 2)`；
   - 与 `rhs.shape = (1, 7, 3, 2)` 对比：`ndim_diff = 0`，在批维度 `rhs.shape[:-2] = (1, 7)` 中，轴 `0` 满足 `dim == 1` 且 `rgrad.shape[0] == 4 != 1`；
   - 执行 `summation(rgrad, (0,))` $\to$ `(7, 3, 2)`，再 `reshape(..., (1, 7, 3, 2))` 精确匹配 `rhs.shape`。
{% enddetails %}

{% details 自测题 3：剖析 `Tensor.make_from_op` 在 Eager 模式下 `if not tensor.requires_grad: return tensor.detach()` 的内存优化意义 %}
**题目**：阅读 `autograd.py` 中 `Tensor.make_from_op` 的实现：
```python
if not LAZY_MODE:
    if not tensor.requires_grad:
        return tensor.detach()
    tensor.realize_cached_data()
```
解释这两行代码在模型推理（Inference）与训练数据预处理中解决了什么系统瓶颈？

**解析**：
1. 在 Eager 模式下，当所有输入节点均满足 `requires_grad=False` 时（例如推理阶段的冻结权重与输入数据、或常量掩码运算），`tensor._init` 计算出的 `tensor.requires_grad` 为 `False`。
2. `tensor.detach()` 首先触发 `self.realize_cached_data()` 算出当前数值结果，随后调用 `Tensor.make_const(cached_data)` 返回一个 **`op=None, inputs=[]` 的新叶子张量**，而临时的 `tensor` 对象离开作用域后立即被 Python 引用计数回收。
3. **系统收益**：所有上游中间激活张量不再被下游节点的 `inputs` 列表强引用，得以立刻释放内存——这与 PyTorch 在 `with torch.no_grad():` 上下文中不保存反向图和中间激活（将峰值显存从 $O(L)$ 层数线性增长降至 $O(1)$）的底层原理完全一致！
{% enddetails %}

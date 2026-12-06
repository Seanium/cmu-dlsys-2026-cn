HW2 是 **Needle** 从“裸自动微分计算器（HW1）”跃迁为“PyTorch 级模块化神经网络库”的关键里程碑。如果说 HW1 解决的是**单步前向/反向传播的微积分引擎**，那么 HW2 解决的就是**工程规模化训练的五大核心基础设施**：方差保持的参数初始化（`init`）、数值稳定的对数归约算子（`ops_logarithmic`）、解耦的可组合网络层与归一化（`nn`）、带状态记忆且不泄漏计算图的优化器（`optim`），以及流式数据增强与批加载管线（`data`）。

本精学指南将逐模块展开每一条公式背后的数学推导、显存与计算图隔离机制、易踩的 `mugrade` 边界陷阱，并在可折叠代码块中提供经完整推导校验的参考实现。

---

## 一、HW2 在 Needle 架构中的全景位置

在深入单个模块之前，先明确 HW2 六大模块之间的**数据流**与**计算图边界（Autograd Firewall）**：

```text
+-----------------------+       +-------------------------+
|  needle.data          |       |  needle.init            |
|  Dataset / Transform  |       |  xavier_* / kaiming_*   |
|  DataLoader (shuffle) |       |  ones / zeros / randb   |
+-----------+-----------+       +------------+------------+
            | mini-batch (X, y)              | Parameter 初始化 (weights-first)
            v                                v
+---------------------------------------------------------+
|  needle.nn (Module 树: _unpack_params / _child_modules) |
|  Linear -> BatchNorm1d/LayerNorm1d -> ReLU -> Dropout   |
|  Residual / Sequential / Flatten -> SoftmaxLoss         |
+---------------------------+-----------------------------+
                            | 调用底层可微 TensorOp
                            v
+---------------------------------------------------------+
|  needle.ops + needle.autograd (HW1 引擎 + HW2 对数算子)  |
|  ops_mathematic + ops_logarithmic (LogSumExp/LogSoftmax)|
|  loss.backward() 反向拓扑遍历 -> 填充每个 p.grad         |
+---------------------------+-----------------------------+
                            |
=============== .data / .detach() 计算图防火墙 ===============
                            |  (严禁将优化器更新或 BN 滑动统计量接入计算图!)
                            v
+---------------------------------------------------------+
|  needle.optim (SGD / Adam)                              |
|  1) grad = p.grad.data + wd * p.data   (不就地改 p.grad) |
|  2) 更新一阶/二阶矩 u / m, v            (全在 detached 域) |
|  3) p.data = p.data - lr * step        (保持 float32)    |
+---------------------------------------------------------+
```

<div class="callout" markdown="1">
**HW2 全程三条铁律（90% 报错的根源）**：
1. **无隐式广播**：Needle 的张量算子不会自动将 `(D,)` 扩展为 `(B, D)`，凡是偏置、均值、方差、缩放系数参与逐元素运算，必须显式 `.reshape(...).broadcast_to(target_shape)`。
2. **计算图防火墙（`.data` / `.detach()`）**：在 `BatchNorm1d` 更新 `running_mean`/`running_var`，以及在 `SGD`/`Adam` 更新状态与参数时，必须操作 `.data`，否则每次迭代会把上一轮的整个计算图挂在参数上，导致 `TENSOR_COUNTER` 爆炸，直接挂掉 `memory_check` 测试。
3. **严格 `float32` 与初始化顺序**：所有新建张量确保 `dtype="float32"`；任何层的 `weight` 必须先于 `bias` 初始化，且网络层构造顺序必须与前向执行顺序一致，确保 PRNG 消耗与评分基准完全对齐。
</div>

---

## 二、Question 1：Xavier 与 Kaiming 初始化方差保持推导

### 2.1 为什么不能直接用固定方差 $\mathcal{N}(0, 0.01)$ 初始化？

考虑一个无偏置线性层 $y = W x$（$x \in \mathbb{R}^{n_{\text{in}}}$，$y \in \mathbb{R}^{n_{\text{out}}}$，$W \in \mathbb{R}^{n_{\text{out}} \times n_{\text{in}}}$），假设输入分量 $x_i$ 与权重 $W_{ji}$ 相互独立、零均值，且分别具有同方差 $\text{Var}(x)$ 与 $\text{Var}(W)$。则输出第 $j$ 个分量的方差为：

$$
\text{Var}(y_j) = \text{Var}\!\left(\sum_{i=1}^{n_{\text{in}}} W_{ji} x_i\right) = \sum_{i=1}^{n_{\text{in}}} \text{Var}(W_{ji} x_i) = \sum_{i=1}^{n_{\text{in}}} \mathbb{E}[W_{ji}^2]\mathbb{E}[x_i^2] = n_{\text{in}}\,\text{Var}(W)\,\text{Var}(x)
$$

若经过 $L$ 层堆叠，输出方差将按 $\big(n_{\text{in}}\text{Var}(W)\big)^L$ 呈指数级缩放：只要 $n_{\text{in}}\text{Var}(W) \ne 1$，深层激活值就会迅速**爆炸（$>1$）**或**坍缩为零（$<1$）**。

同理，在反向传播 $\frac{\partial \mathcal{L}}{\partial x} = W^T \frac{\partial \mathcal{L}}{\partial y}$ 中，输入梯度的方差满足：

$$
\text{Var}\!\left(\frac{\partial \mathcal{L}}{\partial x_i}\right) = n_{\text{out}}\,\text{Var}(W)\,\text{Var}\!\left(\frac{\partial \mathcal{L}}{\partial y_j}\right)
$$

### 2.2 Xavier（Glorot）与 Kaiming（He）公式推导

1. **Xavier / Glorot 初始化（适用于线性或对称饱和激活如 Tanh）**：
   - 前向保方差要求 $\text{Var}(W) = \frac{1}{n_{\text{in}}}$，反向保方差要求 $\text{Var}(W) = \frac{1}{n_{\text{out}}}$。当 $n_{\text{in}} \ne n_{\text{out}}$ 时，取二者的**调和平均**：
     $$
     \text{Var}(W) = \text{gain}^2 \cdot \frac{2}{n_{\text{in}} + n_{\text{out}}}
     $$
   - **正态分布**：直接令 $\text{std} = \sqrt{\text{Var}(W)} = \text{gain}\sqrt{\frac{2}{n_{\text{in}} + n_{\text{out}}}}$。
   - **均匀分布 $\mathcal{U}(-a, a)$**：因为连续均匀分布 $\mathcal{U}(-a, a)$ 的方差为：
     $$
     \text{Var}(\mathcal{U}(-a, a)) = \frac{(a - (-a))^2}{12} = \frac{a^2}{3}
     $$
     令 $\frac{a^2}{3} = \text{gain}^2 \frac{2}{n_{\text{in}} + n_{\text{out}}}$，立即解得：
     $$
     a = \text{gain} \times \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}
     $$

2. **Kaiming / He 初始化（针对 ReLU 非线性）**：
   - 若上一层输出 $z_{l-1}$ 对称分布且零均值，经过 $x_l = \text{ReLU}(z_{l-1}) = \max(0, z_{l-1})$ 后，负半轴被截断为 $0$，其二阶矩恰好减半：
     $$
     \mathbb{E}[x_l^2] = \frac{1}{2}\mathbb{E}[z_{l-1}^2] = \frac{1}{2}\text{Var}(z_{l-1})
     $$
   - 为抵消这一半方差损失，前向保方差条件变为 $\frac{1}{2} n_{\text{in}} \text{Var}(W) = 1$，即：
     $$
     \text{Var}(W) = \frac{2}{n_{\text{in}}} = \frac{\text{gain}^2}{n_{\text{in}}}, \quad \text{其中 } \text{gain} = \sqrt{2}
     $$
   - 对应正态分布 $\text{std} = \frac{\text{gain}}{\sqrt{n_{\text{in}}}}$；对应均匀分布 $\frac{\text{bound}^2}{3} = \frac{\text{gain}^2}{n_{\text{in}}} \implies \text{bound} = \text{gain}\sqrt{\frac{3}{n_{\text{in}}}}$。

| 初始化方法 | 目标方差 $\text{Var}(W)$ | 分布参数 | 推荐适用场景 |
| :--- | :--- | :--- | :--- |
| `xavier_uniform` | $\text{gain}^2 \cdot \frac{2}{\text{fan\_in} + \text{fan\_out}}$ | $\mathcal{U}(-a, a),\; a = \text{gain}\sqrt{\frac{6}{\text{fan\_in} + \text{fan\_out}}}$ | 线性层、Tanh / Sigmoid |
| `xavier_normal` | $\text{gain}^2 \cdot \frac{2}{\text{fan\_in} + \text{fan\_out}}$ | $\mathcal{N}(0, \text{std}^2),\; \text{std} = \text{gain}\sqrt{\frac{2}{\text{fan\_in} + \text{fan\_out}}}$ | 线性层、Attention 投影 |
| `kaiming_uniform` | $\frac{\text{gain}^2}{\text{fan\_in}}$（ReLU 时 $\text{gain}=\sqrt{2}$） | $\mathcal{U}(-b, b),\; b = \text{gain}\sqrt{\frac{3}{\text{fan\_in}}}$ | ReLU MLP / Conv（HW2 `Linear` 默认） |
| `kaiming_normal` | $\frac{\text{gain}^2}{\text{fan\_in}}$（ReLU 时 $\text{gain}=\sqrt{2}$） | $\mathcal{N}(0, \text{std}^2),\; \text{std} = \frac{\text{gain}}{\sqrt{\text{fan\_in}}}$ | 深层 ReLU 网络 / ResNet |

{% details 参考实现：`python/needle/init/init_initializers.py` %}

```python
import math
from .init_basic import *
from typing import Any


def xavier_uniform(fan_in: int, fan_out: int, gain: float = 1.0, **kwargs: Any) -> "Tensor":
    a = gain * math.sqrt(6.0 / (fan_in + fan_out))
    return rand(fan_in, fan_out, low=-a, high=a, **kwargs)


def xavier_normal(fan_in: int, fan_out: int, gain: float = 1.0, **kwargs: Any) -> "Tensor":
    std = gain * math.sqrt(2.0 / (fan_in + fan_out))
    return randn(fan_in, fan_out, mean=0.0, std=std, **kwargs)


def kaiming_uniform(fan_in: int, fan_out: int, nonlinearity: str = "relu", **kwargs: Any) -> "Tensor":
    assert nonlinearity == "relu", "Only relu supported currently"
    gain = math.sqrt(2.0)
    bound = gain * math.sqrt(3.0 / fan_in)
    return rand(fan_in, fan_out, low=-bound, high=bound, **kwargs)


def kaiming_normal(fan_in: int, fan_out: int, nonlinearity: str = "relu", **kwargs: Any) -> "Tensor":
    assert nonlinearity == "relu", "Only relu supported currently"
    gain = math.sqrt(2.0)
    std = gain / math.sqrt(fan_in)
    return randn(fan_in, fan_out, mean=0.0, std=std, **kwargs)
```

**实现要点**：
- 务必透传 `**kwargs`（其中包含 `device`、`dtype`、`requires_grad`）。
- 底层 `rand(fan_in, fan_out, ...)` 内部先调用 `device.rand(*shape)` 生成 `[0, 1)`，再线性映射到 `[low, high)` 并转为 `float32` `Tensor`，与测试集 PRNG 序列逐 bit 对齐。

{% enddetails %}

---

## 三、Question 2A：数值稳定的对数算子（`ops_logarithmic.py`）

### 3.1 `LogSumExp(axes)` 前向与反向推导

对输入张量 $Z$ 沿轴集合 $\mathcal{A} = \text{axes}$ 执行 Log-Sum-Exp 归约。令 $M = \max_{\mathcal{A}}(Z)$（保留维度以便逐元素相减）：

$$
y = \text{LSE}_{\mathcal{A}}(Z) = \log\!\left(\sum_{\mathcal{A}} \exp(Z - M)\right) + M_{\text{reduced}}
$$

**反向伴随量（VJP）推导**：对任意归约维度上的分量 $Z_j$，由链式法则：

$$
\frac{\partial y}{\partial Z_j}
= \frac{1}{\sum_i \exp(Z_i - M)} \cdot \exp(Z_j - M)
= \frac{\exp(Z_j - M)}{\sum_i \exp(Z_i - M)}
= \operatorname{softmax}_{\mathcal{A}}(Z)_j
= \exp(Z_j - y)
$$

因此给定上游伴随梯度 $\bar{y} = \text{out\_grad}$（形状与归约后的 $y$ 相同），输入梯度为：

$$
\bar{Z} = \operatorname{broadcast}(\bar{y}) \odot \operatorname{softmax}_{\mathcal{A}}(Z)
$$

<div class="callout" markdown="1">
**数值稳定性深度对比：为什么 `exp(Z - max_z) / sum(exp(Z - max_z))` 比 `exp(Z - node)` 更稳健？**
在数学上 $\exp(Z - y) = \frac{\exp(Z - M)}{\sum_i \exp(Z_i - M)}$ 恒等，但在 `float32` 浮点算术下二者存在微妙差异：
- 当 $Z = [10^9, 10^9]$ 时，精确值 $y = 10^9 + \ln 2 \approx 10^9 + 0.6931$。但在 `float32` 中，$10^9$ 的最小相邻浮点间隔（ULP）高达 $64.0$，因此 $y$ 会被舍入回 $10^9$！此时直接算 `exp(Z - node)` 会得到 `exp(0) = [1.0, 1.0]`，**概率之和变成 2.0 而非 1.0**！
- 而若先用常量 `max_z` 计算 `exp_z = exp(Z - max_z)` 再除以 `summation(exp_z)`，则 `Z - max_z = [0.0, 0.0]`，`exp_z = [1.0, 1.0]`，相除精确得到 `[0.5, 0.5]`，彻底规避大数吃小数（catastrophic cancellation），同时仍完全由可微 Needle `TensorOp` 构成，支持高阶求导！
</div>

**维度恢复技巧**：若输入 $Z$ 的形状为 `(3, 3, 3)` 且 `axes=(1, 2)`，则 `out_grad` 形状为 `(3,)`。恢复形状时构造：
- 若 `self.axes is None`：`new_shape = (1,) * len(Z.shape)`；
- 否则将 `self.axes` 中每个轴位置置为 `1`（兼容 `int` 与 `tuple`，并处理负轴 `ax % len(Z.shape)`），再执行 `.reshape(new_shape).broadcast_to(Z.shape)`。

### 3.2 `LogSoftmax` 前向与反向推导

对二维输入 $Z \in \mathbb{R}^{B \times C}$ 沿 `axis=1`：

$$
Y_{i,k} = \text{LogSoftmax}(Z)_{i,k} = Z_{i,k} - \text{LSE}(Z_i)
$$

对其求偏导（雅可比矩阵）：

$$
\frac{\partial Y_{i,k}}{\partial Z_{i,j}} = \delta_{kj} - \frac{\partial \text{LSE}(Z_i)}{\partial Z_{i,j}} = \delta_{kj} - \operatorname{softmax}(Z_i)_j = \delta_{kj} - \exp(Y_{i,j})
$$

代入反向模式 AD 伴随累加公式 $\bar{Z}_{i,j} = \sum_{k=1}^C \bar{Y}_{i,k} \frac{\partial Y_{i,k}}{\partial Z_{i,j}}$：

$$
\bar{Z}_{i,j} = \sum_{k=1}^C \bar{Y}_{i,k} \delta_{kj} - \exp(Y_{i,j}) \sum_{k=1}^C \bar{Y}_{i,k}
= \bar{Y}_{i,j} - \exp(Y_{i,j}) \cdot \left(\sum_{k=1}^C \bar{Y}_{i,k}\right)
$$

注意这里 $Y = \text{node}$ 恒满足 $Y_{i,j} \le 0$，因此 $\exp(Y_{i,j}) \in [0, 1]$ 绝不会上溢（即使面对 `test_op_logsoftmax_stable_forward_1` 中 `mult=1e5` 的极端输入也完全稳定）！

{% details 参考实现：`python/needle/ops/ops_logarithmic.py` %}

```python
from typing import Optional, Any, Union
from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp

from .ops_mathematic import *

import numpy as array_api


class LogSoftmax(TensorOp):
    def compute(self, Z: NDArray) -> NDArray:
        max_z = array_api.max(Z, axis=1, keepdims=True)
        lse = array_api.log(array_api.sum(array_api.exp(Z - max_z), axis=1, keepdims=True)) + max_z
        return Z - lse

    def gradient(self, out_grad: Tensor, node: Tensor):
        # node = LogSoftmax(Z), 因此 exp(node) == softmax(Z) 且数值上恒 <= 1
        sum_out_grad = summation(out_grad, axes=(1,)).reshape((out_grad.shape[0], 1)).broadcast_to(out_grad.shape)
        return out_grad - exp(node) * sum_out_grad


def logsoftmax(a: Tensor) -> Tensor:
    return LogSoftmax()(a)


class LogSumExp(TensorOp):
    def __init__(self, axes: Optional[tuple] = None) -> None:
        self.axes = axes

    def compute(self, Z: NDArray) -> NDArray:
        max_z_keep = array_api.max(Z, axis=self.axes, keepdims=True)
        max_z = array_api.max(Z, axis=self.axes)
        return array_api.log(array_api.sum(array_api.exp(Z - max_z_keep), axis=self.axes)) + max_z

    def gradient(self, out_grad: Tensor, node: Tensor):
        Z = node.inputs[0]
        if self.axes is None:
            new_shape = (1,) * len(Z.shape)
            axes_tuple = None
        else:
            axes_tuple = (self.axes,) if isinstance(self.axes, int) else self.axes
            norm_axes = set(ax % len(Z.shape) for ax in axes_tuple)
            new_shape = tuple(1 if i in norm_axes else s for i, s in enumerate(Z.shape))

        # 使用 max_z 平移后显式构造 softmax，避免 float32 大数值下 Z - node 发生精度吞噬
        max_z_np = Z.realize_cached_data().max(axis=axes_tuple, keepdims=True)
        max_z = Tensor(max_z_np, device=Z.device, dtype=Z.dtype, requires_grad=False)
        exp_z = exp(Z - max_z.broadcast_to(Z.shape))
        sum_exp_z = summation(exp_z, axes=axes_tuple).reshape(new_shape).broadcast_to(Z.shape)
        grad_bcast = out_grad.reshape(new_shape).broadcast_to(Z.shape)
        return grad_bcast * (exp_z / sum_exp_z)


def logsumexp(a: Tensor, axes: Optional[tuple] = None) -> Tensor:
    return LogSumExp(axes=axes)(a)
```

{% enddetails %}

---

## 四、Question 2B：神经网络核心模块（`nn_basic.py`）

### 4.1 `Module`、`Parameter` 与递归参数发现机制

在动手写每个层之前，先看懂 `nn_basic.py` 已经提供的核心反射机制：
- `class Parameter(Tensor)`：本质上只是 `Tensor` 的空子类，起到**类型标记**作用。
- `Module.parameters()` 调用 `_unpack_params(self.__dict__)`，递归遍历属性、`Module`、`dict`、`list`、`tuple`，只收集 `isinstance(v, Parameter)` 的对象。
- **关键推论**：
  - `Linear.weight`、`Linear.bias`、`LayerNorm1d.weight/bias`、`BatchNorm1d.weight/bias` **必须**用 `Parameter(...)` 包裹；
  - `BatchNorm1d.running_mean` 与 `running_var` **绝不能**用 `Parameter(...)` 包裹，否则优化器会把滑动统计量当成可训练权重去梯度下降！
- `Module.train()` / `Module.eval()` 通过 `_child_modules(self.__dict__)` 递归切换整个子模块树中所有模块的 `training` 标志。

### 4.2 逐模块核心设计要点与易错陷阱

1. **`Linear(in_features, out_features, bias=True, device=None, dtype="float32")`**：
   - **形状约定**：与 PyTorch 将权重存为 `(out_features, in_features)` 不同，Needle HW2 将权重直接存为 **`(in_features, out_features)`**，因此前向矩阵乘法是 `X @ self.weight`（无需转置）。
   - **初始化顺序与 `bias` 形状（高频踩坑点）**：
     - 必须先初始化 `self.weight`（`kaiming_uniform(in_features, out_features, ...)`），再初始化 `self.bias`（`kaiming_uniform(out_features, 1, ...).reshape((out_features,))`）。
     - 注意 `test_nn_linear_bias_init_1` 检查 `self.bias` 为一维形状 `(out_features,)`！同时 `test_nn_linear_forward_3` 会传入三维输入 `(1, 3, 10)`，因此前向加偏置时应写：
       `self.bias.reshape((1,) * (len(out.shape) - 1) + (self.out_features,)).broadcast_to(out.shape)`，完美兼容 2D、3D 及任意批量前缀维度。
2. **`ReLU` 与 HW1 `ops.ReLU.gradient` 检查**：
   - `nn.ReLU.forward` 直接委托给 `ops.relu(x)`。
   - 请务必检查你从 HW1 复制过来的 `ops_mathematic.py` 中 `ReLU.gradient`：必须采用 `out_grad * Tensor(a.realize_cached_data() > 0, device=out_grad.device, dtype=out_grad.dtype, requires_grad=False)`，绝不可用 `relu(a) / a`（在 $a=0$ 处产生 `0/0 = NaN`）。
3. **`SoftmaxLoss`**：
   - 输入 `logits` 形状 `(N, K)`，`y` 形状 `(N,)`（整数类别标签）。
   - 利用 `init.one_hot(logits.shape[1], y, device=logits.device, dtype=logits.dtype)` 提取真实类别对应的 logit $z_y = \sum_{j=1}^K \text{logits}_{:, j} \cdot \mathbb{I}(j = y)$，再计算 batch 平均：
     $$
     \mathcal{L} = \frac{1}{N}\sum_{i=1}^N \Big(\operatorname{LogSumExp}(z^{(i)}) - z^{(i)}_{y_i}\Big)
     $$
4. **`LayerNorm1d` vs `BatchNorm1d` 归一化维度直观对比**：

```text
输入张量 X，形状 (B, D) —— B 个样本 × D 个特征通道

  LayerNorm1d (沿 axis=1，对每个样本单独归一化)         BatchNorm1d (沿 axis=0，对每个通道跨样本归一化)
       特征 D                                                特征 D
     ┌───────────────────┐  -> μ_0, σ²_0                   ┌───┬───┬───┬───┐
   样│ █████████████████ │                               样│ █ │ ▓ │ ▒ │ ░ │
   本├───────────────────┤  -> μ_1, σ²_1                 本│ █ │ ▓ │ ▒ │ ░ │
   B │ █████████████████ │                               B │ █ │ ▓ │ ▒ │ ░ │
     ├───────────────────┤  -> μ_2, σ²_2                   │ █ │ ▓ │ ▒ │ ░ │
     │ █████████████████ │                                 └───┴───┴───┴───┘
     └───────────────────┘                                   ↓   ↓   ↓   ↓
                                                            μ_0 μ_1 μ_2 μ_3 (每个特征一组统计量)
  · 归约轴: axes=(1,)，reshape 为 (B, 1) 再广播            · 归约轴: axes=(0,)，reshape 为 (1, D) 再广播
  · 无跨样本依赖，train 与 eval 行为完全一致               · 训练用 batch 统计量 + 更新 running_mean/var
  · 有偏方差: sum((x - μ)^2, axis=1) / D                  · 推理(eval)用 running_mean/var (无须重算统计量)
```

   - **BatchNorm1d 两大工程陷阱**：
     1. 更新滑动统计量时**必须通过 `.data` 断开计算图**：
        `self.running_mean.data = (1 - self.momentum) * self.running_mean.data + self.momentum * batch_mean.data`
        如果忘了 `.data`，前一个 mini-batch 的整个前向计算图会被 `running_mean` 长期持有，导致 `test_optim_adam_z_memory_check_1` 失败且显存线性暴涨！
     2. 在 `eval` 模式下，虽然使用 `self.running_mean` 和 `self.running_var` 做归一化，但**仍然必须施加可学习仿射变换** `weight * norm + bias`（原题 Notebook 的评估公式笔误省略了 $w, b$，官方测试用例 `test_optim_adam_batchnorm_eval_mode_1` 验证必须包含仿射变换）。
5. **`Dropout(p=0.5)`**：
   - Inverted Dropout：训练时生成伯努利掩码 $M \sim \text{Bernoulli}(1 - p)$，令 $y = \frac{x \odot M}{1 - p}$；评估时直接返回 $x$。
   - **PRNG 对齐细节**：必须调用 `init.randb(*x.shape, p=1 - self.p, dtype="float32", device=x.device)`（而非用 `p=self.p` 再取反），因为 `init.randb` 底层实现是 `device.rand(*shape) <= p`，只有传入 `1 - self.p` 才能与 `test_nn_dropout_forward_1` 的掩码逐元素一致。

{% details 参考实现：`python/needle/nn/nn_basic.py` %}

```python
class Linear(Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: Any | None = None,
        dtype: str = "float32",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # 严格遵循先 weight 后 bias 的初始化顺序
        self.weight = Parameter(
            init.kaiming_uniform(
                in_features,
                out_features,
                device=device,
                dtype=dtype,
                requires_grad=True,
            )
        )
        if bias:
            self.bias = Parameter(
                init.kaiming_uniform(
                    out_features,
                    1,
                    device=device,
                    dtype=dtype,
                    requires_grad=False,
                ).reshape((out_features,)),
                device=device,
                dtype=dtype,
                requires_grad=True,
            )
        else:
            self.bias = None

    def forward(self, X: Tensor) -> Tensor:
        out = X @ self.weight
        if self.bias is not None:
            bcast_shape = (1,) * (len(out.shape) - 1) + (self.out_features,)
            out = out + self.bias.reshape(bcast_shape).broadcast_to(out.shape)
        return out


class Flatten(Module):
    def forward(self, X: Tensor) -> Tensor:
        batch_size = X.shape[0]
        feat_dim = int(np.prod(X.shape[1:]))
        return X.reshape((batch_size, feat_dim))


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return ops.relu(x)


class Sequential(Module):
    def __init__(self, *modules: Module) -> None:
        super().__init__()
        self.modules = modules

    def forward(self, x: Tensor) -> Tensor:
        for m in self.modules:
            x = m(x)
        return x


class SoftmaxLoss(Module):
    def forward(self, logits: Tensor, y: Tensor) -> Tensor:
        batch_size, num_classes = logits.shape
        y_one_hot = init.one_hot(num_classes, y, device=logits.device, dtype=logits.dtype)
        lse = ops.logsumexp(logits, axes=(1,))
        z_y = (logits * y_one_hot).sum(axes=(1,))
        return (lse - z_y).sum() / batch_size


class BatchNorm1d(Module):
    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        device: Any | None = None,
        dtype: str = "float32",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.momentum = momentum

        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype, requires_grad=True))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype, requires_grad=True))
        # running_mean / running_var 不是 Parameter，且无需梯度
        self.running_mean = init.zeros(dim, device=device, dtype=dtype, requires_grad=False)
        self.running_var = init.ones(dim, device=device, dtype=dtype, requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:
        batch_size = x.shape[0]
        if self.training:
            batch_mean = x.sum(axes=(0,)) / batch_size
            mean_bcast = batch_mean.reshape((1, self.dim)).broadcast_to(x.shape)
            batch_var = ((x - mean_bcast) ** 2).sum(axes=(0,)) / batch_size
            var_bcast = batch_var.reshape((1, self.dim)).broadcast_to(x.shape)

            # 必须在 .data 域更新滑动统计量，切断跨步计算图引用
            self.running_mean.data = (
                (1 - self.momentum) * self.running_mean.data
                + self.momentum * batch_mean.data
            )
            self.running_var.data = (
                (1 - self.momentum) * self.running_var.data
                + self.momentum * batch_var.data
            )
            norm = (x - mean_bcast) / ((var_bcast + self.eps) ** 0.5)
        else:
            mean_bcast = self.running_mean.reshape((1, self.dim)).broadcast_to(x.shape)
            var_bcast = self.running_var.reshape((1, self.dim)).broadcast_to(x.shape)
            norm = (x - mean_bcast) / ((var_bcast + self.eps) ** 0.5)

        w_bcast = self.weight.reshape((1, self.dim)).broadcast_to(x.shape)
        b_bcast = self.bias.reshape((1, self.dim)).broadcast_to(x.shape)
        return w_bcast * norm + b_bcast


class LayerNorm1d(Module):
    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        device: Any | None = None,
        dtype: str = "float32",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps

        self.weight = Parameter(init.ones(dim, device=device, dtype=dtype, requires_grad=True))
        self.bias = Parameter(init.zeros(dim, device=device, dtype=dtype, requires_grad=True))

    def forward(self, x: Tensor) -> Tensor:
        batch_size, feat_dim = x.shape
        mean = (x.sum(axes=(1,)) / feat_dim).reshape((batch_size, 1)).broadcast_to(x.shape)
        var = (((x - mean) ** 2).sum(axes=(1,)) / feat_dim).reshape((batch_size, 1)).broadcast_to(x.shape)
        norm = (x - mean) / ((var + self.eps) ** 0.5)
        w_bcast = self.weight.reshape((1, self.dim)).broadcast_to(x.shape)
        b_bcast = self.bias.reshape((1, self.dim)).broadcast_to(x.shape)
        return w_bcast * norm + b_bcast


class Dropout(Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            mask = init.randb(*x.shape, p=1 - self.p, device=x.device, dtype=x.dtype)
            return x * mask / (1 - self.p)
        return x


class Residual(Module):
    def __init__(self, fn: Module) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        return self.fn(x) + x
```

{% enddetails %}

---

## 五、Question 3：优化器数学推导与显存防泄漏设计（`optim.py`）

### 5.1 L2 权重衰减（Weight Decay）的梯度耦合形式

对于带 L2 正则项的目标函数：

$$
\tilde{f}(\theta) = f(\theta) + \frac{\lambda}{2}\|\theta\|_2^2
$$

其梯度为：

$$
g_t = \nabla_\theta \tilde{f}(\theta_t) = \nabla_\theta f(\theta_t) + \lambda \theta_t
$$

HW2 中的 `SGD` 与 `Adam` 均采用标准 L2 权重衰减（与 PyTorch `optim.SGD`、`optim.Adam` 一致，而非解耦的 AdamW）：先计算 `grad = p.grad.data + self.weight_decay * p.data`，再送入动量或一阶/二阶矩更新。同时注意**绝不修改 `p.grad` 本身**（测试用例 `learn_model_1d` 显式断言 `opt.step()` 前后 `p.grad` 完全不变）。

### 5.2 Adam 偏差修正（Bias Correction）严格推导

设 $u_0 = 0$，递推展开一阶矩 $u_t = \beta_1 u_{t-1} + (1 - \beta_1) g_t$：

$$
u_t = (1 - \beta_1) \sum_{i=1}^{t} \beta_1^{t-i} g_i
$$

假设各步梯度具有近似平稳期望 $\mathbb{E}[g_i] \approx \mathbb{E}[g]$，对其取期望并用等比数列求和：

$$
\mathbb{E}[u_t] = (1 - \beta_1)\,\mathbb{E}[g] \sum_{i=1}^{t} \beta_1^{t-i} = (1 - \beta_1)\,\mathbb{E}[g]\,\frac{1 - \beta_1^t}{1 - \beta_1} = (1 - \beta_1^t)\,\mathbb{E}[g]
$$

当训练初期 $t = 1$ 且 $\beta_2 = 0.999$ 时，$1 - \beta_2^1 = 0.001$，未修正的 $v_1$ 会严重偏小（被初始化零值强烈拉向 $0$）。因此除以 $(1 - \beta_1^t)$ 与 $(1 - \beta_2^t)$ 即可得到无偏估计：

$$
\hat{u}_t = \frac{u_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t \leftarrow \theta_{t-1} - \alpha \frac{\hat{u}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

**关键细节**：`self.t += 1` 必须在每次 `Adam.step()` 开头执行一次（从 $t=1$ 开始），**切忌放在 `for p in self.params:` 循环内部**（否则每更新一个参数 $t$ 就加 1，后面的层会彻底失去偏差修正）！

### 5.3 剖析 `memory_check` 与 `TENSOR_COUNTER`

为什么测试集中有 `test_optim_sgd_z_memory_check_1` 与 `test_optim_adam_z_memory_check_1`？来看 `autograd.py` 中 `Tensor.make_from_op` 的源码逻辑：

```python
if not LAZY_MODE:
    if not tensor.requires_grad:
        return tensor.detach()   # 关键！inputs 全部 requires_grad=False 时自动剪枝图节点
    tensor.realize_cached_data()
```

- 如果你在 `step()` 中误写了 `self.u[p] = self.momentum * self.u[p] + (1 - self.momentum) * p.grad`（忘了 `.data`），因为 `p.grad` 在反向图构建时默认 `requires_grad=True`，导致 `self.u[p]` 的 `requires_grad` 变成 `True`，进而把整张计算图（包含该步所有激活与中间张量）死死钉在 `self.u[p].inputs` 中，Python GC 永远无法回收，`TENSOR_COUNTER` 会随训练步数暴涨到数万！
- 只要所有参与 `step()` 运算的张量都是 `.data`（即 `requires_grad=False` 的叶子 `Tensor`），所有中间计算结果都会立即 `detach()`，旧计算图在每轮 `opt.reset_grad()` 后立即被回收。
- 另外注意 `Tensor.data.setter` 中有严格断言 `assert value.dtype == self.dtype`：在某些 NumPy 版本中，标量运算可能将 `float32` 隐式提升为 `float64`，因此在赋值前显式保证类型一致（如 `ndl.Tensor(..., dtype=p.dtype)` 或在 `float32` 域运算）可彻底杜绝 `AssertionError: float64 float32`。

{% details 参考实现：`python/needle/optim.py` %}

```python
class SGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.u = {}
        self.weight_decay = weight_decay

    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            grad = p.grad.data + self.weight_decay * p.data
            if p not in self.u:
                self.u[p] = ndl.init.zeros_like(p.data)
            u_new = self.momentum * self.u[p].data + (1 - self.momentum) * grad
            self.u[p] = ndl.Tensor(u_new.numpy(), device=p.device, dtype=p.dtype, requires_grad=False)
            p_new = p.data - self.lr * self.u[p].data
            p.data = ndl.Tensor(p_new.numpy(), device=p.device, dtype=p.dtype, requires_grad=False)

    def clip_grad_norm(self, max_norm=0.25):
        """HW2 可跳过"""
        pass


class Adam(Optimizer):
    def __init__(
        self,
        params,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
    ):
        super().__init__(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

        self.m = {}
        self.v = {}

    def step(self):
        self.t += 1
        for p in self.params:
            if p.grad is None:
                continue
            grad = p.grad.data + self.weight_decay * p.data
            if p not in self.m:
                self.m[p] = ndl.init.zeros_like(p.data)
                self.v[p] = ndl.init.zeros_like(p.data)

            m_new = self.beta1 * self.m[p].data + (1 - self.beta1) * grad
            v_new = self.beta2 * self.v[p].data + (1 - self.beta2) * (grad ** 2)
            self.m[p] = ndl.Tensor(m_new.numpy(), device=p.device, dtype=p.dtype, requires_grad=False)
            self.v[p] = ndl.Tensor(v_new.numpy(), device=p.device, dtype=p.dtype, requires_grad=False)

            m_hat = self.m[p].data / (1 - self.beta1 ** self.t)
            v_hat = self.v[p].data / (1 - self.beta2 ** self.t)
            p_new = p.data - self.lr * m_hat / ((v_hat ** 0.5) + self.eps)
            p.data = ndl.Tensor(p_new.numpy(), device=p.device, dtype=p.dtype, requires_grad=False)
```

{% enddetails %}

---

## 六、Question 4：数据增强、MNISTDataset 与 DataLoader（`needle/data/`）

### 6.1 `RandomFlipHorizontal` 与 `RandomCrop` 几何细节

两类变换接收的图像张量均为 `H x W x C` 的三维 NumPy 数组：

1. **`RandomFlipHorizontal(p=0.5)`**：水平翻转对应反转**宽度轴 `axis=1`**（即 `img[:, ::-1, :]` 或 `np.flip(img, axis=1)`），保留高度轴与通道轴不变。
2. **`RandomCrop(padding=3)`**：
   - 先沿高度（axis 0）和宽度（axis 1）两侧各补零 `padding` 个像素，通道维（axis 2）补 `(0, 0)`，得到尺寸 `(H + 2p, W + 2p, C)` 的填充图 `img_pad`。
   - 原图在 `img_pad` 中的起点为 `(padding, padding)`。随机偏移量 `shift_x, shift_y` 取自 `[-padding, padding]`（闭区间），因此裁剪窗口起点为：
     $$
     x_0 = \text{padding} + \text{shift\_x}, \qquad y_0 = \text{padding} + \text{shift\_y}
     $$
   - 切片 `img_pad[x_0 : x_0 + H, y_0 : y_0 + W, :]` 保证任意偏移下均不会越界且输出严格保持 `(H, W, C)`。

### 6.2 `MNISTDataset` 切片兼容与 `DataLoader` 批组装

- **MNIST 二进制 IDX 格式**：
  - 图像文件（`.gz`）：大端 4 个 `uint32` 头（`>IIII`：`magic, num_images, rows, cols`），后接 `num_images * 28 * 28` 个 `uint8`，归一化到 `[0, 1]` 并 reshape 为 **`(N, 28, 28, 1)`** 的 `np.float32` 数组。
  - 标签文件（`.gz`）：大端 2 个 `uint32` 头（`>II`：`magic, num_labels`），后接 `num_labels` 个 `uint8`。
- **`__getitem__` 同时支持整数索引与切片**：测试用例 `test_mnist_dataset` 既调用 `dataset[0]`（期望返回 `(28, 28, 1)`），也调用 `dataset[:5]`（期望返回 `(5, 28, 28, 1)`）！因此当配置了 `transforms` 时，需判断 `img.ndim`：若为 4 维切片则逐张应用 `self.apply_transforms`，若为 3 维单样本则直接应用。
- **`DataLoader` 迭代协议**：
  - `__iter__()`：若 `self.shuffle == True`，调用 `np.random.permutation(len(self.dataset))` 生成全排列并按 `batch_size` 切分 `self.ordering`；重置 `self.idx = 0` 并返回 `self`。
  - `__next__()`：当 `self.idx >= len(self.ordering)` 时抛出 `StopIteration`；否则按 `self.ordering[self.idx]` 取出该 batch 的每个样本元组（例如 `MNISTDataset` 返回 `(img, label)`，`NDArrayDataset` 返回 `(a[i],)`），将每个字段用 `np.stack` 沿第 0 维堆叠并包装为 Needle `Tensor` 列表返回。

{% details 参考实现：`data_transforms.py`、`mnist_dataset.py` 与 `data_basic.py` %}

#### 1. `python/needle/data/data_transforms.py`

```python
import numpy as np


class Transform:
    def __call__(self, x):
        raise NotImplementedError


class RandomFlipHorizontal(Transform):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        flip_img = np.random.rand() < self.p
        if flip_img:
            return img[:, ::-1, :]
        return img


class RandomCrop(Transform):
    def __init__(self, padding=3):
        self.padding = padding

    def __call__(self, img):
        shift_x, shift_y = np.random.randint(low=-self.padding, high=self.padding + 1, size=2)
        H, W, _ = img.shape
        img_pad = np.pad(
            img,
            ((self.padding, self.padding), (self.padding, self.padding), (0, 0)),
            mode="constant",
            constant_values=0,
        )
        start_x = self.padding + shift_x
        start_y = self.padding + shift_y
        return img_pad[start_x : start_x + H, start_y : start_y + W, :]
```

#### 2. `python/needle/data/datasets/mnist_dataset.py`

```python
import gzip
import struct
from typing import List, Optional
from ..data_basic import Dataset
import numpy as np


class MNISTDataset(Dataset):
    def __init__(
        self,
        image_filename: str,
        label_filename: str,
        transforms: Optional[List] = None,
    ):
        super().__init__(transforms)
        with gzip.open(image_filename, "rb") as f:
            magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
            buf = f.read(num_images * rows * cols)
            images = np.frombuffer(buf, dtype=np.uint8).astype(np.float32) / 255.0
            self.images = images.reshape(num_images, rows, cols, 1)

        with gzip.open(label_filename, "rb") as f:
            magic, num_labels = struct.unpack(">II", f.read(8))
            buf = f.read(num_labels)
            self.labels = np.frombuffer(buf, dtype=np.uint8)

    def __getitem__(self, index) -> object:
        img = self.images[index]
        label = self.labels[index]
        if self.transforms is not None:
            if img.ndim == 4:
                img = np.stack([self.apply_transforms(im) for im in img], axis=0)
            else:
                img = self.apply_transforms(img)
        return img, label

    def __len__(self) -> int:
        return len(self.images)
```

#### 3. `python/needle/data/data_basic.py`（`DataLoader` 部分）

```python
class DataLoader:
    dataset: Dataset
    batch_size: Optional[int]

    def __init__(
        self,
        dataset: Dataset,
        batch_size: Optional[int] = 1,
        shuffle: bool = False,
    ):
        self.dataset = dataset
        self.shuffle = shuffle
        self.batch_size = batch_size
        if not self.shuffle:
            self.ordering = np.array_split(
                np.arange(len(dataset)),
                range(batch_size, len(dataset), batch_size),
            )

    def __iter__(self):
        if self.shuffle:
            order = np.random.permutation(len(self.dataset))
            self.ordering = np.array_split(
                order,
                range(self.batch_size, len(self.dataset), self.batch_size),
            )
        self.idx = 0
        return self

    def __next__(self):
        if self.idx >= len(self.ordering):
            raise StopIteration
        batch_indices = self.ordering[self.idx]
        self.idx += 1
        samples = [self.dataset[i] for i in batch_indices]
        num_fields = len(samples[0])
        return [
            Tensor(np.stack([s[k] for s in samples], axis=0))
            for k in range(num_fields)
        ]
```

{% enddetails %}

---

## 七、Question 5：MLP ResNet 架构拆解与端到端训练（`apps/mlp_resnet.py`）

### 7.1 精确对齐官方结构图与参数预算校验

让我们对照两张官方架构图，逐层核对模块顺序与参数量：

![ResidualBlock 结构图：输入 x 经主分支 Linear(dim, hidden_dim) -> norm(hidden_dim) -> ReLU -> Dropout(drop_prob) -> Linear(hidden_dim, dim) -> norm(dim)，与跳跃连接相加后再过 ReLU](/assets/images/hw2_residualblock.png)

![MLPResNet 整体架构图：Linear(dim, hidden_dim) -> ReLU -> 串联 num_blocks 个 ResidualBlock(hidden_dim, hidden_dim // 2) -> Linear(hidden_dim, num_classes)](/assets/images/hw2_mlp_resnet.png)

**参数量交叉校验（与官方单元测试严格对账）**：
1. 以 `ResidualBlock(dim=15, hidden_dim=2, norm=nn.BatchNorm1d)` 为例：
   - `Linear(15, 2)`：$15 \times 2 + 2 = 32$
   - `BatchNorm1d(2)`：$2 + 2 = 4$（`running_mean`/`running_var` 不计入 `parameters()`）
   - `Linear(2, 15)`：$2 \times 15 + 15 = 45$
   - `BatchNorm1d(15)`：$15 + 15 = 30$
   - **合计**：$32 + 4 + 45 + 30 = 111$ —— 与 `test_mlp_residual_block_num_params_1` 的期望值 `111` 分毫不差！
2. 以 `MLPResNet(dim=10, hidden_dim=100, num_blocks=1, num_classes=100, norm=nn.BatchNorm1d)` 为例：
   - 输入层 `Linear(10, 100)`：$10 \times 100 + 100 = 1100$
   - 1 个 `ResidualBlock(100, 50)`：$(100 \times 50 + 50) + 100 + (50 \times 100 + 100) + 200 = 10450$
   - 输出层 `Linear(100, 100)`：$100 \times 100 + 100 = 10100$
   - **合计**：$1100 + 10450 + 10100 = 21650$ —— 与 `test_mlp_resnet_num_params_2` 的期望值 `21650` 分毫不差！

### 7.2 `epoch()` 与 `train_mnist()` 的三个细节提醒

1. **展平输入图像**：`MNISTDataset` + `DataLoader` 吐出的 `X` 形状为 `(B, 28, 28, 1)`，送入 `MLPResNet` 前必须展平为 `(B, 784)`。注意 HW1 的 `Reshape` 算子未必支持 `-1` 占位符，因此请用 `X = X.reshape((X.shape[0], int(np.prod(X.shape[1:]))))` 或 `nn.Flatten()(X)`。
2. **加权平均损失与错误率**：当数据集总样本数不能被 `batch_size` 整除时（例如最后一个 batch 样本数更少），绝不能简单对每个 batch 的 `loss` 求算术平均，而应按**每个 batch 的实际样本数加权**：
   $$
   \text{avg\_loss} = \frac{\sum_b \text{loss}_b \cdot N_b}{\sum_b N_b}, \qquad
   \text{avg\_err} = \frac{\sum_b \sum_{i=1}^{N_b} \mathbb{I}(\arg\max_c z^{(b)}_{i,c} \ne y^{(b)}_i)}{\sum_b N_b}
   $$
3. **保留随机种子**：起始代码中 `epoch()` 和 `train_mnist()` 开头均写有 `np.random.seed(4)`，切勿删除，以确保 `test_mlp_train_epoch_1` 与 `test_mlp_train_mnist_1` 完全可复现。

{% details 参考实现：`apps/mlp_resnet.py` %}

```python
import sys

sys.path.append("../python")
import needle as ndl
import needle.nn as nn
import numpy as np
import time
import os

np.random.seed(0)


def ResidualBlock(dim, hidden_dim, norm=nn.BatchNorm1d, drop_prob=0.1):
    main_branch = nn.Sequential(
        nn.Linear(dim, hidden_dim),
        norm(hidden_dim),
        nn.ReLU(),
        nn.Dropout(drop_prob),
        nn.Linear(hidden_dim, dim),
        norm(dim),
    )
    return nn.Sequential(
        nn.Residual(main_branch),
        nn.ReLU(),
    )


def MLPResNet(
    dim,
    hidden_dim=100,
    num_blocks=3,
    num_classes=10,
    norm=nn.BatchNorm1d,
    drop_prob=0.1,
):
    blocks = [
        ResidualBlock(hidden_dim, hidden_dim // 2, norm=norm, drop_prob=drop_prob)
        for _ in range(num_blocks)
    ]
    return nn.Sequential(
        nn.Linear(dim, hidden_dim),
        nn.ReLU(),
        *blocks,
        nn.Linear(hidden_dim, num_classes),
    )


def epoch(dataloader, model, opt=None):
    np.random.seed(4)
    if opt is not None:
        model.train()
    else:
        model.eval()

    loss_fn = nn.SoftmaxLoss()
    total_loss = 0.0
    total_err = 0
    total_samples = 0

    for X, y in dataloader:
        batch_size = X.shape[0]
        X_flat = X.reshape((batch_size, int(np.prod(X.shape[1:]))))
        logits = model(X_flat)
        loss = loss_fn(logits, y)

        if opt is not None:
            opt.reset_grad()
            loss.backward()
            opt.step()

        total_loss += float(loss.numpy()) * batch_size
        preds = np.argmax(logits.numpy(), axis=1)
        total_err += int(np.sum(preds != y.numpy()))
        total_samples += batch_size

    return float(total_err / total_samples), float(total_loss / total_samples)


def train_mnist(
    batch_size=100,
    epochs=10,
    optimizer=ndl.optim.Adam,
    lr=0.001,
    weight_decay=0.001,
    hidden_dim=100,
    data_dir="data",
):
    np.random.seed(4)
    train_dataset = ndl.data.MNISTDataset(
        os.path.join(data_dir, "train-images-idx3-ubyte.gz"),
        os.path.join(data_dir, "train-labels-idx1-ubyte.gz"),
    )
    test_dataset = ndl.data.MNISTDataset(
        os.path.join(data_dir, "t10k-images-idx3-ubyte.gz"),
        os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz"),
    )
    train_dataloader = ndl.data.DataLoader(
        dataset=train_dataset, batch_size=batch_size, shuffle=True
    )
    test_dataloader = ndl.data.DataLoader(
        dataset=test_dataset, batch_size=batch_size, shuffle=False
    )

    model = MLPResNet(784, hidden_dim=hidden_dim)
    opt = optimizer(model.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in range(epochs):
        train_err, train_loss = epoch(train_dataloader, model, opt)

    test_err, test_loss = epoch(test_dataloader, model)
    return train_err, train_loss, test_err, test_loss


if __name__ == "__main__":
    train_mnist(data_dir="../data")
```

{% enddetails %}

---

## 八、深度自测与排错思考题

{% details 思考题 1：为什么在 `Linear.__init__` 中对 `bias` 传 `kaiming_uniform(out_features, 1)`，把 `fan_in` 设为 `out_features`？ %}

**解析**：
在 HW2 的接口约定中，`kaiming_uniform(fan_in, fan_out)` 返回的形状是 `(fan_in, fan_out)`，且其边界计算公式 $\text{bound} = \sqrt{2}\sqrt{3 / \text{fan\_in}}$ 仅依赖第一个参数 `fan_in`。若调用 `kaiming_uniform(1, out_features)`，虽然也能得到 $H_{\text{out}}$ 个元素，但此时 `fan_in = 1`，导致 $\text{bound} = \sqrt{6} \approx 2.45$——偏置的初始尺度完全不随层宽缩小，会在宽网络中淹没权重贡献。相反，传 `kaiming_uniform(out_features, 1)` 再 `reshape((out_features,))` 使偏置范围按 $1/\sqrt{\text{out\_features}}$ 缩放，同时恰好对齐 `mugrade` 生成测试基准时的随机数序列。

{% enddetails %}

{% details 思考题 2：在 `BatchNorm1d` 训练模式下，如果输入张量 $x$ 只有 1 个样本（`batch_size = 1`），前向与反向会发生什么？而 `LayerNorm1d` 呢？ %}

**解析**：
- 对于 **`BatchNorm1d`**（沿 `axis=0` 归一化）：当 $B = 1$ 时，`batch_mean` 等于 $x$ 本身，因此 `x - batch_mean == 0` 且 `batch_var == 0`，归一化输出恒为 $0$（最终输出退化为常数 `bias`），且流向输入的梯度完全消失；同时 `running_var` 会被 `0` 拉低。这也是为什么 BatchNorm 在极小 batch 场景（如大模型分布式训练微批次、在线强化学习）下表现急剧恶化的根本原因。
- 对于 **`LayerNorm1d`**（沿 `axis=1` 归一化）：统计量仅依赖单个样本内部的 $D$ 个特征维，与 batch size $B$ 完全解耦。即使 $B = 1$（例如自回归 Transformer 解码单条序列），归一化与梯度流仍然完全正常，这也是现代 Transformer 架构全面采用 LayerNorm / RMSNorm 的核心系统原因。

{% enddetails %}

{% details 思考题 3：当 `test_optim_adam_z_memory_check_1` 报告 `TENSOR_COUNTER` 超标（例如从预期 ~1132 涨到 8000+）时，如何系统定位泄漏源？ %}

**解析**：
按以下排查清单逐项检查，99% 的泄漏都落在前三条：
1. **检查 `Adam.step()` / `SGD.step()`**：确保 `grad`、`self.m[p]`、`self.v[p]`、`self.u[p]`、`p.data` 的每一步计算**全部只使用 `.data`（或 `.detach()`）**。哪怕只在一处漏写（例如 `grad = p.grad + self.weight_decay * p.data`），`grad.requires_grad` 就会传播为 `True`，把整个反向图挂在优化器状态字典里永不释放。
2. **检查 `BatchNorm1d.forward()`**：更新 `self.running_mean` 和 `self.running_var` 时必须对**等号右侧的 `batch_mean`、`batch_var`** 取 `.data`，并且对左侧赋值 `.data = ...`（或确保新建张量 `requires_grad=False`）。
3. **检查 `Linear.__init__` 中的 `bias` 初始化**：若先调用 `kaiming_uniform(..., requires_grad=True)` 再 `.reshape(...)` 再包进 `Parameter(...)`，虽然 `Parameter` 自身是叶子节点，但临时 `reshape` 图节点最好直接用 `requires_grad=False` 创建后再包装成 `Parameter(..., requires_grad=True)`，避免无谓的临时图分配。

{% enddetails %}

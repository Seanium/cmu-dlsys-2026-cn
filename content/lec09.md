本讲为 **CMU 10-414 / 10-714 Deep Learning Systems（Fall 2026，授课教师：Tianqi Chen，9/22）** 的现场编程实现课（Implementation Notebook：`L09_ipynb.ipynb`，对应官方仓库 `lecture8/8_nn_library_implementation.ipynb`）。本讲承接自动微分引擎与神经网络库抽象设计，在 Needle 框架中从零演练张量原地更新与计算图分离（`Tensor.data`）、FP32 数值稳定性（稳定 Softmax 与 LogSumExp 思想）、`Parameter` 与 `nn.Module` 模块化接口、损失函数、优化器与完整训练循环、Kaiming 权重初始化方差推导，以及面向融合多输出算子的 `TensorTuple` 编程模型扩展。

> **原始 Colab 笔记入口**：[Open In Colab — `lecture8/8_nn_library_implementation.ipynb`](https://colab.research.google.com/github/dlsyscourse/lecture8/blob/main/8_nn_library_implementation.ipynb)

## 代码仓库与运行环境准备

本讲我们将逐步梳理并实现神经网络库（Neural Network Library）的核心接口设计。首先，在 Colab 环境中挂载 Google Drive 并克隆配套的 `lecture8` 代码仓库：

```python
# Code to set up the assignment
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/
!mkdir -p 10714f26
%cd /content/drive/MyDrive/10714f26

# NOTE: Run the following line
# - uncomment the following line if you run this section for the first time
# - comment and skip the following line when you run this section for a second time
#   so you will have a local copy of lecture8 under 10714f24/lecture8 that you can
#   continue to edit and play with
# !git clone https://github.com/dlsyscourse/lecture8
!ln -s /content/drive/MyDrive/10714f26/lecture8 /content/needle
%cd /content/needle
```

随后运行以下命令，将 `needle` 包路径加入 Colab 环境变量以及 Python 模块搜索路径 `PYTHONPATH`：

```python
%set_env PYTHONPATH /content/needle/python:/env/python
import sys
sys.path.append("/content/needle/python")
```

## Needle 框架回顾（Needle Refresh）

我们将在第 4 讲与 HW1 的基础上持续完善 Needle。首先回顾 Needle API 中的几个关键要素。

### 修改 Needle Tensor 的 `data` 字段

引入 `needle` 并创建两个 `float32` 类型的张量 `w` 与 `g`：

```python
import needle as ndl
```

```python
w = ndl.Tensor([1,2,3], dtype="float32")
```

```python
g = ndl.Tensor([1,1,1], dtype="float32")
```

默认情况下，创建 Needle `Tensor` 时 `requires_grad` 为 `True`，这意味着框架会默认记录由该张量参与运算所生成的梯度计算图：

```python
w = ndl.Tensor([1, 2, 3], dtype="float32")
```

```python
w.requires_grad
```

上述代码返回 `True`。接下来，我们以 SGD 风格对权重 `w` 执行若干步更新：

```python
grad = ndl.Tensor([1, 1, 1], dtype="float32")
lr = 0.1
for i in range(5):
    w = w + (-lr) * grad
```

这种直接赋值的写法存在严重问题：我们在迭代过程中不断构建一个**持续增长的计算图**，记录了过去所有更新步骤的完整历史。这种不必要的计算图追踪会引发显著的显存/内存泄漏与执行速度下降。检查 `w` 的算子节点链可以证实这一点：

```python
w.op
```

```python
w.inputs[0].op
```

```python
w.inputs[0].inputs[0].op
```

上述三行依次返回不同地址的 `<needle.ops.ops_mathematic.EWiseAdd>` 实例，说明 5 次更新叠加形成了深度为 5 的 `EWiseAdd` 链条。

作为替代方案，我们可以通过 `w.data` 创建一个不需要计算梯度的“分离（detached）”张量。当我们需要仅对底层数值进行更新而不记录计算图时：

```python
w.data
```

```python
w.data.requires_grad
```

其中 `w.data` 对应的数值为 `needle.Tensor([0.4999999 1.4999999 2.5000005])`，且 `w.data.requires_grad` 为 `False`。基于 `.data` 计算新权重：

```python
new_w = w.data + (-lr) * grad.data
```

```python
new_w
```

```python
new_w.requires_grad
```

```python
new_w.inputs
```

此时 `new_w` 为 `needle.Tensor([0.39999992 1.3999999 2.4000006])`，`new_w.requires_grad` 为 `False`，且 `new_w.inputs` 为空列表 `[]`，不再挂载任何历史计算图。

我们还可以直接给 `w.data` 赋值，从而原地“更新”权重数组：

```python
w.data = w.data + (-lr) * grad.data
```

```python
w
```

`w.data` 与 `w` 共享同一个底层的 `cached_data` 数据对象，但不携带 `requires_grad=True` 标记（即脱离自动微分追踪）。

### 数值稳定性（Numerical Stability）

深度学习模型中的绝大多数计算都使用 **32 位浮点数（FP32）**执行，因此必须格外警惕潜在的数值问题。Softmax 是损失函数中最常用的算子之一。令 $z = \operatorname{softmax}(x)$，则其定义为：

$$
z_i = \frac{\exp(x_i)}{\sum_k \exp(x_k)}
$$

如果机械地照搬上述公式计算 Softmax，结果极易出现数值错误：

```python
import numpy as np
```

```python
x = np.array([100, 100, 101], dtype="float32")

def softmax_naive(x):
    z = np.exp(x)
    return z / np.sum(z)

p = softmax_naive(x)
p
```

执行上述朴素实现时，NumPy 会抛出 `RuntimeWarning: overflow encountered in exp` 与 `RuntimeWarning: invalid value encountered in divide`，最终得到 `array([nan, nan, nan], dtype=float32)`。

这是因为向 $\exp$ 函数传入较大的正数会轻易触发上溢（overflow）。注意到对于**任意常数** $c$，以下平移不变性恒成立：

$$
z_i = \frac{\exp(x_i)}{\sum_k \exp(x_k)} = \frac{\exp(x_i - c)}{\sum_k \exp(x_k - c)}
$$

因此可以选取 $c = \max(x)$，使得传入 $\exp$ 的所有输入均满足 $x_i - c \le 0$，从而彻底消除上溢风险：

```python
x = np.array([1000, 10000, 100], dtype="float32")
def softmax_stable(x):
    x = x - np.max(x)
    z = np.exp(x)
    return z / np.sum(z)

softmax_stable(x)
```

此时即使输入包含 `10000` 这样的极大值，依然能稳定输出 `array([0., 1., 0.], dtype=float32)`。同样的数值稳定化原则同样适用于计算 `logsoftmax` 或 `logsumexp` 等算子。

## 设计神经网络库（Designing a Neural Network Library）

现在我们已经准备好设计高层神经网络库的接口。高层神经网络库在 Needle 计算图引擎之上按职责解耦为以下核心组件（原 Notebook 此处附有神经网络库模块化结构示意）：

```text
+-----------------------------------------------------------------------+
|                Training Loop (前向 -> 损失 -> 反向 -> 更新)              |
+------------------+-------------------+---------------+----------------+
|    nn.Module     |    nn.Loss        |  optim.Opt    |   init / data  |
|  - Parameter     |  - L2Loss         |  - reset_grad |  - Kaiming/    |
|  - forward()     |  - SoftmaxLoss    |  - step()     |    Xavier      |
|  - parameters()  |  (同为 Module 子类) |  (如 SGD/Adam)|  - DataLoader  |
+------------------+-------------------+---------------+----------------+
|              Needle Autograd Engine (Tensor / Op / TensorTuple)       |
+-----------------------------------------------------------------------+
```

### `nn.Module` 接口

我们从 `Module` 基类接口开始设计。首先引入一个 `Parameter` 类（继承自 `ndl.Tensor`），用于明确标识某个张量是**可训练参数**：

```python
class Parameter(ndl.Tensor):
    """parameter"""
```

接着实现递归参数收集函数 `_get_params` 以及基类 `Module`：

```python
def _get_params(value):
    if isinstance(value, Parameter):
        return [value]
    if isinstance(value, dict):
        params = []
        for k, v in value.items():
            params += _get_params(v)
        return params
    if isinstance(value, Module):
        return value.parameters()
    return []

class Module:
    def parameters(self):
        return _get_params(self.__dict__)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
```

有了基础的 `Module` 接口后，就可以定义各类神经网络模块。我们先定义一个简单的缩放偏置模块 `ScaleAdd`，用于计算 $y = x \times s + b$，其可训练参数为 $s$ 和 $b$：

```python
class ScaleAdd(Module):
    def __init__(self, init_s=1, init_b=0):
        self.s = Parameter([init_s], dtype="float32")
        self.b = Parameter([init_b], dtype="float32")

    def forward(self, x):
        return x * self.s + self.b

```

模块系统允许在一个模块内部包含多个子模块并将其组合起来。下面定义包含两条并行 `ScaleAdd` 支路的 `MultiPathScaleAdd`：

```python
class MultiPathScaleAdd(Module):
    def __init__(self):
        self.path0 = ScaleAdd()
        self.path1 = ScaleAdd()

    def forward(self, x):
        return self.path0(x) + self.path1(x)
```

实例化该组合模块并调用 `parameters()` 递归收集全部可训练参数：

```python
mpath = MultiPathScaleAdd()
mpath.parameters()
```

调用返回全部 4 个可训练参数组成的列表：
`[needle.Tensor([1.]), needle.Tensor([0.]), needle.Tensor([1.]), needle.Tensor([0.])]`（分别对应 `path0.s`、`path0.b`、`path1.s`、`path1.b`）。

### 损失函数（Loss Function）

**注意**：在运行以下涉及反向传播的代码前，需要先补全 HW1 中的自动微分实现并重启运行时（runtime）。

在 Needle 的设计中，损失函数本身也是 `Module` 的子类。下面定义一个简单的平方误差损失 `L2Loss`：

```python
class L2Loss(Module):
    def forward(self, x ,y):
        z = x + (-1) * y
        return z * z
```

构造输入张量 `x` 与目标张量 `y`，前向计算损失：

```python
x = ndl.Tensor([2], dtype="float32")
y = ndl.Tensor([2], dtype="float32")
loss = L2Loss()(mpath(x), y)
```

对损失调用反向传播以计算各参数梯度：

```python
loss.backward()
```

获取模型的所有参数对象（此时每个参数的 `.grad` 字段已由 `backward()` 填充）：

```python
params = mpath.parameters()
```

### 优化器（Optimizer）

现在我们可以定义优化器（`Optimizer`）接口。它包含两个核心方法：

- `reset_grad`：重置每个参数的梯度字段（置为 `None`）；
- `step`：依据梯度更新参数。

```python
class Optimizer:
    def __init__(self, params):
        self.params = params

    def reset_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        raise NotImplemented()
```

基于 `Optimizer` 基类实现随机梯度下降 `SGD` 优化器：

```python
class SGD(Optimizer):
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr

    def step(self):
        for w in self.params:
            w.data = w.data + (-self.lr) * w.grad
```

将模型 `MultiPathScaleAdd`、损失函数 `L2Loss` 与优化器 `SGD` 组合起来，运行一个完整的 10 轮训练循环：

```python
x = ndl.Tensor([2], dtype="float32")
y = ndl.Tensor([2], dtype="float32")

model = MultiPathScaleAdd()
l2loss = L2Loss()
opt = SGD(model.parameters(), lr=0.01)
num_epoch = 10

for epoch in range(num_epoch):
    opt.reset_grad()
    h = model(x)
    loss = l2loss(h, y)
    training_loss = loss.numpy()
    loss.backward()
    opt.step()

    print(training_loss)
```

运行时每轮输出的训练损失依次单调收敛：`[4.]`、`[2.5600004]`、`[1.6384]`、`[1.0485764]`、`[0.6710887]`、`[0.4294967]`、`[0.27487785]`、`[0.17592174]`、`[0.11258985]`、`[0.07205748]`。

### 参数初始化（Initialization）

在课后作业（HW2）中，你需要为线性变换的权重实现初始化函数。考虑一个线性 + ReLU 深度网络，其中 $y^{(l)} = x^{(l-1)} W^T$，$x^{(l)} = \max(y^{(l)}, 0)$，且假设权重矩阵 $W \in \mathbb{R}^{n_{\text{out}} \times n_{\text{in}}}$。一种常用的初始化方式是从零均值高斯分布 $\mathcal{N}(0, \sigma^2)$ 中采样权重，其中标准差为：

$$
\sigma = \sqrt{\frac{2}{n_{\text{in}}}}
$$

这一结论源自经典论文 *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*（He 等人，2015，即 Kaiming 初始化）。其核心推导如下：

对于第 $l$ 层输出向量的第 $i$ 个分量：

$$
y_i = \sum_{j=1}^{n_{\text{in}}} x_j W_{i, j}
$$

假设输入分量同分布、权重各元素独立同分布且零均值（$\mathbb{E}[W_{i,j}] = 0$），并与输入相互独立，则输出方差为：

$$
\operatorname{Var}[y_i] = n_{\text{in}} \mathbb{E}[x_0^2] \operatorname{Var}[W_{i, j}] = n_{\text{in}} \mathbb{E}[x_0^2] \sigma^2
$$

考虑到输入 $x$ 本身是上一层输出 $y^{(l-1)}$ 经过 ReLU 激活后的结果（且假设 $y^{(l-1)}$ 关于 0 对称分布，ReLU 将负半轴置零，保留一半方差）：

$$
\mathbb{E}[x_0^2] = \mathbb{E}\left[\operatorname{relu}\left(y^{(l-1)}\right)^2\right] = \frac{1}{2} \operatorname{Var}\left[y^{(l-1)}\right]
$$

为了保证信号在深层网络前向传播过程中方差既不指数爆炸也不指数衰减，我们要求前后两层线性输出方差保持不变，即 $\operatorname{Var}[y^{(l)}] = \operatorname{Var}[y^{(l-1)}]$，由此解得 $\frac{1}{2} n_{\text{in}} \sigma^2 = 1 \implies \sigma = \sqrt{\frac{2}{n_{\text{in}}}}$。

> **注意**：上述方差系数是在特定深层 ReLU 网络假设下推导得到的；对于不同激活函数（如线性/Tanh 对应的 Xavier 初始化）或存在残差连接的结构，方差条件需要相应调整。

## 编程模型扩展内容（Additional Contents on Programming Model）

本节回顾后续课程与作业中将会用到的自动微分编程模型扩展机制。

### 融合算子与元组值（Fused Operator and Tuple Value）

到目前为止，Needle 中的每一个算子（`Op`）都只返回**单个输出张量**（`Tensor`）。然而在实际应用场景中，有时将多个输出打包在**单个（融合）算子**中一次性计算出来会更加高效（例如拆分张量、同时输出均值与方差的融合归一化算子，或同时计算多个标量偏移的融合内核）。

Needle 从底层设计上支持这一特性。为此，需要引入一种新的 `Value` 子类——**元组（Tuple）**。打开工作区左侧文件面板，检查代码库中的以下两处扩展：

- `autograd.py`：引入 `TensorTuple` 类（与 `Tensor` 并列继承自 `Value`）；
- `ops/ops_tuple.py`：定义 `TupleGetItemOp`（索引解包算子）与 `MakeTupleOp`（打包构建算子）。

下面演示调用多输出融合算子 `fused_add_scalars(x, 1, 2)`，并通过下标索引取出第 0 个输出张量：

```python
x = ndl.Tensor([1], dtype="float32")
```

```python
z = ndl.ops.fused_add_scalars(x, 1, 2)
```

```python
v0 = z[0]
```

```python
v0.op
```

检查 `v0.op` 的结果返回 `<needle.ops.ops_tuple.TupleGetItem>`。这表明 `z[0]` 并非直接断开计算图的普通 Python 列表索引，而是在自动微分计算图中插入了一个可微分的 `TupleGetItem` 算子节点，从而使多输出融合算子能够无缝接入既有的反向模式自动微分引擎。

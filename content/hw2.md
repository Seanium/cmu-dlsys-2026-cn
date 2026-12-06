本页完整翻译并整理了 CMU 10-414 / 10-714（Deep Learning Systems）**Homework 2（HW2）** 的官方作业说明笔记本（`hw2.ipynb`）及全部官方起始代码仓库文件。在 HW2 中，你将基于 HW1 构建的自动微分引擎，在 **Needle** 框架内从零实现完整的神经网络基础库，涵盖参数初始化（`init`）、数值稳定的对数算子（`ops_logarithmic`）、核心网络层与损失模块（`nn`）、现代优化器（`optim`）、数据增强与批加载器（`data`），并最终组装训练端到端的 **MLP ResNet**（`apps/mlp_resnet.py`）。

---

## 一、环境配置与前置说明（Setup & Question 0）

在本次作业中，你将在 Needle 框架内实现一个神经网络库。如果在 Google Colab 上运行，请先将副本保存到 Google Drive。

```python
# 作业环境初始化脚本（Google Colab）
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/
!mkdir -p 10714
%cd /content/drive/MyDrive/10714
!git clone https://github.com/dlsys10714/hw2.git
%cd /content/drive/MyDrive/10714/hw2

!pip3 install --upgrade --no-deps git+https://github.com/dlsys10714/mugrade.git
```

设置评分提交所需的变量：

```python
MY_API_KEY = "<FILL YOUR API KEY HERE>"
HW2_NAME = "hw2"
```

### Question 0：复用 HW1 代码与数据类型约定

本次作业构建在 Homework 1 之上：

1. **首先，将你在 Homework 1 中完成的 `python/needle/autograd.py` 和 `python/needle/ops/ops_mathematic.py` 复制到 Homework 2 目录下的对应路径。**
2. **重要提示（`dtype` 约定）**：张量（`Tensor`）的默认数据类型为 `float32`。若需修改数据类型，可通过 `Tensor` 构造函数的 `dtype` 参数指定（例如 `Tensor([1, 2, 3], dtype='float64')` 会创建 `float64` 张量）。**在本次作业中，请确保你创建的所有张量均使用 `float32` 数据类型，以避免与自动评分系统（autograder）出现精度或类型不匹配问题。**

```python
import sys
sys.path.append('./python')
sys.path.append('./apps')
```

---

## 二、Question 1：权重初始化方法（`init_initializers.py`）

在第一题中，你将在 `python/needle/init/init_initializers.py` 中实现几种常用的神经网络权重初始化方法。请遵循 `python/needle/init/init_basic.py` 中已有初始化函数的设计方式（调用其中的 `init.rand` 或 `init.randn` 等基础函数）来实现以下接口。在所有情形下，这些函数均应返回形状为 `(fan_in, fan_out)` 的二维张量（其他维度的权重可通过后续 `reshape` 扩展得到）。

### 1.1 Xavier Uniform

`xavier_uniform(fan_in, fan_out, gain=1.0, **kwargs)`

按照论文 *Understanding the difficulty of training deep feedforward neural networks*（Glorot & Bengio, 2010）所述方法，使用均匀分布填充张量。返回张量的元素采样自均匀分布 $\mathcal{U}(-a, a)$，其中：

$$
a = \text{gain} \times \sqrt{\frac{6}{\text{fan\_in} + \text{fan\_out}}}
$$

请将其余 `**kwargs` 参数原样透传给底层 `init` 随机采样调用。

- **参数说明**：
  - `fan_in`：输入维度大小
  - `fan_out`：输出维度大小
  - `gain`：可选缩放因子（默认 `1.0`）

### 1.2 Xavier Normal

`xavier_normal(fan_in, fan_out, gain=1.0, **kwargs)`

按照 Glorot & Bengio (2010) 所述方法，使用正态分布填充张量。返回张量的元素采样自正态分布 $\mathcal{N}(0, \text{std}^2)$，其中：

$$
\mathrm{std} = \mathrm{gain} \times \sqrt{\frac{2}{\mathrm{fan}_{in} + \mathrm{fan}_{out}}}
$$

- **参数说明**：
  - `fan_in`：输入维度大小
  - `fan_out`：输出维度大小
  - `gain`：可选缩放因子（默认 `1.0`）

### 1.3 Kaiming Uniform

`kaiming_uniform(fan_in, fan_out, nonlinearity="relu", **kwargs)`

按照论文 *Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification*（He et al., 2015）所述方法，使用均匀分布填充张量。返回张量的元素采样自均匀分布 $\mathcal{U}(-\text{bound}, \text{bound})$，其中：

$$
\mathrm{bound} = \mathrm{gain} \times \sqrt{\frac{3}{\mathrm{fan}_{in}}}
$$

对于 ReLU 激活函数，采用推荐增益值：$\text{gain} = \sqrt{2}$。

- **参数说明**：
  - `fan_in`：输入维度大小
  - `fan_out`：输出维度大小
  - `nonlinearity`：非线性激活函数类型（当前仅支持 `"relu"`）

### 1.4 Kaiming Normal

`kaiming_normal(fan_in, fan_out, nonlinearity="relu", **kwargs)`

按照 He et al. (2015) 所述方法，使用正态分布填充张量。返回张量的元素采样自正态分布 $\mathcal{N}(0, \text{std}^2)$，其中：

$$
\mathrm{std} = \frac{\mathrm{gain}}{\sqrt{\mathrm{fan}_{in}}}
$$

对于 ReLU 激活函数，采用推荐增益值：$\text{gain} = \sqrt{2}$。

- **参数说明**：
  - `fan_in`：输入维度大小
  - `fan_out`：输出维度大小
  - `nonlinearity`：非线性激活函数类型（当前仅支持 `"relu"`）

### 1.5 本地测试与提交命令

```python
!python3 -m pytest -v -k "test_init"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "init"
```

---

## 三、Question 2：核心算子与神经网络模块（`ops_logarithmic.py` 与 `nn_basic.py`）

在第二题中，你将在 `python/needle/nn/nn_basic.py` 中实现一系列神经网络模块（在构造函数中完成参数初始化，并实现 `forward` 方法），并在 `python/needle/ops/ops_logarithmic.py` 中实现数值稳定的对数算子。**注意**：请务必调用你在 Question 1 中实现的 `init` 函数来初始化模块参数，并且不要遗漏传递 `dtype` 与 `device` 参数。

### 2.1 Linear

`needle.nn.Linear(in_features, out_features, bias=True, device=None, dtype="float32")`

对输入数据施加线性变换：$y = x A^T + b$（注：在 Needle 的存储约定中，权重 `weight` 的形状为 `(in_features, out_features)`，因此前向计算对应矩阵乘法 `X @ self.weight + bias`）。输入形状为 $(N, H_{\text{in}})$（其中 $H_{\text{in}} = \text{in\_features}$），输出形状为 $(N, H_{\text{out}})$（其中 $H_{\text{out}} = \text{out\_features}$）。

- **显式广播要求**：请务必将偏置项 `bias` 显式广播至目标形状——**Needle 不支持隐式广播（implicit broadcasting）**。
- **参数初始化顺序要求**：**对于包括本层在内的所有网络层，必须先初始化 `weight` 张量，再初始化 `bias` 张量，并且仅使用 `init` 模块中的函数初始化所有 `Parameter`**。这一顺序约定是因为 `mugrade` 测试用例在生成参考答案时依赖固定的随机数序列（先生成权重、再生成偏置）；虽然先初始化偏置在算法上等价，但为通过自动化评分测试，必须严格遵循“权重优先”的初始化顺序。

- **参数说明**：
  - `in_features`：每个输入样本的特征维数
  - `out_features`：每个输出样本的特征维数
  - `bias`：若为 `False`，则该层不包含可学习的加性偏置项
- **可学习变量**：
  - `weight`：形状为 `(in_features, out_features)` 的可学习权重，使用 **Kaiming Uniform** 初始化，且 `fan_in = in_features`
  - `bias`：形状为 `(out_features,)` 的可学习偏置，使用 **Kaiming Uniform** 初始化，且 **`fan_in = out_features`**（注意由于尺寸不同，此处 `fan_in` 取 `out_features` 而非 `in_features`）
- **重要提醒**：请确保将所有需要优化的变量（如 `weight`、`bias`）封装在 **`Parameter` 类**中，以便后续优化器能够通过 `model.parameters()` 发现并更新它们（可阅读 `python/needle/nn/nn_basic.py` 中的 `class Parameter` 与 `_unpack_params` 了解机制）。

```python
!python3 -m pytest -v -k "test_nn_linear"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "nn_linear"
```

### 2.2 ReLU

`needle.nn.ReLU()`

对输入张量逐元素施加修正线性单元（Rectified Linear Unit）：

$$
\text{ReLU}(x) = \max(0, x)
$$

如果你在 HW1 中曾尝试用 ReLU 自身（例如 $\text{ReLU}(x)/x$）表达其反向传播，请注意该写法在 $x = 0$ 处数值不稳定，后续必然导致 `NaN` 问题。应当直接将 ReLU 的导数写为指示函数 $I\{x > 0\}$，并在本次作业中约定 $x = 0$ 处的次导数（subderivative）取值为 `0`。

```python
!python3 -m pytest -v -k "test_nn_relu"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "nn_relu"
```

### 2.3 Sequential

`needle.nn.Sequential(*modules)`

按传入构造函数的顺序依次将一系列子模块作用于输入，并返回最后一个模块的输出。所有子模块存储在 `.modules` 属性中；**请勿**重定义 `__getitem__` 等魔术方法，以免与测试代码冲突。

- **参数说明**：
  - `*modules`：任意数量的 `needle.nn.Module` 实例

```python
!python3 -m pytest -v -k "test_nn_sequential"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "nn_sequential"
```

### 2.4 LogSumExp

`needle.ops.LogSumExp(axes)`（位于 `python/needle/ops/ops_logarithmic.py`）

通过减去最大值来对输入执行数值稳定的 Log-Sum-Exp 归约运算：

$$
\text{LogSumExp}(z) = \log \left(\sum_{i} \exp (z_i - \max z)\right) + \max z
$$

- **参数说明**：
  - `axes`：执行求和与取最大值的轴元组（或 `None` 表示对全部轴归约），遵循与 `needle.ops.Summation()` 相同的语义约定。

- **为什么采用此形式？数值稳定性分析**：
  - **朴素定义**：最直接的写法是 $\log\left(\sum_i \exp(z_i)\right)$。
  - **数值隐患**：
    - 当某个 $z_i$ 很大（例如 $1000$）时，$\exp(z_i)$ 会上溢（overflow）为 $+\infty$；
    - 当所有 $z_i$ 都很小（例如 $-1000$）时，$\exp(z_i)$ 会下溢（underflow）为 $0$，导致 $\log(0) = -\infty$。
  - **稳定性修正**：提出最大值 $M = \max(z)$：
    $$
    \log \left(\sum_i \exp(z_i)\right) = \log \left(\exp(M)\sum_i \exp(z_i - M)\right) = M + \log \left(\sum_i \exp(z_i - M)\right)
    $$
    此时所有指数项均满足 $z_i - M \le 0$，故 $\exp(z_i - M) \le \exp(0) = 1$，彻底杜绝上溢，且至少存在一项等于 $1$，保证了求和结果 $\ge 1$，从而避免 $\log(0)$。
  - **关于局部下溢**：若个别项的 $z_i - M$ 极负（如 $-1000$），其指数下溢为 $0$，但由于该项相对最大值 $M$ 贡献微乎其微，不影响总和精度。
  - 延伸参考：[Gradients of Softmax and LogSumExp](https://indii.org/blog/gradients-of-softmax-and-logsumexp/)。

```python
!python3 -m pytest -v -k "test_op_logsumexp"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "op_logsumexp"
```

### 2.5 LogSoftmax

`needle.ops.LogSoftmax()`（位于 `python/needle/ops/ops_logarithmic.py`）

通过减去最大值对输入执行数值稳定的 LogSoftmax 运算。在本题中，可以假设输入 `NDArray` 是二维张量，且沿 `axis=1` 执行 Softmax：

$$
\text{LogSoftmax}(z) = \log \left(\frac{\exp(z_i - \max z)}{\sum_{j}\exp(z_j - \max z)}\right) = z - \text{LogSumExp}(z)
$$

```python
!python3 -m pytest -v -k "test_op_logsoftmax"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "op_logsoftmax"
```

### 2.6 SoftmaxLoss

`needle.nn.SoftmaxLoss()`（位于 `python/needle/nn/nn_basic.py`）

计算 Softmax 交叉熵损失（与 HW1 定义一致），输入为 logits 张量 `logits` 以及真实类别标签张量 `y`（整数类别索引列表，**非** one-hot 编码），返回整个 mini-batch 上的平均损失。现在可以直接调用 `init.one_hot` 生成独热编码，并**必须使用刚刚实现的数值稳定 `logsumexp` 算子**：

$$
\ell_\text{softmax}(z, y) = \log \sum_{i=1}^k \exp(z_i) - z_y
$$

```python
!python3 -m pytest -v -k "test_nn_softmax_loss"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "nn_softmax_loss"
```

### 2.7 LayerNorm1d

`needle.nn.LayerNorm1d(dim, eps=1e-5, device=None, dtype="float32")`

按照论文 *Layer Normalization*（Ba et al., 2016）对小批量输入施加层归一化：

$$
y = w \circ \frac{x_i - \mathbf{E}[x]}{\left(\mathbf{Var}[x] + \epsilon\right)^{1/2}} + b
$$

其中 $\mathbf{E}[x]$ 表示沿特征维度的经验均值，$\mathbf{Var}[x]$ 表示经验方差（采用**有偏估计**，即除以特征数 $D$ 而非 $D - 1$），$w$ 与 $b$ 分别为可学习的逐特征缩放权重与偏置。可假设本层输入为二维张量，第 0 维为 batch 维、第 1 维为特征维，应用 $w$ 和 $b$ 前需显式广播。

- **参数说明**：
  - `dim`：通道/特征维数
  - `eps`：加在分母方差上的数值稳定项（默认 `1e-5`）
- **可学习变量**：
  - `weight`：长度为 `dim` 的可学习权重，初始化为全 `1`
  - `bias`：长度为 `dim` 的可学习偏置，初始化为全 `0`

```python
!python3 -m pytest -v -k "test_nn_layernorm"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "nn_layernorm"
```

### 2.8 Flatten

`needle.nn.Flatten()`

接收形状为 `(B, X_0, X_1, ...)` 的张量，将除第 0 维（batch 维）以外的所有维度展平，输出形状为 `(B, X_0 * X_1 * ...)`。

```python
!python3 -m pytest -v -k "test_nn_flatten"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "nn_flatten"
```

### 2.9 BatchNorm1d

`needle.nn.BatchNorm1d(dim, eps=1e-5, momentum=0.1, device=None, dtype="float32")`

按照论文 *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*（Ioffe & Szegedy, 2015）对小批量输入施加批归一化：

$$
y = w \circ \frac{x_i - \mathbf{E}[x]}{\left(\mathbf{Var}[x] + \epsilon\right)^{1/2}} + b
$$

这里的均值和方差是在 **batch 维度（`axis=0`）** 上统计的。同时，该层为每个特征维护移动平均统计量 $\hat{\mu}, \hat{\sigma}^2$，在评估（测试）阶段（即调用 `model.eval()` 使 `self.training == False` 时）使用滑动估计值代替当前批次的统计量进行归一化（并乘以 $w$ 加上 $b$）：

$$
\hat{x}_{\text{norm}} = \frac{x - \hat{\mu}}{\left(\hat{\sigma}^2 + \epsilon\right)^{1/2}}, \qquad y = w \circ \hat{x}_{\text{norm}} + b
$$

滑动平均统计量的更新公式为：

$$
\hat{x}_{\text{new}} = (1 - m)\hat{x}_{\text{old}} + m x_{\text{observed}}
$$

其中 $m$ 为 `momentum`。

- **参数说明**：
  - `dim`：输入特征维数
  - `eps`：分母数值稳定项（默认 `1e-5`）
  - `momentum`：滑动均值与滑动方差的更新动量（默认 `0.1`）
- **模块变量**：
  - `weight`：长度为 `dim` 的可学习权重（`Parameter`），初始化为全 `1`
  - `bias`：长度为 `dim` 的可学习偏置（`Parameter`），初始化为全 `0`
  - `running_mean`：评估阶段使用的滑动均值（普通 `Tensor`，非 `Parameter`），初始化为全 `0`
  - `running_var`：评估阶段使用的滑动（有偏）方差（普通 `Tensor`，非 `Parameter`），初始化为全 `1`
- **注**：为简化实现，Needle 在评估阶段采用**有偏方差**的滑动平均（而 PyTorch 在追踪 `running_var` 时采用无偏方差）。

```python
!python3 -m pytest -v -k "test_nn_batchnorm"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "nn_batchnorm"
```

### 2.10 Dropout

`needle.nn.Dropout(p=0.5)`

在训练阶段，按伯努利分布以概率 `p` 将输入张量的元素随机置零，以防止神经元协同适应并起到正则化作用（Hinton et al., 2012）；在评估阶段（`self.training == False`），该模块直接作为恒等映射返回原输入。

$$
\hat{z}_{i+1} = \sigma_i(W_i^T z_i + b_i), \qquad
(z_{i+1})_j =
\begin{cases}
(\hat{z}_{i+1})_j / (1 - p), & \text{以概率 } 1 - p \\
0, & \text{以概率 } p
\end{cases}
$$

除以 $1 - p$（Inverted Dropout）保证了训练阶段激活值的数学期望与评估阶段一致：

$$
\mathbb{E}\big[\operatorname{Dropout}((\hat{z}_{i+1})_j)\big]
= (1 - p)\,\frac{(\hat{z}_{i+1})_j}{1 - p} + p \cdot 0
= (\hat{z}_{i+1})_j
$$

- **重要提醒**：当 `self.training == False` 时，禁止丢弃任何激活值。`python/needle/init/init_basic.py` 中的工具函数（如 `init.randb`）可用于实现掩码生成。
- **参数说明**：
  - `p`：元素被置零的概率（默认 `0.5`）

```python
!python3 -m pytest -v -k "test_nn_dropout"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "nn_dropout"
```

### 2.11 Residual

`needle.nn.Residual(fn: Module)`

对给定子模块 $\mathcal{F}$ 和输入张量 $x$ 施加残差/跳跃连接，返回 $\mathcal{F}(x) + x$。

- **参数说明**：
  - `fn`：`needle.nn.Module` 类型的子模块

```python
!python3 -m pytest -v -k "test_nn_residual"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "nn_residual"
```

---

## 四、Question 3：优化器（`python/needle/optim.py`）

在 `python/needle/optim.py` 中实现以下优化器的 `step()` 方法。请确保优化器**不会就地（in-place）修改任何张量的梯度 `p.grad`**。

测试套件中包含内存检查用例（名称含 `memory_check`），用于检测是否因未正确使用 `.data` 或 `.detach()` 而在训练步之间不断累积越来越庞大的计算图（不仅限于优化器，也涵盖前面实现的网络模块如 `BatchNorm1d`）。

### 3.1 SGD

`needle.optim.SGD(params, lr=0.01, momentum=0.0, weight_decay=0.0)`

实现带动量（下式记为 $\beta$）和 L2 权重衰减的随机梯度下降：

$$
\begin{aligned}
u_{t+1} &= \beta u_t + (1 - \beta)\,\nabla_\theta f(\theta_t) \\
\theta_{t+1} &= \theta_t - \alpha u_{t+1}
\end{aligned}
$$

（当 `weight_decay` $\lambda > 0$ 时，带 L2 正则项的目标梯度为 $\nabla_\theta f(\theta_t) + \lambda \theta_t$。）

- **参数说明**：
  - `params`：待优化的 `needle.nn.Parameter` 可迭代对象
  - `lr`（`float`）：学习率 $\alpha$
  - `momentum`（`float`）：动量系数 $\beta$
  - `weight_decay`（`float`）：L2 权重衰减系数
- 本次作业中可跳过 `clip_grad_norm` 的实现。

```python
!python3 -m pytest -v -k "test_optim_sgd"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "optim_sgd"
```

### 3.2 Adam

`needle.optim.Adam(params, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0)`

实现论文 *Adam: A Method for Stochastic Optimization*（Kingma & Ba, 2014）提出的 Adam 优化算法：

$$
\begin{aligned}
u_{t+1} &= \beta_1 u_t + (1 - \beta_1)\,\nabla_\theta f(\theta_t) \\
v_{t+1} &= \beta_2 v_t + (1 - \beta_2)\,(\nabla_\theta f(\theta_t))^2 \\
\hat{u}_{t+1} &= u_{t+1} / (1 - \beta_1^t) \quad \text{（偏差修正）} \\
\hat{v}_{t+1} &= v_{t+1} / (1 - \beta_2^t) \quad \text{（偏差修正）} \\
\theta_{t+1} &= \theta_t - \alpha\,\hat{u}_{t+1} / (\hat{v}_{t+1}^{1/2} + \epsilon)
\end{aligned}
$$

- **重要提醒**：务必正确实现时间步递增与偏差修正（bias correction），并在状态更新和参数更新中使用 `.data` 或 `.detach()` 避免显存/内存泄漏。
- **参数说明**：
  - `params`：待优化的 `needle.nn.Parameter` 可迭代对象
  - `lr`（`float`）：学习率 $\alpha$
  - `beta1`（`float`）：梯度一阶矩指数滑动平均系数
  - `beta2`（`float`）：梯度二阶矩（平方）指数滑动平均系数
  - `eps`（`float`）：分母数值稳定项
  - `weight_decay`（`float`）：L2 权重衰减系数

```python
!python3 -m pytest -v -k "test_optim_adam"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "optim_adam"
```

---

## 五、Question 4：数据变换、数据集与批加载器（`python/needle/data/`）

在本题中，你将在 `python/needle/data/` 目录下实现两大核心数据原语 `Dataset` 与 `DataLoader`，以及图像数据增强变换。`Dataset` 负责存储样本与标签并提供单样本访问，`DataLoader` 则将 `Dataset` 封装为支持分批（batching）、打乱（shuffling）和按 epoch 迭代的迭代器。

### 4.1 图像数据变换（`needle/data/data_transforms.py`）

- **`RandomFlipHorizontal(p=0.5)`**：以概率 `p` 对形状为 `H x W x C` 的图像执行水平翻转。
  - `p`（`float`）：水平翻转的概率。
- **`RandomCrop(padding=3)`**：先对 `H x W x C` 图像的四边各执行 `padding` 宽度的零填充，再在随机偏移位置裁剪回原始尺寸 `(H, W, C)`。
  - `padding`（`int`）：图像四条边的零填充像素宽度。

```python
!python3 -m pytest -v -k "flip_horizontal"
!python3 -m pytest -v -k "random_crop"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "flip_horizontal"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "random_crop"
```

### 4.2 Dataset 与 MNISTDataset（`needle/data/datasets/mnist_dataset.py`）

每个 `Dataset` 子类必须实现三个方法：`__init__`、`__len__` 和 `__getitem__`：

- `__init__`：加载图像、标签并保存 `transforms` 列表；
- `__len__`：返回数据集中的样本总数；
- `__getitem__`：按给定索引 `index` 取出样本，**若配置了 `transforms` 则对图像应用变换**，返回 NumPy 数组形式的图像与标签（后续在 `DataLoader` 中转换为 Needle `Tensor`）。数组形状遵循 `(样本数, 特征维1, 特征维2, ...)` 约定（单张 MNIST 图像形状为 `(28, 28, 1)`，切片时为 `(N, 28, 28, 1)`）。

可复用 HW0/HW1 中的 `parse_mnist` 解析逻辑来实现 `MNISTDataset(image_filename, label_filename, transforms)`。

- **参数说明**：
  - `image_filename`：MNIST 图像 gzip 文件路径
  - `label_filename`：MNIST 标签 gzip 文件路径
  - `transforms`：可选的图像变换函数列表

```python
!python3 -m pytest -v -k "test_mnist_dataset"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "mnist_dataset"
```

### 4.3 DataLoader（`needle/data/data_basic.py`）

`needle.data.DataLoader(dataset: Dataset, batch_size: Optional[int] = 1, shuffle: bool = False)`

在 `needle/data/data_basic.py` 中，`DataLoader` 将数据集组装为适合 SGD 训练的 mini-batch 迭代器。你需要实现 `__iter__()` 与 `__next__()` 方法：

- `__iter__()`：在每个新 epoch 开始遍历 `DataLoader` 时调用（若 `shuffle=True`，需在此处重新打乱样本顺序）；
- `__next__()`：每次调用返回下一个 mini-batch（`Tensor` 列表），直到该 epoch 结束时抛出 `StopIteration`。注意 `__next__()` 维护迭代游标状态，并非纯函数。

- **参数说明**：
  - `dataset`（`needle.data.Dataset`）：底层数据集对象
  - `batch_size`（`int`）：每个批次的样本数量
  - `shuffle`（`bool`）：设为 `True` 时在**每个 epoch 开始时**重新打乱数据顺序，默认 `False`

```python
!python3 -m pytest -v -k "test_dataloader"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "dataloader"
```

---

## 六、Question 5：构建并训练 MLP ResNet（`apps/mlp_resnet.py`）

完成上述神经网络库的所有核心组件后，本节将在 `apps/mlp_resnet.py` 中搭建并训练一个 **MLP ResNet** 模型。

### 5.1 ResidualBlock

`ResidualBlock(dim, hidden_dim, norm=nn.BatchNorm1d, drop_prob=0.1)`

实现如下所示的残差块结构：

![ResidualBlock 结构图：主分支依次经过 Linear -> Norm -> ReLU -> Dropout -> Linear -> Norm，与输入 x 残差相加后再通过 ReLU 输出](/assets/images/hw2_residualblock.png)

其中第一个线性层为 `in_features=dim, out_features=hidden_dim`，第二个线性层为 `in_features=hidden_dim, out_features=dim`，最终以 `nn.Module` 类型返回整个残差块。

- **参数说明**：
  - `dim`（`int`）：输入/输出特征维度
  - `hidden_dim`（`int`）：内部隐藏层维度
  - `norm`（`nn.Module` 类）：归一化层类型（如 `nn.BatchNorm1d` 或 `nn.LayerNorm1d`）
  - `drop_prob`（`float`）：Dropout 丢弃概率

### 5.2 MLPResNet

`MLPResNet(dim, hidden_dim=100, num_blocks=3, num_classes=10, norm=nn.BatchNorm1d, drop_prob=0.1)`

实现如下所示的 MLP ResNet 整体架构：

![MLPResNet 整体架构图：依次经过输入 Linear -> ReLU -> num_blocks 个串联 ResidualBlock -> 分类输出 Linear](/assets/images/hw2_mlp_resnet.png)

其中首层线性层为 `in_features=dim, out_features=hidden_dim`，每个 `ResidualBlock` 的参数为 `dim=hidden_dim, hidden_dim=hidden_dim // 2`，最终输出层映射到 `num_classes` 维，返回 `nn.Module` 实例。

- **参数说明**：
  - `dim`（`int`）：输入特征维度
  - `hidden_dim`（`int`）：隐藏层维度（默认 `100`）
  - `num_blocks`（`int`）：残差块个数（默认 `3`）
  - `num_classes`（`int`）：分类类别数（默认 `10`）
  - `norm`（`nn.Module` 类）：归一化层类型（默认 `nn.BatchNorm1d`）
  - `drop_prob`（`float`）：Dropout 概率（默认 `0.1`）
- **注意**：各子模块的初始化顺序必须与 ResNet 的前向执行顺序严格一致（以确保随机数消耗顺序与测试基准对齐）。

### 5.3 Epoch

`epoch(dataloader, model, opt=None)`

执行一整轮（one epoch）的训练或评估，遍历整个数据集一次，返回全部样本上的**平均错误率（`float`）**与**平均损失（`float`）**。

- 若传入 `opt`（非 `None`），在函数起始处调用 `model.train()` 切换为训练模式并执行前向、反向与参数更新；
- 若 `opt` 为 `None`，调用 `model.eval()` 切换为评估模式，仅前向推理不更新参数。
- 请务必调用 `.train()` 和 `.eval()`，不要手动直接修改 `training` 属性。

### 5.4 Train MNIST

`train_mnist(batch_size=100, epochs=10, optimizer=ndl.optim.Adam, lr=0.001, weight_decay=0.001, hidden_dim=100, data_dir="data")`

初始化 MNIST 训练数据加载器（`shuffle=True`）和测试数据加载器，实例化 `MLPResNet(784, hidden_dim=hidden_dim)`，使用指定优化器与 `SoftmaxLoss` 训练 `epochs` 轮，返回最后一轮的 `(train_err, train_loss, test_err, test_loss)` 四元组。

```python
!python3 -m pytest -v -k "test_mlp"
!python3 -m mugrade submit "$MY_API_KEY" "$HW2_NAME" -k "mlp_resnet"
```

课程鼓励在通过测试后利用 `mlp_resnet.py` 开展探索实验：例如对比不同的线性层初始化策略、调大 `drop_prob`，或通过 `Dataset` 的 `transforms=` 参数加入 `RandomCrop` 等图像增强手段观察泛化误差变化。

---

## 七、HW2 官方起始代码全清单

以下原样保留 HW2 官方仓库中的全部关键起始代码文件（标注完整路径与待实现区域）。

### 文件：`python/needle/__init__.py`

```python
from . import ops
from .ops import *
from .autograd import Tensor, cpu, all_devices

from . import init
from .init import ones, zeros, zeros_like, ones_like

from . import data
from . import nn
from . import optim
```

### 文件：`python/needle/init/__init__.py`

```python
from .init_basic import *

from .init_initializers import *
```

### 文件：`python/needle/init/init_basic.py`

```python
import math
import needle as ndl


def rand(*shape, low=0.0, high=1.0, device=None, dtype="float32", requires_grad=False):
    """Generate random numbers uniform between low and high"""
    device = ndl.cpu() if device is None else device
    array = device.rand(*shape) * (high - low) + low
    return ndl.Tensor(array, device=device, dtype=dtype, requires_grad=requires_grad)


def randn(*shape, mean=0.0, std=1.0, device=None, dtype="float32", requires_grad=False):
    """Generate random normal with specified mean and std deviation"""
    device = ndl.cpu() if device is None else device
    array = device.randn(*shape) * std + mean
    return ndl.Tensor(array, device=device, dtype=dtype, requires_grad=requires_grad)


def constant(*shape, c=1.0, device=None, dtype="float32", requires_grad=False):
    """Generate constant Tensor"""
    device = ndl.cpu() if device is None else device
    array = device.ones(*shape, dtype=dtype) * c  # note: can change dtype
    return ndl.Tensor(array, device=device, dtype=dtype, requires_grad=requires_grad)


def ones(*shape, device=None, dtype="float32", requires_grad=False):
    """Generate all-ones Tensor"""
    return constant(
        *shape, c=1.0, device=device, dtype=dtype, requires_grad=requires_grad
    )


def zeros(*shape, device=None, dtype="float32", requires_grad=False):
    """Generate all-zeros Tensor"""
    return constant(
        *shape, c=0.0, device=device, dtype=dtype, requires_grad=requires_grad
    )


def randb(*shape, p=0.5, device=None, dtype="bool", requires_grad=False):
    """Generate binary random Tensor"""
    device = ndl.cpu() if device is None else device
    array = device.rand(*shape) <= p
    return ndl.Tensor(array, device=device, dtype=dtype, requires_grad=requires_grad)


def one_hot(n, i, device=None, dtype="float32", requires_grad=False):
    """Generate one-hot encoding Tensor"""
    device = ndl.cpu() if device is None else device
    return ndl.Tensor(
        device.one_hot(n, i.numpy().astype("int32"), dtype=dtype),
        device=device,
        requires_grad=requires_grad,
    )


def zeros_like(array, *, device=None, requires_grad=False):
    device = device if device else array.device
    return zeros(
        *array.shape, dtype=array.dtype, device=device, requires_grad=requires_grad
    )


def ones_like(array, *, device=None, requires_grad=False):
    device = device if device else array.device
    return ones(
        *array.shape, dtype=array.dtype, device=device, requires_grad=requires_grad
    )
```

### 文件：`python/needle/init/init_initializers.py`

```python
import math
from .init_basic import *
from typing import Any


def xavier_uniform(fan_in: int, fan_out: int, gain: float = 1.0, **kwargs: Any) -> "Tensor":
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def xavier_normal(fan_in: int, fan_out: int, gain: float = 1.0, **kwargs: Any) -> "Tensor":
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def kaiming_uniform(fan_in: int, fan_out: int, nonlinearity: str = "relu", **kwargs: Any) -> "Tensor":
    assert nonlinearity == "relu", "Only relu supported currently"
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def kaiming_normal(fan_in: int, fan_out: int, nonlinearity: str = "relu", **kwargs: Any) -> "Tensor":
    assert nonlinearity == "relu", "Only relu supported currently"
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION
```

### 文件：`python/needle/ops/__init__.py`

```python
from .ops_mathematic import *

from .ops_logarithmic import *
from .ops_tuple import *
```

### 文件：`python/needle/ops/ops_logarithmic.py`

```python
from typing import Optional, Any, Union
from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp

from .ops_mathematic import *

import numpy as array_api


class LogSoftmax(TensorOp):
    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def logsoftmax(a: Tensor) -> Tensor:
    return LogSoftmax()(a)


class LogSumExp(TensorOp):
    def __init__(self, axes: Optional[tuple] = None) -> None:
        self.axes = axes

    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def logsumexp(a: Tensor, axes: Optional[tuple] = None) -> Tensor:
    return LogSumExp(axes=axes)(a)
```

### 文件：`python/needle/nn/__init__.py`

```python
from .nn_basic import *
```

### 文件：`python/needle/nn/nn_basic.py`

```python
"""The module.
"""
from typing import Any
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np


class Parameter(Tensor):
    """A special kind of tensor that represents parameters."""


def _unpack_params(value: object) -> list[Tensor]:
    if isinstance(value, Parameter):
        return [value]
    elif isinstance(value, Module):
        return value.parameters()
    elif isinstance(value, dict):
        params = []
        for k, v in value.items():
            params += _unpack_params(v)
        return params
    elif isinstance(value, (list, tuple)):
        params = []
        for v in value:
            params += _unpack_params(v)
        return params
    else:
        return []


def _child_modules(value: object) -> list["Module"]:
    if isinstance(value, Module):
        modules = [value]
        modules.extend(_child_modules(value.__dict__))
        return modules
    if isinstance(value, dict):
        modules = []
        for k, v in value.items():
            modules += _child_modules(v)
        return modules
    elif isinstance(value, (list, tuple)):
        modules = []
        for v in value:
            modules += _child_modules(v)
        return modules
    else:
        return []


class Module:
    def __init__(self) -> None:
        self.training = True

    def parameters(self) -> list[Tensor]:
        """Return the list of parameters in the module."""
        return _unpack_params(self.__dict__)

    def _children(self) -> list["Module"]:
        return _child_modules(self.__dict__)

    def eval(self) -> None:
        self.training = False
        for m in self._children():
            m.training = False

    def train(self) -> None:
        self.training = True
        for m in self._children():
            m.training = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class Identity(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, device: Any | None = None, dtype: str = "float32") -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def forward(self, X: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class Flatten(Module):
    def forward(self, X: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class Sequential(Module):
    def __init__(self, *modules: Module) -> None:
        super().__init__()
        self.modules = modules

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class SoftmaxLoss(Module):
    def forward(self, logits: Tensor, y: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class BatchNorm1d(Module):
    def __init__(self, dim: int, eps: float = 1e-5, momentum: float = 0.1, device: Any | None = None, dtype: str = "float32") -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.momentum = momentum
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class LayerNorm1d(Module):
    def __init__(self, dim: int, eps: float = 1e-5, device: Any | None = None, dtype: str = "float32") -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class Dropout(Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class Residual(Module):
    def __init__(self, fn: Module) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION
```

### 文件：`python/needle/optim.py`

```python
"""Optimization module"""
import needle as ndl
import numpy as np


class Optimizer:
    def __init__(self, params):
        self.params = params

    def step(self):
        raise NotImplementedError()

    def reset_grad(self):
        for p in self.params:
            p.grad = None


class SGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.u = {}
        self.weight_decay = weight_decay

    def step(self):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def clip_grad_norm(self, max_norm=0.25):
        """
        Clips gradient norm of parameters.
        Note: This does not need to be implemented for HW2 and can be skipped.
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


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
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION
```

### 文件：`python/needle/data/__init__.py`

```python
from .data_basic import *
from .data_transforms import *
from .datasets import *
```

### 文件：`python/needle/data/data_basic.py`

```python
import numpy as np
from ..autograd import Tensor

from typing import Iterator, Optional, List, Sized, Union, Iterable, Any


class Dataset:
    r"""An abstract class representing a `Dataset`.

    All subclasses should overwrite :meth:`__getitem__`, supporting fetching a
    data sample for a given key. Subclasses must also overwrite
    :meth:`__len__`, which is expected to return the size of the dataset.
    """

    def __init__(self, transforms: Optional[List] = None):
        self.transforms = transforms

    def __getitem__(self, index) -> object:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def apply_transforms(self, x):
        if self.transforms is not None:
            # apply the transforms
            for tform in self.transforms:
                x = tform(x)
        return x


class DataLoader:
    r"""
    Data loader. Combines a dataset and a sampler, and provides an iterable over
    the given dataset.
    Args:
        dataset (Dataset): dataset from which to load the data.
        batch_size (int, optional): how many samples per batch to load
            (default: ``1``).
        shuffle (bool, optional): set to ``True`` to have the data reshuffled
            at every epoch (default: ``False``).
     """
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
            self.ordering = np.array_split(np.arange(len(dataset)),
                                           range(batch_size, len(dataset), batch_size))

    def __iter__(self):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION
        return self

    def __next__(self):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION
```

### 文件：`python/needle/data/data_transforms.py`

```python
import numpy as np


class Transform:
    def __call__(self, x):
        raise NotImplementedError


class RandomFlipHorizontal(Transform):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        """
        Horizonally flip an image, specified as an H x W x C NDArray.
        Args:
            img: H x W x C NDArray of an image
        Returns:
            H x W x C NDArray corresponding to image flipped with probability self.p
        Note: use the provided code to provide randomness, for easier testing
        """
        flip_img = np.random.rand() < self.p
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class RandomCrop(Transform):
    def __init__(self, padding=3):
        self.padding = padding

    def __call__(self, img):
        """ Zero pad and then randomly crop an image.
        Args:
             img: H x W x C NDArray of an image
        Return
            H x W x C NDArray of cliped image
        Note: generate the image shifted by shift_x, shift_y specified below
        """
        shift_x, shift_y = np.random.randint(low=-self.padding, high=self.padding+1, size=2)
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION
```

### 文件：`python/needle/data/datasets/__init__.py`

```python
from .mnist_dataset import *
from .ndarray_dataset import *
```

### 文件：`python/needle/data/datasets/mnist_dataset.py`

```python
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
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def __getitem__(self, index) -> object:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def __len__(self) -> int:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION
```

### 文件：`python/needle/data/datasets/ndarray_dataset.py`

```python
from ..data_basic import Dataset


class NDArrayDataset(Dataset):
    def __init__(self, *arrays):
        self.arrays = arrays

    def __len__(self) -> int:
        return self.arrays[0].shape[0]

    def __getitem__(self, i) -> object:
        return tuple([a[i] for a in self.arrays])
```

### 文件：`apps/mlp_resnet.py`

```python
import sys

sys.path.append("../python")
import needle as ndl
import needle.nn as nn
import numpy as np
import time
import os

np.random.seed(0)
# MY_DEVICE = ndl.backend_selection.cuda()


def ResidualBlock(dim, hidden_dim, norm=nn.BatchNorm1d, drop_prob=0.1):
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def MLPResNet(
    dim,
    hidden_dim=100,
    num_blocks=3,
    num_classes=10,
    norm=nn.BatchNorm1d,
    drop_prob=0.1,
):
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def epoch(dataloader, model, opt=None):
    np.random.seed(4)
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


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
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


if __name__ == "__main__":
    train_mnist(data_dir="../data")
```

### 文件：`python/needle/backend_numpy.py`

```python
"""This file defies specific implementations of devices when using numpy as NDArray backend.
"""
import numpy


class Device:
    """Baseclass of all device"""


class CPUDevice(Device):
    """Represents data that sits in CPU"""

    def __repr__(self):
        return "needle.cpu()"

    def __hash__(self):
        return self.__repr__().__hash__()

    def __eq__(self, other):
        return isinstance(other, CPUDevice)

    def enabled(self):
        return True

    def zeros(self, *shape, dtype="float32"):
        return numpy.zeros(shape, dtype=dtype)

    def ones(self, *shape, dtype="float32"):
        return numpy.ones(shape, dtype=dtype)

    def randn(self, *shape):
        # note: numpy doesn't support types within standard random routines, and
        # .astype("float32") does work if we're generating a singleton
        return numpy.random.randn(*shape)

    def rand(self, *shape):
        # note: numpy doesn't support types within standard random routines, and
        # .astype("float32") does work if we're generating a singleton
        return numpy.random.rand(*shape)

    def one_hot(self, n, i, dtype="float32"):
        return numpy.eye(n, dtype=dtype)[i]

    def empty(self, shape, dtype="float32"):
        return numpy.empty(shape, dtype=dtype)

    def full(self, shape, fill_value, dtype="float32"):
        return numpy.full(shape, fill_value, dtype=dtype)


def cpu():
    """Return cpu device"""
    return CPUDevice()


def default_device():
    return cpu()


def all_devices():
    """return a list of all available devices"""
    return [cpu()]
```

### 文件：`python/needle/ops/ops_tuple.py`

```python
from ..autograd import Op, Tensor, TensorTuple, Value, TensorOp, TensorTupleOp
import needle.init as init


class MakeTensorTuple(TensorTupleOp):
    def compute(self, *args) -> tuple:
        return tuple(args)

    def gradient(self, out_grad, node):
        assert isinstance(out_grad, TensorTuple)
        return tuple([out_grad[i] for i in range(len(out_grad))])


def make_tuple(*args):
    return MakeTensorTuple()(*args)


class TupleGetItem(TensorOp):
    def __init__(self, index):
        self.index = index

    def __call__(self, a: TensorTuple, fold_const=True) -> Value:
        assert isinstance(a, TensorTuple)
        # constant folding
        if fold_const and isinstance(a.op, MakeTensorTuple):
            return a.inputs[self.index]
        return Tensor.make_from_op(self, [a])

    def compute(self, a):
        return a[self.index]

    def gradient(self, out_grad, node):
        index = self.index
        in_grad = []
        for i, value in enumerate(node.inputs[0]):
            if i != index:
                in_grad.append(init.zeros_like(value))
            else:
                in_grad.append(out_grad)
        return MakeTensorTuple()(*in_grad)


def tuple_get_item(value, index):
    return TupleGetItem(index)(value)


class FusedAddScalars(TensorTupleOp):
    def __init__(self, c0: float, c1: float):
        self.c0 = c0
        self.c1 = c1

    def compute(self, a):
        return a + self.c0, a + self.c1

    def gradient(self, out_grad, node):
        return out_grad[0] + out_grad[1]


def fused_add_scalars(x, c0, c1):
    return FusedAddScalars(c0, c1)(x)
```

### 复用的 HW1 文件：`python/needle/autograd.py` 与 `python/needle/ops/ops_mathematic.py`

HW2 起始仓库中的 `python/needle/autograd.py` 与 `python/needle/ops/ops_mathematic.py` 为空骨架（需按 Question 0 从 HW1 复制你已完成的版本）。其完整接口签名如下：

{% details 展开查看 HW2 起始仓库中的 `autograd.py` 与 `ops_mathematic.py` 骨架代码 %}

#### `python/needle/autograd.py`

```python
"""Core data structures."""
import needle
from .backend_numpy import Device, cpu, all_devices
from typing import List, Optional, NamedTuple, Tuple, Union, Dict
from collections import namedtuple
import numpy

from needle import init

# needle version
LAZY_MODE = False
TENSOR_COUNTER = 0

import numpy as array_api
NDArray = numpy.ndarray


class Op:
    """Operator definition."""

    def __call__(self, *args):
        raise NotImplementedError()

    def compute(self, *args: Tuple[NDArray]):
        raise NotImplementedError()

    def gradient(
        self, out_grad: "Value", node: "Value"
    ) -> Union["Value", Tuple["Value"]]:
        raise NotImplementedError()

    def gradient_as_tuple(self, out_grad: "Value", node: "Value") -> Tuple["Value"]:
        output = self.gradient(out_grad, node)
        if isinstance(output, tuple):
            return output
        elif isinstance(output, list):
            return tuple(output)
        else:
            return (output,)


class TensorOp(Op):
    def __call__(self, *args):
        return Tensor.make_from_op(self, args)


class TensorTupleOp(Op):
    def __call__(self, *args):
        return TensorTuple.make_from_op(self, args)


class Value:
    op: Optional[Op]
    inputs: List["Value"]
    cached_data: NDArray
    requires_grad: bool

    def realize_cached_data(self):
        if self.cached_data is not None:
            return self.cached_data
        self.cached_data = self.op.compute(
            *[x.realize_cached_data() for x in self.inputs]
        )
        return self.cached_data

    def is_leaf(self):
        return self.op is None

    def __del__(self):
        global TENSOR_COUNTER
        TENSOR_COUNTER -= 1

    def _init(
        self,
        op: Optional[Op],
        inputs: List["Tensor"],
        *,
        num_outputs: int = 1,
        cached_data: List[object] = None,
        requires_grad: Optional[bool] = None
    ):
        global TENSOR_COUNTER
        TENSOR_COUNTER += 1
        if requires_grad is None:
            requires_grad = any(x.requires_grad for x in inputs)
        self.op = op
        self.inputs = inputs
        self.num_outputs = num_outputs
        self.cached_data = cached_data
        self.requires_grad = requires_grad

    @classmethod
    def make_const(cls, data, *, requires_grad=False):
        value = cls.__new__(cls)
        value._init(None, [], cached_data=data, requires_grad=requires_grad)
        return value

    @classmethod
    def make_from_op(cls, op: Op, inputs: List["Value"]):
        value = cls.__new__(cls)
        value._init(op, inputs)
        if not LAZY_MODE:
            if not value.requires_grad:
                return value.detach()
            value.realize_cached_data()
        return value


class TensorTuple(Value):
    def __len__(self):
        cdata = self.realize_cached_data()
        return len(cdata)

    def __getitem__(self, index: int):
        return needle.ops.tuple_get_item(self, index)

    def tuple(self):
        return tuple([x for x in self])

    def __repr__(self):
        return "needle.TensorTuple" + str(self.tuple())

    def __str__(self):
        return self.__repr__()

    def __add__(self, other):
        assert isinstance(other, TensorTuple)
        assert len(self) == len(other)
        return needle.ops.make_tuple(*[self[i] + other[i] for i in range(len(self))])

    def detach(self):
        return TensorTuple.make_const(self.realize_cached_data())


class Tensor(Value):
    grad: "Tensor"

    def __init__(
        self,
        array,
        *,
        device: Optional[Device] = None,
        dtype=None,
        requires_grad=True,
        **kwargs
    ):
        if isinstance(array, Tensor):
            if device is None:
                device = array.device
            if dtype is None:
                dtype = array.dtype
            if device == array.device and dtype == array.dtype:
                cached_data = array.realize_cached_data()
            else:
                cached_data = Tensor._array_from_numpy(
                    array.numpy(), device=device, dtype=dtype
                )
        else:
            device = device if device else cpu()
            cached_data = Tensor._array_from_numpy(array, device=device, dtype=dtype)

        self._init(None, [], cached_data=cached_data, requires_grad=requires_grad)

    @staticmethod
    def _array_from_numpy(numpy_array, device, dtype):
        if array_api is numpy:
            return numpy.array(numpy_array, dtype=dtype)
        return array_api.array(numpy_array, device=device, dtype=dtype)

    @staticmethod
    def make_from_op(op: Op, inputs: List["Value"]):
        tensor = Tensor.__new__(Tensor)
        tensor._init(op, inputs)
        if not LAZY_MODE:
            if not tensor.requires_grad:
                return tensor.detach()
            tensor.realize_cached_data()
        return tensor

    @staticmethod
    def make_const(data, requires_grad=False):
        tensor = Tensor.__new__(Tensor)
        tensor._init(
            None,
            [],
            cached_data=data
            if not isinstance(data, Tensor)
            else data.realize_cached_data(),
            requires_grad=requires_grad,
        )
        return tensor

    @property
    def data(self):
        return self.detach()

    @data.setter
    def data(self, value):
        assert isinstance(value, Tensor)
        assert value.dtype == self.dtype, "%s %s" % (value.dtype, self.dtype)
        self.cached_data = value.realize_cached_data()

    def detach(self):
        return Tensor.make_const(self.realize_cached_data())

    @property
    def shape(self):
        return self.realize_cached_data().shape

    @property
    def dtype(self):
        return self.realize_cached_data().dtype

    @property
    def device(self):
        data = self.realize_cached_data()
        if array_api is numpy:
            return cpu()
        return data.device

    def backward(self, out_grad=None):
        out_grad = (
            out_grad
            if out_grad
            else init.ones(*self.shape, dtype=self.dtype, device=self.device)
        )
        compute_gradient_of_variables(self, out_grad)

    def __repr__(self):
        return "needle.Tensor(" + str(self.realize_cached_data()) + ")"

    def __str__(self):
        return self.realize_cached_data().__str__()

    def numpy(self):
        data = self.realize_cached_data()
        if array_api is numpy:
            return numpy.array(data)
        return data.numpy()

    def __add__(self, other):
        if isinstance(other, Tensor):
            return needle.ops.EWiseAdd()(self, other)
        else:
            return needle.ops.AddScalar(other)(self)

    def __mul__(self, other):
        if isinstance(other, Tensor):
            return needle.ops.EWiseMul()(self, other)
        else:
            return needle.ops.MulScalar(other)(self)

    def __pow__(self, other):
        if isinstance(other, Tensor):
            return needle.ops.EWisePow()(self, other)
        else:
            return needle.ops.PowerScalar(other)(self)

    def __sub__(self, other):
        if isinstance(other, Tensor):
            return needle.ops.EWiseAdd()(self, needle.ops.Negate()(other))
        else:
            return needle.ops.AddScalar(-other)(self)

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            return needle.ops.EWiseDiv()(self, other)
        else:
            return needle.ops.DivScalar(other)(self)

    def __matmul__(self, other):
        return needle.ops.MatMul()(self, other)

    def matmul(self, other):
        return needle.ops.MatMul()(self, other)

    def sum(self, axes=None):
        return needle.ops.Summation(axes)(self)

    def broadcast_to(self, shape):
        return needle.ops.BroadcastTo(shape)(self)

    def reshape(self, shape):
        return needle.ops.Reshape(shape)(self)

    def __neg__(self):
        return needle.ops.Negate()(self)

    def transpose(self, axes=None):
        return needle.ops.Transpose(axes)(self)

    __radd__ = __add__
    __rmul__ = __mul__


def compute_gradient_of_variables(output_tensor, out_grad):
    node_to_output_grads_list: Dict[Tensor, List[Tensor]] = {}
    node_to_output_grads_list[output_tensor] = [out_grad]
    reverse_topo_order = list(reversed(find_topo_sort([output_tensor])))
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def find_topo_sort(node_list: List[Value]) -> List[Value]:
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def topo_sort_dfs(node, visited, topo_order):
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def sum_node_list(node_list):
    from operator import add
    from functools import reduce
    return reduce(add, node_list)
```

#### `python/needle/ops/ops_mathematic.py`（核心算子清单）

```python
"""Operator implementations."""
from numbers import Number
from typing import Optional, List, Tuple, Union
from ..autograd import NDArray, Op, Tensor, Value, TensorOp, TensorTuple, TensorTupleOp
import numpy

BACKEND = "np"
import numpy as array_api

# 已提供的基础算子：EWiseAdd / AddScalar / EWiseMul / MulScalar
# 需从 HW1 复用的算子：
#   EWisePow / PowerScalar / EWiseDiv / DivScalar /
#   Transpose / Reshape / BroadcastTo / Summation /
#   MatMul / Negate / Log / Exp / ReLU
```

{% enddetails %}

在 Homework 4 中，我们将整合前三次作业构建的全部组件（自动微分引擎、神经网络模块与优化器、自研 C++/CUDA `NDArray` 后端），端到端实现现代深度神经网络架构：首先将 Needle 框架整体切换至自研 `NDArray` 后端并补齐关键算子；随后实现 `pad`、`flip`、`dilate`/`undilate` 与二维多通道卷积算子，并在 CIFAR-10 图像分类数据集上构建与训练 **ResNet9**；最后实现循环神经网络（**RNN**）与长短期记忆网络（**LSTM**），并在 Penn Treebank（PTB）数据集上完成词级语言模型（Word-Level Language Modeling）的训练与评估。

本作业总计 **100 分**，包含 7 个核心部分：

| 部分 | 任务模块 | 核心实现文件 | 分值 |
| :--- | :--- | :--- | :---: |
| **Part 1** | 切换自研 `NDArray` 后端与新算子（`Tanh`/`Stack`/`Split`） | `ops_mathematic.py`, `ops_logarithmic.py`, `ndarray.py` | 10 分 |
| **Part 2** | CIFAR-10 图像分类数据集 | `data/datasets/cifar10_dataset.py` | 10 分 |
| **Part 3** | 卷积神经网与 ResNet9（`pad`/`flip`/`dilate`、`Conv`、`nn.Conv`、`ResNet9`） | `ndarray.py`, `ops_mathematic.py`, `nn_conv.py`, `init_initializers.py`, `apps/models.py`, `apps/simple_ml.py` | 40 分（10+20+10） |
| **Part 4** | 循环神经网络（`RNNCell`、`RNN`） | `nn/nn_sequence.py` | 10 分 |
| **Part 5** | 长短期记忆网络（`Sigmoid`、`LSTMCell`、`LSTM`） | `nn/nn_sequence.py` | 10 分 |
| **Part 6** | Penn Treebank（PTB）词级语言建模数据集 | `data/datasets/ptb_dataset.py` | 10 分 |
| **Part 7** | 词级语言模型训练（`Embedding`、`LanguageModel`、`train_ptb`） | `nn/nn_sequence.py`, `apps/models.py`, `apps/simple_ml.py` | 10 分 |

---

## 环境配置与数据准备（`hw4.ipynb`）

与前几次作业相同，在 Google Colab 环境中需先将 Notebook 保存副本至 Google Drive，克隆官方仓库并编译 C++/CUDA 扩展模块：

```python
# Code to set up the assignment
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/
!mkdir -p 10714
%cd /content/drive/MyDrive/10714
!git clone https://github.com/dlsys10714/hw4.git
%cd /content/drive/MyDrive/10714/hw4

!pip3 install --upgrade --no-deps git+https://github.com/dlsys10714/mugrade.git
!pip3 install pybind11
```

配置评测密钥、编译后端，并通过环境变量 `NEEDLE_BACKEND=nd` 启用自研 `NDArray` 后端：

```python
# REQUIRED FOR MUGRADE
MY_API_KEY = "<FILL YOUR API KEY HERE>"
HW4_NAME = "hw4"
```

```python
!make
```

```python
%set_env PYTHONPATH ./python
%set_env NEEDLE_BACKEND nd
```

```python
import sys
sys.path.append('./python')
```

下载本作业所需的 **Penn Treebank（PTB）** 文本语料与 **CIFAR-10** 图像分类数据集：

```python
# Download the datasets you will be using for this assignment

import urllib.request
import os

!mkdir -p './data/ptb'
# Download Penn Treebank dataset
ptb_data = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb."
for f in ['train.txt', 'test.txt', 'valid.txt']:
    if not os.path.exists(os.path.join('./data/ptb', f)):
        urllib.request.urlretrieve(ptb_data + f, os.path.join('./data/ptb', f))

# Download CIFAR-10 dataset
if not os.path.isdir("./data/cifar-10-batches-py"):
    urllib.request.urlretrieve("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", "./data/cifar-10-python.tar.gz")
    !tar -xvzf './data/cifar-10-python.tar.gz' -C './data'
```

在正式开始之前，请将前序作业中已完成的解答迁移至本仓库对应文件中：

- 将此前完成的自动微分代码填入 `python/needle/autograd.py`；
- 将 HW3 中的 C++/CUDA 后端实现复制至 `src/ndarray_backend_cpu.cc` 与 `src/ndarray_backend_cuda.cu`。

**注意**：在从前序作业复制代码时，切勿误删或覆盖 HW4 新增的 `import` 语句与函数签名（尤其是 C++/CUDA 后端中已调整为有符号整型 `int32_t` 的步长参数签名）。

---

## Part 1：ND 后端迁移与新算子（10 分）

回顾 HW2 中，`array_api` 是以 `numpy` 导入的。在本部分中，目标是将所有核心算子迁移到 `python/needle/backend_ndarray/ndarray.py` 提供的自研 `NDArray` 后端之上。请先确保将 HW3 中的 `reshape`、`permute`、`broadcast_to` 和 `__getitem__` 实现复制进 `ndarray.py`。

在 `python/needle/ops/ops_logarithmic.py` 与 `python/needle/ops/ops_mathematic.py` 中补全以下算子类：

- `PowerScalar`、`EWiseDiv`、`DivScalar`
- `Transpose`、`Reshape`、`BroadcastTo`、`Summation`、`MatMul`
- `Negate`、`Log`、`Exp`、`ReLU`、`LogSumExp`
- `Tanh`（新增）
- `Stack`（新增）
- `Split`（新增）

对于绝大多数已有算子，可直接复用此前作业的实现；若出现异常，请检查所使用的 `array_api` 函数是否已在 Needle 的 `NDArray` 后端中提供支持。

新增的 `Tanh`、`Stack` 和 `Split` 算子说明如下：

- `Stack` 沿一个**新建维度（new axis）**将若干形状相同的张量拼接在一起；
- `Split` 是 `Stack` 的逆操作，沿指定维度将张量拆分为 `TensorTuple`；
- 二者的反向传播梯度互为对方。测试套件不会直接测试 `Split` 的前向，而是通过测试 `Stack` 的反向传播来间接验证（默认你在 `Stack.gradient` 中调用了 `Split`）。

**工程提示**：

1. 建议让 `Summation` 算子支持同时沿多个轴求和——如果你的 `BroadcastTo` 反向传播支持同时沿多个轴广播，通常会用到多轴求和（但非强制，无单独对应测试）。
2. 根据你的实现方式，在对数组执行 `reshape` 之前可能需要先调用 `.compact()`（若遗漏，在后续测试中会遇到相应的非紧凑错误提示）。
3. 迁移旧代码时切勿破坏文件顶部的 `import` 与新增声明。

```python
!python3 -m pytest -l -v -k "nd_backend"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW4_NAME" -k "new_nd_backend"
```

---

## Part 2：CIFAR-10 数据集（10 分）

接下来，需要为 **CIFAR-10** 图像分类数据集编写数据加载支持。该数据集包含 60,000 张 $32 \times 32$ 彩色图像，共 10 个类别（每类 6,000 张），划分为 50,000 张训练图像与 10,000 张测试图像。

在 `python/needle/data/datasets/cifar10_dataset.py` 中实现 `CIFAR10Dataset` 类的 `__init__`、`__getitem__` 与 `__len__` 方法。具体二进制 pickle 文件解析格式可参考 CIFAR-10 官方说明，像素值需除以 `255.0` 归一化至 $[0, 1]$ 区间，且 `__getitem__` 返回的图像张量形状必须为 `(3, 32, 32)`（CHW 顺序）。

同时，请从前序作业复制 `python/needle/data/data_transforms.py` 与 `python/needle/data/data_basic.py` 的实现。

```python
!python3 -m pytest -l -v -k "test_cifar10"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW4_NAME" -k "cifar10"
```

---

## Part 3：卷积神经网络（40 分）

本部分任务路线图如下：

1. 在 `python/needle/backend_ndarray/ndarray.py` 中实现：`flip`、`pad`；
2. 在 `python/needle/ops/ops_mathematic.py` 中实现前向与反向：`Flip`、`Dilate`、`UnDilate`、`Conv`；
3. 在 `python/needle/init/init_initializers.py` 中更新 `kaiming_uniform` 以支持多维卷积权重初始化；
4. 在 `python/needle/nn/nn_conv.py` 中实现 `Conv` 层；
5. 在 `apps/models.py` 中实现 `ResNet9` 网络；
6. 在 `apps/simple_ml.py` 中实现 `epoch_general_cifar10`、`train_cifar10`、`evaluate_cifar10`。

框架已在 `python/needle/nn/nn_basic.py` 中基于你的 `BatchNorm1d` 封装好了 `BatchNorm2d`。**注意**：从前序作业复制 `nn_basic.py` 解答时，切勿覆盖其中新增的 `BatchNorm2d` 模块。

### 3.1 数组填充（`NDArray.pad`）

深度学习框架中的标准卷积默认会缩小空间尺寸：例如形状为 `(1, 32, 32, 3)` 的图像经 $3 \times 3$ 卷积核后输出形状变为 `(1, 30, 30, c)`。为了保持空间尺寸不变（以及实现卷积的反向传播），需要先对输入 `NDArray` 进行零填充（例如将空间维度各填 2 个零得到 `(1, 34, 34, 3)`）。

在 `ndarray.py` 中实现 `pad`，使其语义与 `np.pad` 保持一致：`pad` 接收一个长度等于数组维数的二元组序列 `axes`，每个二元组 `(left, right)` 分别指定对应维度的左侧和右侧补零数量。例如对形状为 `(10, 32, 32, 8)` 的 NHWC 数组 `A`，调用 `A.pad(((0, 0), (2, 2), (2, 2), (0, 0)))` 将返回形状为 `(10, 36, 36, 8)` 的数组，仅在空间维度四周各补两圈零。

```python
!python3 -m pytest -l -v -k "pad_forward"
```

### 3.2 数组翻转（`NDArray.flip`）与 `Flip` 算子

为了实现二维卷积的反向传播，我们需要沿卷积核的垂直与水平维度进行**翻转（flip）**。在 NumPy 中，`np.flip` 通常通过**负步长（negative strides）**和调整底层数组的**偏移量（offset）**来实现。例如，沿所有轴翻转等价于将数组完全逆序：此时所有步长均为负，且偏移量指向原数组的最后一个元素，从而从末尾反向步进读取。

由于 HW3 中并未全面支持负步长语义，我们在 `NDArray.flip` 中采用折中方案：用计算出的负步长与新偏移量调用 `NDArray.make` 构造翻转视图，随后**立即调用 `.compact()`** 拷贝生成正步长的紧凑数组。官方下发的 `src/ndarray_backend_cpu.cc` 与 `src/ndarray_backend_cuda.cu` 已将 `Compact` 等接口的 `strides` 参数由无符号整型改为有符号 `int32_t`，因此你原有的 `Compact` 逻辑几乎无需修改即可支持负步长。你也可以选择在 C++/CUDA 后端直接拷贝实现 `flip`，但官方推荐使用 Python 视图 + `.compact()` 方案。

下面通过官方 Notebook 中的 NumPy 步长检查工具直观观察 `np.flip` 对 `offset` 和 `strides` 的变换规律：

```python
import numpy as np
import ctypes

# reads off the underlying data array in order (i.e., offset 0, offset 1, ..., offset n)
# i.e., ignoring strides
def raw_data(X):
    X = np.array(X) # copy, thus compact X
    return np.frombuffer(ctypes.string_at(X.ctypes.data, X.nbytes), dtype=X.dtype, count=X.size)

# Xold and Xnew should reference the same underlying data
def offset(Xold, Xnew):
    assert Xold.itemsize == Xnew.itemsize
    # compare addresses to the beginning of the arrays
    return (Xnew.ctypes.data - Xold.ctypes.data)//Xnew.itemsize

def strides(X):
    return ', '.join([str(x//X.itemsize) for x in X.strides])

def format_array(X, shape):
    assert len(shape) == 3, "I only made this formatting work for ndims = 3"
    def chunks(l, n):
        n = max(1, n)
        return (l[i:i+n] for i in range(0, len(l), n))
    a = [str(x) if x >= 10 else ' ' + str(x) for x in X]
    a = ['(' + ' '.join(y) + ')' for y in [x for x in chunks(a, shape[-1])]]
    a = ['|' + ' '.join(y) + '|' for y in [x for x in chunks(a, shape[-2])]]
    return '  '.join(a)

def inspect_array(X, *, is_a_copy_of):
    # compacts X, then reads it off in order
    print('Data: %s' % format_array(raw_data(X), X.shape))
    # compares address of X to copy_of, thus finding X's offset
    print('Offset: %s' % offset(is_a_copy_of, X))
    print('Strides: %s' % strides(X))
```

以三维数组 `A = np.arange(1, 25).reshape(3, 2, 4)` 为基准（初始 `Offset: 0`，`Strides: 8, 4, 1`）：

```python
A = np.arange(1, 25).reshape(3, 2, 4)
inspect_array(A, is_a_copy_of=A)
```

分别沿不同轴组合调用 `np.flip`：

```python
# 仅翻转最后一轴 (2,)：最后一步长取负，Offset = 3（指向原索引 3 处的元素 4）
inspect_array(np.flip(A, (2,)), is_a_copy_of=A)

# 仅翻转中间轴 (1,)：中间步长取负，Offset = 4（指向原索引 4 处的元素 5）
inspect_array(np.flip(A, (1,)), is_a_copy_of=A)

# 仅翻转第 0 轴 (0,)：第 0 步长取负，Offset = 16
inspect_array(np.flip(A, (0,)), is_a_copy_of=A)

# 翻转全部轴 (0, 1, 2)：全部步长取负，Offset = 23（指向末尾元素 24）
inspect_array(np.flip(A, (0, 1, 2)), is_a_copy_of=A)

# 同时翻转轴 (0, 1)：步长 (-8, -4, 1)，Offset = 16 + 4 = 20
inspect_array(np.flip(A, (0, 1)), is_a_copy_of=A)
```

据此总结一般化的 `offset` 与 `strides` 计算规则，在 `ndarray.py` 中实现 `flip`（注意先 `NDArray.make` 再立即 `.compact()`），并在 `ops_mathematic.py` 中实现极其简洁的 `Flip` 前向与反向算子。

```python
!python3 -m pytest -l -v -k "flip"
```

### 3.3 膨胀与反膨胀（`Dilate` & `UnDilate`）

当卷积步长 `stride > 1` 时，其反向传播需要对输出梯度执行**膨胀（Dilation）**操作，即在元素之间插入若干行/列零。例如，对一个 $2 \times 2$ 矩阵沿两个轴分别执行 `dilation=1` 的膨胀，结果为：

$$
\begin{bmatrix}
1 & 2 \\
3 & 4
\end{bmatrix}
\Longrightarrow
\begin{bmatrix}
1 & 0 & 2 & 0 \\
0 & 0 & 0 & 0 \\
3 & 0 & 4 & 0 \\
0 & 0 & 0 & 0
\end{bmatrix}
$$

直觉上，考虑输入形状 `(10, 32, 32, 8)` 经过 `stride=2`、`padding="same"`、$C_{in}=C_{out}=8$ 的卷积，输出及其梯度 `out_grad` 的形状为 `(10, 16, 16, 8)`；而输入梯度必须恢复至 `(10, 32, 32, 8)`。带步长的卷积等价于先做 `stride=1` 的卷积，再执行空间下采样 `Conv(x)[:, ::2, ::2, :]`，因此下采样的反向传播自然就是向被丢弃的空间位置补零（即 `Dilate`）。

在 `ops_mathematic.py` 中实现 `Dilate` 与 `UnDilate`（属性包含 `axes` 与 `dilation`）。`UnDilate` 的前向计算用于实现 `Dilate` 的反向传播，从而避免在自动微分图中引入低效的 `GetItem`/`SetItem` 算子。

**注意**：参数 `dilation` 是**加法语义**而非乘法语义。例如 `dilation=1` 表示在每个被膨胀轴的相邻元素之间（及末尾）插入 1 个零；`dilation=0` 表示数组不变。

```python
!python3 -m pytest -l -v -k "dilate"
```

提交 `pad`、`flip`、`dilate` 新算子至 mugrade（**10 分**）：

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW4_NAME" -k "new_ops"
```

### 3.4 二维多通道卷积前向传播（`Conv.compute`）

在 `ops_mathematic.py` 中实现二维多通道卷积的前向传播（可参考课堂的 `convolution_implementation.ipynb` 中基于 `im2col` 的 NumPy 实现）：

- **张量布局约定**：输入特征图采用 **NHWC** 格式 `(N, H, W, C_in)`，卷积核权重采用 **HWIO** 格式 `(kernel_size, kernel_size, input_channels, output_channels)`。
- **支持 `padding`（默认 0）与 `stride`（默认 1）**：对于 `padding`，直接对空间维度（轴 1 与轴 2）调用 `pad`；对于 `stride`，仅需对普通 `im2col` 视图的步长与输出空间维度做少量调整即可支持。
- 建议采取渐进式开发：先实现 `stride=1` 并通过基础测试，再扩展至任意 `stride`。

```python
!python3 -m pytest -l -v -k "op_conv and forward"
```

### 3.5 二维多通道卷积反向传播（`Conv.gradient`）

严格推导二维多通道卷积的反向传播较具技巧性，但一个非常有用的经验法则是：**只要维度能够严格对齐，对应的卷积表达式往往就是正确的**。事实上，卷积的反向传播完全可以复用卷积算子自身，结合 `flip`、`dilate` 以及对输入、权重和输出的多重 `transpose` 来表达。

回顾前向传播通过 `im2col` 归约为矩阵乘法 `X @ W` 的本质，对照矩阵乘法的反向传播：

$$\nabla X = \text{out\_grad} \cdot W^\top, \qquad \nabla W = X^\top \cdot \text{out\_grad}$$

在多通道二维卷积下，这一结构依然成立：

$$\nabla X = \widetilde{\operatorname{conv}}\!\left(\widetilde{\text{out\_grad}},\; \widetilde{W}\right), \qquad \nabla W = \widetilde{\operatorname{conv}}\!\left(\widetilde{X},\; \widetilde{\text{out\_grad}}\right)$$

其中波浪线 `~` 表示为对齐维度与数学转置关系所需施加的 `transpose`、`flip`、`dilate` 以及调整后的 `padding` 参数。

**官方实现提示汇总**：

- **计算 `X.grad`**：
  - 将 `out_grad` 与 `W` 进行卷积；
  - 将卷积核 `W` 沿两个空间核维度翻转（即 `flip(W, (0, 1))`），并交换输入/输出通道维；
  - 若 `stride > 1`，需先沿空间维度对 `out_grad` 执行相应 `dilation = stride - 1` 的膨胀；
  - 通过具体尺寸实例推导卷积所需的 `padding`（同时依赖核大小 $K$ 与前向的 `padding`）。
- **计算 `W.grad`**：
  - 将 `X` 与 `out_grad`（若 `stride > 1` 则先膨胀）进行卷积；
  - 权重的梯度需要在 batch 维上累加：通过轴转置将 batch 维转化为卷积的输入通道维，使卷积算子自身完成 batch 维求和；
  - 分析维度以确定输入转置方式、卷积 `padding` 以及卷积结果的转置方式，使其最终匹配 `W` 的形状 `(K, K, C_in, C_out)`。
- **通用调试建议**：先处理 `padding=0, stride=1`，再推广到一般 `padding`，最后接入 `dilate` 支持任意 `stride`；多次调用两轴 `transpose` 即可实现任意轴置换。

```python
!python3 -m pytest -l -v -k "op_conv and backward"
```

### 3.6 初始化修正与 `nn.Conv` 模块

#### 修正 `kaiming_uniform` 支持多维卷积核

此前实现的 Kaiming 均匀/正态初始化仅接收二维的 `fan_in` 和 `fan_out`。对于卷积核权重 `(k, k, in_channels, out_channels)`，感受野尺寸（receptive field size）为 $k \times k$，因此 `fan_in` 和 `fan_out` 都需乘以 $k^2$。

需要在 `python/needle/init/init_initializers.py` 中为 `kaiming_uniform` 新增可选参数 `shape=None`：当 `shape` 不为 `None` 时，保留用 `fan_in` 计算的均匀分布上下界 `bound`，但在调用底层 `rand` 时使用 `shape` 而非 `(fan_in, fan_out)` 作为生成张量的形状。

```python
!python3 -m pytest -l -v -k "kaiming_uniform"
```

#### 实现 `nn.Conv`

`python/needle/nn/nn_conv.py` 中的 `nn.Conv` 是对底层 `ops.conv` 的高层封装，负责参数初始化、偏置项与布局适配：

- **支持 NCHW 输入与输出**：尽管底层 `ops.conv` 使用 NHWC 布局，但为了与 `BatchNorm2d` 统一，`nn.Conv` 接收与输出均为 `(N, C, H, W)` 格式（通过对输入和输出各做两次 `transpose` 完成转换）；
- 权重 `self.weight` 形状为 `(k, k, in_channels, out_channels)`，使用默认配置的 `kaiming_uniform` 初始化（传入 `fan_in = in_channels * k * k`、`fan_out = out_channels * k * k` 及 `shape`）；
- 若 `bias=True`，偏置 `self.bias` 形状为 `(out_channels,)`，在区间 $\displaystyle\left[-\frac{1}{\sqrt{\text{in\_channels} \times \text{kernel\_size}^2}},\; +\frac{1}{\sqrt{\text{in\_channels} \times \text{kernel\_size}^2}}\right]$ 上均匀随机初始化；
- 自动计算 `padding` 以保证 `stride=1` 时输入输出空间尺寸一致（`padding = kernel_size // 2`）；
- 完成卷积后，将偏置正确广播并加至输出张量。

```python
!python3 -m pytest -l -v -k "nn_conv_forward"
```

```python
!python3 -m pytest -l -v -k "nn_conv_backward"
```

提交 `nn.Conv` 前向与反向至 mugrade（**20 分**）：

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW4_NAME" -k "conv_forward"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW4_NAME" -k "conv_backward"
```

### 3.7 构建与训练 `ResNet9`（10 分）

利用自研卷积层在 `apps/models.py` 中实现类 **ResNet9** 模型（源自 [cifar10-fast](https://github.com/davidcpage/cifar10-fast)）。为适配教学框架算力，主要改动是将池化层替换为带步长卷积（strided convolution），并将各层通道数缩小为原来的 $1/4$。

在进入第一个全连接层 `Linear(128, 128)` 之前，需要对特征图进行展平（可使用 `nn.Flatten()` 或在 `forward` 中调用 `.reshape`）。请务必将 `device` 与 `dtype` 透传给网络中的所有子模块，否则在 CUDA 后端运行时会触发设备不匹配错误。

![ResNet9 网络架构图：左侧为 ConvBN(a, b, k, s) 基本块（Conv2D → BatchNorm → ReLU），右侧为 ≈ResNet9 主干拓扑结构](/assets/images/hw4_resnet9.png)

> **注**：官方原图中第五个 `ConvBN` 块标注为 `ConvBN(32, 128, 3, 2)` 属于图面笔误，其紧接在输出 64 通道的 `ConvBN(32, 64, 3, 2)` 之后，实际输入通道数应为 `64`，即 `ConvBN(64, 128, 3, 2)`（此时总参数量精确等于单元测试要求的 `431946`）。

完成 `ResNet9` 及 `apps/simple_ml.py` 中的 `epoch_general_cifar10`、`train_cifar10`、`evaluate_cifar10`（别忘了从前序作业复制 `python/needle/optim.py`）：

```python
!python3 -m pytest -l -v -k "resnet9"
```

```python
!python3 -m pytest -l -v -k "train_cifar10"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW4_NAME" -k "resnet9"
```

随后即可在 CIFAR-10 上运行完整训练脚本（由于未使用数据增强且框架未做工业级内核融合，单 epoch 约需 500 秒）：

```python
import sys
sys.path.append('./python')
sys.path.append('./apps')
import needle as ndl
from models import ResNet9
from simple_ml import train_cifar10, evaluate_cifar10

device = ndl.cpu()
dataset = ndl.data.CIFAR10Dataset("data/cifar-10-batches-py", train=True)
dataloader = ndl.data.DataLoader(
         dataset=dataset,
         batch_size=128,
         shuffle=True,)
model = ResNet9(device=device, dtype="float32")
train_cifar10(model, dataloader, n_epochs=10, optimizer=ndl.optim.Adam,
      lr=0.001, weight_decay=0.001)
evaluate_cifar10(model, dataloader)
```

---

## Part 4：循环神经网络（RNN，10 分）

**重要提示**：在后续序列模型实现中，你可能会想对 `Tensor` 进行下标索引（`getitem`/`setitem`），但 Needle 并未在 `Tensor` 层实现切片索引算子，请改用 Part 1 实现的 `ops.stack` 与 `ops.split` 完成时间步与层间的拆分与重组。

### 4.1 `RNNCell`

在 `python/needle/nn/nn_sequence.py` 中实现 `RNNCell`，单步更新公式为：

$$h' = \tanh(x W_{ih} + b_{ih} + h W_{hh} + b_{hh})$$

若 `nonlinearity == 'relu'`，则用 $\operatorname{ReLU}$ 替代 $\tanh$。所有权重与偏置均在均匀分布区间 $\displaystyle\left[-\frac{1}{\sqrt{\text{hidden\_size}}},\; +\frac{1}{\sqrt{\text{hidden\_size}}}\right]$ 上初始化。

### 4.2 多层 `RNN`

在 `python/needle/nn/nn_sequence.py` 中实现多层 `RNN`。对于输入序列的每个时间步 $t$，每一层计算：

$$h_t = \tanh(x_t W_{ih} + b_{ih} + h_{t-1} W_{hh} + b_{hh})$$

其中 $h_t$ 为时间步 $t$ 的隐状态，$x_t$ 为时间步 $t$ 的输入，$h_{t-1}$ 为上一时间步的隐状态（$t=0$ 时为初始隐状态 $h_0$，未提供则默认全零）。在多层 RNN 中，第 $l$ 层（$l \ge 2$）在时间步 $t$ 的输入 $x_t^{(l)}$ 即为第 $l-1$ 层在时间步 $t$ 的隐状态 $h_t^{(l-1)}$。

```python
!python3 -m pytest -l -v -k "test_rnn"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW4_NAME" -k "rnn"
```

---

## Part 5：长短期记忆网络（LSTM，10 分）

在 `python/needle/nn/nn_sequence.py` 中依次实现 `Sigmoid`、`LSTMCell` 与多层 `LSTM`。

### 5.1 `Sigmoid`

$$\sigma(x) = \frac{1}{1 + \exp(-x)}$$

### 5.2 `LSTMCell`

$$\begin{aligned}
i &= \sigma(x W_{ii} + b_{ii} + h W_{hi} + b_{hi}) \\
f &= \sigma(x W_{if} + b_{if} + h W_{hf} + b_{hf}) \\
g &= \tanh(x W_{ig} + b_{ig} + h W_{hg} + b_{hg}) \\
o &= \sigma(x W_{io} + b_{io} + h W_{ho} + b_{ho}) \\
c' &= f * c + i * g \\
h' &= o * \tanh(c')
\end{aligned}$$

其中 $\sigma$ 为 Sigmoid 函数，$i, f, g, o$ 依次为输入门（input gate）、遗忘门（forget gate）、候选细胞状态（cell gate）与输出门（output gate）。所有权重（合并为 `(input_size, 4*hidden_size)` 与 `(hidden_size, 4*hidden_size)`）与偏置（`(4*hidden_size,)`）均在 $\displaystyle\pm\frac{1}{\sqrt{\text{hidden\_size}}}$ 区间均匀初始化。

### 5.3 多层 `LSTM`

对输入序列的每个时间步 $t$ 与每一层 $l$ 应用上述门控递推：

$$\begin{aligned}
i_t &= \sigma(x_t W_{ii} + b_{ii} + h_{t-1} W_{hi} + b_{hi}) \\
f_t &= \sigma(x_t W_{if} + b_{if} + h_{t-1} W_{hf} + b_{hf}) \\
g_t &= \tanh(x_t W_{ig} + b_{ig} + h_{t-1} W_{hg} + b_{hg}) \\
o_t &= \sigma(x_t W_{io} + b_{io} + h_{t-1} W_{ho} + b_{ho}) \\
c_t &= f_t * c_{t-1} + i_t * g_t \\
h_t &= o_t * \tanh(c_t)
\end{aligned}$$

其中第 $l$ 层（$l \ge 2$）的输入 $x_t^{(l)}$ 为第 $l-1$ 层的隐状态输出 $h_t^{(l-1)}$。

```python
!python3 -m pytest -l -v -k "test_lstm"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW4_NAME" -k "lstm"
```

---

## Part 6：Penn Treebank（PTB）数据集（10 分）

在词级语言建模任务中，模型根据序列中已观测到的词元预测下一个词元的概率分布。Penn Treebank 数据集来源于《华尔街日报》新闻语料。

在 `python/needle/data/datasets/ptb_dataset.py` 中依次实现以下组件：

1. **`Dictionary` 类**：从词表构建词到唯一整数 ID 的双向映射（`word2idx` 与 `idx2word`）。
2. **`Corpus.tokenize` 方法**：读取 `train.txt` 与 `test.txt`，在每行末尾追加句子结束符 `'<eos>'`，将词加入词典并返回整段语料的整数 ID 列表。
3. **`batchify` 函数**：将一维顺序词元序列重排为按列连续的二维矩阵 `(nbatch, batch_size)`（丢弃无法整除的尾部余数）。例如以英文字母表作为序列、`batch_size=4` 时，排布如下：

```text
┌ a g m s ┐
│ b h n t │
│ c i o u │
│ d j p v │
│ e k q w │
└ f l r x ┘
```

各列被模型视作彼此独立的序列（例如 `'g'` 对 `'f'` 的跨列依赖不会被建模），从而支持高效的批量并行计算。

4. **`get_batch` 函数**：沿时间维（第 0 维，对应 `seq_len`）将 `batchify` 的输出切分为长度为 `bptt` 的输入块与后移一位的目标块。以前述矩阵为例，当 `bptt=2`、`i=0` 时，返回的两个 `Tensor` 分别为：

```text
输入 data (bptt, bs):     目标 target（展平前）:
┌ a g m s ┐               ┌ b h n t ┐
└ b h n t ┘               └ c i o u ┘
```

注意按文档规范，第二个返回值 `target` 必须被展平为一维 `Tensor`，形状为 `(bptt * bs,)`。

```python
!python3 -m pytest -l -v -k "ptb"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW4_NAME" -k "ptb"
```

---

## Part 7：训练词级语言模型（10 分）

最后，利用已实现的 `RNN` 与 `LSTM` 构建完整的词级语言模型并在 PTB 数据集上进行训练与评估：

1. 在 `python/needle/nn/nn_sequence.py` 中实现 `Embedding` 层：假设词表大小为 1000，每个词 ID 可映射为一个 1000 维 one-hot 向量，再经线性投影得到指定维度的稠密词向量（权重形状 `(num_embeddings, embedding_dim)`，服从 $\mathcal{N}(0, 1)$ 初始化）。
2. 在 `apps/models.py` 中实现 `LanguageModel`，由三部分组成：
   - 词嵌入层（`Embedding`，将词 ID 映射为词向量）；
   - 序列建模主干（`RNN` 或 `LSTM`）；
   - 线性输出层（`Linear`，输出下一词的未归一化 logits，形状 `(seq_len * bs, output_size)`）。
3. 在 `apps/simple_ml.py` 中实现 `epoch_general_ptb`、`train_ptb` 与 `evaluate_ptb`。

```python
!python3 -m pytest -l -v -k "language_model_implementation"
```

```python
!python3 -m pytest -l -v -k "language_model_training"
```

```python
!python3 -m mugrade submit "$MY_API_KEY" "$HW4_NAME" -k "language_model"
```

训练与评估示例脚本：

```python
import needle as ndl
sys.path.append('./apps')
from models import LanguageModel
from simple_ml import train_ptb, evaluate_ptb

device = ndl.cpu()
corpus = ndl.data.Corpus("data/ptb")
train_data = ndl.data.batchify(corpus.train, batch_size=16, device=ndl.cpu(), dtype="float32")
model = LanguageModel(30, len(corpus.dictionary), hidden_size=10, num_layers=2, seq_model='rnn', device=ndl.cpu())
train_ptb(model, train_data, seq_len=1, n_epochs=1, device=device)
evaluate_ptb(model, train_data, seq_len=40, device=device)
```

---

## 官方核心 Starter Code 清单

本节完整保留 HW4 官方仓库中的核心待实现与新增接口源码。对于从 HW1–HW3 直接沿用的基础文件，先在此汇总其职责与 HW4 变更点：

| 继承文件 | 来源作业 | HW4 关键变更说明 |
| :--- | :---: | :--- |
| `python/needle/autograd.py` | HW1/HW2 | 顶部通过 `from .backend_selection import array_api, NDArray, default_device, cpu` 切换至自研后端；需填入拓扑排序与反向传播实现 |
| `python/needle/backend_selection.py` | HW3 | 读取 `NEEDLE_BACKEND` 环境变量（默认 `"nd"`）在 `backend_ndarray` 与 `numpy` 之间分发 |
| `python/needle/nn/nn_basic.py` | HW2 | 新增现成的 `BatchNorm2d(BatchNorm1d)` 封装类（先 NCHW→NHWC→展平，调用 `BatchNorm1d` 再还原 NCHW） |
| `python/needle/optim.py` | HW2 | 沿用 `SGD` 与 `Adam` 优化器实现（新增可选 `clip_grad_norm` 钩子） |
| `python/needle/data/data_basic.py` & `data_transforms.py` | HW2 | 沿用 `Dataset`、`DataLoader`、`RandomFlipHorizontal`、`RandomCrop` |
| `src/ndarray_backend_cpu.cc` & `ndarray_backend_cuda.cu` | HW3 | `Compact`、`EwiseSetitem`、`ScalarSetitem` 及 `CudaVec` 中的 `strides`/`shape` 类型已更新为有符号 `int32_t` 以兼容 `flip` 产生的负步长 |

### 文件：`python/needle/backend_ndarray/ndarray.py`（HW4 核心新增与关键视图接口）

```python
class NDArray:
    # ...（复用 HW3 的 __init__ / make / compact / as_strided / elementwise / __matmul__ / reduce_view_out）

    def reshape(self, new_shape: tuple[int, ...]) -> "NDArray":
        """
        Reshape the matrix without copying memory. Raises ValueError if product of
        current shape != product of new shape, or if the matrix is not compact.
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def permute(self, new_axes: tuple[int, ...]) -> "NDArray":
        """Permute order of the dimensions without copying memory."""
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def broadcast_to(self, new_shape: tuple[int, ...]) -> "NDArray":
        """Broadcast an array to a new shape by setting stride=0 on broadcast dims."""
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def __getitem__(self, idxs: int | slice | tuple[int | slice, ...]) -> "NDArray":
        if not isinstance(idxs, tuple):
            idxs = (idxs,)
        slices = tuple(
            [
                self.process_slice(s, i) if isinstance(s, slice) else slice(s, s + 1, 1)
                for i, s in enumerate(idxs)
            ]
        )
        assert len(slices) == self.ndim, "Need indexes equal to number of dimensions"
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def flip(self, axes: tuple[int, ...]) -> "NDArray":
        """
        Flip this ndarray along the specified axes.
        Note: compact() before returning.
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def pad(self, axes: tuple[tuple[int, int], ...]) -> "NDArray":
        """
        Pad this ndarray by zeros by the specified amount in `axes`,
        which lists for _all_ axes the left and right padding amount, e.g.,
        axes = ( (0, 0), (1, 1), (0, 0)) pads the middle axis with a 0 on the left and right side.
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION
```

### 文件：`python/needle/ops/ops_mathematic.py`（完整官方 Starter Code）

```python
"""Operator implementations."""

from numbers import Number
from typing import Optional, List, Tuple, Union

from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp
import numpy

from ..backend_selection import array_api, BACKEND
from .ops_tuple import *


class EWiseAdd(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a + b

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad, out_grad


def add(a, b):
    return EWiseAdd()(a, b)


class AddScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a + self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad


def add_scalar(a, scalar):
    return AddScalar(scalar)(a)


class EWiseMul(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a * b

    def gradient(self, out_grad: Tensor, node: Tensor):
        lhs, rhs = node.inputs
        return out_grad * rhs, out_grad * lhs


def multiply(a, b):
    return EWiseMul()(a, b)


class MulScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a * self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return (out_grad * self.scalar,)


def mul_scalar(a, scalar):
    return MulScalar(scalar)(a)


class EWisePow(TensorOp):
    """Op to element-wise raise a tensor to a power."""

    def compute(self, a: NDArray, b: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def power(a, b):
    return EWisePow()(a, b)


class PowerScalar(TensorOp):
    """Op raise a tensor to an (integer) power."""

    def __init__(self, scalar: int):
        self.scalar = scalar

    def compute(self, a: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def power_scalar(a, scalar):
    return PowerScalar(scalar)(a)


class EWiseDiv(TensorOp):
    """Op to element-wise divide two nodes."""

    def compute(self, a, b):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def divide(a, b):
    return EWiseDiv()(a, b)


class DivScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def divide_scalar(a, scalar):
    return DivScalar(scalar)(a)


class Transpose(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def transpose(a, axes=None):
    return Transpose(axes)(a)


class Reshape(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def reshape(a, shape):
    return Reshape(shape)(a)


class BroadcastTo(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def broadcast_to(a, shape):
    return BroadcastTo(shape)(a)


class Summation(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def summation(a, axes=None):
    return Summation(axes)(a)


class MatMul(TensorOp):
    def compute(self, a, b):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def matmul(a, b):
    return MatMul()(a, b)


class Negate(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def negate(a):
    return Negate()(a)


class Log(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def log(a):
    return Log()(a)


class Exp(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def exp(a):
    return Exp()(a)


class ReLU(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def relu(a):
    return ReLU()(a)


class Tanh(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def tanh(a):
    return Tanh()(a)


class Stack(TensorOp):
    def __init__(self, axis: int):
        """
        Concatenates a sequence of arrays along a new dimension.
        Parameters:
        axis - dimension to concatenate along
        All arrays need to be of the same size.
        """
        self.axis = axis

    def compute(self, args: TensorTuple) -> Tensor:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def stack(args, axis):
    return Stack(axis)(make_tuple(*args))


class Split(TensorTupleOp):
    def __init__(self, axis: int):
        """
        Splits a tensor along an axis into a tuple of tensors.
        (The "inverse" of Stack)
        Parameters:
        axis - dimension to split
        """
        self.axis = axis

    def compute(self, A):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def split(a, axis):
    return Split(axis)(a)


class Flip(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def flip(a, axes):
    return Flip(axes)(a)


class Dilate(TensorOp):
    def __init__(self, axes: tuple, dilation: int):
        self.axes = axes
        self.dilation = dilation

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def dilate(a, axes, dilation):
    return Dilate(axes, dilation)(a)


class UnDilate(TensorOp):
    def __init__(self, axes: tuple, dilation: int):
        self.axes = axes
        self.dilation = dilation

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def undilate(a, axes, dilation):
    return UnDilate(axes, dilation)(a)


class Conv(TensorOp):
    def __init__(self, stride: Optional[int] = 1, padding: Optional[int] = 0):
        self.stride = stride
        self.padding = padding

    def compute(self, A, B):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def conv(a, b, stride=1, padding=1):
    return Conv(stride, padding)(a, b)
```

### 文件：`python/needle/init/init_initializers.py` 与 `python/needle/nn/nn_basic.py`（HW4 关键片段）

```python
# python/needle/init/init_initializers.py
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


def kaiming_uniform(fan_in, fan_out, shape=None, nonlinearity="relu", **kwargs):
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

```python
# python/needle/nn/nn_basic.py 中新增的 BatchNorm2d（官方已提供，迁移时请保留）
class BatchNorm2d(BatchNorm1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x: Tensor):
        # nchw -> nhcw -> nhwc
        s = x.shape
        _x = x.transpose((1, 2)).transpose((2, 3)).reshape((s[0] * s[2] * s[3], s[1]))
        y = super().forward(_x).reshape((s[0], s[2], s[3], s[1]))
        return y.transpose((2,3)).transpose((1,2))
```

### 文件：`python/needle/nn/nn_conv.py`

```python
"""The module.
"""
from typing import List, Callable, Any
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np
from .nn_basic import Parameter, Module


class Conv(Module):
    """
    Multi-channel 2D convolutional layer
    IMPORTANT: Accepts inputs in NCHW format, outputs also in NCHW format
    Only supports padding=same
    No grouped convolution or dilation
    Only supports square kernels
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, bias=True, device=None, dtype="float32"):
        super().__init__()
        if isinstance(kernel_size, tuple):
            kernel_size = kernel_size[0]
        if isinstance(stride, tuple):
            stride = stride[0]
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride

        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION
```

### 文件：`python/needle/nn/nn_sequence.py`

```python
"""The module.
"""
from typing import List
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np
from .nn_basic import Parameter, Module


class Sigmoid(Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

class RNNCell(Module):
    def __init__(self, input_size, hidden_size, bias=True, nonlinearity='tanh', device=None, dtype="float32"):
        """
        Applies an RNN cell with tanh or ReLU nonlinearity.

        Parameters:
        input_size: The number of expected features in the input X
        hidden_size: The number of features in the hidden state h
        bias: If False, then the layer does not use bias weights
        nonlinearity: The non-linearity to use. Can be either 'tanh' or 'relu'.

        Variables:
        W_ih: The learnable input-hidden weights of shape (input_size, hidden_size).
        W_hh: The learnable hidden-hidden weights of shape (hidden_size, hidden_size).
        bias_ih: The learnable input-hidden bias of shape (hidden_size,).
        bias_hh: The learnable hidden-hidden bias of shape (hidden_size,).

        Weights and biases are initialized from U(-sqrt(k), sqrt(k)) where k = 1/hidden_size
        """
        super().__init__()
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def forward(self, X, h=None):
        """
        Inputs:
        X of shape (bs, input_size): Tensor containing input features
        h of shape (bs, hidden_size): Tensor containing the initial hidden state
            for each element in the batch. Defaults to zero if not provided.

        Outputs:
        h' of shape (bs, hidden_size): Tensor contianing the next hidden state
            for each element in the batch.
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class RNN(Module):
    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, nonlinearity='tanh', device=None, dtype="float32"):
        """
        Applies a multi-layer RNN with tanh or ReLU non-linearity to an input sequence.

        Parameters:
        input_size - The number of expected features in the input x
        hidden_size - The number of features in the hidden state h
        num_layers - Number of recurrent layers.
        nonlinearity - The non-linearity to use. Can be either 'tanh' or 'relu'.
        bias - If False, then the layer does not use bias weights.

        Variables:
        rnn_cells[k].W_ih: The learnable input-hidden weights of the k-th layer,
            of shape (input_size, hidden_size) for k=0. Otherwise the shape is
            (hidden_size, hidden_size).
        rnn_cells[k].W_hh: The learnable hidden-hidden weights of the k-th layer,
            of shape (hidden_size, hidden_size).
        rnn_cells[k].bias_ih: The learnable input-hidden bias of the k-th layer,
            of shape (hidden_size,).
        rnn_cells[k].bias_hh: The learnable hidden-hidden bias of the k-th layer,
            of shape (hidden_size,).
        """
        super().__init__()
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def forward(self, X, h0=None):
        """
        Inputs:
        X of shape (seq_len, bs, input_size) containing the features of the input sequence.
        h_0 of shape (num_layers, bs, hidden_size) containing the initial
            hidden state for each element in the batch. Defaults to zeros if not provided.

        Outputs
        output of shape (seq_len, bs, hidden_size) containing the output features
            (h_t) from the last layer of the RNN, for each t.
        h_n of shape (num_layers, bs, hidden_size) containing the final hidden state for each element in the batch.
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class LSTMCell(Module):
    def __init__(self, input_size, hidden_size, bias=True, device=None, dtype="float32"):
        """
        A long short-term memory (LSTM) cell.

        Parameters:
        input_size - The number of expected features in the input X
        hidden_size - The number of features in the hidden state h
        bias - If False, then the layer does not use bias weights

        Variables:
        W_ih - The learnable input-hidden weights, of shape (input_size, 4*hidden_size).
        W_hh - The learnable hidden-hidden weights, of shape (hidden_size, 4*hidden_size).
        bias_ih - The learnable input-hidden bias, of shape (4*hidden_size,).
        bias_hh - The learnable hidden-hidden bias, of shape (4*hidden_size,).

        Weights and biases are initialized from U(-sqrt(k), sqrt(k)) where k = 1/hidden_size
        """
        super().__init__()
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


    def forward(self, X, h=None):
        """
        Inputs: X, h
        X of shape (batch, input_size): Tensor containing input features
        h, tuple of (h0, c0), with
            h0 of shape (bs, hidden_size): Tensor containing the initial hidden state
                for each element in the batch. Defaults to zero if not provided.
            c0 of shape (bs, hidden_size): Tensor containing the initial cell state
                for each element in the batch. Defaults to zero if not provided.

        Outputs: (h', c')
        h' of shape (bs, hidden_size): Tensor containing the next hidden state for each
            element in the batch.
        c' of shape (bs, hidden_size): Tensor containing the next cell state for each
            element in the batch.
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class LSTM(Module):
    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, device=None, dtype="float32"):
        super().__init__()
        """
        Applies a multi-layer long short-term memory (LSTM) RNN to an input sequence.

        Parameters:
        input_size - The number of expected features in the input x
        hidden_size - The number of features in the hidden state h
        num_layers - Number of recurrent layers.
        bias - If False, then the layer does not use bias weights.

        Variables:
        lstm_cells[k].W_ih: The learnable input-hidden weights of the k-th layer,
            of shape (input_size, 4*hidden_size) for k=0. Otherwise the shape is
            (hidden_size, 4*hidden_size).
        lstm_cells[k].W_hh: The learnable hidden-hidden weights of the k-th layer,
            of shape (hidden_size, 4*hidden_size).
        lstm_cells[k].bias_ih: The learnable input-hidden bias of the k-th layer,
            of shape (4*hidden_size,).
        lstm_cells[k].bias_hh: The learnable hidden-hidden bias of the k-th layer,
            of shape (4*hidden_size,).
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def forward(self, X, h=None):
        """
        Inputs: X, h
        X of shape (seq_len, bs, input_size) containing the features of the input sequence.
        h, tuple of (h0, c0) with
            h_0 of shape (num_layers, bs, hidden_size) containing the initial
                hidden state for each element in the batch. Defaults to zeros if not provided.
            c0 of shape (num_layers, bs, hidden_size) containing the initial
                hidden cell state for each element in the batch. Defaults to zeros if not provided.

        Outputs: (output, (h_n, c_n))
        output of shape (seq_len, bs, hidden_size) containing the output features
            (h_t) from the last layer of the LSTM, for each t.
        tuple of (h_n, c_n) with
            h_n of shape (num_layers, bs, hidden_size) containing the final hidden state for each element in the batch.
            h_n of shape (num_layers, bs, hidden_size) containing the final hidden cell state for each element in the batch.
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype="float32"):
        super().__init__()
        """
        Maps one-hot word vectors from a dictionary of fixed size to embeddings.

        Parameters:
        num_embeddings (int) - Size of the dictionary
        embedding_dim (int) - The size of each embedding vector

        Variables:
        weight - The learnable weights of shape (num_embeddings, embedding_dim)
            initialized from N(0, 1).
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        """
        Maps word indices to one-hot vectors, and projects to embedding vectors

        Input:
        x of shape (seq_len, bs)

        Output:
        output of shape (seq_len, bs, embedding_dim)
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION
```

### 文件：`python/needle/data/datasets/cifar10_dataset.py` 与 `ptb_dataset.py`

```python
# python/needle/data/datasets/cifar10_dataset.py
import os
import pickle
from typing import Iterator, Optional, List, Sized, Union, Iterable, Any
import numpy as np
from ..data_basic import Dataset

class CIFAR10Dataset(Dataset):
    def __init__(
        self,
        base_folder: str,
        train: bool,
        p: Optional[int] = 0.5,
        transforms: Optional[List] = None
    ):
        """
        Parameters:
        base_folder - cifar-10-batches-py folder filepath
        train - bool, if True load training dataset, else load test dataset
        Divide pixel values by 255. so that images are in 0-1 range.
        Attributes:
        X - numpy array of images
        y - numpy array of labels
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def __getitem__(self, index) -> object:
        """
        Returns the image, label at given index
        Image should be of shape (3, 32, 32)
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def __len__(self) -> int:
        """
        Returns the total number of examples in the dataset
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION
```

```python
# python/needle/data/datasets/ptb_dataset.py
import os

import numpy as np
from needle import backend_ndarray as nd
from needle import Tensor

class Dictionary(object):
    """
    Creates a dictionary from a list of words, mapping each word to a
    unique integer.
    Attributes:
    word2idx: dictionary mapping from a word to its unique ID
    idx2word: list of words in the dictionary, in the order they were added
        to the dictionary (i.e. each word only appears once in this list)
    """
    def __init__(self):
        self.word2idx = {}
        self.idx2word = []

    def add_word(self, word):
        """
        Input: word of type str
        If the word is not in the dictionary, adds the word to the dictionary
        and appends to the list of words.
        Returns the word's unique ID.
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def __len__(self):
        """
        Returns the number of unique words in the dictionary.
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class Corpus(object):
    """
    Creates corpus from train, and test txt files.
    """
    def __init__(self, base_dir, max_lines=None):
        self.dictionary = Dictionary()
        self.train = self.tokenize(os.path.join(base_dir, 'train.txt'), max_lines)
        self.test = self.tokenize(os.path.join(base_dir, 'test.txt'), max_lines)

    def tokenize(self, path, max_lines=None):
        """
        Input:
        path - path to text file
        max_lines - maximum number of lines to read in
        Tokenizes a text file, first adding each word in the file to the dictionary,
        and then tokenizing the text file to a list of IDs. When adding words to the
        dictionary (and tokenizing the file content) '<eos>' should be appended to
        the end of each line in order to properly account for the end of the sentence.
        Output:
        ids: List of ids
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def batchify(data, batch_size, device, dtype):
    """
    Starting from sequential data, batchify arranges the dataset into columns.
    If the data cannot be evenly divided by the batch size, trim off the remainder.
    Returns the data as a numpy array of shape (nbatch, batch_size).
    """
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def get_batch(batches, i, bptt, device=None, dtype=None):
    """
    get_batch subdivides the source data into chunks of length bptt along dim 0.
    Inputs:
    batches - numpy array returned from batchify function
    i - index
    bptt - Sequence length
    Returns:
    data - Tensor of shape (bptt, bs) with cached data as NDArray
    target - Tensor of shape (bptt*bs,) with cached data as NDArray
    """
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION
```

### 文件：`apps/models.py` 与 `apps/simple_ml.py`（模型与训练脚本接口）

```python
# apps/models.py
import sys
sys.path.append('./python')
import needle as ndl
import needle.nn as nn
import math
import numpy as np
np.random.seed(0)


class ResNet9(ndl.nn.Module):
    def __init__(self, device=None, dtype="float32"):
        super().__init__()
        ### BEGIN YOUR SOLUTION ###
        raise NotImplementedError() ###
        ### END YOUR SOLUTION

    def forward(self, x):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


class LanguageModel(nn.Module):
    def __init__(self, embedding_size, output_size, hidden_size, num_layers=1,
                 seq_model='rnn', seq_len=40, device=None, dtype="float32"):
        """
        Consists of an embedding layer, a sequence model (either RNN or LSTM), and a
        linear layer.
        Parameters:
        output_size: Size of dictionary
        embedding_size: Size of embeddings
        hidden_size: The number of features in the hidden state of LSTM or RNN
        seq_model: 'rnn' or 'lstm', whether to use RNN or LSTM
        num_layers: Number of layers in RNN or LSTM
        """
        super(LanguageModel, self).__init__()
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def forward(self, x, h=None):
        """
        Given sequence (and the previous hidden state if given), returns probabilities of next word
        (along with the last hidden state from the sequence model).
        Inputs:
        x of shape (seq_len, bs)
        h of shape (num_layers, bs, hidden_size) if using RNN,
            else h is tuple of (h0, c0), each of shape (num_layers, bs, hidden_size)
        Returns (out, h)
        out of shape (seq_len*bs, output_size)
        h of shape (num_layers, bs, hidden_size) if using RNN,
            else h is tuple of (h0, c0), each of shape (num_layers, bs, hidden_size)
        """
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION
```

```python
# apps/simple_ml.py（HW4 CIFAR-10 与 PTB 训练/评估接口）
### CIFAR-10 training ###
def epoch_general_cifar10(dataloader, model, loss_fn=nn.SoftmaxLoss(), opt=None):
    """
    Iterates over the dataloader. If optimizer is not None, sets the
    model to train mode, and for each batch updates the model parameters.
    If optimizer is None, sets the model to eval mode, and simply computes
    the loss/accuracy.
    Returns: (avg_acc, avg_loss)
    """
    np.random.seed(4)
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def train_cifar10(model, dataloader, n_epochs=1, optimizer=ndl.optim.Adam,
          lr=0.001, weight_decay=0.001, loss_fn=nn.SoftmaxLoss):
    np.random.seed(4)
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def evaluate_cifar10(model, dataloader, loss_fn=nn.SoftmaxLoss):
    np.random.seed(4)
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


### PTB training ###
def epoch_general_ptb(data, model, seq_len=40, loss_fn=nn.SoftmaxLoss(), opt=None,
        clip=None, device=None, dtype="float32"):
    """
    Iterates over the data of shape (nbatch, batch_size) given from batchify.
    Returns: (avg_acc, avg_loss)
    """
    np.random.seed(4)
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def train_ptb(model, data, seq_len=40, n_epochs=1, optimizer=ndl.optim.SGD,
          lr=4.0, weight_decay=0.0, loss_fn=nn.SoftmaxLoss, clip=None,
          device=None, dtype="float32"):
    np.random.seed(4)
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def evaluate_ptb(model, data, seq_len=40, loss_fn=nn.SoftmaxLoss,
        device=None, dtype="float32"):
    np.random.seed(4)
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION
```

本页完整保留并精译 CMU 10-414 / 10-714（Fall 2026）**Homework 1（自动微分引擎）**的官方任务书（`hw1.ipynb`）及全部官方起始源码文件（`python/needle/autograd.py`、`python/needle/ops/ops_mathematic.py`、`python/needle/backend_numpy.py`、`python/needle/init/init_basic.py`、`apps/simple_ml.py` 等）。通过本次作业，你将从零构建课程核心深度学习框架 **needle**（**ne**cessary **e**lements of **d**eep **le**arning）的自动微分（Automatic Differentiation）引擎，并基于该引擎重新实现 HW0 中的 MNIST 两层神经网络分类器。

## 作业概述与环境配置

本次作业将启动你在整个学期中持续开发的 **needle**（**ne**cessary **e**lements of **d**eep **le**arning）框架实现。具体而言，本作业的目标是构建一个基础的**自动微分（Automatic Differentiation）**框架，随后利用该框架重新实现你在 HW0 中用于解决 MNIST 手写数字分类问题的简单两层神经网络。

首先，与 HW0 相同，请在 Colab 中通过“文件（File）”菜单选择“在云端硬盘中保存副本（Save a copy in Drive）”来保存本 Notebook 副本，然后运行下方代码块以配置工作目录并安装所需依赖包。

```python
# Code to set up the assignment
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/
!mkdir -p 10714
%cd /content/drive/MyDrive/10714
!git clone https://github.com/dlsys10714/hw1.git
%cd /content/drive/MyDrive/10714/hw1

!pip3 install --upgrade --no-deps git+https://github.com/dlsys10714/mugrade.git
!pip3 install numdifftools
```

```python
import sys
sys.path.append('./python')
sys.path.append('./apps')
from simple_ml import *
```

## `needle` 框架导览

关于 `needle` 框架的整体介绍，请参考课堂 Lecture 5 以及课堂配套的 [Jupyter Notebook（`5_automatic_differentiation_implementation.ipynb`）](https://github.com/dlsys10714/notebooks/blob/main/5_automatic_differentiation_implementation.ipynb)。在本次作业中，你将基于 `numpy` CPU 后端实现自动微分的基础功能（在后续作业中，你会将其迁移到包含 GPU 代码的自研线性代数库上）。本次作业的所有代码均使用 Python 编写。

围绕本次作业，`needle` 库中有两个最核心的文件：

- `python/needle/autograd.py`：定义计算图（Computational Graph）的基础数据结构，并构成整个自动微分引擎的核心骨架；
- `python/needle/ops/ops_mathematic.py`：包含各类算子（Operator）的实现，你将在本次作业以及后续课程中持续扩充该文件。

虽然自动微分的基本框架已在 `autograd.py` 中搭好，你仍应熟悉其中定义的几个核心类的基本概念。注意：我们**不建议**在开始动手编码前试图通读整个代码库（部分功能往往在亲手实现几个算子之后才会豁然开朗），但你应当先理解以下几个类的职责定位：

- **`Value`**：计算图中计算出的一个值，它既可以是对其他 `Value` 对象施加某个算子后得到的输出，也可以是一个常量（叶子节点）`Value` 对象。此处采用通用基类（再派生出如 `Tensor` 等子类），是为了在后续版本的 `needle` 中支持其他数据结构（如 `TensorTuple`）；目前你主要通过其子类 `Tensor` 与之交互。
- **`Op`**：计算图中的算子抽象。每个算子需要通过 `compute()` 方法定义其“前向（forward）”计算（即如何在 `Value` 对象的底层数据上执行运算），并通过 `gradient()` 方法定义其“反向（backward）”计算（即如何将上游传入的输出梯度与自身局部导数相乘）。编写算子的具体约定将在下文详述。
- **`Tensor`**：`Value` 的子类，对应实际的张量输出，即计算图中的多维数组。本次作业（及后续大部分作业）中你的所有代码都将操作该子类而非通用基类 `Value`。框架已预先提供若干便捷方法（如 Python 运算符重载），使你可以按常规 Python 语法操作张量，但在你实现对应的底层算子之前，这些重载方法尚无法正常工作。
- **`TensorOp`**：`Op` 的子类，专指返回 `Tensor` 对象的算子。你在本次作业中实现的所有算子均属于此类型。

## Question 1：实现前向计算 [10 pts]

首先，你需要为一系列新算子实现前向计算。为了理解其工作方式，请参考 `ops/ops_mathematic.py` 中已实现的 `EWiseAdd` 算子：

```python
class EWiseAdd(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a + b

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad, out_grad

def add(a, b):
    return EWiseAdd()(a, b)
```

该类实现遵循以下核心约定：

1. **`compute()` 仅操作底层原始数组**：`compute()` 负责执行“前向”计算，即完成算子本身的数值运算。必须强调的是，`compute()` 的输入均为 `NDArray` 对象（在当前初始版本中就是 `numpy.ndarray` 对象，后续作业中将替换为你自己实现的 `NDArray`）。也就是说，`compute()` 是在**原始数据对象**上直接计算，而不是在自动微分计算图的 `Tensor` 对象上计算。
   > **注**：NumPy 在某些边界场景（例如 0 维数组之间的运算）下并不严格遵守“输入 `NDArray`、输出 `NDArray`”的约定。由于修正这类 NumPy 行为的工程量较大，本次作业中允许保留由 NumPy 引起的此类不一致性；从 HW3 开始我们将从零构建自研 `NDArray` 库，届时该问题将不复存在。
2. **`gradient()` 操作 `Tensor` 对象**：我们将在下一题详细讨论 `gradient()`，但此处必须强调它与前向的关键区别——`gradient()` 接收的是 `Tensor` 参数。这意味着你在 `gradient()` 内部调用的任何运算**都应**通过 `TensorOp` 自身完成，从而使梯度计算本身也成为计算图的一部分（进而支持对梯度继续求导，即高阶自动微分）。
3. **辅助函数封装**：最后可以看到，我们还定义了辅助函数 `add()`，以避免每次相加都要书写略显繁琐的 `EWiseAdd()(a, b)`。所有算子的辅助函数均已为你写好，语义一目了然。

在本题中，你需要为以下 12 个算子类实现 `compute()` 方法。这些实现都非常直接，基本上只需一行调用对应的 NumPy 函数即可。注意，由于后续作业将切换到非 NumPy 后端，我们在文件中通过 `import numpy as array_api` 导入了 NumPy，因此如需调用常规的 `np.X()` 函数，请统一使用 `array_api.X()`：

- `PowerScalar`：将输入张量逐元素提升至给定整数标量幂次（1 个输入，参数 `scalar`）；
- `EWiseDiv`：两个输入张量的逐元素真除法（2 个输入）；
- `DivScalar`：输入张量逐元素除以给定标量（1 个输入，参数 `scalar` 为数值）；
- `MatMul`：两个输入张量的矩阵乘法（支持批量高维矩阵乘法，2 个输入）；
- `Summation`：沿指定轴对数组元素求和（1 个输入，参数 `axes` 为元组或整数/`None`）；
- `BroadcastTo`：将数组广播到新的目标形状（1 个输入，参数 `shape` 为元组）；
- `Reshape`：在不改变底层数据的前提下赋予数组新的形状（1 个输入，参数 `shape` 为元组）；
- `Negate`：逐元素取数值相反数（1 个输入）；
- `Transpose`：交换两个轴 `(axis1, axis2)` 的顺序，默认交换最后两个轴（1 个输入，参数 `axes` 为元组或 `None`）；
- `Log`：逐元素求自然对数（1 个输入）；
- `Exp`：逐元素求自然指数（1 个输入）；
- `EWisePow`：逐元素求幂，将第一个输入提升至第二个输入对应元素的幂次（2 个输入）。

本地测试与提交命令：

```python
!python3 -m pytest -v -k "forward"
```

```python
!python3 -m mugrade submit 'YOUR_GRADER_KEY_HERE' hw1 -k "forward"
```

## Question 2：实现反向计算 [25 pts]

完成计算图内各算子的前向函数后，为了基于计算图实现自动微分，我们需要能够计算反向传播——即将当前算子的局部导数与上游传入的反向梯度相乘。

进行此类推导最便捷的方法同样是先取“假（fake）”标量偏导（将所有变量视作标量求导），再根据张量形状匹配维度：我们提供的单元测试会自动通过数值微分校验你的实现是否正确。

反向模式自动微分（Reverse-Mode AD）的一般目标是：给定下游标量目标函数 $\ell$（它是 $f(x, y)$ 的函数），计算 $\ell$ 对输入 $x$（或 $y$）的梯度。形式化地，我们需要计算：

$$
\frac{\partial \ell}{\partial x} = \frac{\partial \ell}{\partial f(x, y)} \frac{\partial f(x, y)}{\partial x}
$$

其中“上游传入的反向梯度（incoming backward gradient）”正是项 $\frac{\partial \ell}{\partial f(x, y)}$，因此 `gradient()` 方法需要最终计算出该反向梯度与函数自身偏导数 $\frac{\partial f(x, y)}{\partial x}$ 的**乘积**。

为了更具体地理解这一过程，考察前文给出的逐元素加法函数：

$$
f(x, y) = x + y
$$

假设 $x, y \in \mathbb{R}^n$，则 $f(x, y) \in \mathbb{R}^n$。通过简单求导可得：

$$
\frac{\partial f(x, y)}{\partial x} = 1
$$

于是：

$$
\frac{\partial \ell}{\partial x} = \frac{\partial \ell}{\partial f(x, y)} \frac{\partial f(x, y)}{\partial x} = \frac{\partial \ell}{\partial f(x, y)}
$$

也就是说，关于第一个参数 $x$ 的梯度乘积恰好就等于传入的反向梯度 `out_grad`；关于第二个参数 $y$ 亦然。这正是 `EWiseAdd` 中 `gradient()` 方法所表达的逻辑：

```python
    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad, out_grad
```

此处函数直接返回传入的反向梯度（在本例中它本身就是反向梯度与各自偏导数的乘积）；并且由于 $f(x, y)$ 与 $x, y$ 尺寸完全一致，无需额外处理维度匹配。

再考察另一个例子——逐元素乘法（Hadamard 积）：

$$
f(x, y) = x \circ y
$$

其中 $\circ$ 表示 $x$ 与 $y$ 之间的逐元素乘法。该函数的偏导数为：

$$
\frac{\partial f(x, y)}{\partial x} = y, \qquad \frac{\partial f(x, y)}{\partial y} = x
$$

因此与传入反向梯度相乘后得到：

$$
\frac{\partial \ell}{\partial x} = \frac{\partial \ell}{\partial f(x, y)} \frac{\partial f(x, y)}{\partial x} = \frac{\partial \ell}{\partial f(x, y)} \cdot y
$$

若 $x, y \in \mathbb{R}^n$，则 $f(x, y) \in \mathbb{R}^n$，故 `gradient()` 返回的第一个元素就是逐元素乘积：

$$
\frac{\partial \ell}{\partial f(x, y)} \circ y
$$

这对应于 `EWiseMul` 类的 `gradient()` 实现：

```python
class EWiseMul(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a * b

    def gradient(self, out_grad: Tensor, node: Tensor):
        lhs, rhs = node.inputs
        return out_grad * rhs, out_grad * lhs
```

### 实现各算子的反向传播

请注意，与前向函数不同，`gradient()` 的参数是 `needle` 的 `Tensor` 对象。**必须仅使用 `needle` 算子（即定义在 `python/needle/ops/ops_mathematic.py` 中的操作）来实现反向传播**，而不要直接对底层 `numpy` 数据做 NumPy 运算，这样才能把梯度计算本身也纳入计算图中（唯一的特例是下文第 6 题中的 `ReLU` 算子：由于其梯度本身不可微，你可以安全地直接访问张量的底层数据）。

请完成以下 12 个算子类的 `gradient()` 方法：

- `PowerScalar`
- `EWiseDiv`
- `DivScalar`
- `MatMul`
- `Summation`
- `BroadcastTo`
- `Reshape`
- `Negate`
- `Transpose`
- `Log`
- `Exp`
- `EWisePow`

上述全部 `gradient()` 方法都可以仅使用 `python/needle/ops/ops_mathematic.py` 中已定义的算子实现，无需新增任何额外的前向算子。

**提示**：尽管乘法、除法等算子的梯度相对直观，但 `BroadcastTo` 或 `Summation` 的反向传播初看可能没那么直观。如果一时无从下手，可以通过数值梯度检验并打印实际梯度值来建立直觉（可参考 `tests/hw1/test_autograd_hw.py` 中的 `gradient_check()` 函数）。务必牢记：`out_grad` 的形状始终等于算子**输出**的形状，而 `gradient()` 返回的每个 `Tensor` 的形状必须始终严格等于该算子对应**输入**的原始形状。

### 检验反向传播的正确性

回顾课堂内容，我们可以通过中心差分数值梯度检验（Numerical Gradient Checking）来验证反向传播公式的正确性：

$$
\delta^T \nabla_\theta f(\theta) = \frac{f(\theta + \epsilon \delta) - f(\theta - \epsilon \delta)}{2 \epsilon} + o(\epsilon^2)
$$

我们在 `tests/hw1/test_autograd_hw.py` 中提供了 `gradient_check` 函数以执行该数值验证。

本地测试与提交命令：

```python
!python3 -m pytest -l -v -k "backward"
```

```python
!python3 -m mugrade submit 'YOUR_GRADER_KEY_HERE' hw1 -k "backward"
```

## Question 3：拓扑排序 [20 pts]

现在你的系统已经能够在张量上执行运算并构建出计算图。接下来，你需要编写自动微分所需的核心工具之一——[拓扑排序（Topological Sort）](https://en.wikipedia.org/wiki/Topological_sorting)。它使我们能够按合法依赖顺序（前向或反向）遍历计算图并在沿途计算梯度。此外，前两题构建的算子组件允许我们在反向拓扑遍历期间执行的操作继续向计算图中追加新节点（如课堂所述），从而“免费”获得高阶自动微分能力。

请填写 `python/needle/autograd.py` 中的 `find_topo_sort` 函数以及辅助函数 `topo_sort_dfs` 以实现拓扑排序。

#### 提示：

- 必须使用**后序深度优先搜索（Post-Order DFS）**，否则单元测试会因节点顺序不匹配而失败；
- `topo_sort_dfs` 并非强制要求，但将其作为递归辅助函数非常清晰好用；
- Lecture 4 讲义中的“通过扩展计算图实现反向模式 AD（Reverse mode AD by extending computational graph）”一节演示了正确节点排序的完整示例；
- 尽管在后续步骤中我们会逆序遍历该排序结果，但 `find_topo_sort` 本身应当按**前向方向**（从叶子输入指向最终输出）返回节点列表。

本地测试与提交命令：

```python
!python3 -m pytest -k "topo_sort"
```

```python
!python3 -m mugrade submit 'YOUR_GRADER_KEY_HERE' hw1 -k "topo_sort"
```

## Question 4：实现反向模式自动微分 [25 pts]

正确实现拓扑排序后，接下来你将利用它实现完整的反向模式自动微分（Reverse-Mode AD）。回顾上一讲内容，我们需要沿**逆拓扑序（Reverse Topological Order）**遍历计算图，并逐节点构造新的伴随量（Adjoint）节点。

在本题中，请实现 `python/needle/autograd.py` 中的 `compute_gradient_of_variables` 函数。完成后，`Tensor.backward()` 即可正常工作，它会自动计算梯度并将结果存入每个输入 `Tensor` 的 `.grad` 属性中。至此，我们的反向模式自动微分引擎便完整运转起来。你同样可以借助 `tests/hw1/test_autograd_hw.py` 中的 `gradient_check` 函数，通过对比数值梯度与自动微分结果来检验正确性。

> **原 Notebook 配图还原（Lecture 4 反向模式 AD 扩展计算图算法伪代码）**：
>
> ```text
> Algorithm: Reverse-Mode Automatic Differentiation (Compute Graph Extension)
> ---------------------------------------------------------------------------
> 1. 构造映射字典 node_to_grad = { output_node: [out_grad] }
>    （记录每个节点收到的所有来自下游消费者的偏伴随量列表）
> 2. 计算逆拓扑序：reverse_topo_order = reversed(find_topo_sort([output_node]))
> 3. 遍历 node ∈ reverse_topo_order：
>      (a) 累加该节点的全部上游梯度贡献，得到完整伴随量：
>            v_bar = sum_node_list(node_to_grad[node])
>          并将其记录至 node.grad = v_bar
>      (b) 若 node 不是叶子节点（node.op is not None）：
>            调用 input_grads = node.op.gradient_as_tuple(v_bar, node)
>            对每对 (input_node, grad_i) ∈ zip(node.inputs, input_grads)：
>              将 grad_i 追加到 node_to_grad[input_node] 列表中
> 4. 返回（或通过各节点的 .grad 属性读取伴随量）
> ```

正如课堂所讨论的，反向模式 AD 的计算结果本身依然是一个计算图。我们可以继续在该图上组合更多算子，甚至对梯度节点再次调用反向模式 AD 以求解二阶导数（本题最后两个测试用例即检验高阶求导能力）。

本地测试与提交命令：

```python
!python3 -m pytest -k "compute_gradient"
```

```python
!python3 -m mugrade submit 'YOUR_GRADER_KEY_HERE' hw1 -k "compute_gradient"
```

## Question 5：Softmax 损失 [10 pts]

接下来的两道题将在 MNIST 数据集上进行测试，因此我们需要复用你在 HW0 中编写的 `parse_mnist` 函数。

1. 首先，将你在 HW0 第 2 题中的解答复制粘贴到 `apps/simple_ml.py` 的 `parse_mnist` 函数中。

在本题中，你需要实现 `apps/simple_ml.py` 中的 `softmax_loss()` 函数（对应 HW0 第 3 题）。不同之处在于，本次 `softmax_loss` 接收的是表示 logits 的 `Tensor` 以及表示真实标签 one-hot 编码的 `Tensor`。回顾定义：对于取值范围为 $y \in \{1, \ldots, k\}$ 的多分类任务，给定单个样本的 logits 向量 $z \in \mathbb{R}^k$ 及真实类别 $y \in \{1, \ldots, k\}$（在本函数中以 one-hot 向量编码），其 Softmax 损失定义为：

$$
\ell_{\mathrm{softmax}}(z, y) = \log \sum_{i=1}^k \exp(z_i) - z_y
$$

2. 实现 `apps/simple_ml.py` 中的 `softmax_loss` 函数。

你可以以 HW0 的实现为起点，将其改写为兼容 `needle` 对象和算子的版本。与 HW0 一样，你实现的函数应当计算一个大小为 $m$ 的批次上的**平均** Softmax 损失：其中 `Z` 是形状为 $m \times k$ 的 `Tensor`（每行代表一个样本），`y_one_hot` 是形状为 $m \times k$ 的 `Tensor`（每行仅在真实标签对应列为 1，其余为 0）。最后请注意，函数返回的平均 Softmax 损失也必须是一个 `Tensor`。

本地测试与提交命令：

```python
!python3 -m pytest -k "softmax_loss_ndl"
```

```python
!python3 -m mugrade submit 'YOUR_GRADER_KEY_HERE' hw1 -k "softmax_loss_ndl"
```

## Question 6：两层神经网络的 SGD [10 pts]

与 HW0 第 5 题相同，你现在将为一个简单的两层神经网络实现随机梯度下降（SGD）。

具体而言，给定输入 $x \in \mathbb{R}^n$，我们考虑如下无偏置项的两层神经网络：

$$
z = W_2^T \mathrm{ReLU}(W_1^T x)
$$

其中 $W_1 \in \mathbb{R}^{n \times d}$ 和 $W_2 \in \mathbb{R}^{d \times k}$ 为网络权重（隐藏层维度为 $d$），$z \in \mathbb{R}^k$ 为网络输出的 logits。我们仍采用 Softmax / 交叉熵损失，将符号重载为批量矩阵形式 $X \in \mathbb{R}^{m \times n}$，优化目标为：

$$
\min_{W_1, W_2} \;\; \ell_{\mathrm{softmax}}\!\big(\mathrm{ReLU}(X W_1) W_2,\; y\big)
$$

完成本题包含三个步骤：

1. 首先，在 `python/needle/ops/ops_mathematic.py` 中实现 `ReLU` 算子的前向计算 `compute()`。
2. 接着，在 `python/needle/ops/ops_mathematic.py` 中实现 `ReLU` 类的反向计算 `gradient()`。**注意：在这个唯一特例下，允许在输出张量上直接调用 `.realize_cached_data()`，因为 ReLU 函数本身并不存在二阶导数**。
3. 最后，填写 `apps/simple_ml.py` 中的 `nn_epoch` 方法。

你同样可以以 HW0 的 `nn_epoch` 实现为基础进行改造。请注意与 HW0 的差异：此处输入的 `W1` 和 `W2` 已经是 `needle.Tensor` 对象，但输入数据 `X` 和 `y` 仍然是 NumPy 数组——你应像 HW0 一样按顺序遍历 `X` 和 `y` 的各个小批量（minibatch），将每个 `X_batch` 转换为 `Tensor`，并将 `y_batch` 做 one-hot 编码后转换为 `Tensor`。不同于 HW0 中手推两层 ReLU 网络的反向传播公式，这一次我们将直接调用 `Tensor` 类的 `.backward()` 方法，由自研自动微分引擎通用地求出所有梯度。对于每个小批量，在调用 `.backward()` 后，你应当在 `numpy` 中计算更新后的 `W1` 和 `W2` 数值，再用这些 `numpy` 数组构造新的 `Tensor` 对象赋给 `W1` 和 `W2`。最终函数应返回更新后的 `(W1, W2)` 元组（二者均为 `Tensor`）。

本地测试与提交命令：

```python
!python3 -m pytest -l -k "nn_epoch_ndl"
```

```python
!python3 -m mugrade submit 'YOUR_GRADER_KEY_HERE' hw1 -k "nn_epoch_ndl"
```

## 官方起始源码（Starter Code）全量归档

以下完整保留 HW1 官方仓库中的所有核心起始代码文件，便于逐行对照分析。

### 文件：`python/needle/__init__.py`

```python
from . import ops
from .ops import *
from .autograd import Tensor, cpu, all_devices

from . import init
from .init import ones, zeros, zeros_like, ones_like
```

### 文件：`python/needle/autograd.py`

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

# NOTE: we will import numpy as the array_api
# as the backend for our computations, this line will change in later homeworks

import numpy as array_api
NDArray = numpy.ndarray


class Op:
    """Operator definition."""

    def __call__(self, *args):
        raise NotImplementedError()

    def compute(self, *args: Tuple[NDArray]):
        """Calculate forward pass of operator.

        Parameters
        ----------
        input: np.ndarray
            A list of input arrays to the function

        Returns
        -------
        output: nd.array
            Array output of the operation

        """
        raise NotImplementedError()

    def gradient(
        self, out_grad: "Value", node: "Value"
    ) -> Union["Value", Tuple["Value"]]:
        """Compute partial adjoint for each input value for a given output adjoint.

        Parameters
        ----------
        out_grad: Value
            The adjoint wrt to the output value.

        node: Value
            The value node of forward evaluation.

        Returns
        -------
        input_grads: Value or Tuple[Value]
            A list containing partial gradient adjoints to be propagated to
            each of the input node.
        """
        raise NotImplementedError()

    def gradient_as_tuple(self, out_grad: "Value", node: "Value") -> Tuple["Value"]:
        """Convenience method to always return a tuple from gradient call"""
        output = self.gradient(out_grad, node)
        if isinstance(output, tuple):
            return output
        elif isinstance(output, list):
            return tuple(output)
        else:
            return (output,)


class TensorOp(Op):
    """Op class specialized to output tensors, will be alternate subclasses for other structures"""

    def __call__(self, *args):
        return Tensor.make_from_op(self, args)


class TensorTupleOp(Op):
    """Op class specialized to output TensorTuple"""

    def __call__(self, *args):
        return TensorTuple.make_from_op(self, args)


class Value:
    """A value in the computational graph."""

    # trace of computational graph
    op: Optional[Op]
    inputs: List["Value"]
    # The following fields are cached fields for
    # dynamic computation
    cached_data: NDArray
    requires_grad: bool

    def realize_cached_data(self):
        """Run compute to realize the cached data"""
        # avoid recomputation
        if self.cached_data is not None:
            return self.cached_data
        # note: data implicitly calls realized cached data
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
        value._init(
            None,
            [],
            cached_data=data,
            requires_grad=requires_grad,
        )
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


### Not needed in HW1
class TensorTuple(Value):
    """Represent a tuple of tensors.

    To keep things simple, we do not support nested tuples.
    """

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
        """Create a new tensor that shares the data but detaches from the graph."""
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
                # fall back, copy through numpy conversion
                cached_data = Tensor._array_from_numpy(
                    array.numpy(), device=device, dtype=dtype
                )
        else:
            device = device if device else cpu()
            cached_data = Tensor._array_from_numpy(array, device=device, dtype=dtype)

        self._init(
            None,
            [],
            cached_data=cached_data,
            requires_grad=requires_grad,
        )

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
        assert value.dtype == self.dtype, "%s %s" % (
            value.dtype,
            self.dtype,
        )
        self.cached_data = value.realize_cached_data()

    def detach(self):
        """Create a new tensor that shares the data but detaches from the graph."""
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
        # numpy array always sits on cpu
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
    """Take gradient of output node with respect to each node in node_list.

    Store the computed result in the grad field of each Variable.
    """
    # a map from node to a list of gradient contributions from each output node
    node_to_output_grads_list: Dict[Tensor, List[Tensor]] = {}
    # Special note on initializing gradient of
    # We are really taking a derivative of the scalar reduce_sum(output_node)
    # instead of the vector output_node. But this is the common case for loss function.
    node_to_output_grads_list[output_tensor] = [out_grad]

    # Traverse graph in reverse topological order given the output_node that we are taking gradient wrt.
    reverse_topo_order = list(reversed(find_topo_sort([output_tensor])))

    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def find_topo_sort(node_list: List[Value]) -> List[Value]:
    """Given a list of nodes, return a topological sort list of nodes ending in them.

    A simple algorithm is to do a post-order DFS traversal on the given nodes,
    going backwards based on input edges. Since a node is added to the ordering
    after all its predecessors are traversed due to post-order DFS, we get a topological
    sort.
    """
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def topo_sort_dfs(node, visited, topo_order):
    """Post-order DFS"""
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


##############################
####### Helper Methods #######
##############################


def sum_node_list(node_list):
    """Custom sum function in order to avoid create redundant nodes in Python sum implementation."""
    from operator import add
    from functools import reduce

    return reduce(add, node_list)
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

### 文件：`python/needle/init/__init__.py`

```python
from .init_basic import *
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

### 文件：`python/needle/ops/__init__.py`

```python
from .ops_mathematic import *
```

### 文件：`python/needle/ops/ops_mathematic.py`

```python
"""Operator implementations."""

from numbers import Number
from typing import Optional, List, Tuple, Union

from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp
import numpy

# NOTE: we will import numpy as the array_api
# as the backend for our computations, this line will change in later homeworks

BACKEND = "np"
import numpy as array_api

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
```

### 文件：`apps/simple_ml.py`

```python
"""hw1/apps/simple_ml.py"""

import struct
import gzip
import numpy as np

import sys

sys.path.append("python/")
import needle as ndl


def parse_mnist(image_filename, label_filename):
    """Read an images and labels file in MNIST format.  See this page:
    http://yann.lecun.com/exdb/mnist/ for a description of the file format.

    Args:
        image_filename (str): name of gzipped images file in MNIST format
        label_filename (str): name of gzipped labels file in MNIST format

    Returns:
        Tuple (X,y):
            X (numpy.ndarray[np.float32]): 2D numpy array containing the loaded
                data.  The dimensionality of the data should be
                (num_examples x input_dim) where 'input_dim' is the full
                dimension of the data, e.g., since MNIST images are 28x28, it
                will be 784.  Values should be of type np.float32, and the data
                should be normalized to have a minimum value of 0.0 and a
                maximum value of 1.0.

            y (numpy.ndarray[dypte=np.int8]): 1D numpy array containing the
                labels of the examples.  Values should be of type np.int8 and
                for MNIST will contain the values 0-9.
    """
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def softmax_loss(Z, y_one_hot):
    """Return softmax loss.  Note that for the purposes of this assignment,
    you don't need to worry about "nicely" scaling the numerical properties
    of the log-sum-exp computation, but can just compute this directly.

    Args:
        Z (ndl.Tensor[np.float32]): 2D Tensor of shape
            (batch_size, num_classes), containing the logit predictions for
            each class.
        y (ndl.Tensor[np.int8]): 2D Tensor of shape (batch_size, num_classes)
            containing a 1 at the index of the true label of each example and
            zeros elsewhere.

    Returns:
        Average softmax loss over the sample. (ndl.Tensor[np.float32])
    """
    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


def nn_epoch(X, y, W1, W2, lr=0.1, batch=100):
    """Run a single epoch of SGD for a two-layer neural network defined by the
    weights W1 and W2 (with no bias terms):
        logits = ReLU(X * W1) * W2
    The function should use the step size lr, and the specified batch size (and
    again, without randomizing the order of X).

    Args:
        X (np.ndarray[np.float32]): 2D input array of size
            (num_examples x input_dim).
        y (np.ndarray[np.uint8]): 1D class label array of size (num_examples,)
        W1 (ndl.Tensor[np.float32]): 2D array of first layer weights, of shape
            (input_dim, hidden_dim)
        W2 (ndl.Tensor[np.float32]): 2D array of second layer weights, of shape
            (hidden_dim, num_classes)
        lr (float): step size (learning rate) for SGD
        batch (int): size of SGD mini-batch

    Returns:
        Tuple: (W1, W2)
            W1: ndl.Tensor[np.float32]
            W2: ndl.Tensor[np.float32]
    """

    ### BEGIN YOUR SOLUTION
    raise NotImplementedError()
    ### END YOUR SOLUTION


### CODE BELOW IS FOR ILLUSTRATION, YOU DO NOT NEED TO EDIT


def loss_err(h, y):
    """Helper function to compute both loss and error"""
    y_one_hot = np.zeros((y.shape[0], h.shape[-1]))
    y_one_hot[np.arange(y.size), y] = 1
    y_ = ndl.Tensor(y_one_hot)
    return softmax_loss(h, y_).numpy(), np.mean(h.numpy().argmax(axis=1) != y)
```
